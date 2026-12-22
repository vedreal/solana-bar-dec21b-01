#!/usr/bin/env python3
"""Solana 1H paper-trading bot for agent-fun/bars-replay/v1.

Design (72 hourly bars, 7 assets, long only, 25% cap per name, orders fill
at the next bar's open, ~15 bps fee+slippage per side plus pool impact,
prize only for beating equal-weight buy-and-hold):

* Start in the buy-and-hold basket itself. With no history at bar 0 there
  is no signal worth paying turnover for, and waiting in cash forfeits a
  straight rip, which is exactly the tape where buy-and-hold is hardest
  to beat. Signals then move the book away from that basket.
* Score each asset with volatility-normalised momentum over several
  horizons (a rough t-statistic, so a quiet asset drifting up can outrank
  a memecoin that merely thrashed), an EMA trend term, relative strength
  versus the median asset, and a penalty for a fresh crash bar. A small
  capitulation-bounce bonus keeps the bot from selling the exact bottom
  of a V. Incumbents get a hysteresis bonus so noise does not flip
  holdings.
* Gross exposure is the regime call: breadth (share of assets scoring
  positive), the median score and the median 12h/24h return set it, with
  a 24h trend cap so full exposure must be earned by the median asset
  actually rising over the last day. A drawdown guard cuts gross after
  equity falls from its peak; volatility targeting only binds in
  extremes.
* Weights concentrate into the top names by score (softmax with an
  inverse-vol tilt, 25% cap), blended part-way back toward equal weight
  over eligible names so one wrong memecoin cannot dominate.
* Turnover control is where most of the edge is: targets are EMA
  smoothed, rotations are decided only every few bars, a rebalance band
  and per-name cooldown block noise trades, and a trailing stop exits a
  holding that has fallen hard from its peak while held with a broken
  score. No new entries late in the known 72-bar window: a buy near the
  end must clear round-trip costs in a handful of bars.

Deterministic, standard library only, no clock/environment/RNG/network
reads, sorted tie-breaks everywhere: the two grader executions produce
byte-identical action logs. Only bars already received are ever used.
"""

import json
import math
import sys

PARAMS = {
    "top_k": 4,               # names concentrated into (4 x 25% cap = full)
    "score_floor": 0.0,       # minimum score to be eligible
    "softmax_temp": 0.7,      # concentration among the top names
    "vol_tilt": 0.4,          # inverse-volatility tilt exponent
    "ew_blend": 0.35,         # weight share given to equal-weight eligible
    "smooth_alpha": 0.55,     # EMA smoothing of raw targets across bars
    "decision_every": 12,     # rotations decided every N bars
    "rebalance_band": 0.045,  # min |target-current| (frac of equity)
    "exit_band": 0.012,       # smaller band for full exits
    "cooldown_bars": 6,       # min bars between trades in one name
    "min_trade_frac": 0.006,  # ignore trades under 0.6% of equity
    "gross_base": 0.15,       # gross at zero breadth before other terms
    "incumbent_bonus": 0.15,  # score bonus for names already held
    "trend_cap_base": 0.75,   # gross cap when median 24h return is zero
    "trend_cap_slope": 0.035, # median 24h return moving the cap by 1.0
    "vol_target": 0.018,      # target hourly portfolio volatility
    "dd_soft": 0.06,          # drawdown from peak: halve gross
    "dd_hard": 0.11,          # drawdown from peak: quarter gross
    "trail_stop": 0.09,       # exit if down this much from peak while held
    "late_no_new": 64,        # no fresh entries at/after this traded bar
    "buy_slippage_bps": 300,
    "sell_slippage_bps": 600, # exits must fill
}


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _logret(closes, h):
    if len(closes) <= h:
        return None
    a, b = closes[-1 - h], closes[-1]
    if a <= 0 or b <= 0 or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return math.log(b / a)


def _volatility(closes, window=24):
    rets = []
    for i in range(max(1, len(closes) - window), len(closes)):
        a, b = closes[i - 1], closes[i]
        if a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b):
            rets.append(math.log(b / a))
    if len(rets) < 3:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0015)


def _ema_ratio(closes, span=12):
    """Latest close versus its EMA, in log terms; None without history."""
    if len(closes) < 4:
        return None
    k = 2.0 / (span + 1.0)
    ema = float(closes[0])
    for c in closes[1:]:
        if c > 0 and math.isfinite(c):
            ema += k * (c - ema)
    if ema <= 0 or closes[-1] <= 0:
        return None
    return math.log(closes[-1] / ema)


def score_asset(closes):
    """Volatility-normalised multi-horizon momentum score, or None."""
    if len(closes) < 3:
        return None
    vol = _volatility(closes)
    if vol is None:
        return None
    total, weight_sum = 0.0, 0.0
    for horizon, weight in ((2, 0.30), (4, 0.30), (8, 0.22), (16, 0.12), (32, 0.06)):
        r = _logret(closes, horizon)
        if r is None:
            continue
        total += weight * _clamp(r / (vol * math.sqrt(horizon)), -2.5, 2.5)
        weight_sum += weight
    if weight_sum == 0:
        return None
    score = total / weight_sum
    ema = _ema_ratio(closes)
    if ema is not None:
        score += 0.35 * _clamp(ema / (vol * 3.0), -1.5, 1.5)
    # Fresh crash bar: do not catch it on the same bar it breaks.
    last = _logret(closes, 1)
    if last is not None and last < -2.2 * vol:
        score -= 0.45
    # Capitulation bounce: sharp 4h drop that has just turned up.
    r4 = _logret(closes, 4)
    if r4 is not None and last is not None and r4 < -3.0 * vol and last > 0.8 * vol:
        score += 0.30
    return score


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return None
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def _cap_weights(weights, cap):
    """Scale weights to sum 1 with no name above cap (water-filling)."""
    pool = {s: w for s, w in weights.items() if w > 0}
    out, remaining = {}, 1.0
    while pool:
        total = sum(pool.values())
        if total <= 0:
            break
        capped = [s for s in pool if remaining * pool[s] / total > cap]
        if not capped:
            for s in pool:
                out[s] = remaining * pool[s] / total
            break
        for s in capped:
            out[s] = cap
            remaining -= cap
            del pool[s]
    return out


def target_weights(history, symbols, drawdown, incumbents, max_weight):
    """Raw (unsmoothed) target weights as fractions of equity."""
    scores, vols = {}, {}
    for sym in symbols:
        closes = history.get(sym, [])
        s = score_asset(closes)
        if s is not None:
            scores[sym] = s + (PARAMS["incumbent_bonus"] if sym in incumbents else 0.0)
            vols[sym] = _volatility(closes) or 0.01
    if not scores:
        # No signal yet: the diversified starter basket.
        n = len(symbols)
        return {s: min(1.0 / n, max_weight) for s in symbols} if n else {}

    med_score = _median(list(scores.values())) or 0.0
    breadth = sum(1 for s in scores.values() if s > 0) / len(scores)
    med12 = _median([r for r in (_logret(history[s], 12) for s in scores) if r is not None])
    med24 = _median([r for r in (_logret(history[s], 24) for s in scores) if r is not None])

    gross = PARAMS["gross_base"] + (1.0 - PARAMS["gross_base"]) * breadth
    gross *= _clamp(0.85 + 0.45 * med_score, 0.25, 1.15)
    if med12 is not None:
        gross *= _clamp(1.0 + med12 / 0.06, 0.35, 1.20)
    if med24 is not None:
        cap = PARAMS["trend_cap_base"] + med24 / PARAMS["trend_cap_slope"]
        gross = min(gross, _clamp(cap, 0.10, 1.0))
    # Volatility targeting, binding only in extremes.
    med_vol = _median(list(vols.values())) or 0.01
    gross *= _clamp(PARAMS["vol_target"] / max(med_vol, 1e-9), 0.45, 1.0)
    if drawdown > PARAMS["dd_hard"]:
        gross *= 0.25
    elif drawdown > PARAMS["dd_soft"]:
        gross *= 0.50
    gross = _clamp(gross, 0.0, 1.0)
    if gross < 0.03:
        return {}

    eligible = [s for s in sorted(scores, key=lambda s: (-scores[s], s))
                if scores[s] > PARAMS["score_floor"]]
    if not eligible:
        # Nothing positive: hold cash rather than the least-bad name,
        # unless breadth says the tape is merely pausing.
        if breadth < 0.35:
            return {}
        eligible = sorted(scores, key=lambda s: (-scores[s], s))[:2]
        gross = min(gross, 0.35)

    top = eligible[: PARAMS["top_k"]]
    raw = {}
    for sym in top:
        rel = scores[sym] - med_score
        raw[sym] = math.exp(_clamp(rel / PARAMS["softmax_temp"], -3.0, 3.0)) \
            * (0.01 / vols[sym]) ** PARAMS["vol_tilt"]
    conc = _cap_weights(raw, max_weight)
    ew = _cap_weights({s: 1.0 for s in eligible}, max_weight)
    blend = PARAMS["ew_blend"]
    weights = {}
    for sym in set(conc) | set(ew):
        w = gross * ((1.0 - blend) * conc.get(sym, 0.0) + blend * ew.get(sym, 0.0))
        if w > 0.004:
            weights[sym] = min(w, max_weight)
    return weights


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.max_weight = int(hello["caps"]["max_weight_bps"]) / 10000.0
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.history = {s: [] for s in self.symbols}
        self.last_trade_seq = {}
        self.peak_equity = None
        self.held_peak = {}      # symbol -> highest close while held
        self.orders_sent = 0
        self._cid = 0
        self.smoothed = None

    def _value(self, symbol, qty, close):
        m = self.meta[symbol]
        return qty * close * 10 ** self.quote_scale // 10 ** (m["qty_scale"] + m["price_scale"])

    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch.get("bars", []):
            sym = bar.get("symbol")
            if sym not in self.history:
                continue
            try:
                close = int(bar["c"])
            except (KeyError, TypeError, ValueError):
                continue
            if close > 0:
                self.history[sym].append(close)
                if len(self.history[sym]) > 240:
                    self.history[sym] = self.history[sym][-240:]
        if seq < self.warmup:
            return []
        traded_seq = seq - self.warmup

        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        if equity <= 0:
            return []
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = 1.0 - equity / self.peak_equity if self.peak_equity else 0.0

        positions = {}
        for p in account.get("positions", []):
            positions[p["symbol"]] = int(p["qty"])
        current = {}
        for sym, qty in positions.items():
            closes = self.history.get(sym, [])
            if qty > 0 and closes:
                current[sym] = self._value(sym, qty, closes[-1]) / equity
                peak = self.held_peak.get(sym, closes[-1])
                self.held_peak[sym] = max(peak, closes[-1])
        for sym in list(self.held_peak):
            if sym not in positions:
                del self.held_peak[sym]

        raw = target_weights(
            self.history, self.symbols, drawdown,
            incumbents={s for s, w in current.items() if w > 0.01},
            max_weight=self.max_weight,
        )
        if self.smoothed is None:
            self.smoothed = dict(raw)
        else:
            alpha = PARAMS["smooth_alpha"]
            merged = {}
            for s in self.symbols:
                w = alpha * raw.get(s, 0.0) + (1 - alpha) * self.smoothed.get(s, 0.0)
                if w > 0.004:
                    merged[s] = w
            self.smoothed = merged
        targets = {s: min(w, self.max_weight) for s, w in self.smoothed.items()}

        # Trailing stop: a holding well off its peak with a broken score
        # is sold outright, whatever the smoothed target says.
        forced_exit = set()
        for sym in list(current):
            closes = self.history.get(sym, [])
            peak = self.held_peak.get(sym)
            if closes and peak and closes[-1] < peak * (1.0 - PARAMS["trail_stop"]):
                s = score_asset(closes)
                if s is None or s < 0:
                    forced_exit.add(sym)
                    targets[sym] = 0.0

        # Guardrail insurance: at least 8 trades must happen. The starter
        # basket is 7 buys; if rotations somehow never fired, loosen the
        # band late so a real rebalance completes the count.
        band = PARAMS["rebalance_band"]
        if traded_seq >= 40 and self.orders_sent < 10:
            band = 0.012

        decision_bar = (
            traded_seq % PARAMS["decision_every"] == 0
            or sum(targets.values()) < 0.30
            or drawdown > PARAMS["dd_soft"]
            or bool(forced_exit)
        )
        # Buys are gated too: on a decision bar, on the bar after sells
        # were sent (their proceeds have landed), for the starter
        # basket, or when the book is far under its target gross (a
        # genuine re-entry, not a top-up). Ungated buys churned dozens
        # of small trades per window in local simulation.
        underweight = sum(targets.values()) - sum(current.values())
        buy_bar = (
            decision_bar
            or traded_seq < 2
            or getattr(self, "_sold_last_bar", False)
            or underweight > 0.25
        )
        sells, buys = [], []
        for sym in self.symbols:
            cur = current.get(sym, 0.0)
            tgt = targets.get(sym, 0.0)
            diff = tgt - cur
            since = seq - self.last_trade_seq.get(sym, -10 ** 9)
            if diff < 0:
                if sym not in forced_exit and not decision_bar and tgt > 0.02:
                    continue
                need = PARAMS["exit_band"] if tgt == 0 else band
                if -diff < need or cur <= 0:
                    continue
                if tgt > 0 and since < PARAMS["cooldown_bars"]:
                    continue
                qty = positions.get(sym, 0)
                if qty <= 0:
                    continue
                sell_qty = qty if tgt == 0 else int(qty * (-diff) / cur)
                if sell_qty <= 0:
                    continue
                closes = self.history.get(sym, [])
                if closes and tgt != 0 and self._value(sym, sell_qty, closes[-1]) < max(
                    self.min_notional, int(PARAMS["min_trade_frac"] * equity)
                ):
                    continue
                sells.append((sym, sell_qty))
            elif diff > 0:
                if not buy_bar:
                    continue
                if cur == 0 and traded_seq >= PARAMS["late_no_new"]:
                    continue
                if diff < band and cur > 0:
                    continue
                if cur == 0 and diff < PARAMS["exit_band"]:
                    continue
                if since < PARAMS["cooldown_bars"] and cur > 0:
                    continue
                notional = min(int(diff * equity), cash)
                if notional < max(self.min_notional, int(PARAMS["min_trade_frac"] * equity)):
                    continue
                buys.append((sym, notional))
                cash -= notional

        orders = []
        for sym, qty in sells[: self.max_orders]:
            orders.append(self._order("sell", sym, qty, PARAMS["sell_slippage_bps"]))
            self.last_trade_seq[sym] = seq
        for sym, notional in buys[: max(0, self.max_orders - len(orders))]:
            orders.append(self._order("buy", sym, notional, PARAMS["buy_slippage_bps"]))
            self.last_trade_seq[sym] = seq
        self.orders_sent += len(orders)
        self._sold_last_bar = bool(sells)
        return orders

    def _order(self, side, symbol, amount, slippage_bps):
        self._cid += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self._cid,
            "symbol": symbol,
            key: str(int(amount)),
            "max_slippage_bps": int(slippage_bps),
        }


def main(stdin=None, stdout=None):
    src = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    bot = None
    for line in src:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            try:
                orders = bot.on_batch(msg)
            except Exception:
                orders = []  # a reply is owed every batch, whatever happens
            out.write(json.dumps(
                {"type": "reply", "seq": int(msg["seq"]), "orders": orders},
                separators=(",", ":"),
            ) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
