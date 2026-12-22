#!/usr/bin/env python3
"""Local validation: exact-ish fills simulator + synthetic regimes.

Orders decided on bar k fill at bar k+1 open with fee 10bps, slippage
5bps and constant-product impact (notional / pool depth, summed over
hops). Positions flatten at the final close with the same costs.
Buy-and-hold buys an equal slice of every asset on the first batch.
Dev bars come from the kit dataset (path passed as argv[1] or the
default kit-checks location); synthetic paths are seeded and labelled
by regime. Nothing here is read by main.py.
"""
import gzip
import json
import math
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import main as botmod

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
META = {  # price_scale, qty_scale from the kit manifest
    "FARTCOIN": (10, 6), "JITOSOL": (7, 9), "POPCAT": (11, 9), "RAY": (9, 6),
    "SOL": (7, 9), "WETH": (6, 8), "WIF": (10, 6),
}
CAPITAL = 10_000.0
FEE, SLIP = 0.0010, 0.0005


def hello():
    return {
        "type": "hello", "protocol": "agent-fun/bars-replay/v1", "seed": "7",
        "symbols": [{"symbol": s, "mint": "x", "price_scale": META[s][0],
                     "qty_scale": META[s][1]} for s in SYMBOLS],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": str(int(CAPITAL * 1e6))},
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500, "shorts": False, "leverage": False},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "latency_bars": 1,
    }


def simulate(bars):
    """bars: list per seq of {sym: (open, close, depth_usd_list)} floats.
    Returns (bot_pnl, bh_pnl, trades, max_dd) in USD."""
    bot = botmod.Bot(hello())
    cash, pos, pending = CAPITAL, {}, []
    trades, peak, max_dd = 0, CAPITAL, 0.0
    bh_cash, bh_pos = CAPITAL, {}
    for seq, bar in enumerate(bars):
        # fills for orders decided last bar, at this bar's open
        for side, sym, amount in pending:
            if sym not in bar:
                continue
            o, _c, depths = bar[sym]
            if side == "buy":
                spend = min(amount, cash)
                if spend < 1:
                    continue
                impact = sum(spend / d for d in depths if d > 0)
                qty = spend * (1 - FEE) / (o * (1 + SLIP + impact))
                pos[sym] = pos.get(sym, 0.0) + qty
                cash -= spend
                trades += 1
            else:
                qty = min(amount, pos.get(sym, 0.0))
                if qty <= 0:
                    continue
                gross = qty * o
                impact = sum(gross / d for d in depths if d > 0)
                cash += gross * (1 - FEE) / (1 + SLIP + impact)
                pos[sym] -= qty
                if pos[sym] <= 1e-12:
                    del pos[sym]
                trades += 1
        pending = []
        if seq == 0:  # buy-and-hold decides on batch 0, fills bar 1 open
            bh_pending = [(s, CAPITAL / len(SYMBOLS)) for s in SYMBOLS if s in bar]
        elif seq == 1:
            for sym, spend in bh_pending:
                o, _c, depths = bar[sym]
                impact = sum(spend / d for d in depths if d > 0)
                bh_pos[sym] = spend * (1 - FEE) / (o * (1 + SLIP + impact))
                bh_cash -= spend
        equity = cash + sum(q * bar[s][1] for s, q in pos.items() if s in bar)
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak if peak else 0)
        # build batch for the bot (integer wire format)
        wire_bars, wire_pos = [], []
        for sym in SYMBOLS:
            if sym not in bar:
                continue
            o, c, depths = bar[sym]
            ps = META[sym][0]
            wire_bars.append({
                "symbol": sym, "t": seq * 3600000,
                "o": str(int(o * 10 ** ps)), "h": str(int(max(o, c) * 10 ** ps)),
                "l": str(int(min(o, c) * 10 ** ps)), "c": str(int(c * 10 ** ps)),
                "v": None,
                "o_depth": [str(int(d * 1e6)) for d in depths],
                "c_depth": [str(int(d * 1e6)) for d in depths],
            })
        for sym, q in pos.items():
            wire_pos.append({"symbol": sym, "qty": str(int(q * 10 ** META[sym][1])),
                             "cost_quote_units": "0"})
        batch = {"type": "batch", "seq": seq, "t": seq * 3600000,
                 "bars": wire_bars, "fills": [],
                 "account": {"cash_quote_units": str(int(cash * 1e6)),
                             "positions": wire_pos,
                             "equity_quote_units": str(int(equity * 1e6))}}
        if seq < len(bars) - 1:
            for order in bot.on_batch(batch):
                sym = order["symbol"]
                if order["side"] == "buy":
                    pending.append(("buy", sym, int(order["notional_quote_units"]) / 1e6))
                else:
                    pending.append(("sell", sym, int(order["qty"]) / 10 ** META[sym][1]))
    last = bars[-1]
    final = cash
    for sym, q in pos.items():
        _o, c, depths = last[sym]
        gross = q * c
        impact = sum(gross / d for d in depths if d > 0)
        final += gross * (1 - FEE) / (1 + SLIP + impact)
        trades += 1
    bh_final = bh_cash
    for sym, q in bh_pos.items():
        _o, c, depths = last[sym]
        gross = q * c
        impact = sum(gross / d for d in depths if d > 0)
        bh_final += gross * (1 - FEE) / (1 + SLIP + impact)
    return final - CAPITAL, bh_final - CAPITAL, trades, max_dd


def load_dev(kit):
    per = {}
    for sym in SYMBOLS:
        rows = [json.loads(l) for l in gzip.open(
            pathlib.Path(kit) / "dataset" / "bars" / f"{sym}.ndjson.gz", "rt")]
        ps = META[sym][0]
        per[sym] = [(int(r["o"]) / 10 ** ps, int(r["c"]) / 10 ** ps,
                     [int(d) / 1e6 for d in r["o_depth"]]) for r in rows]
    n = min(len(v) for v in per.values())
    return [{s: per[s][i] for s in SYMBOLS} for i in range(n)]


# per-asset hourly vol / beta character matched loosely to the dev window
VOL = {"FARTCOIN": .011, "JITOSOL": .006, "POPCAT": .012, "RAY": .009,
       "SOL": .0065, "WETH": .0055, "WIF": .011}
BETA = {"FARTCOIN": 1.5, "JITOSOL": 1.05, "POPCAT": 1.6, "RAY": 1.3,
        "SOL": 1.0, "WETH": 0.9, "WIF": 1.5}
DEPTH = {"FARTCOIN": 3.5e6, "JITOSOL": 2.0e6, "POPCAT": 1.7e6, "RAY": 3.2e6,
         "SOL": 9.6e6, "WETH": 3.0e6, "WIF": 2.7e6}
REGIMES = {  # (market drift/hr, market vol/hr, idiosyncratic trend persistence)
    "bull": (0.0035, 0.006, 0.0012), "bear": (-0.0030, 0.007, 0.0012),
    "chop": (0.0, 0.006, 0.0006), "crash_recovery": (None, 0.009, 0.0010),
    "melt_up": (0.0070, 0.008, 0.0015), "slow_bleed": (-0.0012, 0.004, 0.0008),
    "v_shape": (None, 0.008, 0.0010), "whipsaw": (0.0, 0.010, 0.0004),
}


def synth(regime, seed, n=72):
    import zlib
    rng = random.Random(zlib.crc32(f"{regime}:{seed}".encode()))
    drift, mvol, persist = REGIMES[regime]
    price = {s: 100.0 for s in SYMBOLS}
    trend = {s: rng.gauss(0, persist) for s in SYMBOLS}
    bars = []
    for t in range(n):
        if regime == "crash_recovery":
            d = -0.008 if t < 18 else 0.0045
        elif regime == "v_shape":
            d = -0.005 if t < 36 else 0.0055
        elif regime == "whipsaw":
            d = 0.006 if (t // 9) % 2 == 0 else -0.006
        else:
            d = drift
        mkt = rng.gauss(d, mvol)
        bar = {}
        for s in SYMBOLS:
            trend[s] = 0.92 * trend[s] + rng.gauss(0, persist * 0.4)
            r = BETA[s] * mkt + trend[s] + rng.gauss(0, VOL[s] * 0.55)
            o = price[s]
            price[s] = o * math.exp(r)
            depths = [DEPTH[s]] if s in ("SOL", "RAY") else [DEPTH[s], 9.6e6]
            bar[s] = (o, price[s], depths)
        bars.append(bar)
    return bars


def run_all(kit, seeds=40):
    dev = load_dev(kit)
    print(f"dev full {len(dev)} bars: bot/bh/trades/dd =",
          tuple(round(x, 4) if isinstance(x, float) else x for x in simulate(dev)))
    wins, diffs = 0, []
    for start in range(0, len(dev) - 72 + 1, 4):
        b, h, tr, dd = simulate(dev[start:start + 72])
        diffs.append(b - h)
        wins += b > h
    print(f"dev rolling 72h ({len(diffs)} windows): mean excess ${statistics.mean(diffs):.0f}, "
          f"beat {wins}/{len(diffs)}")
    tot_b = tot_h = tot_beat = tot_n = 0
    for regime in REGIMES:
        bs, hs, beat = [], [], 0
        for seed in range(seeds):
            b, h, tr, dd = simulate(synth(regime, seed))
            bs.append(b); hs.append(h); beat += b > h
        print(f"{regime:15s} bot {statistics.mean(bs)/100:+6.2f}%  bh {statistics.mean(hs)/100:+6.2f}%  "
              f"beat {beat}/{seeds}")
        tot_b += sum(bs); tot_h += sum(hs); tot_beat += beat; tot_n += seeds
    print(f"{'OVERALL':15s} bot {tot_b/tot_n/100:+6.2f}%  bh {tot_h/tot_n/100:+6.2f}%  "
          f"beat {tot_beat}/{tot_n}")


if __name__ == "__main__":
    default = pathlib.Path.home() / ("workspace/makefun/kit-checks-20261222-0921/"
        "u-bryanphan-solana-1h-bar-paper-1071b92d/"
        "u-bryanphan-solana-1h-bar-paper-1071b92d-kit")
    run_all(sys.argv[1] if len(sys.argv) > 1 else default)
