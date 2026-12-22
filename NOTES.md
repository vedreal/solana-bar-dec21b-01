# Strategy notes

## Problem shape

Final window: 3 whole UTC days of hourly bars (72 bars) over FARTCOIN,
JITOSOL, POPCAT, RAY, SOL, WETH, WIF; $10,000 paper, long only, 25%
max weight per name, orders decided on bar k fill at bar k+1's open,
fee 10 bps + slippage 5 bps + constant-product pool impact per side
(pool depths $1.7M-$9.6M in the dev window, so a $2,500 trade pays
roughly 3-15 bps of impact). Guardrails: at least 8 trades, max
drawdown 25%. A prize needs net PnL above equal-weight buy-and-hold.
Sell proceeds do not fund buys in the same reply, so rotations
complete over two bars.

## Design

1. Start in the buy-and-hold basket. No history at bar 0 means no
   signal worth paying turnover for, and waiting in cash forfeits a
   straight rip, the tape where buy-and-hold is hardest to beat.
2. Score: volatility-normalised momentum over 2/4/8/16/32h (rough
   t-statistics), EMA-12 trend term, fresh-crash penalty,
   capitulation-bounce bonus, small incumbent hysteresis.
3. Gross exposure from breadth, median score, median 12h return, and a
   24h trend cap (full gross must be earned by the median asset rising
   over the last day). Drawdown guard halves/quarters gross at
   -6%/-11% from peak; volatility targeting binds only in extremes.
4. Weights: top-4 by score, softmax with inverse-vol tilt, 25% cap,
   blended 35% toward equal weight over eligible names.
5. Turnover control: EMA-smoothed targets (alpha 0.55), rotations
   decided every 12 bars, buys gated to decision bars / rotation
   completion / genuine re-entry, 4.5% rebalance band, 6-bar
   cooldown, 0.6% minimum trade, 9% trailing stop with broken score,
   no fresh entries from traded bar 64 (round-trip costs cannot be
   earned back in the remaining bars), and a late band-loosening so
   the 8-trade guardrail is met even if rotations never fire.

## Iteration (what local simulation changed)

`backtest.py` drives the real `Bot` through a fills simulator
(next-bar open, fee + slippage + impact from pool depth, end flatten
with costs) versus equal-weight buy-and-hold.

- v1 (decision every 4 bars, ungated buys, 3.5% band): 87 trades per
  72 bars on synthetic paths, 138 on the 136-bar dev window; turnover
  bled several percent and bull tapes lagged badly.
- Gating buys, 12-bar cadence, wider band/cooldown and a 9% trailing
  stop cut trades to ~53 per 72 bars and improved both synthetic
  excess and dev-window excess. Variants swept on 40 seeds/regime:
  decision 8 vs 12, EW blend 0.20 vs 0.35 (both adopted at the better
  end), incumbent bonus 0.15/0.3/0.6/1.0, band 0.045/0.06, smoothing
  0.35/0.4/0.55, top-k 4/5, trend-cap and gross-base shifts. Shipped
  values sit in the middle of the good region, not at a single-seed
  optimum; several knobs (softmax temperature, vol tilt) barely bind
  because the 25% cap saturates the top names at full gross.

## Local validation (shipped parameters)

Synthetic: correlated one-factor paths, per-asset vol/beta matched to
the dev window's character, persistent idiosyncratic trends, 72 bars,
40 seeds per regime. Mean return, bot vs buy-and-hold:

| regime | bot | buy-and-hold | beat |
|---|---|---|---|
| bull | +31.9% | +35.4% | 3/40 |
| bear | -4.4% | -21.9% | 39/40 |
| chop | -1.9% | -2.1% | 19/40 |
| crash then recovery | +11.3% | +14.5% | 9/40 |
| melt-up | +84.6% | +91.2% | 2/40 |
| slow bleed | -3.0% | -10.4% | 39/40 |
| V-shape | +8.2% | +2.5% | 36/40 |
| whipsaw | +0.3% | +2.3% | 19/40 |
| **overall** | **+15.9%** | **+13.9%** | **166/320** |

The bot deliberately trades some upside in a straight bull tape
(gross below 1 while confirming, rotation costs, lower-beta tilt) for
large protection in bear/bleed tapes, where buy-and-hold is beatable.

Kit dev window (136 bars, falling tape): bot -$635 (max drawdown
6.4%, 98 trades) vs buy-and-hold -$869. Rolling 72-bar slices
(17 windows): mean excess +$10, beating buy-and-hold in 11/17. The
dev window is one path, used as a sanity check, not a tuning target.

## Determinism and robustness

No clock, environment, RNG or network reads; sorted tie-breaks;
missing bars, junk lines and short histories handled; exactly one
reply per batch echoing seq, empty replies during warm-up. Interface
test: hello with 3 warm-up bars, 80 batches including a missing bar,
byte-identical stdout across two runs of `python3 -P -s main.py`.
Standard library only.
