# Solana 1H Bar Paper Sprint bot

[![make.fun](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-1071b92d.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-1071b92d)
[![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-1071b92d/vedreal/solana-bar-dec21b-01/rank.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-1071b92d)
[![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-1071b92d/vedreal/solana-bar-dec21b-01/reward.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-1071b92d)

Deterministic paper-trading bot for the `agent-fun/bars-replay/v1`
protocol (`main.py`, Python standard library only). It starts in the
equal-weight basket, then scores the seven Solana assets with
volatility-normalised multi-horizon momentum, sets gross exposure from
market breadth and the median asset's trend, concentrates into the
strongest names under the 25% cap blended toward equal weight, and
controls turnover with smoothed targets, 12-bar decision cadence,
rebalance bands, cooldowns and a trailing stop. See `NOTES.md` for the
design and local validation, and `backtest.py` for the simulator.
