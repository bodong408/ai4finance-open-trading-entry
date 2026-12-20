# AI4Finance Open Trading Challenge — Reproducible Entry

Autonomous, unlevered US-ETF quantitative trading entry built on the weight-centric interface of [AI4Finance-Foundation/FinRL-Trading](https://github.com/AI4Finance-Foundation/FinRL-Trading) (`FinRL-X`).

- **Execution:** Strictly **Alpaca Paper Trading** (`paper-api.alpaca.markets`, zero real capital)
- **Universe:** Liquid US-listed ETFs (`SPY`, `QQQ`, `TLT`, `GLD`, `DBC`, `EFA`, `EEM`, `EWJ`, `EWG`, `BIL`) — zero CFDs, zero leverage (`<= 100%`), idle capital parked in `BIL`
- **Reproducibility:** Fixed random seed (`SEED = 42`), `requirements.txt`, automated **GitHub Actions** CI (`ci_verify.yml`), verifiable daily logs (`logs/equity_curve.csv`, `logs/trade_log.csv`)
- **Risk Controls:** Pre-trade `-2%` daily loss kill-switch, `3%` rebalance deadband, sells before buys

## Run
```bash
pip install -r requirements.txt
pytest -v test_entry.py
python run_paper.py --dry-run    # read-only check
python run_paper.py --execute    # paper orders only when market is open
```
