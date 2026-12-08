# BursaEdge

Decision support and paper trading for intraday trading on Bursa Malaysia.
Its job is to protect capital, act only where a validated, cost-adjusted edge exists, and
otherwise say **NO TRADE**. It never places live orders.

> **Decision support only. Not financial advice. Past performance does not predict future results.**

Full plan: [docs/PLAN.md](docs/PLAN.md).

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Skeleton, tooling, CI, Docker Compose | done |
| 1 | Data layer, Bursa rules/cost config, data health | in progress |
| 1b | Maybank live-quotes reader (optional) | not started |
| 2–6 | Backtester, risk engine, ML, UI, paper trading + alerts | not started |

## Run it locally without Docker (current setup on Ziqry's PC)

Needs only [uv](https://docs.astral.sh/uv/). Data goes to `data/bursaedge.db` (SQLite).

```powershell
cd backend
uv sync
# terminal 1: API + Data health page
uv run uvicorn bursaedge.api.main:app --port 8000
# terminal 2: recorder (only records during Bursa trading phases)
uv run bursaedge-record --symbols 1155 1023 5347
```

Then open <http://localhost:8000/data-health>. Keep the PC awake 08:30–17:00 MYT.

## Run it with Docker (later: Postgres + TimescaleDB + MLflow)

```bash
cp .env.example .env          # then change POSTGRES_PASSWORD (and DATABASE_URL to match)
                              # and set RECORDER_SYMBOLS, e.g. "1155 1023 5347"
docker compose up -d --build
```

- API health: <http://localhost:8000/health>
- Data health page: <http://localhost:8000/data-health>
- MLflow: <http://localhost:5000>

All ports bind to `127.0.0.1` only.

## Develop

```bash
cd backend
uv sync                       # Python 3.12
uv run pytest --cov=bursaedge
uv run ruff check . && uv run ruff format --check . && uv run mypy src
pre-commit install            # from repo root
```

## Architecture

```
Next.js UI (Phase 5) ──REST/SSE──▶ FastAPI
                                   ├─ data/     DataProvider (Yahoo | licensed stub | Maybank page*)
                                   │            point-in-time access, quality checks, recorder
                                   ├─ market/   ticks, lots, sessions, holidays, limits, costs
                                   ├─ features/ labels/ models/   (Phase 4)
                                   ├─ risk/     engine with veto power  (Phase 3)
                                   ├─ backtest/ paper/ signals/   (Phases 2, 3, 6)
                                   └─ alerts/   Discord bot (Phase 6)
PostgreSQL + TimescaleDB · MLflow                       * Phase 1b, optional
```

Rules that hold everywhere:

- **No lookahead.** Every bar carries `available_ts` (bar end + provider delay). Feature and label
  code reads data only through `PointInTimeBars.as_of(t)`. Tests poison future data and check
  nothing changes.
- **No remembered rates.** Every exchange rule and fee lives in `config/` with its source URL,
  retrieval date and a `verified` flag. Unverified or stale (>90 days) items turn the Data health
  page amber.
- **Risk engine overrides everything** (Phase 3). Live orders cannot be enabled: setting
  `LIVE_ORDERS_ENABLED=true` makes the app refuse to start.

## Config

| File | What |
|---|---|
| `config/bursa/sessions.yaml` | Trading phases, KL time; BursaEdge flat-by 16:45 policy |
| `config/bursa/ticks.yaml` | Tick table, 100-share board lot |
| `config/bursa/costs.yaml` | Clearing, stamp duty, Maybank brokerage profiles, SST |
| `config/bursa/limits.yaml` | Static price limits (**unverified**) |
| `config/bursa/holidays.yaml` | 2026–2027 Bursa holidays |
| `config/risk.yaml` | Capital (RM8,000), risk %, limits, kill switch |
| `config/universe.yaml` | Liquidity/price filters, boards, Shariah option |

## Known limitations (brutally honest)

- **No edge is the base case.** At RM8,000 a round trip costs about RM37 in fees (~0.46%) before
  the spread; with spread it is often ~1%. Most intraday signals don't clear that.
- **Yahoo data is a prototype source.** Delayed (assumed 15 min), unofficial, may break; short
  intraday history; no bid/ask, Level 2 or auction prints; **no delisted stocks, so any backtest
  on Yahoo history has survivorship bias**. The recorder exists to build our own history.
- **Spreads are estimated** until real quotes are available (Maybank reader or a licensed feed).
- **Unverified rules:** official static/dynamic price limits, whether auction phases end at random
  times, and whether SST is charged on Maybank brokerage (assumed yes, 8%, which may overstate
  costs). These must be closed before trusting any backtest.
- **Holiday observances** for Sunday holidays are derived from Bursa's published rule; Bursa's
  final announcements take precedence.
- **Corporate actions from Yahoo** have no announcement time; we treat them as known only from the
  ex-date, which is conservative but can delay adjustments.
- **Instrument master and status lists (PN17/GN3, IDSS, Shariah) are not ingested yet.**
- **Single user, local only.** Auth is minimal; do not expose to the internet.
- **Paper ≠ live:** no queue position, no market impact, and your own alert-to-order delay.
