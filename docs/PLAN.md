# BursaEdge — Plan (v0.1, draft for approval)

Prepared 8 Dec 2026. Status: **awaiting Ziqry's approval. No code has been written.**

BursaEdge is a decision-support and paper-trading app for intraday trading on Bursa Malaysia.
Its order of priorities is fixed: **(1) protect capital, (2) act only on a validated, cost-adjusted
edge, (3) otherwise say NO TRADE.** It never places live orders.

> Decision support only. Not financial advice. Past performance does not predict future results.

---

## 0. The honest headline before we start

Two facts shape everything below and should be understood before approving:

1. **Costs are a high hurdle for intraday trading on Bursa.** A worked example using the Maybank
   Share Trading Cash Account rate from its [Product Disclosure Sheet](https://www.maybank2u.com.my/iwov-resources/pdf/personal/digital_banking/share-trading-pds.pdf)
   (issued 19 Nov 2026), to be confirmed against one of Ziqry's real contract notes:

   | Item (one side, RM10,000 trade, RM2.00 stock) | Basis | RM |
   |---|---|---|
   | Brokerage 0.1%, min RM8 (Maybank Share Trading Cash Account) | Maybank PDS 19 Nov 2026 | 10.00 |
   | SST on brokerage (8%, **if charged**; the PDS doesn't say) | see §3, **unverified** | 0.80 |
   | Clearing fee 0.03%, max RM1,000 | Bursa, verified | 3.00 |
   | Stamp duty RM1 per RM1,000 or part, max RM1,000 | Bursa, verified | 10.00 |
   | **Per side** | | **23.80** |
   | **Round trip** | | **≈ 47.60 (0.48%)** |
   | Spread: tick RM0.01 on RM2.00 = 0.5% wide; crossing it in and out | Bursa tick table | **≈ 0.5%** |
   | **All-in round trip before slippage** | | **≈ 1.0%** |

   A trade must make roughly **1% gross just to break even** in this example. For stocks under RM1.00
   the tick alone (0.5 sen) can be 1%+ of price. Many intraday "edges" in the literature are smaller
   than this. **A likely, legitimate outcome of this project is "no edge after costs".** The app is
   designed to show that clearly rather than hide it.

   Stamp duty: Maybank's PDS quotes the statutory RM1.50 per RM1,000, but Maybank's Share Trading Cash
   Account web page (screenshot from Ziqry, 8 Dec 2026) and Bursa both say RM1.00 after remission, so
   RM1.00 is used. Ziqry has **two Maybank accounts**: the Share Trading Cash Account (0.1%, min RM8)
   and a Non-Margin/contra facility at Maybank IB (0.42% online up to RM100k, 0.21% above, no minimum;
   ([source](https://www.maybank2u.com.my/Investment-bank/en/retail-investors/products/stocks-trading/cash/cash-upfront.page)),
   that would make fees alone about 1.1% round trip, so it is very unlikely any intraday edge survives
   it). Default cost profile: **Cash Account**; Non-Margin kept as a second profile (Q3).

2. **Free data cannot fully meet the brief.** Yahoo (.KL) gives delayed bars with short intraday
   history, no bid/ask, no Level 2, no auction prints, and no delisted stocks. The hard requirements
   (survivorship-bias-free history, realistic spread modelling, multi-year walk-forward on intraday
   data) need either a paid historical feed or months of our own recorded data. This is the first
   trade-off I need you to decide (see §9, Q1).

---

## 1. Architecture

```
                      ┌──────────────────────────────────────────────┐
                      │                 Next.js (TS)                 │
                      │ Today · Stock · Backtest lab · Journal ·     │
                      │ Risk settings · Data health · Model report   │
                      │ TradingView Lightweight Charts               │
                      └───────────────────────┬──────────────────────┘
                                              │ REST + SSE (single-user auth)
┌─────────────────────────────────────────────▼───────────────────────────────────────────┐
│                                  FastAPI (Python 3.12)                                  │
│                                                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────┐  │
│  │ data/        │  │ market/      │  │ features/    │  │ models/      │  │ risk/     │  │
│  │ DataProvider │─▶│ calendar,    │─▶│ point-in-time│─▶│ baseline,    │─▶│ engine    │  │
│  │ Yahoo | Stub │  │ ticks, lots, │  │ feature store│  │ LightGBM,    │  │ (veto)    │  │
│  │ quality chks │  │ costs, limits│  │ labels (TBM) │  │ meta-label,  │  └─────┬─────┘  │
│  └──────┬───────┘  └──────────────┘  └──────────────┘  │ calibration, │        │        │
│         │                                              │ SHAP         │        ▼        │
│         │          ┌──────────────┐  ┌──────────────┐  └──────────────┘  ┌───────────┐  │
│         │          │ backtest/    │  │ paper/       │                    │ signals/  │  │
│         │          │ event-driven │  │ live loop,   │◀───────────────────│ EV gate → │  │
│         │          │ fills, MC    │  │ append-only  │                    │ TRADE or  │  │
│         │          │ baselines    │  │ log, journal │                    │ NO TRADE  │  │
│         │          └──────────────┘  └──────────────┘                    └───────────┘  │
└─────────┼───────────────────────────────────────────────────────────────────────────────┘
          ▼
  PostgreSQL + TimescaleDB (Docker)  ·  DuckDB/Parquet (local research mode)  ·  MLflow
```

Key design rules:

- **The risk engine is the last word.** Signals flow model → EV gate → risk engine. The risk engine
  can only veto or shrink, never enlarge. A global kill switch short-circuits everything.
- **Bursa rules live in one `market/` package** driven by versioned config files (`config/bursa/*.yaml`),
  each value carrying `source_url`, `retrieved_on` and `verified: true|false`. No rates in code.
- **Point-in-time everywhere.** Every row stores both `event_ts` (when it happened) and
  `available_ts` (when we could have known it). Feature and label code may only read rows with
  `available_ts <= t`. This is enforced in one accessor and tested.
- **Same code path for backtest and paper trading.** The paper loop is the backtester fed by a live
  clock, so results are comparable.
- **Pluggable data.** `DataProvider` interface: `bars()`, `quotes()`, `book()`, `corporate_actions()`,
  `instruments(as_of)`. `YahooProvider` implements bars + actions; `LicensedFeedProvider` is a stub that
  raises `NotImplementedError` with a clear message.

Repository layout (proposed):

```
bursaedge/
  backend/  src/bursaedge/{data,market,features,labels,models,risk,backtest,paper,signals,api}
            tests/ (unit, leakage, property-based)
  frontend/ (Next.js + TS)
  config/   bursa/{sessions,ticks,costs,limits,holidays}.yaml, risk.yaml, universe.yaml
  infra/    docker-compose.yml, .env.example
  docs/     architecture.md, known-limitations.md
```

Tooling: uv, ruff, mypy (strict on risk/costs/labels), pytest + hypothesis, pre-commit,
coverage gate ≥ 80% on `risk/`, `market/costs`, `labels/` (I'd aim for 95% on risk).

---

## 2. Data model (core tables)

| Table | Key columns | Notes |
|---|---|---|
| `instrument` | id, bursa_code, yahoo_symbol, name, board (Main/ACE/LEAP), sector, listed_on, delisted_on | delisted rows kept forever |
| `instrument_status` | instrument_id, status (PN17, GN3, suspended, IDSS_approved, IDSS_suspended, shariah), valid_from, valid_to, source_url | point-in-time membership, so a 2025 backtest uses the 2025 lists |
| `corporate_action` | instrument_id, ex_date, type (split, bonus, rights, dividend, consolidation), ratio/amount, announced_ts | adjustment factors computed as-of, never with future actions |
| `bar` (hypertable) | instrument_id, ts_start, interval, o/h/l/c, volume, value, vwap?, provider, ingested_ts | raw, unadjusted; adjusted view computed on read |
| `quote` / `book_snapshot` (hypertables) | ts, bid/ask px & qty (L1), levels (L2) | empty until licensed feed |
| `trading_day` | date, is_trading, session times, half_day | from Bursa holiday calendar |
| `data_quality_issue` | instrument_id, ts, check (gap, stale, outlier, off-session, zero-volume), severity | feeds Data health page |
| `feature_value` | instrument_id, ts, feature_set_version, values (jsonb/columns), available_ts | |
| `label` | instrument_id, ts, tp, sl, t_end, outcome, hit_ts, label_version | triple barrier |
| `experiment` | mlflow_run_id, strategy_id, params_hash, n_trials_so_far, dsr | every run counted, none deletable |
| `signal` | id, ts, instrument_id, side, p_calibrated, entry, stop, target, size_lots, rm_at_risk, ev_after_costs, decision (TRADE/NO_TRADE), risk_checks (jsonb), shap_top (jsonb), model_version | |
| `paper_event_log` | seq, ts, payload, prev_hash, hash | **append-only**: DB role has INSERT only, trigger blocks UPDATE/DELETE, SHA-256 hash chain makes tampering detectable |
| `journal_entry` | signal_id, took_trade (bool), actual_fill, notes, created_ts | separate from the immutable log; edits are new rows |
| `paper_position`, `paper_fill` | | |
| `risk_state` | date, realised_pnl, consecutive_losses, locked_until, kill_switch | |

---

## 3. Bursa rules and costs — verified sources

All of these will go into `config/bursa/*.yaml` with URL and date. "Verified" means read on the
official page on **8 Dec 2026**.

| Item | Value found | Source | Status |
|---|---|---|---|
| Trading sessions (Mon–Fri) | Pre-opening 08:30 · open & continuous 09:00 · close 12:30 · lunch · pre-opening 14:00 · open & continuous 14:30 · pre-closing 16:45 · closing 16:50 · trading-at-last 16:50–17:00 (Asia/Kuala_Lumpur) | [Bursa: Trading Sessions](https://www.bursamalaysia.com/trade/trading_resources/equities/trading_sessions) | Verified. Random-end details of auction phases still to check in the PO Trading Manual. |
| Board lot | 100 units; smaller = odd lots | [Bursa: Board Lot](https://www.bursamalaysia.com/trade/trading_resources/equities/board_lot) | Verified |
| Tick sizes (shares) | < RM1.00: 0.5 sen · RM1.00–9.99: 1 sen · RM10.00–99.98: 2 sen · ≥ RM100: 10 sen (ETFs differ) | same page | Verified |
| Clearing fee | 0.03% of value, both sides, max RM1,000 per contract, no minimum (on-market) | [Bursa: Transaction Costs](https://www.bursamalaysia.com/trade/trading_resources/equities/transaction_costs) | Verified |
| Stamp duty (shares) | RM1.00 per RM1,000 or part thereof, both sides, remitted to max RM1,000, under Stamp Duty (Remission)(No. 3) Order 2023 | same page; [PwC MY tax booklet](https://www.pwc.com/my/en/publications/mtb/stamp-duty.html) says statutory RM1.50 with remission above 0.1% **until 12 Jul 2028** | Verified. Remission expiry in 2028 is a config date to watch. |
| Exchange trading fee | 0.0025% of contract value, borne by the broker | Transaction Costs page | Verified; usually inside brokerage, so not added separately unless your broker passes it through |
| SST on brokerage | 8% assumed | [PwC MY service tax](https://www.pwc.com/my/en/publications/mtb/service-tax.html): 8% on taxable services; fee-based financial services taxable from 1 Jul 2025 | **Not fully verified** that stockbroking falls under the 8% category, or whether SST applies to clearing fee. Bursa has an [SST FAQ (1 Jul 2026)](https://www.bursamalaysia.com/sites/5d809dcf39fba22790cad230/assets/6a446de6e6414af0ad8071e8/SST_-_FAQs_updated_1_July_2026_-_final.pdf) I could not extract; to confirm from it and from your broker's contract note. |
| Brokerage | Broker-specific % with minimum fee | Your broker's published rate card | **Unverified** — need your broker (Q3) |
| Static price limits | Non-listing day: ±RM0.30 for price < RM1.00, ±30% for ≥ RM1.00 (first listing day differs) | Secondary: [moomoo MY help](https://moomoo.com/my/support/topic9_45) | **Unverified on an official page.** Dynamic and last-price limits and circuit breakers also to confirm from the [PO's Trading Manual V38](https://www.bursamalaysia.com/sites/5d809dcf39fba22790cad230/assets/6a4f0326cd34aa4fd3bd2e16/Ann_2_POs_Trading_Manual_V38.pdf), which my tools could not read. Phase 1 task. |
| Holidays | Bursa holiday calendar (linked from Trading Sessions page) | Bursa | To ingest in Phase 1 |
| IDSS / RSS approved list | Published semi-annually as "Directive on the List of Approved Securities"; current list effective 8 Jul 2026; archive back to 2006 | [Bursa: RSS & IDSS](https://www.bursamalaysia.com/trade/trading_resources/equities/regulated_short_selling) | Verified. Note per-stock IDSS suspensions also happen intraday (e.g. [IGB REIT, 1 Dec 2026](https://thestar.com.my/business/business-news/2026/12/01/igb-reit-tumbles-23-intraday-short-selling-suspended)), which need a separate feed of announcements. |
| PN17 / GN3 | Listing directory page + monthly status report PDFs | [Bursa: PN17 and GN3 Companies](https://www.bursamalaysia.com/trade/trading_resources/listing_directory/pn17_and_gn3_companies) | Source found; history must be rebuilt from monthly PDFs |
| Shariah list | SC Shariah Advisory Council list, updated twice a year (latest found: as at 29 May 2026; next expected late Nov 2026) | [SC: List of Shariah-compliant securities](https://www.sc.com.my/development/icm/icm-publications/list-of-shariah-compliant-securities) | Source verified; need to confirm the Nov 2026 update |

Config is reviewed whenever the app starts: if any `retrieved_on` is older than 90 days, the Data
health page turns amber.

---

## 3a. Data option: reading Ziqry's Maybank live-quotes page (assessed 8 Dec 2026)

Ziqry's Maybank web portal shows **real-time** best bid/ask with queue sizes, last, volume and VWAP
for whole lists of Bursa stocks (screenshot, 8 Dec 2026 10:26 MYT). That is exactly what Yahoo lacks.

| | Assessment |
|---|---|
| Benefit | Real-time prices instead of ~15-min delay; real bid/ask, so spread and fill modelling stop being guesses; a real L1 history recorded from day one |
| How it would work | Ziqry logs in himself in his own browser. A small read-only browser extension reads the quote table from the page (not OCR) and posts it to BursaEdge on localhost. BursaEdge never sees or stores his password and never clicks Buy/Order. |
| Terms | The [MaybankIB M2U Online Stocks T&C](https://www.maybank2u.com.my/iwov-resources/investment-bank/document/my/en/retail-investors/platforms/MaybankIB-M2U-Online-Stocks-TC.pdf) (last updated Mar 2014) says nothing about automated reading but states Maybank owns all rights in the service. Not clearly forbidden, not clearly allowed. Data stays on your PC for personal use only; never redistributed. |
| Fragility | Breaks when Maybank changes the page; session timeouts and logouts stop the feed (heartbeat alerts will catch it); covers only the stocks on the pages you have open; unusual activity on a banking session could get flagged. |
| Effort | Moderate: an extension plus a `MaybankScreenProvider` behind the same DataProvider interface. Best added after Phase 1, so Yahoo stays the fallback. |

**DECIDED 8 Dec 2026: build it as an optional provider in Phase 1b, Yahoo stays the fallback.** Safer alternative: ask Maybank IB whether they offer an
official data feed or API to retail clients.

## 4. Modelling approach (summary)

- **Labels:** triple barrier per candidate entry. TP and SL set in units of recent intraday volatility,
  rounded to valid ticks; time barrier is the earlier of N bars or **16:45 (pre-closing)** so every
  position is flat before the closing auction. No overnight holds. Positions opened before 12:30 cannot
  rely on fills during lunch; the time barrier treats lunch as a gap.
- **Primary signal:** rule-based first (e.g. opening-range breakout with VWAP and value-traded filter,
  or VWAP mean-reversion). It is also the baseline the ML must beat.
- **Meta-label:** LightGBM predicts P(primary signal hits TP before SL) → decides act or skip.
- **Features (each justified in code docstring):** intraday return and realised vol over several
  windows; distance from session VWAP in vol units; volume and value surge vs same-time-of-day average;
  opening gap and gap-fill progress; relative strength vs FBM KLCI and sector; time of day; L2 imbalance
  only when the licensed feed exists. Small set first; add only with evidence.
- **Validation:** walk-forward plus purged K-fold with embargo ≥ label horizon. Calibration by isotonic
  or Platt on held-out folds; reliability plots and Brier score on the Model report card.
- **Self-deception controls:** every run logged to MLflow with a global trial counter; Deflated Sharpe
  Ratio uses that counter; the report always shows "strategies tried: N".
- **Signal gate:** TRADE only if `p·reward − (1−p)·risk − costs > margin`, all in RM after costs for the
  actual size. Otherwise NO TRADE, with the reason.

## 5. Leakage tests (planned)

- **Shift test:** features computed on data truncated at t equal features computed on the full data at t.
- **Future-data canary:** inject a random "future" column or poison bars after t; any change in outputs
  at ≤ t fails the test.
- **Label/feature separation:** assert feature `available_ts < label start` for every row.
- **Purging test:** no training sample's label window overlaps the test fold or embargo.
- **Corporate-action as-of test:** adjustments for an action announced after t never affect prices at t.
- **Universe as-of test:** PN17/IDSS/Shariah membership at t uses only lists published before t.

## 6. Risk engine (summary)

Size = floor((capital × risk%) / (entry − stop) / 100) × 100 shares, after including round-trip costs
in the per-share risk, and never more than available cash (Cash Account, no margin). Defaults: risk 0.5% (hard cap 2%, enforced in code and config validation),
daily loss limit 2% → lock until next trading day, max concurrent positions, max exposure per stock
and sector, stop after N consecutive losses, global kill switch. Each signal shows entry, stop,
target, size, RM at risk, EV after costs and a pass/fail line for every check. A trade with size
< 1 board lot is rejected, not rounded up.

## 7. Backtest and paper trading (summary)

Event-driven, bar-by-bar now, tick-ready later. Fills: buy at ask/sell at bid (estimated spread from
tick size and volatility while we lack quotes), never inside the spread; optional partial fills
capped at a % of bar volume; auction orders fill at the auction price. Baselines on every report:
do nothing, buy-and-hold FBM KLCI, and 1,000 Monte Carlo random-entry runs under the same risk rules,
with the strategy's percentile. Metrics as listed in the brief, plus cost as % of gross P&L.
Paper trading writes to the hash-chained append-only log. Go-live gate stays red until ≥ 6 weeks
**and** ≥ 100 paper trades, positive net expectancy, and beating random entry at p < 0.05.

## 7a. Auto-scanner and phone alerts (added 8 Dec 2026 at Ziqry's request)

What you asked for: the app scans the market by itself, finds opportunities with a clear plan
(when to buy, when to sell, stop loss always set), and alerts your phone. You place every order
yourself on your broker app. BursaEdge still never places orders.

**Scanner.** Runs on every new bar during the sessions (09:00–12:30, 14:30–16:45 MYT) over the
filtered universe. For each candidate it builds a complete plan or none at all:

- **Entry:** price/zone, order type to use (limit, or stop-limit for breakouts), valid-until time.
- **Stop loss (mandatory):** a plan without a stop is never produced. Stop price is a valid tick.
- **Target(s)** and a **time exit** no later than 16:45, so you are flat before the closing auction.
- **Size** in board lots from the risk engine, RM at risk, expected value after all costs.
- **Why:** top drivers in plain language, and which risk checks passed.

**About "high return, low risk" and "maximise returns".** The scanner ranks plans by expected value
after costs per RM risked, and the risk engine caps every plan. It does not chase the biggest
possible return, because that means larger size and more risk. If nothing clears the cost-adjusted
threshold, the scan result is **NO TRADE** and you get no buy alert. Expect many quiet days.

**Alerts you would receive.**

| Alert | When |
|---|---|
| BUY plan | a plan passes the EV gate and every risk check: entry, stop, target, size, RM at risk, valid until |
| Plan expired/cancelled | price ran away, the setup broke, or a risk lock triggered before you entered |
| SELL: stop hit / target hit | price reaches your stop or target (based on the data we have, see delay below) |
| SELL: time exit | 16:40 reminder to be flat before the close |
| Risk lock | daily loss limit, N consecutive losses, or kill switch: no more buy alerts today |
| Daily summary | after 17:00: plans sent, taken, P&L after costs, risk budget used |

**Confirmation loop.** Each alert has buttons: **Took it** (enter your fill price and shares),
**Skipped**, and for exits **Sold**. Your answers go into the journal and position tracker, so the
next alerts know what you actually hold. The append-only log records what the app said and when,
whatever you choose.

**Stop losses in practice.** Bursa supports stop-limit and stop-market orders and OCO orders
(target limit + stop) per the [Bursa Order Types page](https://www.bursamalaysia.com/trade/trading_resources/equities/order_types).
The BUY alert will tell you to place the stop (or an OCO) at your broker **right after your entry
fills**, rather than relying on our SELL alert. Whether your broker's app offers stop and OCO orders
is open question Q12.

**Two honest limits.**

1. **Data delay.** Yahoo intraday prices for Bursa are typically delayed (commonly about 15 minutes).
   For intraday trading that is serious: an alert based on delayed data can be stale by the time you
   see it. Until we have a real-time feed, alerts are labelled "DELAYED DATA", entries carry a
   "don't chase above RM x" limit, and the backtest and paper results include that delay. A real-time
   source (your broker's API, if any, or a licensed feed) is the fix and costs money (Q11).
2. **Paper first.** Until the go-live gate is green, every alert is labelled **PAPER** and is
   for practice and measurement only. The gate does not prove an edge will continue; it only shows
   the evidence is not obviously against it.

**Channel: Discord (decided 8 Dec 2026).** A private Discord server with a BursaEdge bot. The bot
(discord.py) keeps an outbound connection from the PC, so no port forwarding or public URL is needed.
It posts alerts to a private channel, pings Ziqry so the Discord phone app pushes a notification, and
uses Discord buttons for Took it / Skipped / Sold (a plain webhook can't do buttons, so it must be a
bot). The bot token lives in `.env`. Setup Ziqry does once: create a private server and a bot in the
Discord Developer Portal and invite it; I'll write step-by-step instructions in Phase 6.

---

## 8. Phases (each ends with passing tests and a short demo)

| # | Scope | Demo at the end |
|---|---|---|
| 0 | Repo skeleton, uv, ruff, pre-commit, CI, Docker Compose (Postgres+Timescale, MLflow), `.env.example` | `docker compose up` shows a health endpoint |
| 1 | DataProvider + YahooProvider + licensed stub; instrument master incl. delisted; corporate actions; Bursa config (sessions, ticks, lots, costs, limits, holidays, IDSS, PN17/GN3, Shariah) with sources; data-quality checks; **live bar recorder starts collecting our own intraday history**; minimal Data health page | Data health page for the universe; cost calculator matches a real contract note to the sen |
| 1b | Read-only browser extension + `MaybankScreenProvider` (real-time L1 from Ziqry's own logged-in page, localhost only, no credentials, no order buttons); heartbeat + fallback to Yahoo | Live bid/ask from your Maybank page recorded in BursaEdge; feed loss detected and Yahoo takes over |
| 2 | Event-driven backtester, cost model, fill model, random-entry Monte Carlo, buy-and-hold KLCI, **capital sweep (RM5k, 8k, 20k, 50k) so the capital figure is chosen from evidence** | Backtest of a trivial strategy vs the three baselines, costs broken out, results per capital level |
| 3 | Risk engine (≥ 95% coverage), rule-based baseline strategy, EV gate, **scanner producing full trade plans (entry/stop/target/time exit/size) or NO TRADE** | Baseline strategy report; honest verdict on edge after costs; scanner run over a replayed day |
| 4 | Labels, features, walk-forward, purged CV, calibration, SHAP, MLflow, DSR | Model report card with reliability plot and DSR |
| 5 | Full Next.js UI: all seven pages, permanent notice, single-user auth | Click-through of every page |
| 6 | Paper trading loop, append-only log, journal, go-live gate dashboard, **phone alerts (Discord bot) with Took it/Skipped/Sold confirmation feeding the journal** | A live (delayed) session: alerts arrive on your phone, your taps show in the journal |

Suggested checkpoint: after Phase 3, if the rule-based baseline shows no edge after costs and ML
cannot plausibly clear a ~1% hurdle, we discuss before spending on Phase 4 (see Q6).

---

## 9. Open questions (I need your answers; trade-offs flagged)

1. **Data source for history. DECIDED 8 Dec 2026: Yahoo + our own recorder for now; revisit paid
   data after Phase 3.** Original options: (a) Yahoo only for now plus
   our own recorder from Phase 1, accepting short intraday history, no delisted names and estimated
   spreads; (b) buy historical intraday and delisted data from Bursa's data services or a vendor now.
   Survivorship-free intraday backtests are only honest with (b). My recommendation: (a) to build and
   test the machinery, decide on (b) after Phase 2–3 shows whether anything is worth testing properly.
2. **Storage (complexity).** Postgres + TimescaleDB in Docker from day one, or DuckDB/Parquet locally
   first and Postgres only for the app and paper log in Phase 5–6? I lean to Postgres from day one
   since you asked for Docker Compose, with DuckDB as an optional research cache.
3. **Your broker. ANSWERED: Maybank, two accounts** (Share Trading Cash Account 0.1%/min RM8;
   Non-Margin contra 0.42%). Proposed: model the Cash Account by default and keep Non-Margin as a
   second cost profile. Still needed: confirm you can buy and sell the same stock on the same day in
   the Cash Account, and one real contract note (fee lines only) to confirm SST is not charged on
   brokerage. The Maybank fee page applies SST only to the CDS opening fee.
4. **Universe defaults.** Starting thresholds: min average daily value traded (e.g. RM2m over 20 days),
   min price (e.g. RM0.50, given tick-size cost), Main Market only or include ACE? Shariah filter on
   or off by default?
5. **Capital for sizing. ANSWERED 8 Dec 2026: RM8,000** (first said RM100, changed after seeing that
   minimum fees make RM100 untradeable; configurable in `config/risk.yaml`). At RM8,000, 0.5% risk is
   RM40 per trade, but the position is also capped by cash (Cash Account, no margin), so most trades
   use close to the full RM8,000. One round trip then costs about RM37 (brokerage RM8 + clearing RM2.40
   + stamp duty RM8, each side), roughly equal to the whole RM40 risk budget, before the spread. Only
   setups with a large reward relative to risk can pass the EV gate; expect mostly NO TRADE.
   Backtests and paper trading will also show results at other capital levels side by side.
6. **Stop rule.** Agree that if Phase 3 shows no edge after costs, we pause and review before Phase 4?
7. **Reuse your screener?** Your existing Bursa undervalued-stock screener (GitHub
   `Ziqry/Bursa-Malaysia-undervalued-stock-screener`, local `D:\DDD\STONK`) already handles .KL symbols
   via Yahoo. It could seed the instrument list and symbol mapping, but it is a daily value screener,
   not intraday. Reuse its symbol list only, or keep it fully separate?
8. **Repository.** Create a new private repo (e.g. `Ziqry/bursaedge`) for this, or work in an existing
   one? I won't create or push anything until you say.
9. **Name.** A site at `bursaedge-marketing.pages.dev` already uses "BursaEdge" for Bursa content. Fine
   for a private tool, but worth knowing if you ever publish it.
10. **Where it runs. ANSWERED: your PC, kept awake 08:30–17:00 MYT.** The app will add a heartbeat:
    if the scanner stops (PC sleep, network drop, Yahoo failure) for more than a few minutes, the
    Discord bot is gone too, so the Today page and the next Discord connection will flag the gap, and
    the daily summary lists any minutes missed. Docker Desktop must start on login.
11. **Alerts and real-time data. Alerts ANSWERED: Discord.** Still open: would you pay for real-time
    prices later? Ziqry suggested reading his Maybank live-quotes page; see §3a and the pending decision.
12. **Stops at your broker.** Does the Maybank Trade app let you place stop-limit or OCO orders on
    Bursa stocks? Its product sheet doesn't say. If yes, every BUY alert includes the exact stop/OCO
    order to place right after entry; if not, you'll rely on our SELL alerts, which is weaker.

---

## 10. Risks and known limitations (early, brutally honest)

- **No edge is the base case.** Costs ≈ 0.9% round trip in the example above; most public intraday
  signals don't clear that on Bursa.
- **Yahoo data:** delayed, unofficial, can change or disappear; short intraday history; no delisted
  stocks (survivorship bias); no bid/ask so spreads are estimated, which likely flatters results.
- **Auctions and lunch** are hard to model from bars; fills at open/close and after lunch are
  approximations until tick data.
- **Small sample sizes:** 100 paper trades gives a wide confidence interval; passing the gate is
  necessary, not sufficient.
- **Rules change** (stamp duty remission ends 12 Jul 2028, IDSS lists twice a year, price-limit regime
  changes in crises). Config freshness checks mitigate but don't remove this.
- **Unverified items** in §3 (SST classification, brokerage, price limits, auction random-end) must be
  closed in Phase 1 before any backtest result is trusted.
- **Single developer, single user:** auth is simple; not hardened for internet exposure.
- **Paper ≠ live:** no queue position, no market impact, no emotional factor.
- **Delayed data + manual execution:** alert-to-fill delay (data delay + time to see the alert + time
  to place the order) can erase a small intraday edge entirely. We will measure it from your journal.
- **Alert reliability:** if the PC, internet or Discord is down, you miss exits. This is why the
  stop must sit at your broker, not only in our app.
