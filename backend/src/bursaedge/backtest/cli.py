"""Run a backtest on real data and write an honest report.

    uv run bursaedge-backtest --days 55 --strategy fixed_time --runs 1000

Data: Yahoo 5m bars for today's universe (data/universe_<date>.csv, or --symbols), plus FBM KLCI
(^KLSE) daily for the buy-and-hold baseline. Yahoo keeps only ~60 days of 5m history, has no
delisted stocks (survivorship bias) and no bid/ask (spread is assumed one tick each way).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from bursaedge import DISCLAIMER
from bursaedge.backtest.baselines import capital_sweep, compare
from bursaedge.backtest.engine import BacktestConfig, Strategy
from bursaedge.backtest.strategies import FixedTimeEntry, OpeningRangeBreakout
from bursaedge.data.yahoo import YahooProvider
from bursaedge.market.calendar import KL


def _fixed_time() -> Strategy:
    return FixedTimeEntry(at="10:00", stop_pct=0.01, target_pct=0.02)


def _orb() -> Strategy:
    return OpeningRangeBreakout()


STRATEGIES: dict[str, Callable[[], Strategy]] = {"fixed_time": _fixed_time, "orb_vwap": _orb}


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:,.4f}" if abs(v) < 10 else f"{v:,.2f}"
    return str(v)


def render_markdown(rep: dict[str, Any], sweep: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    s, rnd = rep["strategy"], rep["random_entry"]
    th = rep.get("target_hit", {"hits": 0, "trades": 0, "rate": 0.0, "wilson_low": 0.0})
    lines = [
        f"# Backtest report: {s['strategy']}",
        "",
        f"> {DISCLAIMER}",
        "",
        f"**Verdict: {rep['verdict']}**",
        "",
        f"Period: {meta['start']} to {meta['end']} · symbols: {meta['symbols']} · "
        f"bars: {meta['bars']} · data: {meta['data']}",
        "",
        "## Strategy vs baselines",
        "",
        "| | Net P&L (RM) | Return |",
        "|---|---|---|",
        f"| Strategy | {_fmt(s['net_pnl'])} | {s['return_pct']:.2%} |",
        "| Do nothing | 0.00 | 0.00% |",
    ]
    bh = rep["buy_hold_klci"]
    if bh["return_pct"] is not None:
        lines.append(f"| Buy & hold FBM KLCI | {_fmt(bh['net_pnl'])} | {bh['return_pct']:.2%} |")
    lines += [
        f"| Random entry, median of {rnd['runs']} | {_fmt(rnd['median_net_pnl'])} | |",
        "",
        f"Strategy sits at the **{rnd['strategy_percentile']:.0f}th percentile** of random entry "
        f"(5th-95th: {_fmt(rnd['p5'])} to {_fmt(rnd['p95'])}); one-sided p = {rnd['p_value']:.3f}.",
        "",
        "## Metrics (after all Bursa costs)",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k in (
        "trades",
        "net_pnl",
        "gross_pnl",
        "costs",
        "cost_pct_of_gross",
        "max_drawdown",
        "win_rate",
        "avg_win",
        "avg_loss",
        "profit_factor",
        "expectancy",
        "sharpe",
        "sortino",
        "exposure_time",
        "turnover_rm",
    ):
        lines.append(f"| {k} | {_fmt(s[k])} |")
    lines += [
        "",
        f"Rejected signals: {s['rejected'] or 'none'}",
        "",
        f"Target reached in {th['hits']} of {th['trades']} trades "
        f"({th['rate']:.1%}; 95% lower bound {th['wilson_low']:.1%}). "
        "The scanner uses the lower bound as its win probability.",
        "",
        "## Capital sweep",
        "",
        "| Capital | Trades | Net P&L | Costs | Cost % of gross | Refused (below 1 lot) |",
        "|---|---|---|---|---|---|",
    ]
    for r in sweep:
        lines.append(
            f"| {r['capital']:,.0f} | {r['trades']} | {_fmt(r['net_pnl'])} | {_fmt(r['costs'])} | "
            f"{_fmt(r['cost_pct_of_gross'])} | {r['rejected'].get('size_below_one_lot', 0)} |"
        )
    lines += [
        "",
        "## Known limitations of this run",
        "",
        "- Yahoo data: delayed, ~60 days of 5m history, no delisted stocks (survivorship bias).",
        "- No bid/ask: spread assumed one tick each way; real spreads on thin stocks are wider.",
        "- Universe chosen with today's liquidity list, which is itself a lookahead for past days.",
        "- SST on brokerage assumed 8% (unverified).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:  # pragma: no cover - network + filesystem; logic is tested via parts
    ap = argparse.ArgumentParser(description="BursaEdge backtest on Yahoo data")
    ap.add_argument("--days", type=int, default=55)
    ap.add_argument("--strategy", choices=sorted(STRATEGIES), default="fixed_time")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--capital", type=float, default=8000.0)
    ap.add_argument("--out", default="../data/reports")
    args = ap.parse_args()

    now = datetime.now(KL)
    symbols = args.symbols
    if not symbols:
        files = sorted(Path("../data").glob("universe_*.csv"))
        if not files:
            raise SystemExit(
                "No universe file yet: run the recorder with --universe first, or pass --symbols"
            )
        u = pd.read_csv(files[-1], dtype={"bursa_code": str})
        symbols = u.loc[u["eligible"], "bursa_code"].tolist()
    yp = YahooProvider()
    start = now - timedelta(days=args.days)
    frames = [yp.bars(symbols[i : i + 50], start, now, "5m") for i in range(0, len(symbols), 50)]
    bars = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    bars = bars[bars["ts"].dt.date < now.date()]  # completed days only
    idx_raw = yp._download(
        tickers=["^KLSE"],
        start=start,
        end=now,
        interval="1d",
        auto_adjust=False,
        actions=False,
        group_by="ticker",
        progress=False,
        threads=False,
    )
    idx = yp.normalise(idx_raw, ["^KLSE"], "1d")

    strat_factory = STRATEGIES[args.strategy]
    strat: Strategy = strat_factory()
    cfg = BacktestConfig(capital=args.capital)
    rep = compare(bars, strat, cfg, idx, runs=args.runs)
    sweep = capital_sweep(bars, strat_factory, cfg, [5000, 8000, 20000, 50000])
    meta = {
        "start": str(bars["ts"].min().date()) if not bars.empty else "-",
        "end": str(bars["ts"].max().date()) if not bars.empty else "-",
        "symbols": bars["symbol"].nunique(),
        "bars": len(bars),
        "data": "Yahoo 5m (delayed, survivorship-biased)",
        "config": asdict(cfg),
        "generated": now.isoformat(timespec="seconds"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{now:%Y%m%d-%H%M}-{args.strategy}"
    (out / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "report": rep, "capital_sweep": sweep}, default=str, indent=2)
    )
    md = render_markdown(rep, sweep, meta)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
