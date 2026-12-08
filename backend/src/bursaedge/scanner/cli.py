"""Replay the scanner over a past day as if live (Phase 3 demo).

    uv run bursaedge-scan --replay 2026-12-05 --strategy orb_vwap

Win probability: by default the 95% lower bound of the target-hit rate from the latest backtest
report for the strategy (data/reports/*-<strategy>.json). Without one, every signal is NO TRADE.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from bursaedge import DISCLAIMER
from bursaedge.backtest.cli import STRATEGIES
from bursaedge.risk.config import load_risk_config
from bursaedge.scanner.scanner import ReplayEvent, ScanResult, replay_day


def p_win_from_reports(strategy: str, reports: Path) -> Decimal | None:
    files = sorted(reports.glob(f"*-{strategy}.json"))
    if not files:
        return None
    rep = json.loads(files[-1].read_text())["report"]
    th = rep.get("target_hit")
    if not th or not th["trades"]:
        return None
    return Decimal(str(round(th["wilson_low"], 4)))


def summarise(
    day: str,
    strategy: str,
    p_win: Decimal | None,
    events: list[ReplayEvent],
    scans: list[ScanResult],
    realized: Decimal,
) -> str:
    reasons: Counter[str] = Counter()
    for s in scans:
        for d in s.rejected:
            for ch in d.checks:
                if not ch.passed:
                    reasons[ch.name] += 1
    lines = [
        f"# Scanner replay {day} ({strategy})",
        "",
        f"> {DISCLAIMER}",
        "",
        f"Win probability used: {p_win if p_win is not None else 'none (no validated estimate)'}",
        f"Scans: {len(scans)} · plans: {sum(len(s.plans) for s in scans)} · "
        f"signals refused: {sum(len(s.rejected) for s in scans)} · "
        f"replayed P&L after costs: RM{realized:.2f}",
        "",
        "## Events",
        "",
    ]
    lines += [f"- {e.at:%H:%M} {e.kind}: {e.text}" for e in events] or ["- NO TRADE all day."]
    lines += ["", "## Why signals were refused", ""]
    lines += [f"- {k}: {v}" for k, v in reasons.most_common()] or ["- none"]
    return "\n".join(lines) + "\n"


def main() -> None:  # pragma: no cover - network + filesystem
    from bursaedge.data.yahoo import YahooProvider
    from bursaedge.market.calendar import KL

    ap = argparse.ArgumentParser(description="Replay the BursaEdge scanner over a past day")
    ap.add_argument("--replay", required=True, help="YYYY-MM-DD")
    ap.add_argument("--strategy", choices=sorted(STRATEGIES), default="orb_vwap")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--p-win", type=Decimal)
    ap.add_argument("--reports", default="../data/reports")
    args = ap.parse_args()

    symbols = args.symbols
    if not symbols:
        u = pd.read_csv(
            sorted(Path("../data").glob("universe_*.csv"))[-1], dtype={"bursa_code": str}
        )
        symbols = u.loc[u["eligible"], "bursa_code"].tolist()
    day = pd.Timestamp(args.replay).date()
    start = datetime.combine(day, datetime.min.time(), tzinfo=KL)
    yp = YahooProvider()
    frames = [
        yp.bars(symbols[i : i + 50], start, start + timedelta(days=1), "5m")
        for i in range(0, len(symbols), 50)
    ]
    bars = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    p_win = (
        args.p_win
        if args.p_win is not None
        else p_win_from_reports(args.strategy, Path(args.reports))
    )
    events, state, scans = replay_day(
        bars, args.replay, STRATEGIES[args.strategy](), load_risk_config(), p_win
    )
    md = summarise(args.replay, args.strategy, p_win, events, scans, state.realized_pnl_today)
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"replay-{args.replay}-{args.strategy}.md").write_text(md, encoding="utf-8")
    print(md)
