"""Refresh the four reference-day Gemini briefings without re-training any model.

The packets stored in ``reports/gemini_cached_briefings.json`` are exactly the inputs the last pipeline run built
(each carries its SHA-256 hash), so the memos can be regenerated live from them and the Gemini block of
``reports/metrics_summary.json`` updated in place.

    uv run python scripts/refresh_gemini.py            # regenerate the days that are not live memos yet
    uv run python scripts/refresh_gemini.py --force    # regenerate all four days
    uv run python scripts/refresh_gemini.py german_brueckentag    # regenerate the named day(s)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.gemini_advisor import DayTradingContextPacket, packet_hash, run_briefings, summarize_briefings  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    cache = json.loads(C.GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    packets = {k: DayTradingContextPacket.model_validate(b["packet"]) for k, b in cache["briefings"].items()}
    for k, p in packets.items():
        if cache["briefings"][k].get("packet_hash") not in (None, packet_hash(p)):
            print(f"{k}: packet re-serialised under the current schema, its memo will be regenerated")
    named = [a for a in sys.argv[1:] if a in packets]
    for k in named:   # drop the named days from the cache so they are written afresh
        cache["briefings"].pop(k)
    if named:
        C.GEMINI_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    gem = run_briefings(packets, refresh="--force" in sys.argv[1:])
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    metrics["gemini"] = summarize_briefings(gem)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for k, b in gem["briefings"].items():
        a = b["guardrail_audit"]
        print(f"{k:26s} {b['packet']['delivery_date']}  {b['mode']:16s} {b.get('reasoning_model_used') or '-':22s} "
              f"{sum(c['passed'] for c in a['checks'])}/{len(a['checks'])} checks  {'; '.join(b['failover_notes']) or ''}")
    print(f"all live: {gem['all_live']}")
    return 0 if gem["all_live"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
