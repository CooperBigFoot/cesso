"""Append-only Hetzner Cloud spend ledger with benchmark budget enforcement."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LEDGER_PATH = Path(".cesso/budget_ledger.jsonl")
DEFAULT_BENCHMARK_CAP_USD = 3.00
DEFAULT_EUR_TO_USD = 1.12


class BudgetLedger:
    """Tracks started-hour VM billing separately for benchmark vs. live Lichess roles."""

    def __init__(
        self,
        path: Path | str = DEFAULT_LEDGER_PATH,
        benchmark_cap_usd: float = DEFAULT_BENCHMARK_CAP_USD,
    ) -> None:
        self.path = Path(path)
        self.benchmark_cap_usd = benchmark_cap_usd

    def read_entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def record_session(
        self,
        *,
        server_name: str,
        role: str,
        server_type: str,
        location: str,
        duration_seconds: float,
        hourly_eur: float,
        eur_to_usd: float = DEFAULT_EUR_TO_USD,
        note: str = "",
    ) -> dict[str, Any]:
        """Append one completed/stopped VM session with Hetzner started-hour rounding."""
        started_hours = max(1, math.ceil(max(1.0, float(duration_seconds)) / 3600.0))
        estimated_eur = round(started_hours * float(hourly_eur), 6)
        estimated_usd = round(estimated_eur * float(eur_to_usd), 6)
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "server_name": server_name,
            "role": role,
            "server_type": server_type,
            "location": location,
            "duration_seconds": round(float(duration_seconds), 2),
            "started_hours": started_hours,
            "hourly_eur": float(hourly_eur),
            "eur_to_usd": float(eur_to_usd),
            "estimated_eur": estimated_eur,
            "estimated_usd": estimated_usd,
            "note": note,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def summary(self) -> dict[str, Any]:
        entries = self.read_entries()
        bench = [e for e in entries if e.get("role") == "benchmark"]
        lichess = [e for e in entries if e.get("role") == "lichess"]
        bench_usd = round(sum(float(e.get("estimated_usd", 0.0)) for e in bench), 6)
        lichess_usd = round(sum(float(e.get("estimated_usd", 0.0)) for e in lichess), 6)
        return {
            "benchmark_sessions": len(bench),
            "benchmark_hours": sum(int(e.get("started_hours", 0)) for e in bench),
            "benchmark_usd": bench_usd,
            "benchmark_cap_usd": self.benchmark_cap_usd,
            "benchmark_remaining_usd": round(self.benchmark_cap_usd - bench_usd, 6),
            "lichess_sessions": len(lichess),
            "lichess_hours": sum(int(e.get("started_hours", 0)) for e in lichess),
            "lichess_usd": lichess_usd,
        }

    def assert_budget_available(self, required_usd: float = 0.02) -> None:
        info = self.summary()
        if info["benchmark_remaining_usd"] < required_usd:
            raise RuntimeError(
                f"Benchmark budget exhausted: spent ${info['benchmark_usd']:.4f} "
                f"of ${self.benchmark_cap_usd:.2f} cap; "
                f"need at least ${required_usd:.4f} remaining."
            )
