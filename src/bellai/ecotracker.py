"""Environmental tracking of LLM calls: energy, CO2 and water estimated by EcoLogits.

Each call (Mistral SDK, LangChain ChatMistralAI, Claude) appends a line to the JSONL log
`ECO_LOG` (default `.bellai/eco_calls.jsonl`). `ECO_LOG=off` turns tracking off.

EcoLogits' automatic instrumentation covers neither mistralai 3.x (`mistralai.client`) nor
LangChain (which goes through httpx): so we call `llm_impacts` ourselves, from the generated
tokens and the measured latency.

Embeddings have no impact model in EcoLogits: they are logged (tokens) without an estimate.
The log's keys (energie_kwh, gwp_kgco2eq, eau_l, ...) and the printed summary stay in French.

Summary:
    uv run python -m bellai.ecotracker            # the whole log
    uv run python -m bellai.ecotracker --since 2026-12-01
    uv run python -m bellai.web                   # dashboard at http://127.0.0.1:8000/eco
    uv run python -m bellai.ecotracker --html empreinte.html   # standalone dashboard (snapshot)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger(__name__)

DEFAULT_LOG = Path(".bellai/eco_calls.jsonl")
# Electricity mix zone (ISO 3166-1 alpha-3) assumed per provider; WOR = world average.
ZONES = {"mistralai": "FRA", "anthropic": "USA"}
# Rough equivalents for the summary.
SMARTPHONE_KWH = 0.015      # one full smartphone charge
CAR_KGCO2_PER_KM = 0.2      # average petrol car, per km


def _log_path() -> Path | None:
    value = os.getenv("ECO_LOG", "").strip()
    if value.lower() in {"off", "0", "false"}:
        return None
    return Path(value) if value else DEFAULT_LOG


def _value(impact: Any) -> float | None:
    """Value of an EcoLogits impact; the middle of the interval if it is a range."""
    if impact is None:
        return None
    v = impact.value
    if hasattr(v, "min") and hasattr(v, "max"):
        return (v.min + v.max) / 2
    return float(v)


def _impacts(provider: str, model: str, output_tokens: int, latency: float) -> dict[str, Any]:
    from ecologits.tracers.utils import llm_impacts

    try:
        impacts = llm_impacts(provider, model, output_tokens, latency, ZONES.get(provider))
    except Exception as exc:  # unknown model, missing data…
        return {"erreur": f"{type(exc).__name__}: {exc}"}
    if impacts is None or impacts.has_errors:
        return {"erreur": "; ".join(e.message for e in (impacts.errors or [])) if impacts else "modèle inconnu"}
    return {
        "energie_kwh": _value(impacts.energy),
        "gwp_kgco2eq": _value(impacts.gwp),
        "eau_l": _value(getattr(impacts, "wcf", None)),
        "avertissements": [w.code for w in impacts.warnings or []],
    }


def record(
    *,
    source: str,
    provider: str,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    latency: float,
    kind: str = "chat",
) -> dict[str, Any] | None:
    """Estimates the impact of a call and appends it to the log. Never fails: a tracking issue
    must not break the actual call."""
    path = _log_path()
    if path is None:
        return None
    try:
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "kind": kind,
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_s": round(latency, 3),
        }
        if kind == "chat" and output_tokens is not None:
            entry |= _impacts(provider, model, output_tokens, latency)
        line = json.dumps(entry, ensure_ascii=False) + "\n"  # before opening: never a half-written line
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        return entry
    except Exception as exc:
        log.warning("ecotracker: call not logged (%s)", exc)
        return None


class Stopwatch:
    """`with Stopwatch() as s: ...` then `s.elapsed` in seconds."""

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start


class EcoCallback(BaseCallbackHandler):
    """LangChain callback: logs each call of a chat model (e.g. ChatMistralAI)."""

    def __init__(self, source: str, provider: str = "mistralai", model: str | None = None):
        self.source, self.provider, self.model = source, provider, model
        self._starts: dict[UUID, float] = {}

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts.pop(run_id, None)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        start = self._starts.pop(run_id, None)
        latency = time.perf_counter() - start if start is not None else 0.0
        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage") or {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        if output_tokens is None:  # fallback: the message's usage_metadata
            for gens in response.generations:
                for gen in gens:
                    meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                    input_tokens = meta.get("input_tokens", input_tokens)
                    output_tokens = meta.get("output_tokens", output_tokens)
        model = llm_output.get("model_name") or llm_output.get("model") or self.model or "inconnu"
        record(
            source=self.source, provider=self.provider, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens, latency=latency,
        )


# --- Summary -------------------------------------------------------------------------------

def read_log(path: Path, since: str | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if since and row["ts"] < since:
            continue
        rows.append(row)
    return rows


def summary(rows: list[dict[str, Any]]) -> str:
    """Text table per source and model (printed for the user, in French)."""
    if not rows:
        return "Aucun appel journalisé."
    groups: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        g = groups[(r["source"], r["model"])]
        g["calls"] += 1
        g["tokens_out"] += r.get("output_tokens") or 0
        g["tokens_in"] += r.get("input_tokens") or 0
        g["kwh"] += r.get("energie_kwh") or 0
        g["gco2"] += (r.get("gwp_kgco2eq") or 0) * 1000
        g["water_l"] += r.get("eau_l") or 0

    lines = [f"{'source':<22}{'modèle':<24}{'appels':>7}{'tok in':>10}{'tok out':>9}{'Wh':>9}{'gCO2e':>9}{'eau mL':>9}"]
    total: dict[str, float] = defaultdict(float)
    for (source, model), g in sorted(groups.items(), key=lambda kv: -kv[1]["gco2"]):
        lines.append(
            f"{source:<22}{model:<24}{int(g['calls']):>7}{int(g['tokens_in']):>10}{int(g['tokens_out']):>9}"
            f"{g['kwh'] * 1000:>9.2f}{g['gco2']:>9.2f}{g['water_l'] * 1000:>9.1f}"
        )
        for k, v in g.items():
            total[k] += v
    lines.append("-" * len(lines[0]))
    lines.append(
        f"{'TOTAL':<46}{int(total['calls']):>7}{int(total['tokens_in']):>10}{int(total['tokens_out']):>9}"
        f"{total['kwh'] * 1000:>9.2f}{total['gco2']:>9.2f}{total['water_l'] * 1000:>9.1f}"
    )
    lines.append(
        f"\n≈ {total['kwh'] / SMARTPHONE_KWH:.2f} recharge(s) de smartphone · "
        f"≈ {total['gco2'] / 1000 / CAR_KGCO2_PER_KM * 1000:.1f} m en voiture thermique"
    )
    unestimated = sum(1 for r in rows if r.get("kind") == "chat" and "energie_kwh" not in r)
    embeddings = sum(1 for r in rows if r.get("kind") == "embedding")
    if unestimated or embeddings:
        lines.append(f"Non estimés : {unestimated} appel(s) chat (modèle inconnu), {embeddings} appel(s) d'embedding.")
    lines.append("Estimations EcoLogits (ordre de grandeur, pas une mesure).")
    return "\n".join(lines)


DASHBOARD = Path(__file__).parent / "web" / "eco.html"


def dashboard_data(since: str | None = None) -> dict[str, Any]:
    """Log for the dashboard: raw rows, filtered and aggregated in the browser."""
    path = _log_path() or DEFAULT_LOG
    return {"path": str(path), "rows": read_log(path, since)}


def export_html(output: Path, since: str | None = None) -> Path:
    """Standalone dashboard: the page with the data embedded, no server needed."""
    data = dashboard_data(since) | {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = DASHBOARD.read_text(encoding="utf-8")
    page = page.replace("<script>\n\"use strict\";", f"<script>window.ECO_DATA = {payload};</script>\n<script>\n\"use strict\";", 1)
    output.write_text(page, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilan écologique des appels LLM de BellAI")
    parser.add_argument("--log", type=Path, default=None, help="Journal JSONL (défaut : ECO_LOG ou .bellai/eco_calls.jsonl)")
    parser.add_argument("--since", help="Date ISO minimale, ex. 2026-12-01")
    parser.add_argument("--html", type=Path, help="Écrit un dashboard HTML autonome à ce chemin")
    args = parser.parse_args()
    if args.html:
        if args.log:
            os.environ["ECO_LOG"] = str(args.log)
        print(f"Dashboard écrit : {export_html(args.html, args.since)}")
        return
    path = args.log or _log_path() or DEFAULT_LOG
    print(summary(read_log(path, args.since)))


if __name__ == "__main__":
    main()
