"""Evaluation of the intake on evals/intake_user_stories.json.

For each expected field, measures the share of stories where the extraction is correct, counts
invented fields (listed in "doit_rester_null" but filled in) and checks whether a clarification
was asked for when it should have been.

    uv run python -m bellai.evals.intake --provider mistral --save resultats.json
    uv run python -m bellai.evals.intake --from resultats.json      # rescore, aucun appel API

Cost: one extraction call per story, plus one per clarification round (17 to 50 calls).
Today's date is set to the file's "date_reference", so that relative dates ("la semaine
passée") are comparable; dates tolerate a gap of a few days.

JSON keys of the stories, results and report stay in French (saved files are rescored with --from).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from ..agents.intake_agent import build_graph
from ..agents.intake_agent.graph import PROVIDERS, Extractor, extractor_for
from ..agents.intake_agent.schema import CaseFile

STORIES = Path(__file__).resolve().parents[3] / "evals" / "intake_user_stories.json"
DATE_TOLERANCE_DAYS = 7
NO_ANSWER = "Je ne sais pas."  # simulated user reply when a story has no answer left
FREE_TEXT_FIELDS = {"motif_invoque", "secteur", "etat_emotionnel"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_stories(path: Path = STORIES) -> tuple[date, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return date.fromisoformat(data["date_reference"]), data["stories"]


def run_story(story: dict, extractor: Extractor, today: date) -> dict:
    """Runs a story through the graph, with its planned clarification answers."""
    app = build_graph(extractor=extractor, today=today)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "tags": ["eval", story["id"]]}
    out = app.invoke({"messages": [("user", story["recit"])]}, config)
    clarification = "__interrupt__" in out
    answers = iter(story.get("reponses_clarification", []))
    rounds = 0
    while "__interrupt__" in out:
        rounds += 1
        out = app.invoke(Command(resume=next(answers, NO_ANSWER)), config)
    return {
        "case_file": out["case_file"].model_dump(mode="json"),
        "clarification_demandee": clarification,
        "tours_clarification": rounds,
    }


def run_all(stories: list[dict], extractor: Extractor, today: date) -> dict[str, dict]:
    results = {}
    for story in stories:
        try:
            results[story["id"]] = run_story(story, extractor, today)
        except Exception as exc:  # an API failure must not stop the evaluation
            results[story["id"]] = {"erreur": f"{type(exc).__name__}: {exc}"[:300]}
        print(f"{story['id']} : {'erreur' if 'erreur' in results[story['id']] else 'ok'}", file=sys.stderr)
    return results


def _words(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return {word for word in re.findall(r"[a-z0-9]+", text) if len(word) > 3}


def value_matches(field: str, expected: Any, actual: Any) -> bool:
    """Compares an extracted value with the expected value, according to the field's type."""
    if actual is None:
        return expected is None
    if isinstance(expected, list):
        return isinstance(actual, list) and set(expected) == set(actual)
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and abs(float(expected) - float(actual)) < 0.01
    if isinstance(expected, str) and _DATE.match(expected) and isinstance(actual, str) and _DATE.match(actual):
        gap = date.fromisoformat(expected) - date.fromisoformat(actual)
        return abs(gap.days) <= DATE_TOLERANCE_DAYS
    if field in FREE_TEXT_FIELDS:
        return _words(str(expected)) <= _words(str(actual))
    # "moyenne ou haute": either value is enough.
    return str(actual) in [option.strip() for option in str(expected).split(" ou ")]


def _is_empty(field: str, value: Any) -> bool:
    """A "not filled in" value: None, "inconnu", an empty list or the schema default."""
    info = CaseFile.model_fields.get(field)
    default = info.get_default(call_default_factory=True) if info else None
    return value in (None, "inconnu", [], default)


def score(stories: list[dict], results: dict[str, dict]) -> dict:
    per_field: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]
    errors, invented, clarifications, not_evaluated = [], [], [0, 0], []
    for story in stories:
        result = results.get(story["id"])
        if result is None or "erreur" in result:
            not_evaluated.append({"id": story["id"], "raison": (result or {}).get("erreur", "absent")})
            continue
        case = result["case_file"]
        for field, expected in story["attendu"].items():
            per_field[field][1] += 1
            if value_matches(field, expected, case.get(field)):
                per_field[field][0] += 1
            else:
                errors.append({"id": story["id"], "champ": field, "attendu": expected, "obtenu": case.get(field)})
        for field in story.get("doit_rester_null", []):
            if not _is_empty(field, case.get(field)):
                invented.append({"id": story["id"], "champ": field, "obtenu": case.get(field)})
        if "clarification_attendue" in story:
            clarifications[1] += 1
            clarifications[0] += story["clarification_attendue"] == result["clarification_demandee"]
    return {
        "precision_par_champ": {f: {"corrects": ok, "total": n, "precision": round(ok / n, 3)}
                                for f, (ok, n) in sorted(per_field.items())},
        "champs_inventes": invented,
        "clarification": {"corrects": clarifications[0], "total": clarifications[1]},
        "erreurs": errors,
        "non_evalues": not_evaluated,
    }


def print_report(report: dict, out: Callable[[str], None] = print) -> None:
    out("Précision par champ")
    for field, s in report["precision_par_champ"].items():
        out(f"  {field:32} {s['corrects']:>2}/{s['total']:<2}  {s['precision']:.0%}")
    total = sum(s["total"] for s in report["precision_par_champ"].values())
    correct = sum(s["corrects"] for s in report["precision_par_champ"].values())
    if total:
        out(f"  {'TOTAL':32} {correct:>2}/{total:<2}  {correct / total:.0%}")
    c = report["clarification"]
    out(f"\nClarification demandée à bon escient : {c['corrects']}/{c['total']}")
    out(f"\nChamps inventés : {len(report['champs_inventes'])}")
    for i in report["champs_inventes"]:
        out(f"  {i['id']} {i['champ']} = {i['obtenu']!r}")
    if report["erreurs"]:
        out("\nValeurs incorrectes")
        for e in report["erreurs"]:
            out(f"  {e['id']} {e['champ']} : attendu {e['attendu']!r}, obtenu {e['obtenu']!r}")
    for n in report["non_evalues"]:
        out(f"\nNon évalué : {n['id']} ({n['raison']})")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m bellai.evals.intake",
                                     description="Évaluation de l'intake sur evals/intake_user_stories.json.")
    parser.add_argument("--provider", choices=PROVIDERS, default="mistral")
    parser.add_argument("--stories", type=Path, default=STORIES)
    parser.add_argument("--only", nargs="*", help="Identifiants des récits à évaluer (ex. L01 C02)")
    parser.add_argument("--save", type=Path, help="Enregistre les CaseFile obtenus (JSON)")
    parser.add_argument("--from", dest="source", type=Path, help="Rescore des résultats enregistrés, sans appel API")
    parser.add_argument("--json", action="store_true", help="Affiche le rapport en JSON")
    args = parser.parse_args(argv)

    today, stories = load_stories(args.stories)
    if args.only:
        stories = [s for s in stories if s["id"] in args.only]
    if args.source:
        results = json.loads(args.source.read_text(encoding="utf-8"))["resultats"]
    else:
        try:
            extractor = extractor_for(args.provider)
        except ValueError as exc:
            print(f"Erreur de configuration : {exc}", file=sys.stderr)
            return 1
        results = run_all(stories, extractor, today)
        if args.save:
            args.save.write_text(json.dumps(
                {"provider": args.provider, "date_reference": today.isoformat(), "resultats": results},
                ensure_ascii=False, indent=2,
            ), encoding="utf-8")
    report = score(stories, results)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
