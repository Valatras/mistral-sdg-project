"""Évaluation de l'intake sur evals/intake_user_stories.json.

Mesure, pour chaque champ attendu, la part de récits où l'extraction est correcte, compte les
champs inventés (listés dans « doit_rester_null » mais remplis) et vérifie si une clarification
a été demandée quand il le fallait.

    uv run python -m bellai.evals.intake --provider mistral --save resultats.json
    uv run python -m bellai.evals.intake --from resultats.json      # rescore, aucun appel API

Coût : un appel d'extraction par récit, plus un par tour de clarification (17 à 50 appels).
La date du jour est fixée à la « date_reference » du fichier, pour que les dates relatives
(« la semaine passée ») soient comparables ; les dates tolèrent un écart de quelques jours.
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
from ..agents.intake_agent.graph import FOURNISSEURS, Extracteur, extracteur_pour
from ..agents.intake_agent.schema import CaseFile

STORIES = Path(__file__).resolve().parents[3] / "evals" / "intake_user_stories.json"
TOLERANCE_JOURS = 7
SANS_REPONSE = "Je ne sais pas."
TEXTE_LIBRE = {"motif_invoque", "secteur", "etat_emotionnel"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def charger(path: Path = STORIES) -> tuple[date, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return date.fromisoformat(data["date_reference"]), data["stories"]


def executer(story: dict, extracteur: Extracteur, today: date) -> dict:
    """Fait passer un récit dans le graphe, avec ses réponses de clarification prévues."""
    app = build_graph(extracteur=extracteur, today=today)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "tags": ["eval", story["id"]]}
    out = app.invoke({"messages": [("user", story["recit"])]}, config)
    clarification = "__interrupt__" in out
    reponses = iter(story.get("reponses_clarification", []))
    tours = 0
    while "__interrupt__" in out:
        tours += 1
        out = app.invoke(Command(resume=next(reponses, SANS_REPONSE)), config)
    return {
        "case_file": out["case_file"].model_dump(mode="json"),
        "clarification_demandee": clarification,
        "tours_clarification": tours,
    }


def executer_tout(stories: list[dict], extracteur: Extracteur, today: date) -> dict[str, dict]:
    resultats = {}
    for story in stories:
        try:
            resultats[story["id"]] = executer(story, extracteur, today)
        except Exception as exc:  # un échec d'API ne doit pas arrêter l'évaluation
            resultats[story["id"]] = {"erreur": f"{type(exc).__name__}: {exc}"[:300]}
        print(f"{story['id']} : {'erreur' if 'erreur' in resultats[story['id']] else 'ok'}", file=sys.stderr)
    return resultats


def _mots(texte: str) -> set[str]:
    texte = unicodedata.normalize("NFKD", texte.lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return {mot for mot in re.findall(r"[a-z0-9]+", texte) if len(mot) > 3}


def conforme(champ: str, attendu: Any, obtenu: Any) -> bool:
    """Compare une valeur extraite à la valeur attendue, selon le type du champ."""
    if obtenu is None:
        return attendu is None
    if isinstance(attendu, list):
        return isinstance(obtenu, list) and set(attendu) == set(obtenu)
    if isinstance(attendu, bool) or isinstance(obtenu, bool):
        return attendu is obtenu
    if isinstance(attendu, (int, float)):
        return isinstance(obtenu, (int, float)) and abs(float(attendu) - float(obtenu)) < 0.01
    if isinstance(attendu, str) and _DATE.match(attendu) and isinstance(obtenu, str) and _DATE.match(obtenu):
        ecart = date.fromisoformat(attendu) - date.fromisoformat(obtenu)
        return abs(ecart.days) <= TOLERANCE_JOURS
    if champ in TEXTE_LIBRE:
        return _mots(str(attendu)) <= _mots(str(obtenu))
    # « moyenne ou haute » : l'une des valeurs suffit.
    return str(obtenu) in [option.strip() for option in str(attendu).split(" ou ")]


def _vide(champ: str, valeur: Any) -> bool:
    """Valeur « non remplie » : None, « inconnu », liste vide ou défaut du schéma."""
    info = CaseFile.model_fields.get(champ)
    defaut = info.get_default(call_default_factory=True) if info else None
    return valeur in (None, "inconnu", [], defaut)


def scorer(stories: list[dict], resultats: dict[str, dict]) -> dict:
    par_champ: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [corrects, total]
    erreurs, inventes, clarifications, non_evalues = [], [], [0, 0], []
    for story in stories:
        resultat = resultats.get(story["id"])
        if resultat is None or "erreur" in resultat:
            non_evalues.append({"id": story["id"], "raison": (resultat or {}).get("erreur", "absent")})
            continue
        case = resultat["case_file"]
        for champ, attendu in story["attendu"].items():
            par_champ[champ][1] += 1
            if conforme(champ, attendu, case.get(champ)):
                par_champ[champ][0] += 1
            else:
                erreurs.append({"id": story["id"], "champ": champ, "attendu": attendu, "obtenu": case.get(champ)})
        for champ in story.get("doit_rester_null", []):
            if not _vide(champ, case.get(champ)):
                inventes.append({"id": story["id"], "champ": champ, "obtenu": case.get(champ)})
        if "clarification_attendue" in story:
            clarifications[1] += 1
            clarifications[0] += story["clarification_attendue"] == resultat["clarification_demandee"]
    return {
        "precision_par_champ": {c: {"corrects": ok, "total": n, "precision": round(ok / n, 3)}
                                for c, (ok, n) in sorted(par_champ.items())},
        "champs_inventes": inventes,
        "clarification": {"corrects": clarifications[0], "total": clarifications[1]},
        "erreurs": erreurs,
        "non_evalues": non_evalues,
    }


def afficher(rapport: dict, out: Callable[[str], None] = print) -> None:
    out("Précision par champ")
    for champ, s in rapport["precision_par_champ"].items():
        out(f"  {champ:32} {s['corrects']:>2}/{s['total']:<2}  {s['precision']:.0%}")
    total = sum(s["total"] for s in rapport["precision_par_champ"].values())
    corrects = sum(s["corrects"] for s in rapport["precision_par_champ"].values())
    if total:
        out(f"  {'TOTAL':32} {corrects:>2}/{total:<2}  {corrects / total:.0%}")
    c = rapport["clarification"]
    out(f"\nClarification demandée à bon escient : {c['corrects']}/{c['total']}")
    out(f"\nChamps inventés : {len(rapport['champs_inventes'])}")
    for i in rapport["champs_inventes"]:
        out(f"  {i['id']} {i['champ']} = {i['obtenu']!r}")
    if rapport["erreurs"]:
        out("\nValeurs incorrectes")
        for e in rapport["erreurs"]:
            out(f"  {e['id']} {e['champ']} : attendu {e['attendu']!r}, obtenu {e['obtenu']!r}")
    for n in rapport["non_evalues"]:
        out(f"\nNon évalué : {n['id']} ({n['raison']})")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m bellai.evals.intake", description=__doc__.split("\n")[0])
    parser.add_argument("--provider", choices=FOURNISSEURS, default="mistral")
    parser.add_argument("--stories", type=Path, default=STORIES)
    parser.add_argument("--only", nargs="*", help="Identifiants des récits à évaluer (ex. L01 C02)")
    parser.add_argument("--save", type=Path, help="Enregistre les CaseFile obtenus (JSON)")
    parser.add_argument("--from", dest="source", type=Path, help="Rescore des résultats enregistrés, sans appel API")
    parser.add_argument("--json", action="store_true", help="Affiche le rapport en JSON")
    args = parser.parse_args(argv)

    today, stories = charger(args.stories)
    if args.only:
        stories = [s for s in stories if s["id"] in args.only]
    if args.source:
        resultats = json.loads(args.source.read_text(encoding="utf-8"))["resultats"]
    else:
        try:
            extracteur = extracteur_pour(args.provider)
        except ValueError as exc:
            print(f"Erreur de configuration : {exc}", file=sys.stderr)
            return 1
        resultats = executer_tout(stories, extracteur, today)
        if args.save:
            args.save.write_text(json.dumps(
                {"provider": args.provider, "date_reference": today.isoformat(), "resultats": resultats},
                ensure_ascii=False, indent=2,
            ), encoding="utf-8")
    rapport = scorer(stories, resultats)
    if args.json:
        print(json.dumps(rapport, ensure_ascii=False, indent=2))
    else:
        afficher(rapport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
