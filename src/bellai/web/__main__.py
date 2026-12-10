"""Local web interface to try the intake agent and the legal research.

    uv run python -m bellai.web            # then open http://127.0.0.1:8000
    uv run python -m bellai.web --port 8080
    http://127.0.0.1:8000/eco              # dashboard of the LLM calls' footprint

Standard library server, reachable only from this machine.
Stories are sent to the chosen provider (Mistral or Claude), as with the terminal.
Messages shown to the user, and the JSON keys, stay in French.
"""

import argparse
import json
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from ..agents.legal_research_agent.answer import format_source
from ..agents.legal_research_agent.index import DEFAULT_INDEX
from ..agents.intake_agent import build_graph
from ..agents.intake_agent.graph import PROVIDERS, extractor_for
from ..agents.legal_research_agent import research_with_mistral
from .. import ecotracker

HERE = Path(__file__).parent
STORIES = Path(__file__).resolve().parents[3] / "evals" / "intake_user_stories.json"

_graphs: dict[str, object] = {}        # one compiled graph per provider
_sessions: dict[str, str] = {}         # thread_id -> provider
_lock = threading.Lock()


def _graph(provider: str):
    with _lock:
        if provider not in _graphs:
            _graphs[provider] = build_graph(extractor=extractor_for(provider))
        return _graphs[provider]


def _state_payload(out: dict) -> dict:
    """JSON answer: pending clarification questions, or the final case file."""
    if "__interrupt__" in out:
        return {"status": "questions", "questions": out["__interrupt__"][0].value}
    return {
        "status": "done",
        "case_file": out["case_file"].model_dump(mode="json", exclude_defaults=True),
        "anciennete_mois": out.get("anciennete_mois"),
        "preavis": out.get("preavis"),
        "organisme_regional": out.get("organisme_regional"),
        "manquants": out.get("manquants", []),
        "contexte_rag": out["contexte_rag"],
    }


def start(body: dict) -> dict:
    story = (body.get("recit") or "").strip()
    if not story:
        raise ValueError("Le récit est vide.")
    provider = body.get("provider") or "mistral"
    if provider not in PROVIDERS:
        raise ValueError(f"Fournisseur inconnu : {provider}")
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "tags": ["web", provider]}
    out = _graph(provider).invoke({"messages": [("user", story)]}, config)
    _sessions[thread_id] = provider
    return {"thread_id": thread_id, "provider": provider, **_state_payload(out)}


def _session(body: dict) -> tuple[object, dict]:
    thread_id = body.get("thread_id")
    if thread_id not in _sessions:
        raise ValueError("Session inconnue : recommencez avec un nouveau récit.")
    provider = _sessions[thread_id]
    return _graph(provider), {"configurable": {"thread_id": thread_id}, "tags": ["web", provider]}


def resume(body: dict) -> dict:
    app, config = _session(body)
    out = app.invoke(Command(resume=(body.get("reponse") or "").strip()), config)
    return {"thread_id": body["thread_id"], **_state_payload(out)}


def search(body: dict) -> dict:
    app, config = _session(body)
    values = app.get_state(config).values
    if "contexte_rag" not in values:
        raise ValueError("Le dossier n'est pas encore complet.")
    findings = research_with_mistral(
        values["contexte_rag"], index=DEFAULT_INDEX, top_k=max(1, int(body.get("top_k") or 5)),
    )
    return {"findings": [
        {
            "question": f.question,
            "answer": f.answer,
            "sources": [
                {"label": label, "ref": format_source(chunk), "text": chunk.text}
                for label, chunk in f.sources.items()
            ],
        }
        for f in findings
    ]}


def stories() -> dict:
    if not STORIES.exists():
        return {"stories": []}
    data = json.loads(STORIES.read_text(encoding="utf-8"))
    return {"stories": [
        {"id": s["id"], "objectif": s.get("objectif", ""), "recit": s["recit"],
         "reponses": s.get("reponses_clarification", [])}
        for s in data.get("stories", [])
    ]}


POST_ROUTES = {"/api/start": start, "/api/resume": resume, "/api/research": search}


class Handler(BaseHTTPRequestHandler):
    def _respond(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, payload: dict) -> None:
        self._respond(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode())

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            data = (HERE / "index.html").read_bytes()
            self._respond(HTTPStatus.OK, "text/html; charset=utf-8", data)
        elif self.path in ("/eco", "/eco/"):
            self._respond(HTTPStatus.OK, "text/html; charset=utf-8", (HERE / "eco.html").read_bytes())
        elif self.path == "/api/eco":
            self._json(HTTPStatus.OK, ecotracker.dashboard_data())
        elif self.path == "/api/stories":
            self._json(HTTPStatus.OK, stories())
        elif self.path == "/api/providers":
            self._json(HTTPStatus.OK, {"providers": list(PROVIDERS)})
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})

    def do_POST(self) -> None:
        route = POST_ROUTES.get(self.path)
        if route is None:
            return self._json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            self._json(HTTPStatus.OK, route(body))
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # API errors (key, quota, network…): shown in the page
            self._json(HTTPStatus.BAD_GATEWAY, {"error": f"{type(exc).__name__} : {exc}"})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.command} {self.path} → {args[1] if len(args) > 1 else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interface web locale de BellAI.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir le navigateur")
    args = parser.parse_args()
    load_dotenv()
    url = f"http://127.0.0.1:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"BellAI → {url}  (Ctrl+C pour arrêter)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt.")


if __name__ == "__main__":
    main()
