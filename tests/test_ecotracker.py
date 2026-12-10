import json
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from bellai import ecotracker


def test_enregistrer_ecrit_impacts(tmp_path, monkeypatch):
    log = tmp_path / "eco.jsonl"
    monkeypatch.setenv("ECO_LOG", str(log))
    entry = ecotracker.enregistrer(
        source="chat", provider="mistralai", model="mistral-small-latest",
        input_tokens=1200, output_tokens=300, latency=2.0,
    )
    assert entry and entry["energie_kwh"] > 0 and entry["gwp_kgco2eq"] > 0
    row = json.loads(log.read_text().strip())
    assert row["model"] == "mistral-small-latest" and row["output_tokens"] == 300


def test_modele_inconnu_ne_casse_pas(tmp_path, monkeypatch):
    monkeypatch.setenv("ECO_LOG", str(tmp_path / "eco.jsonl"))
    entry = ecotracker.enregistrer(
        source="chat", provider="mistralai", model="modele-imaginaire",
        input_tokens=1, output_tokens=1, latency=0.1,
    )
    assert entry and "erreur" in entry and "energie_kwh" not in entry


def test_desactive(tmp_path, monkeypatch):
    monkeypatch.setenv("ECO_LOG", "off")
    assert ecotracker.enregistrer(
        source="x", provider="mistralai", model="mistral-small-latest",
        input_tokens=1, output_tokens=1, latency=0.1,
    ) is None


def test_callback_langchain(tmp_path, monkeypatch):
    log = tmp_path / "eco.jsonl"
    monkeypatch.setenv("ECO_LOG", str(log))
    cb = ecotracker.EcoCallback("intake", "mistralai", "mistral-small-latest")
    run_id = uuid4()
    cb.on_chat_model_start({}, [[]], run_id=run_id)
    message = AIMessage("{}", usage_metadata={"input_tokens": 800, "output_tokens": 150, "total_tokens": 950})
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
    row = json.loads(log.read_text().strip())
    assert row["source"] == "intake" and row["output_tokens"] == 150 and row["energie_kwh"] > 0


def test_bilan(tmp_path, monkeypatch):
    log = tmp_path / "eco.jsonl"
    monkeypatch.setenv("ECO_LOG", str(log))
    for _ in range(3):
        ecotracker.enregistrer(source="chat", provider="mistralai", model="mistral-small-latest",
                               input_tokens=100, output_tokens=200, latency=1.0)
    ecotracker.enregistrer(source="embed", kind="embedding", provider="mistralai", model="mistral-embed",
                           input_tokens=50, output_tokens=None, latency=0.2)
    texte = ecotracker.bilan(ecotracker.lire(log))
    assert "TOTAL" in texte and "1 appel(s) d'embedding" in texte


def test_export_html_autonome(tmp_path, monkeypatch):
    log = tmp_path / "eco.jsonl"
    monkeypatch.setenv("ECO_LOG", str(log))
    ecotracker.enregistrer(source="</script><b>x", provider="mistralai", model="mistral-small-latest",
                           input_tokens=10, output_tokens=20, latency=0.5)
    page = ecotracker.exporter_html(tmp_path / "dash.html").read_text()
    assert "window.ECO_DATA = " in page
    assert "</script><b>x" not in page  # les données ne peuvent pas fermer la balise script
