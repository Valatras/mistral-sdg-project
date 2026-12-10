import pytest


@pytest.fixture(autouse=True)
def _eco_log_isole(tmp_path, monkeypatch):
    """Les tests n'écrivent jamais dans le vrai journal écologique."""
    monkeypatch.setenv("ECO_LOG", str(tmp_path / "eco_calls.jsonl"))
