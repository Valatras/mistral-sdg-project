import pytest


@pytest.fixture(autouse=True)
def _isolated_eco_log(tmp_path, monkeypatch):
    """Tests never write to the real environmental log."""
    monkeypatch.setenv("ECO_LOG", str(tmp_path / "eco_calls.jsonl"))
