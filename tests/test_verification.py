import json
import math

import numpy as np
import pytest

from masc import MASC, Reading, cli, document, id_bits, verify_readings


def test_reference_bits():
    assert id_bits("demo", 2) == "01"
    assert id_bits("demo", 2, ["doc-s000", "doc-s001"]) == "00"
    for ids in ([], ["a"], ["", "b"], ["a", "a"], "ab"):
        with pytest.raises(ValueError):
            id_bits("demo", 2, ids)
    with pytest.raises(ValueError):
        id_bits("", 2)


def test_rms():
    a, b = Reading(0, 0, 0, 1), Reading(0.0002, 2, 0, 3)
    assert verify_readings([a, b], "01").score == pytest.approx(-2 / math.sqrt(20))
    assert verify_readings([a, b], "10").score == pytest.approx(2 / math.sqrt(20))
    assert verify_readings([a, a], "01", 0).matched is False
    assert verify_readings([a], "0").score == 1
    assert verify_readings([a], "1").score == -1
    assert verify_readings([Reading(0, 0, 0, 0)], "0").score == 0
    for bits in ("", "x", "00"):
        with pytest.raises(ValueError):
            verify_readings([a], bits)


def test_verify():
    def embed(text):
        return np.array([0, 1]) if text == "One." else np.array([0.0256, 0.9996722663])

    model = MASC(np.array([1, 0]), embedder=embed)
    text = "One. Two."
    assert model.verify(text, "demo").matched is None
    assert model.verify(text, "demo", threshold=0.8).matched is True
    assert model.verify(text, "demo", sentence_ids=["doc-s000", "doc-s001"]).score == 0
    assert model.verify(text, "demo", threshold=1).matched is False
    with pytest.raises(ValueError):
        model.verify(text, "demo", threshold=float("nan"))
    with pytest.raises(ValueError):
        model.verify("", "demo")


def test_cli_id(tmp_path, monkeypatch, capsys):
    path = tmp_path / "source.txt"
    path.write_text("One. Two.")
    out = tmp_path / "out.txt"
    ids = tmp_path / "ids.txt"
    ids.write_text("doc-s000\ndoc-s001\n")
    monkeypatch.setenv("MASC_SECRET_KEY", "42")
    monkeypatch.setattr(document, "QwenEmbedding", lambda _: lambda text: np.ones(1024))
    monkeypatch.setattr(document.ChatAPI, "rewrite", lambda *args: "")
    args = ["--id", "demo", "--sentence-ids", str(ids)]
    assert cli.main(["encode", str(path), *args, "--budget", "1", "-o", str(out)]) in (0, 3)
    assert out.read_text() == path.read_text()
    monkeypatch.setattr(document.ChatAPI, "from_env", lambda: pytest.fail("unexpected chat"))
    assert cli.main(["verify", str(out), *args, "--threshold", "0"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["count"] == 2 and abs(result["score"]) == 1
    assert result["matched"] == (result["score"] > 0)
    with pytest.raises(SystemExit):
        cli.main(["encode", str(path), *args, "--polar"])
