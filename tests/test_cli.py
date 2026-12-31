import json

import numpy as np
import pytest

from masc import cli, document


def test_file_round_trip(tmp_path, monkeypatch, capsys):
    path = tmp_path / "source.txt"
    out = tmp_path / "result.txt"
    trace = tmp_path / "trace.jsonl"
    path.write_bytes(b"  One.\r\nTwo.\n")
    assert cli.main(["split", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == ["One.", "Two."]
    monkeypatch.setenv("MASC_SECRET_KEY", "42")
    monkeypatch.setattr(document, "QwenEmbedding", lambda _: lambda text: np.ones(1024))
    monkeypatch.setattr(document.ChatAPI, "rewrite", lambda *args: "")
    # Constant vectors cannot yield two distinct bits.
    args = [
        "encode",
        str(path),
        "--bits",
        "01",
        "--budget",
        "1",
        "-o",
        str(out),
        "--trace",
        str(trace),
    ]
    assert cli.main(args) == 3
    assert out.read_bytes() == path.read_bytes()
    records = list(map(json.loads, trace.read_text().splitlines()))
    assert [row["ordinal"] for row in records] == [None, None]
    assert trace.stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit):
        cli.main(args)
    monkeypatch.setattr(document.ChatAPI, "from_env", lambda: pytest.fail("API used in decode"))
    assert cli.main(["decode", str(out), "--expected-count", "2"]) == 0
    assert capsys.readouterr().out.strip() == "".join(str(r["reading"]["bit"]) for r in records)
