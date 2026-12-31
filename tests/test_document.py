from threading import Barrier

import numpy as np
import pytest

from masc import MASC, split_sentences
from masc.sentences import check_document


class API:
    def __init__(self, candidates, rejected=()):
        self.candidates = candidates
        self.rejected = rejected
        self.judged = []
        self.calls = []

    def rewrite(self, source, ordinal):
        self.calls.append(ordinal)
        return self.candidates[ordinal]

    def equivalent(self, source, candidate):
        self.judged.append(candidate)
        return candidate not in self.rejected


def model(api, values, losses=None):
    def embed(text):
        x = values.get(text, 0) / 10000
        return np.array([x, np.sqrt(1 - x * x)])

    def score(texts):
        return [(losses or {}).get(t, 1.0) for t in texts]

    return MASC(np.array([1, 0]), api=api, embedder=embed, scorer=score)


def test_parallel_and_order():
    barrier = Barrier(2, timeout=5)

    class Concurrent(API):
        def rewrite(self, source, ordinal):
            barrier.wait()
            return super().rewrite(source, ordinal)

    api = Concurrent(["First.", "Second."])
    m = model(api, {"First.": 64, "Second.": 64})
    out = m.encode("Start.", "0", budget=2, workers=2)
    assert out.text == "First."
    assert out.carriers[0].ordinal == 0


def test_best_pass_anchors_shortlist():
    # The two highest margins fail. The shortlist must extend four below
    # the next eligible margin. The lowest NLL outside that band is irrelevant.
    texts = ["A.", "B.", "C.", "D.", "E.", "F.", "G.", "H."]
    values = dict(zip(texts, [127, 125, 124, 120, 119, 300, 10000, 121], strict=True))
    api = API(texts + ["D.", "", "Truncated", "Two. Sentences."], rejected=texts[:2])
    m = model(api, values, {"D.": 0.1, "E.": 0.01})
    out = m.encode("Start.", "0", budget=12)
    assert out.text == "D."
    assert out.carriers[0].ordinal == 3
    assert sorted(api.calls) == list(range(12))
    assert sorted(api.judged) == sorted(["A.", "B.", "C.", "D.", "H."])


def test_tie_order_margin_then_similarity():
    api = API(["A.", "B.", "C."])
    # B and C have equal margin. C has the higher source similarity.
    m = model(api, {"A.": 98, "B.": 156, "C.": 99})
    assert m.encode("Start.", "0", budget=3).text == "C."


def test_whitespace_blind_decode_and_fallback():
    raw = "  Dr. Singh arrived.\r\n\r\nWe waited.\t"
    assert split_sentences(raw) == ["Dr. Singh arrived.", "We waited."]
    m = model(API(["We arrived."]), {"We arrived.": -1})
    out = m.encode(raw, "11", budget=1)
    assert out.text == "  We arrived.\r\n\r\nWe arrived.\t"
    receiver = model(None, {"We arrived.": -1})
    assert receiver.decode(out.text, expected_count=2) == "11"
    with pytest.raises(ValueError):
        receiver.decode(out.text, expected_count=3)
    failed = model(API(["No end", "Two. Sentences."]), {"We waited.": -1})
    out = failed.encode(raw, "11", budget=2)
    assert out.text == raw and out.failures == (0, 1)
    assert out.observed_bits == failed.decode(raw) == "01"


def test_detects_boundary_changes():
    assert split_sentences("We live in the U.S. Army vehicles arrived.") == [
        "We live in the U.S. Army vehicles arrived."
    ]
    with pytest.raises(ValueError, match="alignment"):
        check_document("One. Two words.", ["One. Two", "words."])

    class Context(API):
        def rewrite(self, source, ordinal):
            return "We live in the U.S." if source == "One." else "Army vehicles arrived."

    with pytest.raises(ValueError, match="alignment"):
        model(Context([]), {}).encode("One. Two.", "00", budget=1)


def test_fresh_decode_is_required():
    calls = iter([[0, 1], [0, 1], [-0.001, 1]])
    m = MASC(
        np.array([1, 0]),
        api=API(["Winner."]),
        embedder=lambda _: next(calls),
        scorer=lambda texts: [0],
    )
    with pytest.raises(RuntimeError, match="singleton"):
        m.encode("Start.", "0", budget=1)


@pytest.mark.parametrize(
    "source,bits,budget",
    [
        ("One.", "", 1),
        ("Two. Words.", "0", 1),
        ("One.", "x", 1),
        ("One.", "0", 513),
        ("One.", "0", 0),
        ("Incomplete", "1", 3),
    ],
)
def test_invalid_input_before_api(source, bits, budget):
    api = API([])
    with pytest.raises(ValueError):
        model(api, {}).encode(source, bits, budget=budget)
    assert not api.calls


def test_end_to_end_polar():
    api = API(["Zero.", "Unit."])
    m = model(api, {"Unit.": -1})
    raw = " ".join(["Source."] * 128)
    result = m.encode(raw, "10011110", use_polar=True, budget=2)
    assert not result.failures
    assert m.decode(result.text, payload_size=8) == "10011110"
    with pytest.raises(ValueError):
        m.decode("Unit.", payload_size=8)
