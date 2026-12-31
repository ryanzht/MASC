"""Document transmission with the same sentence boundaries at both ends."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from . import polar
from .api import ChatAPI
from .channel import Channel, Reading, unit
from .models import GemmaNLL, QwenEmbedding
from .selection import Embedder, Paraphraser, Scorer, select
from .sentences import (
    assemble,
    check_document,
    is_single_complete_sentence,
    sentence_spans,
    split_sentences,
)
from .verification import Verification, id_bits, verify_readings


@dataclass(frozen=True)
class Carrier:
    """An absent ordinal means no eligible rewrite. The actual source bit is retained."""

    text: str
    target: int
    reading: Reading
    ordinal: int | None = None
    similarity: float | None = None
    mean_nll: float | None = None


@dataclass(frozen=True)
class EncodedDocument:
    text: str
    carriers: tuple[Carrier, ...]

    @property
    def failures(self) -> tuple[int, ...]:
        return tuple(i for i, c in enumerate(self.carriers) if c.ordinal is None)

    @property
    def observed_bits(self) -> str:
        return "".join(str(c.reading.bit) for c in self.carriers)


class MASC:
    """Create a sender or a blind receiver. Models are loaded on first use."""

    def __init__(
        self,
        secret_key: int | np.ndarray,
        *,
        k: int = 8,
        device: str | None = None,
        api: Paraphraser | None = None,
        embedder: Embedder | None = None,
        scorer: Scorer | None = None,
    ):
        self.channel = Channel(secret_key, k)
        self.device = device
        self.api = api
        self._embedder = embedder
        self._scorer = scorer

    def _embed(self, text: str) -> np.ndarray:
        if self._embedder is None:
            self._embedder = QwenEmbedding(self.device)
        # Match the reference's float32 storage on both sides of transmission.
        raw = np.asarray(self._embedder(text), dtype=np.float32)
        return unit(raw).astype(np.float32)

    def _score(self, texts: list[str]) -> list[float]:
        if self._scorer is None:
            self._scorer = GemmaNLL(self.device)
        return self._scorer(texts)

    def read(self, sentence: str) -> Reading:
        """Return the key cosine, quantized value, bit and boundary margin."""
        return self.channel.read(self._embed(sentence))

    def encode(
        self,
        text: str,
        bits: str,
        *,
        budget: int = 512,
        workers: int = 16,
        use_polar: bool = False,
        on_carrier: Callable[[Carrier], None] | None = None,
    ) -> EncodedDocument:
        """Encode one bit per sentence or an explicit Polar payload over 128 sentences."""
        if type(budget) is not int or not 1 <= budget <= 512:
            raise ValueError("budget must be an integer from 1 to 512")
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
            raise ValueError("bits must be a nonempty binary string")
        spans = sentence_spans(text)
        source = [text[a:b] for a, b in spans]
        check_document(text, source)
        for index, sentence in enumerate(source):
            if not is_single_complete_sentence(sentence):
                raise ValueError(f"unstable standalone sentence at position {index}")
        check_document(" ".join(source), source)
        wire = polar.encode(bits) if use_polar else bits
        if len(wire) != len(source):
            raise ValueError(f"received {len(wire)} wire bits for {len(source)} sentences")

        carriers = []
        with ExitStack() as stack:
            api = self.api if self.api is not None else stack.enter_context(ChatAPI.from_env())
            executor = ThreadPoolExecutor(max_workers=min(workers, budget))
            stack.callback(executor.shutdown, cancel_futures=True)
            for index, (sentence, bit) in enumerate(zip(source, wire, strict=True)):
                target = int(bit)
                result = select(
                    sentence, target, budget, api, self.channel, self._embed, self._score, executor
                )
                if result is None:
                    carrier = Carrier(sentence, target, self.read(sentence))
                else:
                    winner, nll = result
                    fresh = self.read(winner.text)
                    if fresh.bit != target:
                        raise RuntimeError(f"singleton decode changed at position {index}")
                    carrier = Carrier(
                        winner.text, target, fresh, winner.ordinal, winner.similarity, nll
                    )
                carriers.append(carrier)
                if on_carrier is not None:
                    on_carrier(carrier)

        marked = assemble(text, spans, [c.text for c in carriers])
        return EncodedDocument(marked, tuple(carriers))

    def decode(
        self,
        text: str,
        *,
        payload_size: int | None = None,
        expected_count: int | None = None,
    ) -> str:
        """Read the received document alone. Supply payload_size to use Polar."""
        sentences = split_sentences(text)
        check_document(text, sentences)
        if expected_count is not None and len(sentences) != expected_count:
            raise ValueError(f"expected {expected_count} sentences, received {len(sentences)}")
        if payload_size is not None:
            if len(sentences) != polar.N:
                raise ValueError("Polar decoding requires exactly 128 sentences")
            if type(payload_size) is not int or not 1 <= payload_size < polar.N:
                raise ValueError("Polar payload length must be 1–127 bits")
        wire = "".join(str(self.read(sentence).bit) for sentence in sentences)
        return wire if payload_size is None else polar.decode(wire, payload_size)

    def verify(
        self,
        text: str,
        key_id: str,
        *,
        sentence_ids: Sequence[str] | None = None,
        threshold: float | None = None,
    ) -> Verification:
        """Test a claimed ID using only the received text and the local embedding model."""
        sentences = split_sentences(text)
        check_document(text, sentences)
        bits = id_bits(key_id, len(sentences), sentence_ids)
        return verify_readings((self.read(s) for s in sentences), bits, threshold)
