# MASC

MASC embeds a binary message in English prose by choosing a paraphrase for each sentence. The **Least Informative Bit** decoder reads the resulting document using a shared projection and a local embedding model. The receiver needs neither the original document nor a chat endpoint.

- [Quick start](#quick-start) · [Python API](#python-api) · [Verify a claimed ID](#verify-a-claimed-id) · [Method](#method) · [Reproducibility](#reproducibility)
- Input and output are UTF-8 plain text. The encoder preserves whitespace between sentences, including paragraph breaks.
- Raw mode carries one bit per sentence. Optional Polar coding carries a shorter payload across 128 sentences.

## Quick start

Use Python 3.12. From this directory, install the package and local inference dependencies.

```bash
uv venv --python 3.12.13
source .venv/bin/activate
uv pip install '.[models]'
```

The sender needs access to the Hugging Face models `Qwen/Qwen3-Embedding-0.6B` and `google/gemma-2-2b`. Arrange access to Gemma and authenticate with Hugging Face before the first run. The receiver loads only the embedding model. Weights are downloaded to the standard Hugging Face cache. Set `HF_HUB_OFFLINE=1` to use cached snapshots exclusively.

For generation and factual verification, point the sender at an OpenAI-compatible Chat Completions service. The defaults are a local vLLM endpoint and Qwen. Set `OPENAI_API_KEY` separately if your endpoint requires authentication. The key is used only when `OPENAI_BASE_URL` is set explicitly.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_MODEL=Qwen/Qwen3.6-35B-A3B-FP8
export MASC_SECRET_KEY=42  # Public reference seed for this example

printf 'The team published its findings on Monday.\n\nThe city opened a new library in June.\n' > source.txt
masc split source.txt
masc encode source.txt --bits 01 --budget 12 --workers 4 --k 8 -o marked.txt
masc decode marked.txt --expected-count 2 --k 8
```

The intended output is `01`. This small budget keeps the example inexpensive and may leave some bits unencoded. Check the sender's exit status and diagnostics. With the default budget, a document of **N** sentences requests **512 × N** rewrites plus separate equivalence judgments. Use `masc split` to inspect the required bit count before generating.

For private experiments, generate a fresh seed with `python -c 'import secrets; print(secrets.randbits(256))'` and set the same decimal value as `MASC_SECRET_KEY` on both ends. Keep it separate from the API credential. The seed and payload are excluded from chat prompts. The chat service sees source text and pairs submitted for verification. A decoded bit string alone cannot establish authorship or authenticate the key.

### Options and outcomes

| Setting | Default | Meaning |
| --- | --- | --- |
| `--k` | 8 | Zero-based bit position from 0 through 8, shared by sender and receiver |
| `--budget` | 512 | Raw rewrite requests per sentence, from 1 through 512 |
| `--workers` | 16 | Maximum concurrent requests within a sentence |
| `--max-tokens` | 64 | Generation cap per rewrite |
| `--device` | automatic | Torch device, CUDA if available, otherwise CPU |
| `--generic` | off | Omit Qwen fields and request the NLI schema in the prompt |
| `--trace` | off | New private JSONL file flushed once per sentence |
| `--expected-count` | unset | Reject an unexpected sentence count during raw decoding |

For another provider, set the URL and model in the environment. Model names containing `qwen` enable vLLM generation options and structured output. Use `--generic` if the endpoint rejects these options. Other model names automatically use the generic format. Both modes use the same endpoint for rewrites and bidirectional factual verification.

A sentence with no qualifying carrier retains the original text. Its true decoded bit enters recovery, even when that bit differs from the target. A fallback still counts as a clean encoding failure when the original happens to match. At budget 512, the Clean Error Rate is the number of failed source-bit assignments divided by all attempted assignments.

- Exit **0** means the sender recovered the payload from fresh readings. Check the fallback count separately.
- Exit **3** means the document was written but the payload was wrong or ambiguous.
- Invalid input, transport failure, a changed winner bit or a sentence alignment failure stops encoding. Existing output and trace files are never overwritten.

A trace includes plaintext carriers, target bits, key cosines, quantized values, margins, zero-based candidate ordinals, source similarities and mean NLLs. A null ordinal identifies a fallback. Keep traces private. An interrupted run may leave a partial trace. Only the final output file has passed the document checks.

## Python API

```python
import os
from pathlib import Path
from masc import MASC, split_sentences

text = Path("source.txt").read_bytes().decode("utf-8")
assert len(split_sentences(text)) == 2
codec = MASC(secret_key=int(os.environ["MASC_SECRET_KEY"]), k=8)
result = codec.encode(text, "01", budget=12, workers=4)
print(result.text)
print(result.failures)  # Zero-based positions with no eligible carrier
print(result.observed_bits)  # Fresh readings including fallback bits
print(codec.decode(result.text, expected_count=2))
```

To inspect one sentence, use `codec.read(sentence)`. To supply your own projection, pass a finite nonzero NumPy vector with the same dimension as the embedding instead of a seed.

For an explicitly configured provider, use `with ChatAPI(base_url=url, model=name, api_key=token) as api:` and pass `api=api` to `MASC`. Import `ChatAPI` from `masc`. You can also pass a thread-safe object with `rewrite(source, ordinal) -> str` and `equivalent(source, candidate) -> bool`. Optional `embedder` and `scorer` callables accept a sentence and a list of sentences respectively. They return a raw vector and one mean NLL per input text. Install the base package alone when providing both model adapters.

### Optional Polar coding

For a document with exactly 128 sentences, use `encode(..., bits="10011110", use_polar=True)` and `decode(..., payload_size=8)`. The CLI equivalents are `--bits 10011110 --polar` and `--payload-size 8`. Payload length **K** ranges from 1 to 127 and is independent of projection index **k**. For 128 uncoded bits, use raw mode. The receiver rejects an unexpected block length or a tie for the minimum path metric.

## Verify a claimed ID

Use the same projection key, bit position and ordered sentence IDs at both ends.
The watermark ID determines the expected bits independently of the projection.
Verification needs the received text and embedding model only.

```bash
masc encode source.txt --id demo --budget 12 -o tagged.txt
masc verify tagged.txt --id demo
masc verify tagged.txt --id demo --threshold 0.8
```

The JSON output contains `score`, sentence `count` and `matched`. Without a threshold,
`matched` is null. Otherwise it is true exactly when the score exceeds the threshold.
Read the JSON for the decision. A successful command exits with status 0 for either decision.
The example threshold is illustrative. Calibrate on held-out negatives at the same
window length, including marked texts with other IDs if false attribution matters.
A single sentence scores either +1 or −1 and cannot reliably identify a sender.

```python
from masc import MASC, id_bits, split_sentences

model = MASC(secret_key=42)  # public example only
ids = ["doc-s000", "doc-s001"]
text = "The team published its findings on Monday. The city opened a new library in June."
bits = id_bits("demo", len(split_sentences(text)), ids)
marked = model.encode(text, bits, budget=12)
result = model.verify(marked.text, "demo", sentence_ids=ids, threshold=0.8)
print(result.score, result.matched)
```

By default sentence IDs are decimal positions starting at 0 within the input.
Pass `--sentence-ids ids.txt` to both commands for stable identifiers, one per line.
For an excerpt, supply the corresponding original IDs in order. Insertions, deletions
or changed sentence boundaries can break alignment. Use distinct IDs across documents
to avoid repeating the same pattern. ID mode uses raw wire bits and excludes `--polar`.

For each sentence ID, take the low bit of the first HMAC-SHA256 byte, using the
watermark ID as key and `semantic-embed-zerobit-v1`, a NUL byte and the sentence ID
as the message. Strings use UTF-8. Let $a_i$ be the received integer boundary margin
and $s_i$ be +1 for an expected bit match and −1 otherwise. The normalized score is

$$
S = \frac{\sum_{i=1}^n s_i a_i}{\sqrt{n\sum_{i=1}^n a_i^2}}.
$$

The score lies in [−1, 1]. All-zero margins score zero. To test multiple claims
without repeating inference, cache the ordered `model.read(sentence)` results
and call `masc.verify_readings(readings, bits)` for each expected wire string.
For a known Polar payload use `masc.polar.encode(payload)` as the expected wire string.

## Method

1. **Segment.** A custom component on a blank English spaCy pipeline defines sentence boundaries. Input must contain complete sentences with terminal punctuation. Both original and assembled documents are split again and compared with the expected ordered strings, including a pass with spaces between sentences. A receiver without the original cannot detect every boundary shift that preserves the count.
2. **Generate.** One request per slot follows the first B entries of a 16 × 32 variation schedule. Responses are processed in original ordinal order. Truncated, empty, duplicate and malformed rewrites consume their slots. Keep the first occurrence of each cleaned text. A generated copy of the source is eligible under the same gates.
3. **Read.** For a sentence embedding `h` and a secret direction `r`, compute `s = cosine(h, r)` in float64, `q = int(rint(10000 × s))`, and `bit = (q >> k) & 1`. Rounding is nearest-even. The signed shift is arithmetic. For `w = 2**k` and `u = q % w`, the integer distance to a bit change is `min(u + 1, w - u)`.
4. **Filter.** Require a single complete sentence, the target bit and a source–candidate cosine of at least 0.85. A single bidirectional factual check must confirm source coverage, support for candidate facts, preserved attributes and no contradiction. Uncertain or malformed judgments fail.
5. **Select.** Check descending margin bands until the largest passing margin is known. Evaluate every remaining candidate within four integer steps of it. Minimize Gemma mean token NLL in this shortlist. Break ties by larger margin, higher source similarity, then earlier ordinal. Re-embed the winner independently and require its bit to match.

## Reproducibility

| Component | Configuration |
| --- | --- |
| Projection | NumPy PCG64, 1,024 Gaussian coordinates, normalized, public seed 42 |
| Embedding | Qwen3-Embedding-0.6B revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, singleton, last token, max 2,048 tokens, normalized float32 vectors |
| Rewrites | Qwen3.6-35B-A3B-FP8, temperature 1.2, top-p 0.99, top-k 0, thinking disabled |
| Factual checks | Temperature 0, top-p 1, 256 tokens, [schema and prompts](src/masc/prompts.py) |
| Fluency | Gemma-2-2b revision `c5ebcd40d208330abc697524c919956e692655cf`, FP32 eager, one BOS, no EOS, up to 16 texts per batch |
| Polar | [Fixed channel order](src/masc/polar.py), BSC crossover 0.09375, construction seed 9132026, 4,096 samples in batches of 256, SCL list size 8 |

Use the same embedding precision, device, tokenizer and software versions on both sides. CUDA embeddings use BF16 and CPU embeddings use FP32. Small numerical changes can flip a bit near a quantization boundary. The reference environment uses Python 3.12.13, NumPy 2.3.5, spaCy 3.8.15, HTTPX 0.28.1, PyTorch 2.11.0 and Transformers 5.14.1. No external spaCy model is required.

The API uses source text and ordinal to seed Qwen rewrites because plain documents have no corpus identifiers. The endpoint controls the served checkpoint and sampling implementation. Fresh generations may differ across runs. The custom spaCy checks can also reject candidates accepted by earlier sentence filters.

### Offline tests

The tests use deterministic adapters and mocked HTTP responses. They require no model weights, GPU or account.

```bash
uv pip install '.[test]'
python -m pytest -q
```
