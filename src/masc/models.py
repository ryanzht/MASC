"""Local model adapters. Import torch only when using a pretrained model."""

import numpy as np


def _runtime(device):
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError("Install masc-watermark[models] for local inference") from exc
    return torch, transformers, device or ("cuda" if torch.cuda.is_available() else "cpu")


class QwenEmbedding:
    """Singleton, last-token pooling with no query prefix."""

    def __init__(self, device: str | None = None):
        torch, hf, self.device = _runtime(device)
        self.torch = torch
        name = "Qwen/Qwen3-Embedding-0.6B"
        revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
        self.tokenizer = hf.AutoTokenizer.from_pretrained(
            name, revision=revision, padding_side="left"
        )
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = (
            hf.AutoModel.from_pretrained(name, revision=revision, dtype=dtype)
            .to(self.device)
            .eval()
        )

    def __call__(self, text: str) -> np.ndarray:
        tokens = self.tokenizer(
            [text], padding=True, truncation=True, max_length=2048, return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            raw = self.model(**tokens).last_hidden_state[0, -1].float().cpu().numpy()
        return raw


class GemmaNLL:
    """FP32 causal mean negative log likelihood with one BOS and no EOS."""

    def __init__(self, device: str | None = None):
        torch, hf, self.device = _runtime(device)
        self.torch = torch
        name = "google/gemma-2-2b"
        revision = "c5ebcd40d208330abc697524c919956e692655cf"
        self.tokenizer = hf.AutoTokenizer.from_pretrained(
            name, revision=revision, padding_side="right"
        )
        self.model = (
            hf.AutoModelForCausalLM.from_pretrained(
                name, revision=revision, dtype=torch.float32, attn_implementation="eager"
            )
            .to(self.device)
            .eval()
        )

    def __call__(self, texts: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(texts), 16):
            content = self.tokenizer(texts[start : start + 16], add_special_tokens=False)[
                "input_ids"
            ]
            if not all(content):
                raise ValueError("empty Gemma token sequence")
            ids = [[self.tokenizer.bos_token_id, *row] for row in content]
            batch = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            inputs = batch["input_ids"].to(self.device)
            attention = batch["attention_mask"].to(self.device)
            with self.torch.inference_mode():
                logits = self.model(input_ids=inputs, attention_mask=attention).logits[:, :-1]
                losses = self.torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), inputs[:, 1:], reduction="none"
                )
                mask = attention[:, 1:].bool()
                totals = (losses * mask).sum(dim=1).tolist()
                counts = mask.sum(dim=1).tolist()
                scores.extend(t / n for t, n in zip(totals, counts, strict=True))
                del logits
        return scores
