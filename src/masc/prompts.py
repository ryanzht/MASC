"""The 16 × 32 variation schedule and bidirectional fidelity prompts."""

import re
from typing import Any

SYSTEM_PROMPT = """You conservatively rewrite text without changing its meaning.
Preserve all facts, named entities, technical terms, numbers, units, citations, and negations.
Do not add explanations or new claims. Return only the rewritten text."""


def clean_rewrite(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
        text = re.sub(r"^(?:text|plaintext)\s*\n", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(?:rewrite|rewritten text|output)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    if not text:
        raise ValueError("LLM returned an empty rewrite")
    return text


DIVERSITY_STRUCTURE_MODES = (
    "Rebuild the sentence around a different main verb while preserving all arguments.",
    "Change the clause order where logically safe, keeping the same causal and temporal relations.",
    "Switch between active and passive voice where natural without changing agency.",
    "Recast a nominal expression as a verb phrase, or a verb phrase as a nominal expression.",
    "Move a contextual phrase or qualifier to a different grammatical position.",
    "Use a relative clause or appositive to reorganize one existing modifier.",
    "Replace coordination with subordination, or subordination with coordination, only when equivalent.",
    "Use a participial or prepositional phrase to reorganize existing information.",
    "Change the subject-predicate framing while retaining exactly the same participants and claim.",
    "Express the same relation with a different conventional predicate or collocation.",
    "Split the syntax into two short clauses if possible, while returning one self-contained rewrite.",
    "Combine tightly related phrases into a more integrated sentence structure.",
    "Reframe an existing condition, limitation, or comparison without strengthening or weakening it.",
    "Reorder descriptive modifiers and complements while keeping their scope unambiguous.",
    "Prefer a grammatically different but natural construction rather than word-by-word synonym swaps.",
    "Create a fresh conservative paraphrase using any safe structural transformation not emphasized above.",
)

_DIVERSITY_WORDING = (
    "Prefer common, plain-English wording.",
    "Prefer verb-centered wording and avoid unnecessary nominalizations.",
    "Prefer compact technical wording and natural domain collocations.",
    "Prefer different content-word choices where exact synonyms are safe.",
)
_DIVERSITY_OPENING = (
    "Begin with the principal subject or entity.",
    "Begin with an existing context, condition, or qualifier if the source contains one; otherwise vary the subject opening.",
    "Begin with the principal action or relation where grammatical; otherwise use a distinctly different opening.",
    "Begin with an existing object, result, or complement where natural; otherwise vary clause order.",
)
_DIVERSITY_LENGTH = (
    "Keep approximately the same level of detail and length.",
    "Make the wording modestly more concise, but omit no fact or qualification.",
)


def rewrite_messages(source: str, ordinal: int) -> list[dict[str, str]]:
    """Take the same prefix of the prompt bank for every candidate budget."""
    variant = (ordinal // 16 * 13) % 32
    instruction = " ".join(
        (
            DIVERSITY_STRUCTURE_MODES[ordinal % 16],
            _DIVERSITY_WORDING[variant % 4],
            _DIVERSITY_OPENING[(variant // 4) % 4],
            _DIVERSITY_LENGTH[variant // 16],
        )
    )
    prompt = (
        "Paraphrase the following text conservatively. Change the wording or "
        "sentence structure while preserving every fact, named entity, technical "
        "term, number, unit, citation, and negation. Do not copy the input verbatim "
        "unless no safe alternative exists. Return only the rewrite."
        f"\n\nVariation constraints:\n{instruction}\n"
        "If that construction is unsafe, use another meaning-preserving structure. "
        "Return exactly one sentence with clearly different wording. Do not copy "
        f"the source and do not discuss these constraints.\n\n{source}\n\nRewrite:"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


RELAXED_NLI_SYSTEM_PROMPT = """You are a lenient bidirectional factual-equivalence judge.
Judge whether the candidate preserves the same material facts and relations as
the source. Allow synonyms, active/passive voice, clause reordering,
grammatical cleanup, harmless conventional restatement, and minor awkwardness.
Do not fail merely for wording, style, or fluency. Fail only for a material
factual addition or omission, contradiction, changed entity, quantity,
negation, condition, causality, modality, uncertainty, or garbled/off-topic
output. Evaluate both directions using material facts, not surface form.
Return only the required JSON. Do not provide chain-of-thought."""

RELAXED_NLI_USER_TEMPLATE = """Source:
{source}

Candidate:
{candidate}

Return the structured factual-equivalence judgement."""

RELAXED_NLI_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "source_facts_preserved",
        "candidate_facts_supported_by_source",
        "contradiction",
        "fact_attributes_preserved",
        "issues",
    ],
    "properties": {
        "source_facts_preserved": {"enum": ["yes", "no", "uncertain"]},
        "candidate_facts_supported_by_source": {"enum": ["yes", "no", "uncertain"]},
        "contradiction": {"enum": ["yes", "no", "uncertain"]},
        "fact_attributes_preserved": {"enum": ["yes", "no", "uncertain"]},
        "issues": {
            "type": "array",
            "maxItems": 4,
            "items": {"type": "string", "minLength": 1, "maxLength": 160},
        },
    },
}
