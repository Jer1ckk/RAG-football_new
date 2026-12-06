"""Retrieval-augmented answers: retrieve passages, ask the LLM to answer only from them, keep citations."""

import re
from dataclasses import dataclass, field
from datetime import datetime

from sportsfinder.rag.providers import LLM, LLMError, Message

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SYSTEM_PROMPT = """You answer questions about football news using ONLY the numbered news passages provided.

Rules:
- Every factual sentence must cite its passage numbers in square brackets, like [1] or [2][3].
- Use only facts stated in the passages. Do not add knowledge of your own.
- If the passages answer the question only in part, give what they support and say briefly what they do not cover.
- Never answer from your own knowledge, even for simple facts. If the question is not about football or the passages are unrelated to it, reply exactly: "The articles found do not answer this question."
- Only if the passages contain nothing relevant to the question, reply exactly: "The articles found do not answer this question."
- Passages have publication dates. When they disagree, prefer the most recent and mention the date.
- Answer in 2 to 5 sentences of plain English. No headings, no lists, no preamble."""


@dataclass(frozen=True)
class Source:
    number: int
    article_id: int
    title: str
    source: str
    published_at: datetime | None
    url: str
    passage: str


@dataclass
class Answer:
    text: str | None  # None when the LLM was unavailable
    sources: list[Source]
    cited: list[int] = field(default_factory=list)  # source numbers the answer actually cites
    model: str | None = None
    error: str | None = None


def build_prompt(question: str, sources: list[Source]) -> list[Message]:
    blocks = []
    for s in sources:
        date = s.published_at.strftime("%d %B %Y") if s.published_at else "date unknown"
        blocks.append(f"[{s.number}] {s.title} ({s.source}, {date})\n{s.passage}")
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [Message("system", SYSTEM_PROMPT), Message("user", user)]


def clean_citations(text: str, valid: set[int]) -> tuple[str, list[int]]:
    """Drop citation numbers that do not match a source, and list the ones that remain in order."""
    cited: list[int] = []

    def replace(match: re.Match) -> str:
        numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        kept = [n for n in numbers if n in valid]
        for n in kept:
            if n not in cited:
                cited.append(n)
        return "".join(f"[{n}]" for n in kept)

    cleaned = CITATION.sub(replace, text)
    return re.sub(r"[ \t]+([.,;])", r"\1", cleaned).strip(), cited


def answer_question(question: str, sources: list[Source], llm: LLM) -> Answer:
    if not sources:
        return Answer("The articles found do not answer this question.", [], [])
    try:
        raw = llm.complete(build_prompt(question, sources))
    except LLMError as error:
        return Answer(None, sources, error=str(error))
    text, cited = clean_citations(raw, {s.number for s in sources})
    return Answer(text, sources, cited, model=llm.name)
