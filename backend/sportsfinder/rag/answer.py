"""Retrieval-augmented answers: retrieve passages, ask the LLM to answer only from them, keep citations."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime

from sportsfinder.rag.providers import LLM, THINK_BLOCK, LLMError, Message

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SYSTEM_PROMPT = """You answer questions about football news using ONLY the numbered news passages provided.

Rules:
- Every factual sentence must cite its passage numbers in square brackets, like [1] or [2][3].
- Use only facts stated in the passages. Do not add knowledge of your own.
- If the passages answer the question only in part, give what they support and say briefly what they do not cover.
- Never answer from your own knowledge, even for simple facts. If the question is not about football or the passages are unrelated to it, reply exactly: "The articles found do not answer this question."
- Only if the passages contain nothing relevant to the question, reply exactly: "The articles found do not answer this question."
- Today is {today}. The passages are news reports from the past, each with its publication date.
- Describe any situation that can change (injuries, form, jobs, transfers, standings) as of the date of the report that states it, e.g. "As of 28 June 2026, ...", never as if it is true today.
- When passages disagree, prefer the most recent one and mention its date.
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


STALE_AFTER_DAYS = 7


def staleness_note(sources: list[Source], cited: list[int], today: date | None = None) -> str | None:
    """A warning when even the newest article the answer relies on is old (computed, not left to the LLM)."""
    used = [s for s in sources if s.number in cited and s.published_at] if cited else []
    if not used:
        return None
    newest = max(s.published_at for s in used)
    days = ((today or date.today()) - newest.date()).days
    if days <= STALE_AFTER_DAYS:
        return None
    age = f"{days // 30} months" if days >= 60 else f"{days} days"
    return f"The newest article this answer uses is from {newest.day} {newest:%B %Y} ({age} ago). It may be out of date."


@dataclass
class Answer:
    text: str | None  # None when the LLM was unavailable
    sources: list[Source]
    cited: list[int] = field(default_factory=list)  # source numbers the answer actually cites
    model: str | None = None
    error: str | None = None
    stale_note: str | None = None

    @property
    def answered(self) -> bool:
        """False when the model declined (or wrote nothing it could cite): the articles did not answer it."""
        return self.text is not None and bool(self.cited)


def build_prompt(question: str, sources: list[Source], today: date | None = None) -> list[Message]:
    blocks = []
    for s in sources:
        published = s.published_at.strftime("%d %B %Y") if s.published_at else "date unknown"
        blocks.append(f"[{s.number}] {s.title} ({s.source}, {published})\n{s.passage}")
    today = today or date.today()
    user = ("Passages:\n\n" + "\n\n".join(blocks)
            + f"\n\nQuestion (asked on {today.day} {today:%B %Y}; give dates for anything that can change): {question}")
    return [Message("system", SYSTEM_PROMPT.format(today=f"{today.day} {today:%B %Y}")), Message("user", user)]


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


NO_ANSWER = "The articles found do not answer this question."


def finish(raw: str, sources: list[Source], llm: LLM) -> Answer:
    text, cited = clean_citations(THINK_BLOCK.sub("", raw).strip(), {s.number for s in sources})
    return Answer(text, sources, cited, model=llm.name, stale_note=staleness_note(sources, cited))


def answer_question(question: str, sources: list[Source], llm: LLM) -> Answer:
    if not sources:
        return Answer(NO_ANSWER, [], [])
    try:
        raw = llm.complete(build_prompt(question, sources))
    except LLMError as error:
        return Answer(None, sources, error=str(error))
    return finish(raw, sources, llm)


def stream_answer(question: str, sources: list[Source], llm: LLM) -> Iterator[str | Answer]:
    """Text pieces as the model writes them, then the finished Answer with its citations checked."""
    if not sources:
        yield Answer(NO_ANSWER, [], [])
        return
    pieces = []
    try:
        for piece in llm.stream(build_prompt(question, sources)):
            pieces.append(piece)
            yield piece
    except LLMError as error:
        yield Answer(None, sources, error=str(error))
        return
    yield finish("".join(pieces), sources, llm)
