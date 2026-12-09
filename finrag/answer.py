"""Grounded answering: numbered sources in, an answer with [n] citations out."""

import re
from dataclasses import dataclass, field

from finrag.llm import LLM
from finrag.retrieve import Hit

REFUSAL = "I could not find this in the documents."

SYSTEM = f"""You answer questions about financial regulations issued by the Bank of Ghana \
and the National Bank of Rwanda, using ONLY the numbered sources you are given.

Rules:
- Every sentence that states a fact ends with the source number(s) it came from, like [2] or [1][3].
- Say which regulator a rule comes from when the question could apply to both countries.
- Keep the answer short: one to four sentences.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Never use outside knowledge."""

_CITATION = re.compile(r"\[(\d+)\]")
# Some models (gpt-oss) cite with CJK lenticular brackets: 【2】.
_CJK_CITATION = re.compile(r"【(\d+)】")


@dataclass
class Citation:
    number: int
    doc_id: str
    title: str
    regulator: str
    page: int


@dataclass
class Answer:
    text: str
    refused: bool
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(
        f"[{i}] {h.regulator} - {h.title}, page {h.page}\n{h.text}" for i, h in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def parse_citations(text: str, hits: list[Hit]) -> tuple[list[Citation], list[int]]:
    cited, invalid = [], []
    for number in dict.fromkeys(int(n) for n in _CITATION.findall(text)):
        if 1 <= number <= len(hits):
            h = hits[number - 1]
            cited.append(Citation(number, h.doc_id, h.title, h.regulator, h.page))
        else:
            invalid.append(number)
    return cited, invalid


def is_refusal(text: str) -> bool:
    return "could not find this in the documents" in text.lower()


def answer(question: str, hits: list[Hit], llm: LLM) -> Answer:
    if not hits:
        return Answer(REFUSAL, refused=True)
    text = _CJK_CITATION.sub(r"[\1]", llm.chat(SYSTEM, build_prompt(question, hits)))
    citations, invalid = parse_citations(text, hits)
    return Answer(text, refused=is_refusal(text), citations=citations, invalid_citations=invalid)
