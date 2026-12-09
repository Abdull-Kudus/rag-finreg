"""HTTP API: POST /ask returns a cited answer; open /docs to try it in the browser."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from finrag import answer as answering
from finrag.config import settings
from finrag.db import open_pool
from finrag.llm import LLM, make_llm
from finrag.retrieve import search

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pool"] = open_pool()
    state["llm"] = make_llm()
    yield
    state["pool"].close()


app = FastAPI(
    title="FinReg RAG",
    description="Ask questions about Bank of Ghana and National Bank of Rwanda regulations. "
    "Answers cite the document and page they came from.",
    lifespan=lifespan,
)


def get_conn():
    with state["pool"].connection() as conn:
        yield conn


def get_llm() -> LLM:
    return state["llm"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What is a large exposure under the Bank of Ghana directive?"])
    k: int = Field(default=settings.top_k, ge=1, le=10)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class Source(BaseModel):
    number: int
    doc_id: str
    regulator: str
    title: str
    page: int
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[dict]
    sources: list[Source]


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, conn=Depends(get_conn), llm: LLM = Depends(get_llm)) -> AskResponse:
    hits = search(conn, req.question, k=req.k, mode=req.mode)
    result = answering.answer(req.question, hits, llm)
    return AskResponse(
        answer=result.text,
        refused=result.refused,
        citations=[asdict(c) for c in result.citations],
        sources=[Source(number=i, doc_id=h.doc_id, regulator=h.regulator, title=h.title, page=h.page, text=h.text)
                 for i, h in enumerate(hits, start=1)],
    )


@app.get("/documents")
def documents(conn=Depends(get_conn)) -> list[dict]:
    rows = conn.execute(
        "SELECT d.id, d.regulator, d.title, d.url, count(c.id) FROM documents d "
        "LEFT JOIN chunks c ON c.doc_id = d.id GROUP BY d.id ORDER BY d.id"
    ).fetchall()
    return [dict(zip(("id", "regulator", "title", "url", "chunks"), r)) for r in rows]


@app.get("/health")
def health(conn=Depends(get_conn)) -> dict:
    try:
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except Exception as exc:  # the database is the only dependency worth reporting
        raise HTTPException(503, "database unavailable") from exc
    return {"status": "ok", "chunks": chunks}
