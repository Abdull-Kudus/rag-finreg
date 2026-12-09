"""Evaluate retrieval and answers against eval/questions.jsonl.

  python eval/run.py retrieval                 # every search mode x k, seconds
  python eval/run.py answers --mode hybrid     # generate + judge, resumable, slow on CPU
  python eval/run.py report                    # write eval/RESULTS.md from the saved runs
"""

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finrag.answer import answer  # noqa: E402
from finrag.db import connect  # noqa: E402
from finrag.config import settings  # noqa: E402
from finrag.llm import make_llm  # noqa: E402
from finrag.retrieve import search  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

JUDGE_SYSTEM = """You grade answers from a question-answering system about financial regulations.
Compare the SYSTEM ANSWER with the REFERENCE ANSWER, and check it against the CITED SOURCES.
Return only JSON: {"correctness": 0|1|2, "supported": true|false, "reason": "<one short sentence>"}
- correctness 2: states every key fact of the reference (numbers, limits, conditions) correctly.
- correctness 1: partly right: some key facts right, some missing or wrong.
- correctness 0: wrong, missing the key fact, or refuses.
- supported: true only if every factual claim in the system answer appears in the cited sources."""


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line]


def gold_pages(q: dict) -> set[tuple[str, int]]:
    return {(s["doc"], s["page"]) for s in q["sources"]}


def retrieval_metrics(questions: list[dict], conn, mode: str, k: int) -> dict:
    hits_at_k, mrr, doc_recall = [], [], []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        gold, gold_docs = gold_pages(q), {s["doc"] for s in q["sources"]}
        found = [(h.doc_id, h.page) for h in search(conn, q["question"], k=k, mode=mode)]
        ranks = [i for i, p in enumerate(found, start=1) if p in gold]
        hits_at_k.append(bool(ranks))
        mrr.append(1 / ranks[0] if ranks else 0.0)
        doc_recall.append(len(gold_docs & {d for d, _ in found}) / len(gold_docs))
    return {"mode": mode, "k": k, "n": len(hits_at_k), "page_hit": mean(hits_at_k),
            "mrr": mean(mrr), "doc_recall": mean(doc_recall)}


def cmd_retrieval(_args) -> None:
    conn, questions = connect(), load_questions()
    rows = [retrieval_metrics(questions, conn, mode, k)
            for mode in ("keyword", "vector", "hybrid") for k in (3, 5, 10)]
    RUNS.mkdir(exist_ok=True)
    (RUNS / "retrieval.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['mode']:<8} k={r['k']:<3} page_hit={r['page_hit']:.2f} mrr={r['mrr']:.2f} doc_recall={r['doc_recall']:.2f}")


def parse_judgement(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models may think out loud first
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
        return {"correctness": int(data["correctness"]), "supported": bool(data["supported"]),
                "reason": str(data.get("reason", ""))}
    except (ValueError, KeyError, TypeError):
        return {"correctness": 0, "supported": False, "reason": f"unparseable judge output: {text[:120]}"}


def judge(llm, q: dict, result, hits) -> dict:
    cited = "\n\n".join(f"[{c.number}] {hits[c.number - 1].text}" for c in result.citations) or "(none)"
    prompt = (f"QUESTION: {q['question']}\n\nREFERENCE ANSWER: {q['answer']}\n\n"
              f"SYSTEM ANSWER: {result.text}\n\nCITED SOURCES:\n{cited}")
    return parse_judgement(llm.chat(JUDGE_SYSTEM, prompt))


def cmd_answers(args) -> None:
    conn, llm, questions = connect(), make_llm(), load_questions()
    judge_llm = make_llm(settings.judge_model or None)
    out = RUNS / f"answers-{args.mode}-k{args.k}.jsonl"
    RUNS.mkdir(exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    for q in questions:
        if q["id"] in done:
            continue
        started = time.perf_counter()
        hits = search(conn, q["question"], k=args.k, mode=args.mode)
        result = answer(q["question"], hits, llm)
        record = {"id": q["id"], "type": q["type"], "answer": result.text, "refused": result.refused,
                  "citations": [asdict(c) for c in result.citations], "invalid_citations": result.invalid_citations,
                  "retrieved": [[h.doc_id, h.page] for h in hits]}
        if q["type"] != "unanswerable" and not result.refused:
            record["judge"] = judge(judge_llm, q, result, hits)
        record["seconds"] = round(time.perf_counter() - started, 1)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{q['id']} {record['seconds']:>6}s refused={result.refused} judge={record.get('judge', {}).get('correctness')}")


def answer_metrics(path: Path, questions: dict) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    answerable = [r for r in records if r["type"] != "unanswerable"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    scores = [r.get("judge", {}).get("correctness", 0) for r in answerable]
    judged = [r for r in answerable if "judge" in r]
    cites = [c for r in answerable for c in r["citations"]]
    gold_doc = lambda r, c: c["doc_id"] in {s["doc"] for s in questions[r["id"]]["sources"]}  # noqa: E731
    return {
        "run": path.stem.removeprefix("answers-"),
        "answered": len(records),
        "correct": sum(s == 2 for s in scores) / len(answerable),
        "partial": sum(s == 1 for s in scores) / len(answerable),
        "score": sum(scores) / (2 * len(answerable)),
        "supported": sum(r["judge"]["supported"] for r in judged) / max(len(judged), 1),
        "cited_answers": sum(bool(r["citations"]) for r in answerable) / len(answerable),
        "citation_precision": sum(gold_doc(r, c) for r in answerable for c in r["citations"]) / max(len(cites), 1),
        "false_refusals": sum(r["refused"] for r in answerable) / len(answerable),
        "correct_refusals": sum(r["refused"] for r in unanswerable) / max(len(unanswerable), 1),
        "median_seconds": sorted(r["seconds"] for r in records)[len(records) // 2],
    }


def cmd_report(_args) -> None:
    questions = {q["id"]: q for q in load_questions()}
    lines = ["# Evaluation results", "",
             f"{len(questions)} questions: {sum(q['type'] != 'unanswerable' for q in questions.values())} answerable "
             f"(incl. {sum(q['type'] == 'comparison' for q in questions.values())} Ghana-vs-Rwanda comparisons), "
             f"{sum(q['type'] == 'unanswerable' for q in questions.values())} not answerable from the documents.", ""]
    retrieval = json.loads((RUNS / "retrieval.json").read_text(encoding="utf-8"))
    lines += ["## Retrieval", "", "| Mode | k | Gold page in top k | MRR | Gold document recall |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {r['mode']} | {r['k']} | {r['page_hit']:.0%} | {r['mrr']:.2f} | {r['doc_recall']:.0%} |" for r in retrieval]
    runs = sorted(RUNS.glob("answers-*.jsonl"))
    if runs:
        lines += ["", "## Answers", "",
                  "| Run | Correct | Partly correct | Score | Supported by citations | Answers with a citation | "
                  "Citation precision | False refusals | Correct refusals | Median seconds |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for path in runs:
            m = answer_metrics(path, questions)
            lines.append(f"| {m['run']} | {m['correct']:.0%} | {m['partial']:.0%} | {m['score']:.0%} | {m['supported']:.0%} | "
                         f"{m['cited_answers']:.0%} | {m['citation_precision']:.0%} | {m['false_refusals']:.0%} | "
                         f"{m['correct_refusals']:.0%} | {m['median_seconds']} |")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval").set_defaults(func=cmd_retrieval)
    p = sub.add_parser("answers")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "keyword"])
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_answers)
    sub.add_parser("report").set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
