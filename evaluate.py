"""
Evaluate retrieval (and optionally answers) over the documents already indexed in data/.

Usage:
    python evaluate.py generate --n 30     # draft questions from indexed passages (Gemini)
    python evaluate.py run                 # retrieval metrics for each configuration
    python evaluate.py run --answers       # also generate and grade answers (Gemini)

Questions live in eval/questions.jsonl, one JSON object per line:
    {"id": "q001", "question": "...", "answer": "...",
     "evidence": "short quote copied verbatim from the document",
     "source": "report.pdf", "page": 3}
Generated questions are a draft: read them, delete bad ones, and add your own.

A retrieved source counts as a hit when it contains the evidence quote (for page
images: when it is the evidence page), so results stay comparable if chunking
changes. Every API result is cached in eval/cache/: re-running costs no API calls,
and a run stopped by a quota error resumes where it left off.

Cost of a first run with N questions: N query embeddings + N reranks (Cohere);
with --answers, also up to 4N answers + 4N grades (Gemini; configurations that
retrieve the same sources share an answer). Re-runs: none.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

EVAL_DIR = "eval"
QUESTIONS_PATH = os.path.join(EVAL_DIR, "questions.jsonl")
CACHE_DIR = os.path.join(EVAL_DIR, "cache")
REPORT_PATH = os.path.join(EVAL_DIR, "report.md")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.json")

TOP_K = 5
HIT_KS = (1, 3, 5)
# Share of the evidence quote's word trigrams that must appear in a source, for
# quotes split across two chunks or slightly altered by PDF text extraction
MIN_EVIDENCE_OVERLAP = 0.6


@dataclass(frozen=True)
class Config:
    name: str
    mode: str      # retrieval.retrieve mode
    rerank: bool


CONFIGS = [
    Config("vector, standard", "standard", False),
    Config("vector, hierarchical", "hierarchical", False),
    Config("vector + rerank, standard", "standard", True),
    Config("vector + rerank, hierarchical", "hierarchical", True),
]


# --------------------------------------------------------------------------- #
# Caching
# --------------------------------------------------------------------------- #
class JsonCache:
    """API results on disk, keyed by a hash of the request. Saved after every new entry.

    Saving never raises: on Windows another program (antivirus, OneDrive, an editor)
    can briefly lock the file, and losing a paid API result to that would be worse
    than retrying the save with the next entry or at the end of the run.
    """

    SAVE_ATTEMPTS = 5
    opened: List["JsonCache"] = []  # so main() can retry unsaved caches on exit

    def __init__(self, name: str, directory: str = CACHE_DIR):
        JsonCache.opened.append(self)
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"{name}.json")
        self.tmp_path = self.path + ".tmp"
        self.data = {}
        # The .tmp file is left behind when a save couldn't replace the main file;
        # it holds the newest entries, so merge it in
        for path in (self.path, self.tmp_path):
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        self.data.update(json.load(f))
                except (OSError, ValueError) as e:
                    print(f"Ignoring unreadable cache file {path}: {e}")
        self.hits = self.misses = 0
        self.unsaved = False

    def save(self) -> bool:
        """Write the cache to disk; returns False (and keeps the data in memory) if it can't."""
        try:
            with open(self.tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False)
        except OSError as e:
            print(f"Warning: could not write {self.tmp_path}: {e}")
            self.unsaved = True
            return False
        for attempt in range(self.SAVE_ATTEMPTS):
            try:
                os.replace(self.tmp_path, self.path)
                self.unsaved = False
                return True
            except PermissionError:
                time.sleep(0.2 * (attempt + 1))  # file briefly locked by another program
        # Still locked for replacing: try writing the file in place instead
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False)
            os.remove(self.tmp_path)
            self.unsaved = False
            return True
        except OSError as e:
            print(f"Warning: could not save {self.path} ({e}); results are kept in "
                  f"{self.tmp_path} and saving will be retried.")
            self.unsaved = True
            return False

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get_or_compute(self, key: str, compute: Callable):
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        value = compute()  # an exception here caches nothing
        self.data[key] = value
        self.save()
        return value


# --------------------------------------------------------------------------- #
# Evidence matching
# --------------------------------------------------------------------------- #
def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _trigrams(words: List[str]) -> set:
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def contains_evidence(text: str, evidence: str, min_overlap: float = MIN_EVIDENCE_OVERLAP) -> bool:
    """Whether text contains the evidence quote (ignoring case, punctuation and spacing)."""
    text_n, evidence_n = normalize(text), normalize(evidence)
    if not evidence_n:
        return False
    if f" {evidence_n} " in f" {text_n} ":
        return True
    quote = _trigrams(evidence_n.split())
    if not quote:
        return False
    return len(quote & _trigrams(text_n.split())) / len(quote) >= min_overlap


def source_has_evidence(source, question: Dict) -> bool:
    if question.get("source") and source.source != question["source"]:
        return False
    if source.content_type == "image":
        return question.get("page") is not None and source.start_page == question["page"]
    return contains_evidence(source.text, question["evidence"])


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def load_questions(path: str = QUESTIONS_PATH) -> List[Dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            q = json.loads(line)
            missing = [k for k in ("id", "question", "answer", "evidence") if not q.get(k)]
            if missing:
                raise ValueError(f"{path}:{line_number}: missing {', '.join(missing)}")
            questions.append(q)
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: question ids must be unique")
    return questions


def save_questions(questions: List[Dict], path: str = QUESTIONS_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")


GENERATION_PROMPT = """You are writing test questions for a document search system.
From the passage below, write ONE question that:
- someone could ask without having seen the passage (no "according to the passage", no "in this section"),
- is answered by a specific fact stated in the passage,
- cannot be answered from general knowledge alone.

Return JSON only:
{"question": "...", "answer": "short answer", "evidence": "the exact sentence or phrase from the passage that contains the answer, copied verbatim, at most 30 words"}

Passage (from <<SOURCE>>, page <<PAGE>>):
<<TEXT>>"""


def candidate_passages(docs_info: Sequence[Dict], min_chars: int = 300, max_chars: int = 4000) -> List[Dict]:
    """Indexed text chunks suitable for a question: not the whole document, not tiny, not huge."""
    return [
        d for d in docs_info
        if d.get("content_type") == "hierarchical_text"
        and d.get("level") != 0
        and min_chars <= len(d.get("content", "")) <= max_chars
    ]


def generate_questions(docs_info: Sequence[Dict], n: int, ask_json: Callable[[str], Dict],
                       seed: int = 0) -> List[Dict]:
    """
    Draft n questions, spread across source files, each from a different passage.

    A draft is kept only if its evidence quote is really in the passage.
    """
    rng = random.Random(seed)
    by_source: Dict[str, List[Dict]] = {}
    for d in candidate_passages(docs_info):
        by_source.setdefault(d.get("source", ""), []).append(d)
    for passages in by_source.values():
        rng.shuffle(passages)

    # Round-robin over files so one long document doesn't dominate
    order = []
    queues = [list(p) for _, p in sorted(by_source.items())]
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop())

    questions = []
    for passage in order:
        if len(questions) == n:
            break
        prompt = (GENERATION_PROMPT
                  .replace("<<SOURCE>>", passage.get("source", "unknown"))
                  .replace("<<PAGE>>", str(passage.get("start_page", "?")))
                  .replace("<<TEXT>>", passage["content"]))
        try:
            draft = ask_json(prompt)
        except Exception as e:
            print(f"Skipping passage {passage['doc_id'][:8]}: {e}")
            continue
        if not all(isinstance(draft.get(k), str) and draft[k].strip() for k in ("question", "answer", "evidence")):
            continue
        if not contains_evidence(passage["content"], draft["evidence"], min_overlap=0.9):
            continue  # quote not actually from the passage
        if normalize(draft["question"]) in {normalize(q["question"]) for q in questions}:
            continue  # same question from a similar passage
        questions.append({
            "id": f"q{len(questions) + 1:03d}",
            "question": draft["question"].strip(),
            "answer": draft["answer"].strip(),
            "evidence": draft["evidence"].strip(),
            "source": passage.get("source"),
            "page": passage.get("start_page"),
        })
    return questions


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def run_retrieval(questions: Sequence[Dict], index, docs_info: Sequence[Dict],
                  embed_query: Callable, rerank: Callable,
                  configs: Sequence[Config] = CONFIGS, top_k: int = TOP_K) -> List[Dict]:
    """Retrieve sources for every question under every configuration and score them."""
    from retrieval import retrieve

    rows = []
    for config in configs:
        for q in questions:
            sources = retrieve(q["question"], index, list(docs_info), embed_query,
                               rerank if config.rerank else None,
                               mode=config.mode, top_k=top_k)
            hit_rank = next((i for i, s in enumerate(sources, 1) if source_has_evidence(s, q)), None)
            rows.append({
                "config": config.name,
                "question_id": q["id"],
                "hit_rank": hit_rank,
                "context_chars": sum(len(s.text) for s in sources),
                "sources": [s.label() for s in sources],
                "_sources": sources,  # for answering; not written to results.json
            })
    return rows


ANSWER_JUDGE_PROMPT = """You are grading an answer from a document Q&A system against a reference answer.

Question: <<QUESTION>>
Reference answer: <<REFERENCE>>
System answer: <<ANSWER>>

Grades:
- "correct": states the reference answer's key facts and nothing contradicting them
- "partial": some of the key facts, or the right answer plus a wrong claim
- "incorrect": wrong, missing, or says the documents don't contain the answer

Ignore citation markers like [1]. Return JSON only:
{"grade": "correct" | "partial" | "incorrect", "reason": "one sentence"}"""

GRADE_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def run_answers(rows: List[Dict], questions: Sequence[Dict],
                answer: Callable, ask_json: Callable[[str], Dict]) -> None:
    """Add answer, grade and citation fields to each retrieval row."""
    from retrieval import cited_numbers

    by_id = {q["id"]: q for q in questions}
    for row in rows:
        q = by_id[row["question_id"]]
        sources = row["_sources"]
        text = answer(q["question"], sources)
        verdict = ask_json(ANSWER_JUDGE_PROMPT
                           .replace("<<QUESTION>>", q["question"])
                           .replace("<<REFERENCE>>", q["answer"])
                           .replace("<<ANSWER>>", text))
        grade = verdict.get("grade") if verdict.get("grade") in GRADE_SCORES else "incorrect"
        cited = cited_numbers(text, sources)
        row.update({
            "answer": text,
            "grade": grade,
            "grade_reason": verdict.get("reason", ""),
            "cited": cited,
            "cites_evidence": any(source_has_evidence(s, q) for s in sources if s.number in cited),
        })


def summarize(rows: Sequence[Dict], configs: Sequence[Config] = CONFIGS) -> List[Dict]:
    summary = []
    for config in configs:
        mine = [r for r in rows if r["config"] == config.name]
        if not mine:
            continue
        n = len(mine)
        item = {"config": config.name, "questions": n}
        for k in HIT_KS:
            item[f"hit@{k}"] = sum(1 for r in mine if r["hit_rank"] and r["hit_rank"] <= k) / n
        item["mrr"] = sum(1 / r["hit_rank"] for r in mine if r["hit_rank"]) / n
        item["avg_context_chars"] = sum(r["context_chars"] for r in mine) / n
        if all("grade" in r for r in mine):
            item["correct"] = sum(r["grade"] == "correct" for r in mine) / n
            item["answer_score"] = sum(GRADE_SCORES[r["grade"]] for r in mine) / n
            item["cites_evidence"] = sum(r["cites_evidence"] for r in mine) / n
        summary.append(item)
    return summary


def render_report(summary: Sequence[Dict], rows: Sequence[Dict], questions: Sequence[Dict],
                  meta: Dict) -> str:
    pct = lambda x: f"{x * 100:.0f}%"
    lines = [
        "# RAG evaluation",
        "",
        f"{meta['date']} · {len(questions)} questions · {meta['index_entries']} indexed entries · "
        f"top {meta['top_k']} sources · embeddings `{meta['embed_model']}` · rerank `{meta['rerank_model']}`",
        "",
        "## Retrieval",
        "",
        "| Configuration | " + " | ".join(f"Hit@{k}" for k in HIT_KS) + " | MRR | Avg context (chars) |",
        "|---|" + "---|" * (len(HIT_KS) + 2),
    ]
    for s in summary:
        lines.append(f"| {s['config']} | " + " | ".join(pct(s[f'hit@{k}']) for k in HIT_KS)
                     + f" | {s['mrr']:.2f} | {s['avg_context_chars']:,.0f} |")
    lines += [
        "",
        f"**Hit@k**: share of questions where one of the first k sources contains the evidence "
        f"quote (a page image counts if it is the evidence page). **MRR**: mean of 1/rank of "
        f"the first such source. Hierarchical mode sends whole sections, so compare hit rates "
        f"together with context size.",
    ]
    if summary and "answer_score" in summary[0]:
        lines += [
            "",
            "## Answers",
            "",
            "| Configuration | Correct | Score | Cites the evidence |",
            "|---|---|---|---|",
        ]
        for s in summary:
            lines.append(f"| {s['config']} | {pct(s['correct'])} | {s['answer_score']:.2f} | {pct(s['cites_evidence'])} |")
        lines += [
            "",
            "Graded by Gemini against the reference answers (correct = 1, partial = 0.5). "
            "**Cites the evidence**: a source the answer cites contains the evidence quote.",
        ]

    missed = [q for q in questions
              if not any(r["hit_rank"] for r in rows if r["question_id"] == q["id"])]
    lines += ["", f"## Never retrieved ({len(missed)})", ""]
    if missed:
        lines.append("Questions whose evidence no configuration found in its top sources:")
        lines.append("")
        for q in missed:
            lines.append(f"- **{q['id']}** {q['question']} — expected {q.get('source', '?')}, p. {q.get('page', '?')}")
    else:
        lines.append("Every question's evidence was retrieved by at least one configuration.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# API wiring (imports deferred so --help works without keys)
# --------------------------------------------------------------------------- #
def parse_json_reply(text: str) -> Dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def make_gemini(cache: JsonCache, calls_per_minute: int):
    """Returns (ask_json, answer) Gemini functions, rate limited and cached."""
    import google.generativeai as genai
    from config import GEMINI_API_KEY, GEMINI_MODEL
    from rate_limiter import RateLimiter
    from search import answer_with_citations

    genai.configure(api_key=GEMINI_API_KEY)
    limiter = RateLimiter(max_calls=calls_per_minute, period=60.0)

    def ask_json(prompt: str) -> Dict:
        def call():
            limiter.acquire()
            model = genai.GenerativeModel(
                GEMINI_MODEL,
                generation_config={"response_mime_type": "application/json", "temperature": 0},
            )
            return parse_json_reply(model.generate_content(prompt).text)
        return cache.get_or_compute(cache.key("json", GEMINI_MODEL, prompt), call)

    def answer(question: str, sources) -> str:
        def call():
            limiter.acquire()
            text = answer_with_citations(question, sources)
            if text.startswith("Gemini error:"):
                raise RuntimeError(text)  # don't cache failures
            return text
        key = cache.key("answer", GEMINI_MODEL, question,
                        [(s.number, s.doc_id, s.content_type, s.text) for s in sources])
        return cache.get_or_compute(key, call)

    return ask_json, answer


def make_cohere(cache: JsonCache):
    """Returns (embed_query, rerank) Cohere functions that wait for quota and are cached."""
    import embedding_rate_limit as erl

    def embed_query(query: str):
        vector = cache.get_or_compute(
            cache.key("query", erl.EMBED_MODEL, query),
            lambda: [float(x) for x in erl.embed_texts([query], input_type="search_query")[0]],
        )
        return np.array(vector, dtype="float32")

    def rerank(query: str, texts: List[str], top_n: int):
        order = cache.get_or_compute(
            cache.key("rerank", erl.RERANK_MODEL, query, texts, top_n),
            lambda: [[int(i), float(score)] for i, score in erl.rerank_texts(query, texts, top_n, wait=True)],
        )
        return [(i, score) for i, score in order]

    return embed_query, rerank, erl.EMBED_MODEL, erl.RERANK_MODEL


def main(argv: Optional[List[str]] = None) -> int:
    try:
        return _main(argv)
    finally:
        # Last attempt to save API results a locked file kept in memory
        for cache in JsonCache.opened:
            if cache.unsaved:
                cache.save()
        JsonCache.opened.clear()


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers over the indexed documents.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="draft questions from indexed passages with Gemini")
    gen.add_argument("--n", type=int, default=30, help="number of questions (default 30)")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--force", action="store_true", help=f"overwrite {QUESTIONS_PATH}")
    gen.add_argument("--gemini-rpm", type=int, default=10, help="Gemini calls per minute (default 10)")

    run = sub.add_parser("run", help="score each configuration and write eval/report.md")
    run.add_argument("--answers", action="store_true", help="also generate and grade answers (Gemini)")
    run.add_argument("--top-k", type=int, default=TOP_K)
    run.add_argument("--gemini-rpm", type=int, default=10, help="Gemini calls per minute (default 10)")

    args = parser.parse_args(argv)

    from enhanced_documents_utils import load_embeddings_and_info
    from rate_limiter import QuotaExceededError

    index, docs_info, _ = load_embeddings_and_info()
    if index is None or not docs_info:
        print("No index found in data/. Index some PDFs in the app first.")
        return 1

    gemini_cache = JsonCache("gemini")

    if args.command == "generate":
        if os.path.exists(QUESTIONS_PATH) and not args.force:
            print(f"{QUESTIONS_PATH} exists; pass --force to overwrite it.")
            return 1
        ask_json, _ = make_gemini(gemini_cache, args.gemini_rpm)
        questions = generate_questions(docs_info, args.n, ask_json, seed=args.seed)
        save_questions(questions)
        print(f"Wrote {len(questions)} questions to {QUESTIONS_PATH}. Review them before running.")
        return 0

    if not os.path.exists(QUESTIONS_PATH):
        print(f"No {QUESTIONS_PATH}. Run `python evaluate.py generate` or write it by hand.")
        return 1
    questions = load_questions()
    indexed_sources = {d.get("source") for d in docs_info}
    skipped = [q for q in questions if q.get("source") and q["source"] not in indexed_sources]
    for q in skipped:
        print(f"Skipping {q['id']}: {q['source']} is not indexed")
    questions = [q for q in questions if q not in skipped]
    if not questions:
        print("No questions about indexed documents.")
        return 1

    cohere_cache = JsonCache("cohere")
    embed_query, rerank, embed_model, rerank_model = make_cohere(cohere_cache)
    try:
        rows = run_retrieval(questions, index, docs_info, embed_query, rerank, top_k=args.top_k)
        if args.answers:
            ask_json, answer = make_gemini(gemini_cache, args.gemini_rpm)
            run_answers(rows, questions, answer, ask_json)
    except QuotaExceededError as e:
        print(f"Stopped: {e}\nResults so far are cached; re-run to continue.")
        return 2

    summary = summarize(rows)
    meta = {
        "date": date.today().isoformat(),
        "index_entries": len(docs_info),
        "top_k": args.top_k,
        "embed_model": embed_model,
        "rerank_model": rerank_model,
    }
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(render_report(summary, rows, questions, meta))
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary,
                   "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]},
                  f, indent=2, ensure_ascii=False)

    for s in summary:
        print(f"{s['config']:<32} hit@1 {s['hit@1']:.0%}  hit@5 {s['hit@5']:.0%}  MRR {s['mrr']:.2f}"
              + (f"  answer {s['answer_score']:.2f}" if "answer_score" in s else ""))
    print(f"API calls this run: Cohere {cohere_cache.misses} (cached {cohere_cache.hits}), "
          f"Gemini {gemini_cache.misses} (cached {gemini_cache.hits})")
    print(f"Report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
