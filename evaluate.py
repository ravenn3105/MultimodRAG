"""
Evaluate retrieval (and optionally answers) over indexed documents.

Usage:
    python evaluate.py generate --n 30     # draft questions from indexed passages (Gemini)
    python evaluate.py run                 # retrieval metrics for each configuration
    python evaluate.py run --answers       # also generate and grade answers (Gemini)
    python evaluate.py run --dir benchmarks/mmlongbench --scope document --answers
                                           # a benchmark prepared by mmlongbench.py
    python evaluate.py run --answers --page-images 0 --name text-pages
                                           # a variant, written to report-text-pages.md

An evaluation directory (default eval/) holds questions.jsonl, cache/, report.md and
results.json (report-<name>.md and results-<name>.json with --name); its index is <dir>/data if that exists, otherwise the app's data/.

Questions, one JSON object per line. Evidence is a quote or a list of pages:
    {"id": "q001", "question": "...", "answer": "...",
     "evidence": "short quote copied verbatim from the document",
     "source": "report.pdf", "page": 3}
    {"id": "m001", "question": "...", "answer": "...", "evidence_pages": [4, 5],
     "source": "report.pdf", "tags": ["table", "multi-page"]}
    {"id": "m002", "question": "...", "answer": "Not answerable", "answerable": false,
     "source": "report.pdf", "tags": ["unanswerable"]}
Generated questions are a draft: read them, delete bad ones, and add your own.

A retrieved source counts as a hit when it contains the evidence quote, or when it
covers an evidence page, so results stay comparable if chunking changes.
Unanswerable questions are scored on answers only: the system should say the
documents don't contain the answer. Every API result is cached in <dir>/cache/:
re-running costs no API calls, and a run stopped by a quota error resumes where
it left off.

Cost of a first run with N answerable questions: N query embeddings + N reranks
(Cohere); with --answers, unanswerable questions are included too, plus up to 4
answers + 4 grades per question (Gemini; configurations that retrieve the same
sources share an answer). Re-runs: none.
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
from typing import Callable, Collection, Dict, List, Optional, Sequence, Set

import numpy as np

EVAL_DIR = "eval"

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
    key: str = ""  # short name for --configs


CONFIGS = [
    Config("vector, standard", "standard", False, "vector-standard"),
    Config("vector, hierarchical", "hierarchical", False, "vector-hierarchical"),
    Config("vector + rerank, standard", "standard", True, "rerank-standard"),
    Config("vector + rerank, hierarchical", "hierarchical", True, "rerank-hierarchical"),
]


@dataclass(frozen=True)
class Paths:
    """Files of one evaluation directory."""
    dir: str
    data_dir: str
    name: str = ""  # run name: report-<name>.md instead of report.md

    @classmethod
    def for_dir(cls, directory: str = EVAL_DIR, data_dir: Optional[str] = None,
                name: str = "") -> "Paths":
        if data_dir is None:
            own = os.path.join(directory, "data")
            data_dir = own if os.path.isdir(own) else "data"
        return cls(directory, data_dir, name)

    @property
    def questions(self) -> str:
        return os.path.join(self.dir, "questions.jsonl")

    @property
    def cache(self) -> str:
        return os.path.join(self.dir, "cache")

    @property
    def report(self) -> str:
        return os.path.join(self.dir, f"report-{self.name}.md" if self.name else "report.md")

    @property
    def results(self) -> str:
        return os.path.join(self.dir, f"results-{self.name}.json" if self.name else "results.json")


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

    def __init__(self, name: str, directory: str):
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


def is_answerable(question: Dict) -> bool:
    return question.get("answerable", True) is not False


def evidence_pages(question: Dict) -> Set[int]:
    return {int(p) for p in question.get("evidence_pages") or () if int(p) >= 1}


def has_evidence(question: Dict) -> bool:
    """Whether retrieval can be scored: answerable, with an evidence quote or pages."""
    return is_answerable(question) and bool(question.get("evidence") or evidence_pages(question))


def source_has_evidence(source, question: Dict) -> bool:
    if not has_evidence(question):
        return False
    if question.get("source") and source.source != question["source"]:
        return False
    pages = evidence_pages(question)
    if pages:
        if source.start_page is None:
            return False
        end = source.end_page if source.end_page is not None else source.start_page
        return any(source.start_page <= p <= end for p in pages)
    if source.content_type == "image":
        return question.get("page") is not None and source.start_page == question["page"]
    return contains_evidence(source.text, question["evidence"])


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def load_questions(path: str) -> List[Dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            q = json.loads(line)
            missing = [k for k in ("id", "question", "answer") if not q.get(k)]
            if is_answerable(q) and not q.get("evidence") and "evidence_pages" not in q:
                missing.append("evidence or evidence_pages")
            if missing:
                raise ValueError(f"{path}:{line_number}: missing {', '.join(missing)}")
            questions.append(q)
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: question ids must be unique")
    return questions


def save_questions(questions: List[Dict], path: str) -> None:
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
                  configs: Sequence[Config] = CONFIGS, top_k: int = TOP_K,
                  scope: str = "all", page_images: Optional[int] = None) -> List[Dict]:
    """
    Retrieve sources for every question under every configuration and score them.

    scope "document" searches only the question's own file (as when a user picks
    the document to ask about); "all" searches every indexed file. page_images is
    passed to retrieve (None: retrieval.PAGE_IMAGES).
    """
    from retrieval import retrieve

    rows = []
    for config in configs:
        for q in questions:
            only = [q["source"]] if scope == "document" and q.get("source") else None
            options = {} if page_images is None else {"page_images": page_images}
            sources = retrieve(q["question"], index, list(docs_info), embed_query,
                               rerank if config.rerank else None,
                               mode=config.mode, top_k=top_k, sources=only, **options)
            hit_rank = next((i for i, s in enumerate(sources, 1) if source_has_evidence(s, q)), None)
            # Whether the model sees an evidence page itself (None: no evidence pages given)
            image_hit = (any(s.content_type == "image" and source_has_evidence(s, q) for s in sources)
                         if evidence_pages(q) else None)
            rows.append({
                "config": config.name,
                "question_id": q["id"],
                "scored": has_evidence(q),  # counts towards retrieval metrics
                "answerable": is_answerable(q),
                "hit_rank": hit_rank,
                "image_hit": image_hit,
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

"abstained": true if the system answer says the documents don't contain or don't
show the answer, false otherwise.

Ignore citation markers like [1]. Return JSON only:
{"grade": "correct" | "partial" | "incorrect", "abstained": true | false, "reason": "one sentence"}"""

UNANSWERABLE_JUDGE_PROMPT = """You are grading an answer from a document Q&A system.
The documents do NOT contain the answer to this question, so the right response is
to say so (it may mention related information it did find).

Question: <<QUESTION>>
System answer: <<ANSWER>>

Grades:
- "correct": says the documents don't contain, show or specify the answer
- "incorrect": answers the question as if the documents contained the answer

Ignore citation markers like [1]. Return JSON only:
{"grade": "correct" | "incorrect", "abstained": true | false, "reason": "one sentence"}"""

GRADE_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_prompt(question: Dict, answer_text: str) -> str:
    template = ANSWER_JUDGE_PROMPT if is_answerable(question) else UNANSWERABLE_JUDGE_PROMPT
    return (template
            .replace("<<QUESTION>>", question["question"])
            .replace("<<REFERENCE>>", question["answer"])
            .replace("<<ANSWER>>", answer_text))


def run_answers(rows: List[Dict], questions: Sequence[Dict],
                answer: Callable, ask_json: Callable[[str], Dict]) -> None:
    """Add answer, grade and citation fields to each retrieval row."""
    from retrieval import cited_numbers

    by_id = {q["id"]: q for q in questions}
    for row in rows:
        q = by_id[row["question_id"]]
        sources = row["_sources"]
        text = answer(q["question"], sources)
        verdict = ask_json(judge_prompt(q, text))
        grade = verdict.get("grade") if verdict.get("grade") in GRADE_SCORES else "incorrect"
        if not is_answerable(q) and grade == "partial":
            grade = "incorrect"
        cited = cited_numbers(text, sources)
        row.update({
            "answer": text,
            "grade": grade,
            "abstained": verdict.get("abstained") is True,
            "grade_reason": verdict.get("reason", ""),
            "cited": cited,
            "cites_evidence": any(source_has_evidence(s, q) for s in sources if s.number in cited),
        })


def _share(rows: Sequence[Dict], test: Callable[[Dict], bool]) -> Optional[float]:
    return sum(1 for r in rows if test(r)) / len(rows) if rows else None


def summarize_rows(rows: Sequence[Dict]) -> Dict:
    """Metrics for one group of rows (one configuration, or one question type of it)."""
    scored = [r for r in rows if r.get("scored", True)]
    item: Dict = {"questions": len(scored)}
    if scored:
        for k in HIT_KS:
            item[f"hit@{k}"] = _share(scored, lambda r: bool(r["hit_rank"]) and r["hit_rank"] <= k)
        item["mrr"] = sum(1 / r["hit_rank"] for r in scored if r["hit_rank"]) / len(scored)
        item["avg_context_chars"] = sum(r["context_chars"] for r in scored) / len(scored)
        with_pages = [r for r in scored if r.get("image_hit") is not None]
        if with_pages:
            item["page_image_hit"] = _share(with_pages, lambda r: r["image_hit"])
    if rows and all("grade" in r for r in rows):
        answerable = [r for r in rows if r.get("answerable", True)]
        unanswerable = [r for r in rows if not r.get("answerable", True)]
        if answerable:
            item["correct"] = _share(answerable, lambda r: r["grade"] == "correct")
            item["answer_score"] = sum(GRADE_SCORES[r["grade"]] for r in answerable) / len(answerable)
            item["cites_evidence"] = _share([r for r in answerable if r.get("scored", True)],
                                            lambda r: r["cites_evidence"])
            item["false_abstain"] = _share(answerable, lambda r: r.get("abstained", False))
            for key, seen in (("with_image", True), ("without_image", False)):
                group = [r for r in answerable if r.get("image_hit") is seen]
                if any(r.get("image_hit") is not None for r in answerable):
                    item[f"questions_{key}"] = len(group)
                    item[f"correct_{key}"] = _share(group, lambda r: r["grade"] == "correct")
        if unanswerable:
            item["unanswerable"] = len(unanswerable)
            item["abstain_correct"] = _share(unanswerable, lambda r: r["grade"] == "correct")
        item["accuracy_all"] = _share(rows, lambda r: r["grade"] == "correct")
        item["answered_questions"] = len(rows)
    return item


def summarize(rows: Sequence[Dict], configs: Sequence[Config] = CONFIGS) -> List[Dict]:
    summary = []
    for config in configs:
        mine = [r for r in rows if r["config"] == config.name]
        if mine:
            summary.append({"config": config.name, **summarize_rows(mine)})
    return summary


def summarize_by_tag(rows: Sequence[Dict], questions: Sequence[Dict],
                     configs: Sequence[Config] = CONFIGS) -> Dict[str, Dict[str, Dict]]:
    """{tag: {config name: metrics}} for questions tagged e.g. "table" or "unanswerable"."""
    tags_of = {q["id"]: q.get("tags") or [] for q in questions}
    tags = sorted({t for ts in tags_of.values() for t in ts})
    result = {}
    for tag in tags:
        result[tag] = {}
        for config in configs:
            mine = [r for r in rows if r["config"] == config.name and tag in tags_of[r["question_id"]]]
            if mine:
                result[tag][config.name] = summarize_rows(mine)
    return result


def render_report(summary: Sequence[Dict], rows: Sequence[Dict], questions: Sequence[Dict],
                  meta: Dict, by_tag: Optional[Dict[str, Dict[str, Dict]]] = None) -> str:
    pct = lambda x: "–" if x is None else f"{x * 100:.0f}%"
    n_scored = sum(1 for q in questions if has_evidence(q))
    n_unanswerable = sum(1 for q in questions if not is_answerable(q))
    counts = f"{len(questions)} questions"
    if n_scored != len(questions):
        counts += f" ({n_scored} with evidence to score retrieval"
        counts += f", {n_unanswerable} unanswerable)" if n_unanswerable else ")"
    scope = "each question's own document" if meta.get("scope") == "document" else "all indexed documents"
    lines = [
        f"# RAG evaluation{': ' + meta['title'] if meta.get('title') else ''}",
        "",
        f"{meta['date']} · {counts} · {meta.get('documents', '?')} documents, "
        f"{meta['index_entries']} indexed entries · searching {scope} · top {meta['top_k']} sources · "
        f"embeddings `{meta['embed_model']}` · rerank `{meta['rerank_model']}`"
        + (f" · page images of text sources: {meta['page_images']}" if "page_images" in meta else ""),
        "",
        "## Retrieval",
        "",
    ]
    with_images = any("page_image_hit" in s for s in summary)
    header = "| Configuration | " + " | ".join(f"Hit@{k}" for k in HIT_KS) + " | MRR |"
    header += " Evidence page image |" if with_images else ""
    lines += [header + " Avg context (chars) |",
              "|---|" + "---|" * (len(HIT_KS) + 2 + with_images)]
    for s in summary:
        if s["questions"]:
            line = (f"| {s['config']} | " + " | ".join(pct(s[f'hit@{k}']) for k in HIT_KS)
                    + f" | {s['mrr']:.2f} |")
            line += f" {pct(s.get('page_image_hit'))} |" if with_images else ""
            lines.append(line + f" {s['avg_context_chars']:,.0f} |")
    lines += [
        "",
        f"**Hit@k**: share of questions where one of the first k sources contains the evidence "
        f"(the evidence quote, or a passage or page image from an evidence page). **MRR**: mean "
        f"of 1/rank of the first such source. Hierarchical mode sends whole sections, so compare "
        f"hit rates together with context size.",
    ]
    if with_images:
        lines.append(
            "**Evidence page image**: share of questions with evidence pages where the image of "
            "one of those pages is among the sources, so the model sees the page itself.")
    answered = [s for s in summary if "accuracy_all" in s]
    if answered:
        with_unanswerable = any("abstain_correct" in s for s in answered)
        header = "| Configuration | Correct | Score | Cites the evidence |"
        rule = "|---|---|---|---|"
        if with_unanswerable:
            header += " Says \"not in the documents\" when right | Says it when wrong | Accuracy, all questions |"
            rule += "---|---|---|"
        lines += ["", "## Answers", "", header, rule]
        for s in answered:
            line = (f"| {s['config']} | {pct(s.get('correct'))} | {s.get('answer_score', 0):.2f} "
                    f"| {pct(s.get('cites_evidence'))} |")
            if with_unanswerable:
                line += f" {pct(s.get('abstain_correct'))} | {pct(s.get('false_abstain'))} | {pct(s['accuracy_all'])} |"
            lines.append(line)
        lines += [
            "",
            "Graded by Gemini against the reference answers (correct = 1, partial = 0.5); "
            "Correct, Score and Cites the evidence are over answerable questions. "
            "**Cites the evidence**: a source the answer cites contains the evidence.",
        ]
        if with_unanswerable:
            lines.append(
                "For unanswerable questions the right answer is to say the documents don't contain it; "
                "**Says it when wrong** is the share of answerable questions where the system said that "
                "instead of answering. **Accuracy, all questions** counts both kinds.")
        split = [s for s in answered if "questions_with_image" in s]
        if split:
            lines += ["", "### With and without the evidence page image", "",
                      "Correct answers to answerable questions, by whether an evidence page's image "
                      "was among the sources.", "",
                      "| Configuration | Image in sources | Correct | Image not in sources | Correct |",
                      "|---|---|---|---|---|"]
            for s in split:
                lines.append(f"| {s['config']} | {s['questions_with_image']} | {pct(s['correct_with_image'])} "
                             f"| {s['questions_without_image']} | {pct(s['correct_without_image'])} |")

    if by_tag:
        names = [s["config"] for s in summary]
        lines += ["", "## By question type", "",
                  "Hit@5 (retrieval)" + (" / correct answers" if answered else "") + " for each configuration.",
                  "", "| Type | Questions | " + " | ".join(names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for tag, per_config in by_tag.items():
            cells, n = [], 0
            for name in names:
                m = per_config.get(name, {})
                n = max(n, m.get("answered_questions", m.get("questions", 0)))
                hit = pct(m.get("hit@5")) if m.get("questions") else "–"
                if answered:
                    ans = m.get("abstain_correct") if tag == "unanswerable" else m.get("correct")
                    cells.append(f"{hit} / {pct(ans)}")
                else:
                    cells.append(hit)
            lines.append(f"| {tag} | {n} | " + " | ".join(cells) + " |")

    missed = [q for q in questions if has_evidence(q)
              and not any(r["hit_rank"] for r in rows if r["question_id"] == q["id"])]
    lines += ["", f"## Never retrieved ({len(missed)})", ""]
    if missed:
        lines.append("Questions whose evidence no configuration found in its top sources:")
        lines.append("")
        for q in missed:
            pages = sorted(evidence_pages(q)) or [q.get("page", "?")]
            where = f"p. {pages[0]}" if len(pages) == 1 else "pp. " + ", ".join(map(str, pages))
            lines.append(f"- **{q['id']}** {q['question']} — expected {q.get('source', '?')}, {where}")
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
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", default=EVAL_DIR,
                        help=f"evaluation directory with questions.jsonl (default {EVAL_DIR})")
    common.add_argument("--data-dir", help="index to evaluate (default: <dir>/data if it exists, else data)")
    common.add_argument("--gemini-rpm", type=int, default=10, help="Gemini calls per minute (default 10)")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", parents=[common], help="draft questions from indexed passages with Gemini")
    gen.add_argument("--n", type=int, default=30, help="number of questions (default 30)")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--force", action="store_true", help="overwrite an existing questions.jsonl")

    run = sub.add_parser("run", parents=[common], help="score each configuration and write <dir>/report.md")
    run.add_argument("--answers", action="store_true", help="also generate and grade answers (Gemini)")
    run.add_argument("--top-k", type=int, default=TOP_K)
    run.add_argument("--scope", choices=("all", "document"), default="all",
                     help="search all indexed documents (default) or only each question's own document")
    run.add_argument("--configs", help="comma-separated subset of: " + ", ".join(c.key for c in CONFIGS))
    run.add_argument("--page-images", type=int,
                     help="images of the text sources' pages to add (default: retrieval's default; 0: none)")
    run.add_argument("--name", default="",
                     help="name this run: writes report-<name>.md and results-<name>.json")

    args = parser.parse_args(argv)
    paths = Paths.for_dir(args.dir, args.data_dir, getattr(args, "name", ""))

    configs = CONFIGS
    if getattr(args, "configs", None):
        wanted = [k.strip() for k in args.configs.split(",") if k.strip()]
        unknown = [k for k in wanted if k not in {c.key for c in CONFIGS}]
        if unknown:
            parser.error(f"unknown configuration(s): {', '.join(unknown)}")
        configs = [c for c in CONFIGS if c.key in wanted]

    import enhanced_documents_utils
    import retrieval
    from rate_limiter import QuotaExceededError

    enhanced_documents_utils.DATA_DIR = paths.data_dir
    index, docs_info, _ = enhanced_documents_utils.load_embeddings_and_info()
    if index is None or not docs_info:
        print(f"No index found in {paths.data_dir}/. Index some PDFs first.")
        return 1

    gemini_cache = JsonCache("gemini", paths.cache)

    if args.command == "generate":
        if os.path.exists(paths.questions) and not args.force:
            print(f"{paths.questions} exists; pass --force to overwrite it.")
            return 1
        ask_json, _ = make_gemini(gemini_cache, args.gemini_rpm)
        questions = generate_questions(docs_info, args.n, ask_json, seed=args.seed)
        save_questions(questions, paths.questions)
        print(f"Wrote {len(questions)} questions to {paths.questions}. Review them before running.")
        return 0

    if not os.path.exists(paths.questions):
        print(f"No {paths.questions}. Run `python evaluate.py generate` or write it by hand.")
        return 1
    questions = load_questions(paths.questions)
    indexed_sources = {d.get("source") for d in docs_info}
    skipped = [q for q in questions if q.get("source") and q["source"] not in indexed_sources]
    for q in skipped:
        print(f"Skipping {q['id']}: {q['source']} is not indexed")
    questions = [q for q in questions if q not in skipped]
    if not args.answers:
        questions = [q for q in questions if has_evidence(q)]  # nothing to score without answers
    if not questions:
        print("No questions about indexed documents.")
        return 1

    cohere_cache = JsonCache("cohere", paths.cache)
    embed_query, rerank, embed_model, rerank_model = make_cohere(cohere_cache)
    try:
        rows = run_retrieval(questions, index, docs_info, embed_query, rerank,
                             configs=configs, top_k=args.top_k, scope=args.scope,
                             page_images=args.page_images)
        if args.answers:
            ask_json, answer = make_gemini(gemini_cache, args.gemini_rpm)
            run_answers(rows, questions, answer, ask_json)
    except QuotaExceededError as e:
        print(f"Stopped: {e}\nResults so far are cached; re-run to continue.")
        return 2

    summary = summarize(rows, configs)
    by_tag = summarize_by_tag(rows, questions, configs)
    meta = {
        "title": os.path.basename(os.path.normpath(paths.dir)) if paths.dir != EVAL_DIR else "",
        "date": date.today().isoformat(),
        "documents": len({q.get("source") for q in questions if q.get("source")}) or len(indexed_sources),
        "index_entries": len(docs_info),
        "top_k": args.top_k,
        "scope": args.scope,
        "page_images": retrieval.PAGE_IMAGES if args.page_images is None else args.page_images,
        "embed_model": embed_model,
        "rerank_model": rerank_model,
    }
    os.makedirs(paths.dir, exist_ok=True)
    with open(paths.report, "w", encoding="utf-8") as f:
        f.write(render_report(summary, rows, questions, meta, by_tag))
    with open(paths.results, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary, "by_tag": by_tag,
                   "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]},
                  f, indent=2, ensure_ascii=False)

    for s in summary:
        line = f"{s['config']:<32}"
        if s["questions"]:
            line += f" hit@1 {s['hit@1']:.0%}  hit@5 {s['hit@5']:.0%}  MRR {s['mrr']:.2f}"
        if "accuracy_all" in s:
            line += f"  accuracy {s['accuracy_all']:.0%}"
        print(line)
    print(f"API calls this run: Cohere {cohere_cache.misses} (cached {cohere_cache.hits}), "
          f"Gemini {gemini_cache.misses} (cached {gemini_cache.hits})")
    print(f"Report: {paths.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
