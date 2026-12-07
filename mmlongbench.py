"""
Prepare and index a subset of MMLongBench-Doc, a public benchmark for question
answering over long, multimodal PDFs (Ma et al., NeurIPS 2024 Datasets & Benchmarks:
https://huggingface.co/datasets/yubo2333/MMLongBench-Doc).

Its questions need text, tables, charts, figures and page layout, some need
several pages, and about a fifth are unanswerable from the document. That makes
it a much harder test than questions generated from the text we indexed.

Usage:
    python mmlongbench.py prepare --docs 15 --max-pages 60   # download PDFs + questions (free)
    python mmlongbench.py index --dry-run                    # count the Cohere calls indexing needs
    python mmlongbench.py index                              # embed into benchmarks/mmlongbench/data
    python evaluate.py run --dir benchmarks/mmlongbench --scope document --answers

The benchmark asks each question about one given document, so evaluate with
--scope document (search only that document). Documents and questions are
downloaded, not stored in this repository.
"""

import argparse
import ast
import json
import math
import os
import random
import sys
import urllib.parse
import urllib.request
from typing import Dict, List, Sequence

DATASET = "yubo2333/MMLongBench-Doc"
REVISION = "2ff6aa9237fc777b6627dc57a486e9225ac5fb86"  # pinned so the subset is reproducible
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
QUESTIONS_FILE = "data/train-00000-of-00001.parquet"
DEFAULT_DIR = os.path.join("benchmarks", "mmlongbench")
MAX_DOWNLOAD_BYTES = 40 * 1024 * 1024  # skip very large PDFs

# MMLongBench evidence_sources -> our question tags
SOURCE_TAGS = {
    "Pure-text (Plain-text)": "text",
    "Generalized-text (Layout)": "layout",
    "Table": "table",
    "Chart": "chart",
    "Figure": "figure",
}
NOT_ANSWERABLE = "Not answerable"


class LocalPDF:
    """A PDF on disk with the interface of a Streamlit upload (name, getvalue)."""

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)

    def getvalue(self) -> bytes:
        with open(self.path, "rb") as f:
            return f.read()


def download(url: str, path: str) -> None:
    """Download to path (atomically: a partial download never looks complete)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "rag-benchmark-script"})
    tmp = path + ".part"
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, path)


def page_count(path: str) -> int:
    import PyPDF2
    with open(path, "rb") as f:
        return len(PyPDF2.PdfReader(f).pages)


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #
def convert_question(row: Dict, number: int) -> Dict:
    """One MMLongBench row -> an evaluate.py question."""
    answerable = row["answer"].strip() != NOT_ANSWERABLE
    pages = sorted({int(p) for p in ast.literal_eval(row["evidence_pages"] or "[]") if int(p) >= 1})
    kinds = ast.literal_eval(row["evidence_sources"] or "[]")
    q = {
        "id": f"m{number:03d}",
        "question": row["question"].strip(),
        "answer": row["answer"].strip(),
        "source": row["doc_id"],
        "doc_type": row["doc_type"],
        "answer_format": row["answer_format"],
    }
    if answerable:
        q["evidence_pages"] = pages
        tags = [SOURCE_TAGS[k] for k in kinds if k in SOURCE_TAGS]
        if len(pages) > 1:
            tags.append("multi-page")
    else:
        q["answerable"] = False
        tags = ["unanswerable"]
    q["tags"] = sorted(set(tags))
    return q


def candidate_order(rows: Sequence[Dict], seed: int) -> List[str]:
    """Documents in a seeded order that alternates between document types."""
    rng = random.Random(seed)
    by_type: Dict[str, List[str]] = {}
    for row in rows:
        docs = by_type.setdefault(row["doc_type"], [])
        if row["doc_id"] not in docs:
            docs.append(row["doc_id"])
    queues = []
    for doc_type in sorted(by_type):
        docs = sorted(by_type[doc_type])
        rng.shuffle(docs)
        queues.append(docs)
    order = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop())
    return order


def select_documents(rows: Sequence[Dict], n_docs: int, max_pages: int, seed: int,
                     documents_dir: str, sizes: Dict[str, int]) -> List[Dict]:
    """Download candidates in order, keeping the first n_docs with at most max_pages pages."""
    chosen = []
    for doc_id in candidate_order(rows, seed):
        if len(chosen) == n_docs:
            break
        if sizes.get(doc_id, 0) > MAX_DOWNLOAD_BYTES:
            print(f"  skip {doc_id}: {sizes[doc_id] / 2**20:.0f} MB")
            continue
        path = os.path.join(documents_dir, doc_id)
        if not os.path.exists(path):
            print(f"  downloading {doc_id}")
            download(f"{BASE_URL}/documents/{urllib.parse.quote(doc_id)}", path)
        try:
            pages = page_count(path)
        except Exception as e:
            print(f"  skip {doc_id}: unreadable PDF ({e})")
            continue
        if pages > max_pages:
            print(f"  skip {doc_id}: {pages} pages")
            os.remove(path)
            continue
        doc_type = next(r["doc_type"] for r in rows if r["doc_id"] == doc_id)
        chosen.append({"doc_id": doc_id, "doc_type": doc_type, "pages": pages})
        print(f"  + {doc_id} ({doc_type}, {pages} pages)")
    return chosen


def document_sizes() -> Dict[str, int]:
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/documents"
    request = urllib.request.Request(url, headers={"User-Agent": "rag-benchmark-script"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            listing = json.load(response)
        return {os.path.basename(item["path"]): item.get("size", 0) for item in listing}
    except Exception as e:
        print(f"Could not list document sizes ({e}); downloading without a size check.")
        return {}


def prepare(args) -> int:
    import pandas as pd
    from evaluate import save_questions

    source_dir = os.path.join(args.dir, "source")
    parquet = os.path.join(source_dir, os.path.basename(QUESTIONS_FILE))
    if not os.path.exists(parquet):
        print(f"Downloading questions ({DATASET} @ {REVISION[:7]})")
        download(f"{BASE_URL}/{QUESTIONS_FILE}", parquet)
    rows = pd.read_parquet(parquet).to_dict("records")
    print(f"{len(rows)} questions about {len({r['doc_id'] for r in rows})} documents in the full benchmark")

    print(f"Choosing {args.docs} documents of at most {args.max_pages} pages (seed {args.seed}):")
    chosen = select_documents(rows, args.docs, args.max_pages, args.seed,
                              os.path.join(args.dir, "documents"), document_sizes())
    chosen_ids = [d["doc_id"] for d in chosen]
    questions = []
    for doc_id in chosen_ids:
        for row in rows:
            if row["doc_id"] == doc_id:
                questions.append(convert_question(row, len(questions) + 1))

    save_questions(questions, os.path.join(args.dir, "questions.jsonl"))
    with open(os.path.join(args.dir, "documents.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": DATASET, "revision": REVISION, "seed": args.seed,
                   "max_pages": args.max_pages, "documents": chosen}, f, indent=2)

    answerable = [q for q in questions if q.get("answerable", True)]
    tags: Dict[str, int] = {}
    for q in questions:
        for t in q["tags"]:
            tags[t] = tags.get(t, 0) + 1
    print(f"\n{len(chosen)} documents, {sum(d['pages'] for d in chosen)} pages, {len(questions)} questions "
          f"({len(questions) - len(answerable)} unanswerable)")
    print("Question types:", ", ".join(f"{t} {n}" for t, n in sorted(tags.items())))
    print(f"Next: python mmlongbench.py index --dry-run --dir {args.dir}")
    return 0


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #
def load_selection(directory: str) -> List[LocalPDF]:
    path = os.path.join(directory, "documents.json")
    if not os.path.exists(path):
        raise SystemExit(f"No {path}. Run `python mmlongbench.py prepare` first.")
    with open(path, encoding="utf-8") as f:
        documents = json.load(f)["documents"]
    return [LocalPDF(os.path.join(directory, "documents", d["doc_id"])) for d in documents]


def index(args) -> int:
    import enhanced_documents_utils as edu
    import embedding_rate_limit as erl

    edu.DATA_DIR = os.path.join(args.dir, "data")
    pdfs = load_selection(args.dir)

    if args.dry_run:
        total = 0
        for pdf in pdfs:
            chunks, _ = edu.extract_text_hierarchically(pdf)
            chunks = [c for c in chunks if c.content.strip()]
            images = edu.pdf_to_images(pdf)
            text_calls = math.ceil(len(chunks) / erl.MAX_TEXTS_PER_CALL)
            image_calls = len(list(erl._image_batches([erl.base64_from_image(i) for i in images])))
            total += text_calls + image_calls
            print(f"  {pdf.name}: {len(chunks)} chunks, {len(images)} pages -> "
                  f"{text_calls} + {image_calls} embed calls")
        with open(os.path.join(args.dir, "questions.jsonl"), encoding="utf-8") as f:
            questions = [json.loads(line) for line in f if line.strip()]
        scored = sum(1 for q in questions if q.get("answerable", True) and q.get("evidence_pages"))
        print(f"\nIndexing: about {total} Cohere calls (trial keys allow 1,000 per month).")
        print(f"Evaluation: about {2 * len(questions)} more with --answers "
              f"({2 * scored} without): one query embedding and one rerank per question.")
        return 0

    _, docs_info, _ = edu.load_embeddings_and_info()
    for position, pdf in enumerate(pdfs, 1):
        print(f"[{position}/{len(pdfs)}] {pdf.name}")
        result = edu.process_documents_hierarchically(
            [pdf], erl.embed_texts, erl.embed_images, existing_docs_info=docs_info)
        for name, reason in result.skipped:
            print(f"  skipped: {reason}")
        for name, error in result.failed:
            print(f"  failed: {error}")
        if result.embeddings:
            # Save after every document, so a quota stop keeps what was paid for
            edu.save_hierarchical_embeddings_and_info(result.embeddings, result.chunks, result.docs_info)
            _, docs_info, _ = edu.load_embeddings_and_info()
            print(f"  indexed {len(result.docs_info)} entries")
        if result.stopped:
            print(f"Stopped: {result.stopped}\nRe-run later: indexed documents are skipped.")
            return 2
    print(f"Index ready in {edu.DATA_DIR}: {len(docs_info)} entries.")
    print(f"Next: python evaluate.py run --dir {args.dir} --scope document --answers")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and index an MMLongBench-Doc subset.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="download a subset of documents and write questions.jsonl")
    p.add_argument("--docs", type=int, default=15, help="number of documents (default 15)")
    p.add_argument("--max-pages", type=int, default=60, help="skip longer documents (default 60)")
    p.add_argument("--seed", type=int, default=0)
    i = sub.add_parser("index", help="embed the chosen documents into <dir>/data")
    i.add_argument("--dry-run", action="store_true", help="only count the API calls it would make")
    for s in (p, i):
        s.add_argument("--dir", default=DEFAULT_DIR, help=f"benchmark directory (default {DEFAULT_DIR})")
    args = parser.parse_args(argv)
    return prepare(args) if args.command == "prepare" else index(args)


if __name__ == "__main__":
    sys.exit(main())
