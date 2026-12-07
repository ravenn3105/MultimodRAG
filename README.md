# Multimodal RAG over PDFs: hierarchical chunking, reranking, cited answers

Ask questions about your PDFs and get answers that cite their sources by file, page and section. Each PDF is indexed two ways: as text chunks that follow the document's own headings, and as page images. Charts, tables and scanned or slide-style pages can therefore be found even when they have no usable text. A Streamlit app handles indexing and search, and an evaluation harness measures retrieval and answer quality, including on a public benchmark.

**Results** (30 questions on the BERT paper): the evidence for 29 of 30 questions is found in the top 5 sources, adding Cohere Rerank raises Hit@1 from 87% to 97%, and 97% of answers are graded correct. On the harder [MMLongBench-Doc](#mmlongbench-doc) benchmark the evaluation found that answers failed when the evidence page's image was missing from the sources (3 of 20 correct, against 17 of 26 with it). Sending the images of the retrieved passages' pages raised that image coverage from 60% to 88–93% and cut wrongly declined questions from 35% to 17–24%. The remaining errors are mostly the answer model misreading figures.

## How it works

```mermaid
flowchart LR
    PDF[PDF] --> T[Text per page] --> C[Hierarchical chunker<br/>sections, subsections, passages]
    PDF --> I[Page images]
    C --> E[Cohere embed-v4.0<br/>batched]
    I --> E
    E --> F[(FAISS index<br/>+ metadata)]
    Q[Question] --> QE[Query embedding] --> F
    F --> R[Top 20 candidates] --> RR[Cohere Rerank] --> S[Top 5 passages<br/>+ images of their pages]
    S --> G[Gemini] --> A[Answer with citations 1, 2, ...]
```

- **Chunking follows the document's structure.** Headings (numbered, markdown or ALL CAPS) become sections and subsections. Numbered list items are not mistaken for headings, running headers, footers and page numbers are removed, and every chunk records its page range. Long sections are split into overlapping passages.
- **Multimodal retrieval.** Text chunks and page images share one embedding space (Cohere `embed-v4.0`), so a question can match a chart or a slide directly. Page images are sent to Gemini as images.
- **Rerank, then expand.** The top 20 vector matches are reranked with Cohere Rerank. In *Hierarchical* mode a matched passage is replaced by its whole section (when short enough), so the model sees the surrounding context.
- **Passages bring their pages.** Questions about figures, charts and layout need the page itself, and a passage often finds the right page when the page's image doesn't rank on its own. So besides page images that match the question directly, the model gets the images of the pages the top passages come from (up to 3, closest to the question first). The image vectors are read back from the index, so this costs no extra API calls. The [evaluation](#mmlongbench-doc) showed why: answers were correct far more often when the evidence page's image was among the sources.
- **Cited answers.** Gemini answers from numbered sources and cites them as [1], [2]. The app shows each source with its page image and whether it was cited. The model is told to say when the sources don't contain the answer instead of guessing.
- **Built for a rate-limited trial key.** Texts are embedded 96 per call, and page images are batched up to the request size limit. A thread-safe sliding-window rate limiter paces the calls. Unchanged files are skipped by content fingerprint, and when the monthly quota runs out, indexing stops cleanly without leaving a half-indexed file.

## Quick start

Requirements: Python 3.10+, [Poppler](https://poppler.freedesktop.org/) on `PATH` (for rendering pages), a Cohere API key and a Google Gemini API key.

```bash
git clone https://github.com/your-username/multimodal-rag.git
cd multimodal-rag
pip install -r requirements.txt
```

Create `config.py` in the project root (it is git-ignored):

```python
COHERE_API_KEY = "your-cohere-api-key"
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-3.5-flash-lite"   # any Gemini model that accepts images
COHERE_RERANK_MODEL = "rerank-v3.5"      # optional
```

Run the app:

```bash
streamlit run enhanced_app.py
```

## Using the app

1. **Index Documents**: upload PDFs and click *Process Documents*. Re-uploading a changed file replaces its old entries, and unchanged files are skipped.
2. **Search**: ask a question. You can choose:
   - the mode: **Hierarchical** (whole sections as context) or **Standard** (only the matching passages);
   - the documents to search in (all of them by default).

   The answer cites its sources, and each source can be expanded to show the passage and its page image.
3. **Hierarchical Analysis**: see how each document was split into levels and browse its sections.

The sidebar shows the Cohere calls left in the current minute and lets you clear the index.

## Project structure

```
enhanced_app.py              Streamlit UI
enhanced_documents_utils.py  Indexing: PDF -> chunks + page images -> embeddings -> FAISS on disk
hierarchical_chunker.py      Heading detection, header/footer removal, section tree, splitting
embedding_rate_limit.py      Cohere embed (batched) and rerank, quota and rate-limit handling
rate_limiter.py              Thread-safe sliding-window rate limiter
retrieval.py                 Vector search -> rerank -> section expansion -> numbered sources
search.py                    Cited answers with Gemini (text and page images)
evaluate.py                  Evaluation harness (retrieval and answer metrics)
mmlongbench.py               Downloads and indexes the MMLongBench-Doc benchmark subset
tests/                       Unit and end-to-end tests (fake APIs, no keys needed)
data/                        The app's index and page images (git-ignored)
```

## Evaluation

`evaluate.py` compares four configurations: vector search with and without Cohere Rerank, each in Standard and Hierarchical mode. A retrieved source counts as a **hit** if it contains the question's evidence: either a quote copied from the document, or one of the evidence pages for a passage or page image. Because hits are defined by the evidence rather than by chunk IDs, results stay comparable when the chunking changes.

Reported metrics:
- **Retrieval**: Hit@1/3/5, MRR and context size. For questions with evidence pages, also how often an evidence page's image is among the sources, since questions about figures and layout need the page itself.
- **Answers**, with `--answers`, graded by Gemini against a reference answer:
  - correctness;
  - whether the answer cites the evidence;
  - for unanswerable questions, whether the system says the documents don't contain the answer;
  - accuracy with and without the evidence page's image among the sources.

Every API result is cached, so re-running costs nothing, and a run stopped by the Cohere quota resumes where it left off. `--page-images 0` turns off the page images added for text sources, and `--name` writes a run to its own `report-<name>.md`, so variants can be compared side by side.

### On your own documents

```bash
python evaluate.py generate --n 30   # draft questions from your indexed passages (Gemini)
python evaluate.py run               # retrieval metrics -> eval/report.md
python evaluate.py run --answers     # also generate and grade answers
```

Questions are drafted into `eval/questions.jsonl`, each with a reference answer and an evidence quote. Review them and add your own.

### Public benchmark: MMLongBench-Doc

[MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc) (NeurIPS 2024 Datasets & Benchmarks) is a set of 1,091 questions about 135 long PDFs: research reports, papers, brochures, guidebooks, slide decks and financial reports. Its questions need text, tables, charts, figures and page layout, a third span several pages, and about a fifth cannot be answered from the document. That makes it much harder than generated questions.

`mmlongbench.py` takes a reproducible subset: the dataset revision is pinned, and documents are chosen by a seeded draw that alternates between document types. It indexes the subset into its own folder, so the app's index is untouched.

```bash
python mmlongbench.py prepare --docs 15 --max-pages 60   # download PDFs and questions (free)
python mmlongbench.py index --dry-run                    # how many Cohere calls indexing needs
python mmlongbench.py index                              # embed into benchmarks/mmlongbench/data
python evaluate.py run --dir benchmarks/mmlongbench --scope document --answers
```

With the defaults the subset has 15 documents (385 pages) and 118 questions:

| Question type | Text | Layout | Table | Chart | Figure | Multi-page | Unanswerable |
|---|---|---|---|---|---|---|---|
| Questions | 34 | 20 | 12 | 13 | 42 | 35 | 27 |

These counts overlap: a question can need more than one kind of evidence. The 60-page cap leaves out the benchmark's financial reports (10-Ks run to 70+ pages): raise `--max-pages` to include them, at the cost of more indexing time and disk. Indexing takes about 31 Cohere calls. A full run with `--answers` takes about 236 more, plus Gemini calls for answers and grades. Use `--configs rerank-standard` to evaluate a single configuration.

Each question is asked about one document, as in the benchmark (`--scope document`). The report breaks results down by question type. Grading here uses Gemini as a judge, while the official leaderboard uses GPT-4o answer extraction with rule-based matching, so scores are indicative and not directly comparable. Documents and questions are downloaded, not stored in this repository.

### Results

#### MMLongBench-Doc

62 questions about 7 of the subset's documents (two academic papers, three administration and industry files including a scanned one, a chip datasheet and a product brochure; 473 indexed text chunks and page images). 46 questions are answerable and 16 are not. Each question is asked about its own document, with the top 5 sources.

**First run: text passages only.** Retrieval looked good, but answers didn't:

| Configuration | Hit@1 | Hit@5 | MRR | Evidence page image | Answers correct | Declines unanswerable | Declines answerable |
|---|---|---|---|---|---|---|---|
| Vector search, standard | 60% | 88% | 0.72 | 60% | 43% | 94% | 35% |
| Vector search, hierarchical | 65% | 93% | 0.78 | 60% | 41% | 94% | 33% |
| Vector + rerank, standard | 58% | 91% | 0.73 | 60% | 41% | 88% | 35% |
| Vector + rerank, hierarchical | 58% | 93% | 0.74 | 60% | 37% | 94% | 35% |

The evidence page was in the top 5 for about 90% of questions, but only about 40% of answers were correct. Splitting the answers showed why. Questions about figures, charts and layout (for example "how many signatures are on pages 15 and 16?") need the page itself, and a passage from that page isn't enough. Answers were correct for 17 of 26 questions when the evidence page's image was among the sources, and for 3 of 20 when it wasn't, usually because the model said the sources don't contain the answer. Page images competed with text passages for the 5 slots, so on text-heavy documents they were often left out.

**The fix: passages bring the images of their pages** (see [How it works](#how-it-works)). Same questions, same index, same retrieved passages:

| Configuration | Evidence page image | Answers correct | Declines answerable | Declines unanswerable |
|---|---|---|---|---|
| Vector search, standard | 60% → **93%** | 43% → 39% | 35% → 24% | 94% → 94% |
| Vector search, hierarchical | 60% → **93%** | 41% → 46% | 33% → **17%** | 94% → 94% |
| Vector + rerank, standard | 60% → 88% | 41% → **48%** | 35% → 24% | 88% → 81% |
| Vector + rerank, hierarchical | 60% → 88% | 37% → 41% | 35% → 24% | 94% → 81% |

- **The fix gets the pages to the model.** The evidence page's image now reaches it for 88–93% of questions instead of 60%. It costs no extra API calls, because the image vectors are already in the index.
- **The model stops saying "not in the sources" so often:** wrongly declining answerable questions falls from about 35% to 17–24%.
- **Accuracy improves only a little.** Correct answers average 44% across the configurations, up from 41%. Across all four configurations, 29 answers that used to be "not in the sources" became attempts, but only 10 of them were right. The model now sees the page but miscounts or misreads it: it sums the wrong handwritten numbers, reads a voltage off the wrong part of a waveform, or counts 4 faces instead of 10. On these questions the limit is now the answer model's visual reasoning, not retrieval.
- **More images mean slightly more guessing.** In the two rerank configurations, 1 and 2 unanswerable questions that used to be declined are now answered from a diagram or table that only looks relevant.
- **Reranking doesn't help retrieval here.** The reranker reads only text, so it can't judge scanned pages, slides or figures, and Hit@1 stays at 58–65%. On the BERT paper reranking raised Hit@1 from 87% to 97%.
- **The sample is small.** One question is about 2 percentage points, and every answer was generated again for the second run, so differences of a few points between configurations are within noise. The clear effects are the jump in evidence-page images and the drop in declined answerable questions.

The other 8 documents of the subset weren't indexed for these runs. `report-text-pages.md` is the first run (reproduced from cache with `--page-images 0 --name text-pages`), and `report.md` is the second. Scores are graded by Gemini and aren't comparable with the official leaderboard (see above).

#### BERT paper

30 questions about the BERT paper (`bert.pdf`, 16 pages, 143 indexed text chunks and page images), top 5 sources, `embed-v4.0` embeddings, `rerank-v3.5` reranking, answers graded by Gemini.

| Configuration | Hit@1 | Hit@5 | MRR | Avg context (chars) | Answers correct |
|---|---|---|---|---|---|
| Vector search, standard | 87% | 97% | 0.91 | 5,502 | 97% |
| Vector search, hierarchical | 87% | 97% | 0.92 | 10,445 | 97% |
| **Vector + rerank, standard** | **97%** | **97%** | **0.97** | 7,609 | 97% |
| Vector + rerank, hierarchical | 97% | 97% | 0.97 | 10,994 | 97% |

- **Reranking puts the right passage first more often.** Hit@1 goes from 87% to 97% and MRR from 0.91 to 0.97, for one extra Cohere call per question.
- **Hierarchical mode roughly doubles the text sent to the model**, with no gain on these single-fact questions.
- **Answers are equally good in every configuration.** The evidence is in the top 5 for 29 of 30 questions, and the model reads all five sources, so the configurations differ mainly in cost.
- **The one miss is an ambiguous question** ("How many epochs was the model fine-tuned for?"): the paper uses 2 or 3 epochs depending on the task.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use the real numpy, FAISS and Pillow libraries with fake Cohere and Gemini clients and fake PDFs, so no API keys or Poppler are needed. They cover the chunker, index/metadata alignment, re-indexing, batching, quota handling, retrieval, citations, the evaluation metrics, an end-to-end evaluation run and the Streamlit app itself (run headless with Streamlit's `AppTest`). GitHub Actions runs them on Python 3.10 and 3.12.

## Customization

- **Chunk sizes and overlap**: `chunk_sizes` (maximum characters per level) and `overlap_ratios` in `HierarchicalChunker.__init__`.
- **Heading detection**: `_match_heading` in `hierarchical_chunker.py`. Running headers, footers and page numbers are removed in `_clean_lines`.
- **Retrieval**: `candidates`, `top_k`, `max_images` and `page_images` in `retrieval.retrieve`, `PAGE_IMAGES` for the number of page images added for the text sources, and `MAX_SECTION_CHARS` for section expansion.
- **Rate limits**: `max_calls` and `period` of the limiters in `rate_limiter.py` and `embedding_rate_limit.py`.
- **Index location**: set `RAG_DATA_DIR` to keep the index somewhere other than `data/`.

## Troubleshooting

- **"Cohere API quota used up"**: Cohere trial keys allow 1,000 calls per month. Already-indexed files are kept, and files that were not indexed can be uploaded again after the reset.
- **"Unable to get page count. Is poppler installed and in PATH?"**: install Poppler (see `requirements.txt`) and restart the terminal.
- **"Saved index has N vectors but docs_info has M entries"**: the index was written by an old version. Use *Clear All Data* in the sidebar and re-index.
