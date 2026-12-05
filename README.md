# Multimodal RAG with Hierarchical Chunking & Rate Limiting

Enhanced Streamlit application for Retrieval-Augmented Generation (RAG) that indexes text and images, preserves document structure through hierarchical chunking, and enforces client-side rate limiting for Cohere embeddings.

**Results** (30 questions on the BERT paper): the evidence for 29 of 30 questions is found in the top 5 sources, adding Cohere Rerank raises Hit@1 from 87% to 97%, and 97% of answers are graded correct. [Details](#results)

## Features

- **Multimodal Retrieval**: Index text and image content from PDFs.
- **Hierarchical Chunking**: Split documents into nested levels (sections, paragraphs, sentences) for improved context preservation.
- **Vector Search**: FAISS-based nearest-neighbor search for embeddings.
- **LLM Integration**: Generate answers using Google Gemini.
- **Rate Limiting**: Token-bucket implementation (90 calls/minute) to avoid 429 errors on Cohere Trial key.
- **Interactive UI**: Streamlit interface with three tabs:
  1. **Index Documents** – Upload and process PDFs with optional hierarchical chunking.
  2. **Search** – Perform hierarchical or standard search with real-time API quota display.
  3. **Hierarchical Analysis** – Visualize chunk distribution and explore document structure.
- **App Health Indicator**: “✅ App is running!” banner on startup, plus quota metrics.

## Quick Start

### Prerequisites

- Python 3.9 or higher  
- Cohere Trial API key  
- Google Gemini API key  

### Installation

1. Clone this repository:
git clone https://github.com/your-username/multimodal-rag.git
cd multimodal-rag


2. Install dependencies:
pip install -r requirements.txt


3. Create a `config.py` in the project root:
COHERE_API_KEY = "your-cohere-api-key"
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-pro"
COHERE_RERANK_MODEL = "rerank-v3.5"  # optional; any Cohere rerank model


## Project Structure

multimodal-rag/
├── enhanced_app.py # Main Streamlit application
├── embeddings.py # Rate-limited Cohere embeddings
├── rate_limiter.py # Token-bucket rate limiter
├── hierarchical_chunker.py # Hierarchical chunking implementation
├── enhanced_document_utils.py # PDF parsing & chunk management
├── search.py # FAISS-based retrieval logic
├── config.py # API key configuration
├── requirements.txt # Python dependencies
└── data/ # Persisted FAISS index & metadata


## Usage

1. Run the app:
streamlit run enhanced_app.py

2. **Index Documents**  
- Navigate to the **Index Documents** tab.  
- Upload one or more PDF files.  
- Toggle **Use Hierarchical Chunking** for structure-aware processing.  
- Watch the progress bar and API quota warnings.

3. **Search**  
- Go to the **Search** tab.  
- Enter a natural-language query.  
- Choose **Hierarchical** or **Standard** mode.  
- View the AI-generated answer and, for hierarchical mode, context hierarchy.

4. **Analyze Structure**  
- Open the **Hierarchical Analysis** tab.  
- Inspect chunk level distribution charts.  
- Explore document sections and subsections interactively.

5. **Monitor Quota**  
- Check remaining Cohere API calls in the header or sidebar.  
- The app will auto-throttle when nearing the limit.

## Evaluation

`evaluate.py` measures how well retrieval and answers work on the documents you have indexed, comparing vector search with and without Cohere Rerank, in Standard and Hierarchical mode.

```
python evaluate.py generate --n 30   # draft questions from indexed passages (Gemini)
python evaluate.py run               # retrieval metrics -> eval/report.md
python evaluate.py run --answers     # also generate and grade answers (Gemini)
```

- Questions are stored in `eval/questions.jsonl` with a reference answer and an evidence quote copied from the document. Generated questions are a draft: review them and add your own.
- A retrieved source is a hit if it contains the evidence quote, so results stay comparable when chunking changes. The report gives Hit@1/3/5, MRR, context size and, with `--answers`, answer correctness and whether the answer cites the evidence.
- API results are cached in `eval/cache/`: a first run with N questions costs about N query embeddings and N reranks; re-runs cost nothing, and a run stopped by the Cohere quota resumes where it left off.

### Results

30 questions about the BERT paper (`bert.pdf`, 16 pages, 143 indexed text chunks and page images), top 5 sources, `embed-v4.0` embeddings, `rerank-v3.5` reranking, answers graded by Gemini. 

| Configuration | Hit@1 | Hit@5 | MRR | Avg context (chars) | Answers correct |
|---|---|---|---|---|---|
| Vector search, standard | 87% | 97% | 0.91 | 5,502 | 97% |
| Vector search, hierarchical | 87% | 97% | 0.92 | 10,445 | 97% |
| **Vector + rerank, standard** | **97%** | **97%** | **0.97** | 7,609 | 97% |
| Vector + rerank, hierarchical | 97% | 97% | 0.97 | 10,994 | 97% |

- **Reranking puts the right passage first more often**: Hit@1 goes from 87% to 97% and MRR from 0.91 to 0.97, for one extra Cohere call per question.
- **Hierarchical mode roughly doubles the text sent to the model** with no gain on these single-fact questions.
- **Answers are equally good in every configuration**: the evidence is in the top 5 for 29 of 30 questions and the model reads all five, so the configurations differ mainly in cost.
- **The one miss is an ambiguous question** ("How many epochs was the model fine-tuned for?"): the paper uses 2 or 3 epochs depending on the task.

## Customization

- **Chunk Sizes & Overlap**  
Edit `chunk_sizes` (maximum characters per chunk at each level) and `overlap_ratios` in `HierarchicalChunker.__init__` (`hierarchical_chunker.py`).
- **Header Detection**  
Headings are markdown (`## Title`), numbered (`2.1 Title`, accepted only when the numbering continues) or short ALL CAPS lines. Adjust `_match_heading` in `hierarchical_chunker.py` to suit your PDF formats. Running headers/footers and page numbers are removed in `_clean_lines`.
- **Rate Limit Settings**  
Tweak `max_calls` and `period` in `rate_limiter.py` for different quotas.
- **LLM Model**  
Change `GEMINI_MODEL` in `config.py` to use alternative Gemini variants.

## Troubleshooting

- **429 Rate Limit Errors**  
Confirm the rate limiter is active and reduce document processing concurrency.
- **KeyError: 'source'**  
Ensure `search.py` uses `doc_info.get("source", "Unknown Source")`.
- **Answer Bolded**  
Verify you use `st.write(answer)` or `st.markdown(f"{answer}")`, not `**{answer}**`.
