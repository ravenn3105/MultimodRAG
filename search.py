import numpy as np
from PIL import Image
from config import GEMINI_API_KEY, GEMINI_MODEL
import google.generativeai as genai

# Initialize Gemini
genai.configure(api_key=GEMINI_API_KEY)
gemini_client = genai

# search.py

def search_documents(query, index, docs_info, query_embed_fn, top_k=3):
    query_vector = query_embed_fn(query)
    if query_vector is None or index is None:
        return []

    D, I = index.search(np.array([query_vector.astype("float32")]), top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if 0 <= idx < len(docs_info):  # FAISS pads missing results with -1
            doc_info = docs_info[idx]
            results.append({
                "doc_id": doc_info["doc_id"],
                # Use .get() with a default for missing keys
                "source": doc_info.get("source", "Unknown Source"),
                "content_type": doc_info.get("content_type", "text"),
                "page": doc_info.get("page", None),
                "start_page": doc_info.get("start_page"),
                "similarity": 1 / (1 + score),
                "content": doc_info.get("content", ""),
                "preview": doc_info.get("preview", ""),
            })
    return results

def answer_with_gemini(question, content):
    try:
        model = gemini_client.GenerativeModel(GEMINI_MODEL)

        if isinstance(content, Image.Image):
            prompt = [f"""Answer the question based on the following image.
Don't use markdown.
Please provide enough context for your answer.

Question: {question}""", content]
            response = model.generate_content(contents=prompt)
        else:
            prompt = f"""Answer the question based on the following information.
Don't use markdown.
Please provide enough context for your answer.

Information: {content}

Question: {question}"""
            response = model.generate_content(prompt)

        answer = response.text
        print("LLM Answer:", answer)
        return answer.strip() if answer else "Gemini returned no answer."
    except Exception as e:
        print("Gemini error:", str(e))
        return f"Gemini error: {e}"


CITED_ANSWER_INSTRUCTIONS = """Answer the question using only the numbered sources below. \
Sources are text excerpts or images of document pages.

Rules:
- After each claim, cite the sources that support it by number in square brackets, e.g. [2] or [1][3].
- Use only information from the sources. If they do not contain the answer, say so plainly instead of guessing.
- If sources disagree, say so and cite each.
- Be concise. Plain text or simple bullet points; no headings."""


def build_cited_prompt(question, sources):
    """Gemini content parts: instructions, each numbered source (text or page image), then the question."""
    parts = [CITED_ANSWER_INSTRUCTIONS]
    for source in sources:
        if source.content_type == "image":
            try:
                image = Image.open(source.image_path)
            except Exception as e:
                print(f"Skipping source [{source.number}], image unavailable: {e}")
                continue
            parts.append(f"\n[{source.number}] {source.label()}:")
            parts.append(image)
        else:
            parts.append(f"\n[{source.number}] {source.label()}:\n{source.text}")
    parts.append(f"\nQuestion: {question}")
    return parts


def answer_with_citations(question, sources):
    """Answer from several sources (text and page images), citing them as [n]."""
    if not sources:
        return "I couldn't find anything relevant to this question in the indexed documents."
    try:
        model = gemini_client.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(build_cited_prompt(question, sources))
        answer = response.text
        return answer.strip() if answer else "Gemini returned no answer."
    except Exception as e:
        print("Gemini error:", str(e))
        return f"Gemini error: {e}"