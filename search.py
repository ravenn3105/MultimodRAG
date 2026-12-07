# search.py
# Answer generation with Gemini: numbered sources (text and page images) in, cited answer out.

from PIL import Image
from config import GEMINI_API_KEY, GEMINI_MODEL
import google.generativeai as genai

genai.configure(api_key=GEMINI_API_KEY)
gemini_client = genai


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