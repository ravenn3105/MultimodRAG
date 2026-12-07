"""
Shared test fixtures. No API keys, network or Poppler needed:

- config.py (API keys, not in the repo) is replaced by a stub module.
- Cohere and Gemini clients are replaced by fakes that embed with a bag of words
  and answer from the prompt.
- PDFs are fakes: a JSON list of page texts, read by a fake PyPDF2 reader and
  rendered by a fake pdf2image as small real PIL images.

numpy, FAISS and Pillow are the real libraries.
"""

import hashlib
import json
import os
import re
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

config = types.ModuleType("config")
config.COHERE_API_KEY = config.GEMINI_API_KEY = "test-key"
config.GEMINI_MODEL = "test-gemini"
sys.modules["config"] = config

from PIL import Image  # noqa: E402

import embedding_rate_limit as erl  # noqa: E402
import enhanced_documents_utils as edu  # noqa: E402
import hierarchical_chunker  # noqa: E402
import search  # noqa: E402


# --------------------------------------------------------------------------- #
# Fake PDFs
# --------------------------------------------------------------------------- #
class FakePDF:
    """An "uploaded PDF" (name + getvalue) whose pages are given as text."""

    def __init__(self, name, pages, content_key=None):
        self.name = name
        # The page images are tagged with content_key (default: the name), so two
        # uploads with the same content_key are byte-identical files
        self._bytes = json.dumps({"name": content_key or name, "pages": pages}).encode()

    def getvalue(self):
        return self._bytes


class _FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _FakeReader:
    def __init__(self, stream):
        self.pages = [_FakePage(t) for t in json.loads(stream.read())["pages"]]


def page_tag(name, page_index):
    return f"{name}-img{page_index}"


def _fake_convert_from_path(path, dpi=200, **kwargs):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    images = []
    for i in range(len(doc["pages"])):
        image = Image.new("RGB", (24, 32), "white")
        image.info["tag"] = page_tag(doc["name"], i)
        images.append(image)
    return images


# --------------------------------------------------------------------------- #
# Fake embeddings: bag of words, so similar texts are close
# --------------------------------------------------------------------------- #
DIM = 256


def bow(text):
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % DIM] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


def image_text(tag):
    """What a fake page image "looks like" to the fake embedder."""
    return f"page image {tag}"


class QuotaHit(Exception):
    status_code = 429

    def __str__(self):
        return ("headers: {...}, status_code: 429, body: {'message': \"You are using a Trial key, "
                "which is limited to 1000 API calls / month.\"}")


class MinuteHit(Exception):
    status_code = 429

    def __str__(self):
        return "headers: {...}, status_code: 429, body: {'message': 'too many requests'}"


class FakeCohere:
    """Stands in for cohere.ClientV2: embed (texts or images) and rerank."""

    def __init__(self):
        self.calls = []            # (kind, batch size, payload chars)
        self.quota_after = None    # monthly quota error once this many calls succeeded
        self.minute_failures = 0   # next N calls fail with a per-minute 429
        self.rerank_fails = False

    def _check(self):
        if self.quota_after is not None and sum(c[0] != "error" for c in self.calls) >= self.quota_after:
            self.calls.append(("error", 0, 0))
            raise QuotaHit()
        if self.minute_failures:
            self.minute_failures -= 1
            self.calls.append(("error", 0, 0))
            raise MinuteHit()

    def embed(self, model, embedding_types, input_type, texts=None, inputs=None):
        assert model == erl.EMBED_MODEL and embedding_types == ["float"]
        self._check()
        if texts is not None:
            self.calls.append(("texts", len(texts), sum(map(len, texts))))
            vectors = [bow(t) for t in texts]
        else:
            payloads = [item["content"][0]["image"] for item in inputs]
            self.calls.append(("images", len(payloads), sum(map(len, payloads))))
            vectors = [bow(image_text(p.split(",", 1)[1])) for p in payloads]
        return types.SimpleNamespace(embeddings=types.SimpleNamespace(float=[v.tolist() for v in vectors]))

    def rerank(self, model, query, documents, top_n):
        self._check()
        self.calls.append(("rerank", len(documents), top_n))
        if self.rerank_fails:
            raise RuntimeError("rerank failed")
        words = set(re.findall(r"[a-z]+", query.lower()))
        scores = [len(words & set(re.findall(r"[a-z]+", d.lower()))) / 50 for d in documents]
        order = sorted(range(len(documents)), key=lambda i: -scores[i])[:top_n]
        R = types.SimpleNamespace
        return R(results=[R(index=i, relevance_score=scores[i]) for i in order])


# --------------------------------------------------------------------------- #
# Fake Gemini
# --------------------------------------------------------------------------- #
class FakeGemini:
    """Stands in for genai.GenerativeModel; behaviour depends on the prompt."""

    calls = 0
    last_parts = None

    def __init__(self, name, generation_config=None):
        self.name = name

    def generate_content(self, prompt):
        FakeGemini.calls += 1
        if isinstance(prompt, list):  # cited answer from numbered sources
            FakeGemini.last_parts = prompt
            return types.SimpleNamespace(text=self._cited_answer(prompt))
        if "writing test questions" in prompt:
            passage = prompt.split("):\n", 1)[1]
            sentence = re.split(r"(?<=\.)\s", passage.split("\n", 1)[1].strip())[0]
            topic = " ".join(re.findall(r"[a-z]+", sentence.lower())[1:5])
            return self._json({"question": f"What was said about {topic}?",
                               "answer": sentence, "evidence": sentence})
        if "do NOT contain the answer" in prompt:
            answer = prompt.split("System answer: ", 1)[1].split("\n", 1)[0]
            abstained = "not contain" in answer
            return self._json({"grade": "correct" if abstained else "incorrect",
                               "abstained": abstained, "reason": "test"}, fenced=True)
        if "grading an answer" in prompt:
            ref = prompt.split("Reference answer: ", 1)[1].split("\n", 1)[0]
            ans = prompt.split("System answer: ", 1)[1].split("\n", 1)[0]
            ref_words = set(ref.lower().split())
            overlap = len(ref_words & set(ans.lower().split())) / len(ref_words)
            grade = "correct" if overlap > 0.6 else "partial" if overlap > 0.3 else "incorrect"
            return self._json({"grade": grade, "abstained": "not contain" in ans, "reason": "test"}, fenced=True)
        raise AssertionError(f"unexpected prompt: {prompt[:80]}")

    @staticmethod
    def _cited_answer(parts):
        question = parts[-1].split("Question:", 1)[1].strip()
        if "unicorn" in question.lower():
            return "The sources do not contain this information."
        first = next((p for p in parts if isinstance(p, str) and p.lstrip().startswith("[1]")), None)
        if first is None:
            return "The sources do not contain this information."
        body = first.split(":\n", 1)[1] if ":\n" in first else "a page image"
        return " ".join(body.split()[:25]) + " [1]"

    @staticmethod
    def _json(value, fenced=False):
        text = json.dumps(value)
        return types.SimpleNamespace(text=f"```json\n{text}\n```" if fenced else text)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    """Every test runs in an empty directory with fresh rate limiters."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(edu, "DATA_DIR", "data")
    erl.cohere_rate_limiter.calls.clear()
    erl.cohere_rerank_limiter.calls.clear()
    return tmp_path


@pytest.fixture(autouse=True)
def fake_pdfs(monkeypatch):
    monkeypatch.setattr(hierarchical_chunker.PyPDF2, "PdfReader", _FakeReader)
    monkeypatch.setattr(edu.pdf2image, "convert_from_path", _fake_convert_from_path)


@pytest.fixture
def cohere(monkeypatch):
    client = FakeCohere()
    monkeypatch.setattr(erl, "co_client", client)
    monkeypatch.setattr(erl, "RATE_LIMIT_RETRY_SECONDS", 0)
    # Fake pages are tiny real images; send their tag so the fake embedder can "see" them
    monkeypatch.setattr(erl, "base64_from_image", lambda img: "data:image/png;base64," + img.info["tag"])
    return client


@pytest.fixture
def gemini(monkeypatch):
    import google.generativeai as genai
    monkeypatch.setattr(genai, "configure", lambda **kwargs: None)
    monkeypatch.setattr(genai, "GenerativeModel", FakeGemini)
    monkeypatch.setattr(search, "gemini_client", types.SimpleNamespace(GenerativeModel=FakeGemini))
    FakeGemini.calls = 0
    FakeGemini.last_parts = None
    return FakeGemini


def index_pdfs(pdfs, existing=()):
    """Index fake PDFs with the app's pipeline and the fake Cohere; returns the saved index."""
    result = edu.process_documents_hierarchically(pdfs, erl.embed_texts, erl.embed_images, existing)
    if result.embeddings:
        edu.save_hierarchical_embeddings_and_info(result.embeddings, result.chunks, result.docs_info)
    return result


def para(topic, n):
    return " ".join(f"The {topic} figure {i} was discussed at the {topic} review meeting number {i}."
                    for i in range(n))
