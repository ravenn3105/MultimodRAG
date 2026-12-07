"""Retrieval (vector search, rerank, sections, images, document filter), prompts and citations."""

import os

import pytest

import embedding_rate_limit as erl
import enhanced_documents_utils as edu
import retrieval
import search
from conftest import FakePDF, FakeGemini, bow, index_pdfs
from retrieval import Source, cited_numbers, retrieve


def para(tag, words, n):
    return " ".join(f"The {tag} {words} item {i} was reviewed by the committee." for i in range(n))


ACME = [
    "1. INTRODUCTION\n" + para("introduction", "company history", 5),
    "2. FINANCIAL RESULTS\n2.1 Revenue\n" + para("revenue", "sales growth subscription", 40),
    "2.2 Operating Costs\n" + para("cost", "expenses headcount", 6)
    + "\n3. OUTLOOK\n" + para("outlook", "guidance forecast", 4),
]
HANDBOOK = [
    "1. ONBOARDING\n" + para("onboarding", "laptop badge", 6),
    "2. LEAVE POLICY\n" + para("leave", "vacation holiday sales", 6),
]


@pytest.fixture
def indexed(cohere):
    index_pdfs([FakePDF("acme.pdf", ACME), FakePDF("handbook.pdf", HANDBOOK)])
    index, docs_info, _ = edu.load_embeddings_and_info()
    return index, docs_info, {d["doc_id"]: d for d in docs_info}


def embed_query(q):
    return bow(q)


def rerank(q, texts, n):
    return erl.rerank_texts(q, texts, n)


def check_sources(sources, by_id, top_k=5):
    texts = [s for s in sources if s.content_type == "text"]
    assert [s.number for s in sources] == list(range(1, len(sources) + 1))
    assert len(texts) <= top_k
    ids = [s.doc_id for s in sources]
    assert len(ids) == len(set(ids)), "duplicate source"
    for s in texts:
        assert by_id[s.doc_id].get("level") != 0, "whole-document chunk used as a source"
        assert s.text and s.start_page is not None
        doc = by_id[s.doc_id]
        if doc.get("metadata", {}).get("type") == "chunk":
            assert doc["parent_id"] not in ids, "a piece sent together with its own section"
    assert texts == sources[:len(texts)], "text sources come before images"


def test_standard_mode_finds_matching_passages(indexed):
    index, docs_info, by_id = indexed
    sources = retrieve("revenue sales growth", index, docs_info, embed_query, mode="standard")
    check_sources(sources, by_id)
    assert sources[0].section == "2.1 Revenue" and "revenue" in sources[0].text
    assert all(s.rerank_score is None for s in sources)


def test_hierarchical_mode_reads_whole_short_sections_once(indexed):
    index, docs_info, by_id = indexed
    sources = retrieve("revenue sales growth", index, docs_info, embed_query, mode="hierarchical")
    check_sources(sources, by_id)
    labels = [s.label() for s in sources]
    assert sum('"2.1 Revenue"' in label for label in labels) == 1, labels
    section = next(d for d in docs_info if d.get("metadata", {}).get("title") == "2.1 Revenue")
    chosen = next(s for s in sources if s.section == "2.1 Revenue")
    if len(section["content"]) <= retrieval.MAX_SECTION_CHARS:
        assert chosen.doc_id == section["doc_id"]
    else:
        assert by_id[chosen.doc_id]["metadata"]["type"] == "chunk"


def test_rerank_reorders_candidates(indexed, cohere):
    index, docs_info, by_id = indexed
    sources = retrieve("forecast guidance", index, docs_info, embed_query, rerank, mode="standard")
    check_sources(sources, by_id)
    assert sources[0].section == "3. OUTLOOK" and sources[0].rerank_score > 0
    kind, n_docs, top_n = cohere.calls[-1]
    assert kind == "rerank" and n_docs == top_n <= 20


def test_rerank_unavailable_falls_back_to_vector_order(indexed, cohere):
    index, docs_info, _ = indexed
    for _ in range(erl.cohere_rerank_limiter.max_calls):
        erl.cohere_rerank_limiter.try_acquire()
    sources = retrieve("forecast guidance", index, docs_info, embed_query, rerank, mode="standard")
    assert sources and all(s.rerank_score is None for s in sources)


def test_page_images_only_when_relevant(indexed):
    # Images ranked by vector search alone (page_images=0: none added for the text sources' pages)
    index, docs_info, _ = indexed
    sources = retrieve("page image acme", index, docs_info, embed_query, mode="standard",
                       max_images=2, page_images=0)
    images = [s for s in sources if s.content_type == "image"]
    assert 1 <= len(images) <= 2 and all(os.path.exists(s.image_path) for s in images)
    assert "page image" in images[0].label()

    sources = retrieve("revenue sales growth subscription", index, docs_info, embed_query,
                       mode="standard", top_k=2, page_images=0)
    assert not [s for s in sources if s.content_type == "image"]


@pytest.mark.parametrize("mode", retrieval.MODES)
def test_text_sources_bring_their_page_images(indexed, mode):
    index, docs_info, by_id = indexed
    query = "operating costs expenses headcount"
    plain = retrieve(query, index, docs_info, embed_query, mode=mode, top_k=2, max_images=0, page_images=0)
    assert all(s.content_type == "text" for s in plain)

    sources = retrieve(query, index, docs_info, embed_query, mode=mode, top_k=2, max_images=0, page_images=2)
    check_sources(sources, by_id, top_k=2)
    texts = [s for s in sources if s.content_type == "text"]
    images = [s for s in sources if s.content_type == "image"]
    assert [s.doc_id for s in texts] == [s.doc_id for s in plain], "text sources are unchanged"
    assert 1 <= len(images) <= 2
    text_pages = {(s.source, p) for s in texts for p in range(s.start_page, (s.end_page or s.start_page) + 1)}
    assert all((s.source, s.start_page) in text_pages for s in images)
    assert all(os.path.exists(s.image_path) and s.distance < float("inf") for s in images)
    assert [s.distance for s in images] == sorted(s.distance for s in images)


def test_page_images_are_ranked_by_closeness_and_not_repeated(indexed):
    index, docs_info, by_id = indexed
    spanning = {"source": "acme.pdf", "start_page": 1, "metadata": {"end_page": 3}}
    query = bow("page image acme pdf img1")  # the fake image of page 2 ("acme.pdf-img1")
    found = retrieval._page_images_of([spanning], query, index, docs_info)
    assert [doc["page"] for doc, _ in found][:1] == [2] and len(found) == 3
    assert {doc["source"] for doc, _ in found} == {"acme.pdf"}

    # An image already found by vector search isn't added a second time
    sources = retrieve("page image acme img0 introduction company history", index, docs_info,
                       embed_query, mode="standard", max_images=2, page_images=3)
    check_sources(sources, by_id)
    assert sum(s.content_type == "image" for s in sources) <= 5


def test_search_can_be_limited_to_some_documents(indexed):
    index, docs_info, _ = indexed
    everywhere = retrieve("sales", index, docs_info, embed_query, mode="standard")
    assert {s.source for s in everywhere} == {"acme.pdf", "handbook.pdf"}
    only = retrieve("sales", index, docs_info, embed_query, mode="standard", sources=["handbook.pdf"])
    assert only and {s.source for s in only} == {"handbook.pdf"}
    assert retrieve("sales", index, docs_info, embed_query, sources=["missing.pdf"]) == []


def test_edge_cases(indexed):
    index, docs_info, _ = indexed
    assert retrieve("x", None, docs_info, embed_query) == []
    assert retrieve("x", index, docs_info, lambda q: None) == []
    with pytest.raises(ValueError):
        retrieve("x", index, docs_info, embed_query, mode="Hierarchical")


def make_source(number, content_type="text", path=None):
    return Source(number, f"id{number}", "a.pdf", content_type, "" if path else f"text {number}",
                  path, 1, 2, "", 0.0, None)


def test_cited_numbers():
    sources = [make_source(n) for n in (1, 2, 3)]
    assert cited_numbers("A [1]. B [2, 3]. C [1-2]. D [9]. E [3][1]", sources) == [1, 2, 3]
    assert cited_numbers("no citations", sources) == []
    assert cited_numbers("range [2–3]", sources) == [2, 3]


def test_prompt_numbers_every_source_and_sends_page_images(indexed, gemini):
    index, docs_info, _ = indexed
    sources = retrieve("page image acme", index, docs_info, embed_query, mode="standard")
    answer = search.answer_with_citations("How did revenue do?", sources)
    parts = FakeGemini.last_parts
    for s in sources:
        assert any(isinstance(p, str) and p.lstrip().startswith(f"[{s.number}]") for p in parts)
    n_images = sum(not isinstance(p, str) for p in parts)
    assert n_images == sum(s.content_type == "image" for s in sources)
    assert parts[-1].strip() == "Question: How did revenue do?"
    assert cited_numbers(answer, sources) == [1]


def test_missing_page_image_is_skipped_and_no_sources_means_no_call(gemini):
    parts = search.build_cited_prompt("q", [make_source(9, "image", "missing.png")])
    assert len(parts) == 2
    assert search.answer_with_citations("q", []).startswith("I couldn't find")
    assert gemini.calls == 0
