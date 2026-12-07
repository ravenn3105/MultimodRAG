"""Indexing: FAISS rows stay aligned with metadata, re-indexing, skipping, quota stops."""

import os
import pickle

import numpy as np
import pytest

import embedding_rate_limit as erl
import enhanced_documents_utils as edu
from conftest import FakePDF, bow, image_text, index_pdfs, page_tag


def body(tag, lines=60):
    return "\n".join(f"Line {i} of {tag} text about revenue and growth." for i in range(lines))


def stored_vector_key(doc):
    """The text the fake embedder saw for a docs_info entry."""
    if doc["content_type"] == "image":
        return image_text(page_tag(doc["source"], doc["page"] - 1))
    return doc["content"]


def check_consistent(index, docs_info, relationships):
    assert index.ntotal == len(docs_info)
    ids = [d["doc_id"] for d in docs_info]
    assert len(ids) == len(set(ids)), "duplicate doc_ids"
    vectors = index.reconstruct_n(0, index.ntotal)
    for row, doc in enumerate(docs_info):  # row i holds the embedding of docs_info[i]
        assert np.allclose(vectors[row], bow(stored_vector_key(doc)), atol=1e-6), f"row {row} misaligned"
    text_ids = {d["doc_id"] for d in docs_info if d["content_type"] == "hierarchical_text"}
    assert text_ids <= set(relationships)
    assert {r["metadata"].get("source") for r in relationships.values()} == {d["source"] for d in docs_info}


def sources(docs_info):
    counts = {}
    for d in docs_info:
        counts[d["source"]] = counts.get(d["source"], 0) + 1
    return counts


def test_rows_align_with_metadata_and_images_are_findable(cohere):
    index_pdfs([FakePDF("a.pdf", [f"1. INTRODUCTION\n{body('alpha')}", f"2. RESULTS\n1.1 Revenue\n{body('beta')}"]),
                FakePDF("b.pdf", [f"OVERVIEW\n{body('gamma')}"])])
    index, docs_info, relationships = edu.load_embeddings_and_info()
    check_consistent(index, docs_info, relationships)

    images = [d for d in docs_info if d["content_type"] == "image"]
    assert len(images) == 3 and all(os.path.exists(d["preview"]) for d in images)
    for doc in images:
        query = bow(image_text(page_tag(doc["source"], doc["page"] - 1))).astype("float32")[None]
        _, ids = index.search(query, 1)
        assert docs_info[ids[0][0]]["doc_id"] == doc["doc_id"]


def test_uploads_accumulate_and_reuploads_replace(cohere):
    index_pdfs([FakePDF("a.pdf", [f"1. INTRODUCTION\n{body('alpha')}"])])
    _, info, _ = edu.load_embeddings_and_info()
    n_a = sources(info)["a.pdf"]

    index_pdfs([FakePDF("b.pdf", [f"OVERVIEW\n{body('beta')}", f"2. RESULTS\n{body('beta2')}"])])
    index, info, rel = edu.load_embeddings_and_info()
    check_consistent(index, info, rel)
    assert sources(info)["a.pdf"] == n_a and "b.pdf" in sources(info)
    n_b = sources(info)["b.pdf"]

    index_pdfs([FakePDF("a.pdf", [f"1. INTRODUCTION\n{body('alpha-v2')}"])])
    index, info, rel = edu.load_embeddings_and_info()
    check_consistent(index, info, rel)
    assert sources(info)["b.pdf"] == n_b
    a_text = " ".join(d.get("content", "") for d in info if d["source"] == "a.pdf")
    assert "alpha-v2" in a_text and "of alpha text" not in a_text, "old a.pdf content survived"


def test_stale_index_is_rejected_not_extended(cohere):
    index_pdfs([FakePDF("a.pdf", [f"1. INTRODUCTION\n{body('alpha')}"])])
    _, info, _ = edu.load_embeddings_and_info()
    with open(os.path.join("data", "docs_info.pkl"), "wb") as f:
        pickle.dump(info + info[:3], f)  # more metadata than vectors, like the old bug
    with pytest.raises(ValueError, match="re-index"):
        index_pdfs([FakePDF("c.pdf", [f"NEW\n{body('gamma')}"])])


def test_scanned_pdf_still_indexes_page_images(cohere):
    result = index_pdfs([FakePDF("scan.pdf", ["", ""])])
    assert result.chunks == []
    assert [d["content_type"] for d in result.docs_info] == ["image", "image"]


def pdf(name, tag, pages=6, content_key=None):
    text = "\n".join(f"Line {i} about revenue, costs and growth in the market." for i in range(80))
    return FakePDF(name, [f"{i + 1}. SECTION {tag} {i}\n{text}" for i in range(pages)], content_key)


def test_one_text_call_and_one_image_call_per_pdf(cohere):
    steps = []
    result = edu.process_documents_hierarchically([pdf("a.pdf", "A")], erl.embed_texts, erl.embed_images,
                                                  progress=lambda done, total, msg: steps.append((done, total)))
    assert result.indexed == ["a.pdf"] and not result.failed and not result.stopped
    assert [c[0] for c in cohere.calls] == ["texts", "images"], f"{len(result.docs_info)} items"
    assert steps[0] == (0, 1) and steps[-1] == (1, 1)
    assert all(d["file_hash"] for d in result.docs_info)


def test_unchanged_files_are_skipped_without_api_calls(cohere):
    index_pdfs([pdf("a.pdf", "A")])
    _, saved, _ = edu.load_embeddings_and_info()
    cohere.calls.clear()

    result = edu.process_documents_hierarchically(
        [pdf("a.pdf", "A"), pdf("copy-of-a.pdf", "A", content_key="a.pdf")],
        erl.embed_texts, erl.embed_images, saved)
    assert not cohere.calls and not result.embeddings and not result.indexed
    assert result.skipped == [("a.pdf", "unchanged since last indexed"),
                              ("copy-of-a.pdf", "same content already indexed as a.pdf")]

    result = edu.process_documents_hierarchically([pdf("a.pdf", "A-v2")], erl.embed_texts, erl.embed_images, saved)
    assert result.indexed == ["a.pdf"], "changed content is re-indexed"


def test_duplicate_files_in_one_upload_are_embedded_once(cohere):
    result = edu.process_documents_hierarchically(
        [pdf("x.pdf", "X"), pdf("x-again.pdf", "X", content_key="x.pdf")], erl.embed_texts, erl.embed_images)
    assert result.indexed == ["x.pdf"] and result.skipped[0][0] == "x-again.pdf"
    assert len(cohere.calls) == 2


def test_quota_stop_keeps_finished_files_and_leaves_no_partial_file(cohere):
    cohere.quota_after = 3  # c.pdf uses 2 calls; b.pdf's text call works, its image call hits the quota
    result = edu.process_documents_hierarchically(
        [pdf("c.pdf", "C"), pdf("b.pdf", "B"), pdf("d.pdf", "D")], erl.embed_texts, erl.embed_images)
    assert result.indexed == ["c.pdf"]
    assert result.failed == [("b.pdf", result.stopped)] and "per month" in result.stopped
    assert result.skipped == [("d.pdf", "not processed: indexing stopped early")]
    assert {d["source"] for d in result.docs_info} == {"c.pdf"}
    assert len(result.embeddings) == len(result.docs_info)
    assert not [f for f in os.listdir("data") if f.startswith("b.pdf_page")], "no page images for failed file"
    assert len(cohere.calls) == 4, "no calls after the quota error"


def test_other_errors_fail_only_that_file(cohere):
    def flaky_images(images):
        if any("bad" in image.info["tag"] for image in images):
            raise ValueError("corrupt page")
        return erl.embed_images(images)

    result = edu.process_documents_hierarchically(
        [pdf("bad.pdf", "bad"), pdf("ok.pdf", "ok")], erl.embed_texts, flaky_images)
    assert result.indexed == ["ok.pdf"]
    assert result.failed[0][0] == "bad.pdf" and "corrupt page" in result.failed[0][1]
    assert not result.stopped
