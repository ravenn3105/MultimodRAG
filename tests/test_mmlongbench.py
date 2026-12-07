"""MMLongBench-Doc conversion and document selection (no downloads)."""

import mmlongbench


def row(**overrides):
    base = {"doc_id": "report.pdf", "doc_type": "Financial report", "question": " What was revenue? ",
            "answer": "4.2", "evidence_pages": "[5, 6]", "evidence_sources": "['Table', 'Pure-text (Plain-text)']",
            "answer_format": "Float"}
    return {**base, **overrides}


def test_answerable_question():
    q = mmlongbench.convert_question(row(), 7)
    assert q["id"] == "m007" and q["question"] == "What was revenue?"
    assert q["evidence_pages"] == [5, 6] and q["source"] == "report.pdf"
    assert q["tags"] == ["multi-page", "table", "text"]
    assert "answerable" not in q


def test_unanswerable_question():
    q = mmlongbench.convert_question(row(answer="Not answerable", evidence_pages="[]", evidence_sources="[]"), 1)
    assert q["answerable"] is False and q["tags"] == ["unanswerable"]
    assert "evidence_pages" not in q


def test_invalid_page_zero_is_dropped():
    q = mmlongbench.convert_question(row(evidence_pages="[0]", evidence_sources="['Figure']"), 1)
    assert q["evidence_pages"] == [] and q["tags"] == ["figure"]


def test_candidate_order_is_seeded_and_alternates_document_types():
    rows = [row(doc_id=f"{t}{i}.pdf", doc_type=t) for t in ("A", "B", "C") for i in range(3)]
    order = mmlongbench.candidate_order(rows, seed=0)
    assert sorted(order) == sorted({r["doc_id"] for r in rows})
    assert [d[0] for d in order[:3]] == ["A", "B", "C"]
    assert order == mmlongbench.candidate_order(rows, seed=0)
    assert order != mmlongbench.candidate_order(rows, seed=1)
