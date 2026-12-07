"""The Streamlit app runs, searches and shows a cited answer (fake APIs, headless)."""

import os

import pytest

from conftest import ROOT, FakePDF, index_pdfs, para

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = os.path.join(ROOT, "enhanced_app.py")


def test_app_starts_with_an_empty_index():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any("No documents indexed yet" in info.value for info in app.info)


def test_question_gets_a_cited_answer_and_document_filter(cohere, gemini):
    index_pdfs([FakePDF("annual.pdf", [f"1. REVENUE\n{para('revenue subscription', 12)}"]),
                FakePDF("handbook.pdf", [f"1. LEAVE POLICY\n{para('vacation holiday', 12)}"])])
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.multiselect[0].options == ["annual.pdf", "handbook.pdf"]

    app.multiselect[0].select("handbook.pdf")
    app.text_input[0].input("What is the vacation holiday policy?").run()
    assert not app.exception
    markdown = " ".join(m.value for m in app.markdown)
    assert "Answer" in markdown and "[1]" in markdown
    labels = [e.label for e in app.expander]
    sources = [label for label in labels if label.startswith("[")]
    assert sources and all("handbook.pdf" in label for label in sources)
    assert "✅ cited" in sources[0]
