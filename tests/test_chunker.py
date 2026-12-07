"""Hierarchical chunker: headings, running headers, page tracking, splitting."""

import hashlib
import json
from collections import Counter

import pytest

from hierarchical_chunker import HierarchicalChunker


def para(tag, n):
    return " ".join(f"The {tag} figure {i} was reviewed by the committee and found consistent with guidance."
                    for i in range(n))


REPORT_PAGES = [
    "ACME CORP ANNUAL REPORT 2023\n"
    "This report summarises the fiscal year for shareholders.\n"
    "1. INTRODUCTION\n"
    f"{para('intro', 6)}\n"
    "Key priorities for the year were:\n"
    "1. Increase recurring revenue\n"
    "2. Reduce operating costs\n"
    "Page 1 of 4",

    "ACME CORP ANNUAL REPORT 2023\n"
    "2. FINANCIAL RESULTS\n"
    "2.1 Revenue\n"
    f"{para('revenue', 30)}\n"
    "12 Months Ended December 31\n"
    "Total revenue rose to 4.2 billion\n"
    "Page 2 of 4",

    "ACME CORP ANNUAL REPORT 2023\n"
    "2.2 Operating Costs\n"
    f"{para('cost', 8)}\n"
    "Costs Were Managed Carefully Across Units\n"
    "3. OUTLOOK\n"
    f"{para('outlook', 5)}\n"
    "Page 3 of 4",

    "ACME CORP ANNUAL REPORT 2023\n"
    f"{para('outlook-cont', 4)}\n"
    "Page 4 of 4",
]


class Upload:
    name = "acme.pdf"

    def getvalue(self):
        return json.dumps({"name": self.name, "pages": REPORT_PAGES}).encode()


def chunks_for(pages):
    chunker = HierarchicalChunker()
    return chunker.chunk_hierarchically(chunker.build_structure(list(enumerate(pages, 1))))


def check_tree(chunks):
    by_id = {c.id: c for c in chunks}
    for c in chunks:
        assert c.content.strip(), "empty chunk"
        assert c.start_page is not None, "missing page"
        for kid in c.children_ids:
            assert by_id[kid].parent_id == c.id and by_id[kid].level == c.level + 1
    texts = [c.content for c in chunks]
    assert len(texts) == len(set(texts)), "duplicate chunk text"


def section_titles(structure):
    def walk(sections):
        for s in sections:
            yield s["title"]
            yield from walk(s.get("subsections", []))
    return list(walk(structure.get("sections", [])))


@pytest.fixture
def report():
    chunker = HierarchicalChunker()
    structure = chunker.extract_pdf_structure(Upload())
    return chunker, structure, chunker.chunk_hierarchically(structure)


def test_detects_real_headings_not_list_items_or_running_headers(report):
    _, structure, _ = report
    titles = [t for t in section_titles(structure) if t != "Preamble"]
    assert titles == ["1. INTRODUCTION", "2. FINANCIAL RESULTS", "2.1 Revenue",
                      "2.2 Operating Costs", "3. OUTLOOK"]


def test_no_empty_duplicate_or_doubled_title_chunks(report):
    _, _, chunks = report
    check_tree(chunks)
    for c in chunks:
        title = c.metadata.get("title", "").strip()
        assert c.content.strip() != title or not title, "title-only chunk"
        assert not title or c.content.count(title) <= 1, "title repeated in content"


def test_removes_running_headers_and_page_numbers_but_keeps_body(report):
    _, _, chunks = report
    full = chunks[0].content
    for noise in ("ACME CORP ANNUAL REPORT 2023", "Page 2 of 4"):
        assert noise not in full
    for kept in ("1. Increase recurring revenue", "12 Months Ended December 31",
                 "Costs Were Managed Carefully Across Units", "outlook-cont figure 3"):
        assert kept in full


def test_every_sentence_reaches_a_leaf_chunk(report):
    _, _, chunks = report
    leaves = " ".join(c.content for c in chunks if not c.children_ids)
    for tag in ("intro", "revenue", "cost", "outlook", "outlook-cont"):
        for i in range(3):
            assert f"The {tag} figure {i} " in leaves


def test_pages_are_tracked(report):
    _, _, chunks = report
    sections = {c.metadata.get("title"): c for c in chunks if c.metadata.get("type") == "section"}
    assert sections["2.1 Revenue"].start_page == 2
    assert (sections["3. OUTLOOK"].start_page, sections["3. OUTLOOK"].end_page) == (3, 4)
    assert all(c.start_page is not None for c in chunks)


def test_long_sections_are_split_into_bounded_pieces(report):
    chunker, _, chunks = report
    pieces = [c for c in chunks if c.metadata.get("type") == "chunk"]
    assert pieces, "the 30-paragraph revenue section should be split"
    assert max(len(c.content) for c in pieces) <= max(chunker.chunk_sizes) * 1.3


def test_document_without_headings():
    text = " ".join(f"Sentence number {i} talks about nothing in particular." for i in range(80))
    chunks = chunks_for([text, text.replace("nothing", "something")])
    check_tree(chunks)
    assert chunks[0].metadata["type"] == "document"
    assert "Document Content" not in chunks[0].content
    assert all(c.level == 1 and c.metadata["type"] == "chunk" for c in chunks[1:])
    assert max(len(c.content) for c in chunks[1:]) <= 1024 * 1.3


def test_page_numbered_running_header_removed_numbered_headings_kept():
    body = "\n".join(f"Line {i} about revenue, costs and growth in the market." for i in range(20))
    chunks = chunks_for([f"Annual Report | {p}\n{p}. SECTION {p}\n{body}" for p in range(1, 7)])
    check_tree(chunks)
    titles = [c.metadata.get("title") for c in chunks if c.metadata.get("type") == "section"]
    assert titles == [f"{p}. SECTION {p}" for p in range(1, 7)]
    assert "Annual Report" not in chunks[0].content
    assert chunks[0].content.count("Line 0 about revenue") == 6, "body lines at page edges dropped"


def test_empty_pdf_has_no_chunks():
    assert chunks_for(["", "   ", "\n"]) == []


def test_markdown_headings_and_heading_with_only_subsections():
    chunks = chunks_for(["# Guide\n## Setup\nInstall the package.\n## Usage\nRun the app.\n# Empty Heading"])
    check_tree(chunks)
    assert [(c.level, c.metadata.get("title")) for c in chunks[1:]] == [(1, "Guide"), (2, "Setup"), (2, "Usage")]
    assert chunks[1].content == "Guide\nSetup\nUsage"


def test_unbroken_text_is_hard_cut_without_loss():
    blob = "".join(hashlib.md5(str(i).encode()).hexdigest() for i in range(160))[:5000]
    chunks = chunks_for([f"1. DATA\n{blob}"])
    check_tree(chunks)
    pieces = [c for c in chunks if c.metadata["type"] == "chunk"]
    assert pieces and all(len(c.content) <= 1024 + len("1. DATA\n") for c in pieces)
    assert "".join(c.content[len("1. DATA\n"):] for c in pieces) == blob


def test_chunk_levels_are_consistent(report):
    _, _, chunks = report
    levels = Counter(c.level for c in chunks)
    assert levels[0] == 1, "exactly one whole-document chunk"
