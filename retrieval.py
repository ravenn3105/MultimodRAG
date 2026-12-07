# retrieval.py
# Retrieval for answering: vector search -> rerank -> numbered sources the answer cites.

import re
from dataclasses import dataclass
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Each document sent to the reranker is cut to this many characters
RERANK_DOC_CHARS = 8000
# Hierarchical mode reads a matched piece's whole section only if it is at most this long
MAX_SECTION_CHARS = 6000
# Images of the pages the text sources come from, added to the sources (see retrieve)
PAGE_IMAGES = 3

MODES = ("hierarchical", "standard")


@dataclass
class Source:
    """One numbered source given to the model and shown to the user as a citation."""
    number: int                    # cited as [number]
    doc_id: str
    source: str                    # file name
    content_type: str              # "text" or "image"
    text: str                      # text given to the model ("" for images)
    image_path: Optional[str]      # page image, for image sources
    start_page: Optional[int]
    end_page: Optional[int]
    section: str                   # section title, if known
    distance: float                # FAISS L2 distance of the match (lower is closer)
    rerank_score: Optional[float]  # Cohere relevance score, None if not reranked
    part: Optional[int] = None     # 1-based piece number when a section was split

    def pages(self) -> str:
        if self.start_page is None:
            return ""
        if self.end_page is None or self.end_page == self.start_page:
            return f"p. {self.start_page}"
        return f"pp. {self.start_page}-{self.end_page}"

    def label(self) -> str:
        """e.g. 'report.pdf, pp. 2-3, "2.1 Revenue"'."""
        parts = [self.source]
        if self.pages():
            parts.append(self.pages())
        if self.section:
            parts.append(f'"{self.section}"')
        if self.part is not None:
            parts.append(f"part {self.part}")
        if self.content_type == "image":
            parts.append("page image")
        return ", ".join(parts)


def vector_candidates(query_vector: np.ndarray, index, docs_info: List[Dict],
                      n: int, sources: Optional[Collection[str]] = None) -> List[Tuple[Dict, float]]:
    """The n nearest docs_info entries to the query vector, closest first.

    With `sources`, only entries from those files count. The index is a flat
    (exact) index, so searching all of it and filtering is still cheap.
    """
    k = index.ntotal if sources is not None else min(n, index.ntotal)
    if k <= 0 or n <= 0:
        return []
    distances, ids = index.search(np.asarray([query_vector], dtype="float32"), k)
    found = [
        (docs_info[i], float(d))
        for d, i in zip(distances[0], ids[0])
        if 0 <= i < len(docs_info)  # FAISS pads missing results with -1
    ]
    if sources is not None:
        allowed = set(sources)
        found = [(doc, d) for doc, d in found if doc.get("source") in allowed]
    return found[:n]


def retrieve(query: str, index, docs_info: List[Dict],
             embed_query: Callable[[str], Optional[np.ndarray]],
             rerank: Optional[Callable[[str, List[str], int], Optional[List[Tuple[int, float]]]]] = None,
             mode: str = "hierarchical", candidates: int = 20, top_k: int = 5,
             max_images: int = 2, page_images: int = PAGE_IMAGES,
             sources: Optional[Collection[str]] = None) -> List[Source]:
    """
    Find the sources to answer a query from.

    1. Vector search for `candidates` nearest entries.
    2. Rerank the text candidates with `rerank` (if given and it succeeds).
    3. Keep the best `top_k` text sources, skipping any that overlaps one already
       kept (a piece and the section containing it). In "hierarchical" mode a
       matched piece is replaced by its whole section when that section is at most
       MAX_SECTION_CHARS, so the model sees the surrounding context.
    4. Add up to `max_images` page images that ranked within the vector top_k:
       the reranker reads text only, so images keep their vector-search rank.
    5. Add up to `page_images` images of the pages the text sources come from,
       closest to the query first. Questions about figures, charts and layout
       need the page itself, and a passage often finds the right page when that
       page's image doesn't rank on its own. 0 turns this off.

    `sources` limits the search to those file names (None: every indexed file).

    Returns:
        Sources numbered from 1, text first (best first), then images.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if index is None or not docs_info:
        return []
    query_vector = embed_query(query)
    if query_vector is None:
        return []

    found = vector_candidates(query_vector, index, docs_info, candidates, sources)
    by_id = {doc["doc_id"]: doc for doc in docs_info}

    # The level-0 chunk is the whole document: too broad to cite, too long to send
    texts = [(doc, dist) for doc, dist in found
             if doc.get("content_type") != "image" and doc.get("level") != 0]
    images = [(doc, dist) for rank, (doc, dist) in enumerate(found)
              if doc.get("content_type") == "image" and rank < top_k][:max_images]

    ranked = [(doc, dist, None) for doc, dist in texts]
    if rerank and texts:
        order = rerank(query, [doc["content"][:RERANK_DOC_CHARS] for doc, _ in texts], len(texts))
        if order is not None:
            ranked = [(texts[i][0], texts[i][1], score) for i, score in order]

    chosen: List[Tuple[Dict, float, Optional[float]]] = []
    matched: List[Dict] = []  # the entries that matched, before section expansion
    for doc, dist, score in ranked:
        if len(chosen) == top_k:
            break
        unit = _section_for(doc, by_id) if mode == "hierarchical" else doc
        if any(_overlaps(unit, kept, by_id) for kept, _, _ in chosen):
            continue
        chosen.append((unit, dist, score))
        matched.append(doc)

    if page_images > 0:
        have = {doc["doc_id"] for doc, _ in images}
        images += [(doc, dist) for doc, dist in
                   _page_images_of(matched, query_vector, index, docs_info)
                   if doc["doc_id"] not in have][:page_images]

    sources = [_text_source(n, doc, dist, score) for n, (doc, dist, score) in enumerate(chosen, 1)]
    for doc, dist in images:
        sources.append(Source(
            number=len(sources) + 1,
            doc_id=doc["doc_id"],
            source=doc.get("source", "Unknown"),
            content_type="image",
            text="",
            image_path=doc.get("preview"),
            start_page=doc.get("page"),
            end_page=doc.get("page"),
            section="",
            distance=dist,
            rerank_score=None,
        ))
    return sources


def _page_range(doc: Dict) -> Tuple[Optional[int], Optional[int]]:
    metadata = doc.get("metadata", {})
    start = doc.get("start_page", metadata.get("start_page"))
    end = metadata.get("end_page")
    if start is None or end is None or end < start:
        end = start
    return start, end


def _page_images_of(texts: Sequence[Dict], query_vector: np.ndarray, index,
                    docs_info: List[Dict]) -> List[Tuple[Dict, float]]:
    """Page images of the pages the given text entries span, closest to the query first.

    An entry's position in docs_info is its row in the index, so the image
    vectors are read back from the index instead of being embedded again.
    """
    pages = set()
    for doc in texts:
        start, end = _page_range(doc)
        if start is not None:
            pages.update((doc.get("source"), p) for p in range(start, end + 1))
    if not pages:
        return []
    query = np.asarray(query_vector, dtype="float32").ravel()
    found = []
    for i, doc in enumerate(docs_info):
        if doc.get("content_type") == "image" and (doc.get("source"), doc.get("page")) in pages:
            try:
                vector = index.reconstruct(i)
            except Exception:  # index type without stored vectors: keep page order
                found.append((doc, float("inf")))
                continue
            found.append((doc, float(np.sum((np.asarray(vector) - query) ** 2))))
    return sorted(found, key=lambda pair: pair[1])


def _section_for(doc: Dict, by_id: Dict[str, Dict]) -> Dict:
    """The section a split piece belongs to, if short enough to read whole; else the piece."""
    if doc.get("metadata", {}).get("type") != "chunk":
        return doc
    parent = by_id.get(doc.get("parent_id"))
    if parent and parent.get("level") != 0 and len(parent.get("content", "")) <= MAX_SECTION_CHARS:
        return parent
    return doc


def _ancestor_ids(doc: Dict, by_id: Dict[str, Dict]) -> set:
    ids = set()
    parent_id = doc.get("parent_id")
    while parent_id and parent_id not in ids:
        ids.add(parent_id)
        parent_id = by_id.get(parent_id, {}).get("parent_id")
    return ids


def _overlaps(a: Dict, b: Dict, by_id: Dict[str, Dict]) -> bool:
    """Same entry, or one contains the other (section and a piece of it)."""
    if a["doc_id"] == b["doc_id"]:
        return True
    if a.get("metadata", {}).get("type") == "chunk" or b.get("metadata", {}).get("type") == "chunk":
        return a["doc_id"] in _ancestor_ids(b, by_id) or b["doc_id"] in _ancestor_ids(a, by_id)
    return False  # a section holds only its own text, not its subsections'


def _text_source(number: int, doc: Dict, distance: float, score: Optional[float]) -> Source:
    metadata = doc.get("metadata", {})
    chunk_index = metadata.get("chunk_index") if metadata.get("type") == "chunk" else None
    return Source(
        number=number,
        doc_id=doc["doc_id"],
        source=doc.get("source", "Unknown"),
        content_type="text",
        text=doc.get("content", ""),
        image_path=None,
        start_page=doc.get("start_page", metadata.get("start_page")),
        end_page=metadata.get("end_page", doc.get("start_page")),
        section=metadata.get("title") or metadata.get("section_title") or "",
        distance=distance,
        rerank_score=score,
        part=chunk_index + 1 if chunk_index is not None else None,
    )


def cited_numbers(answer: str, sources: Sequence[Source]) -> List[int]:
    """Source numbers cited in the answer as [2], [1, 3] or [1-3], in first-cited order."""
    valid = {s.number for s in sources}
    cited: List[int] = []
    for group in re.findall(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", answer):
        for part in re.split(r"\s*,\s*", group):
            bounds = [int(x) for x in re.split(r"\s*[–-]\s*", part)]
            numbers = range(bounds[0], bounds[-1] + 1) if len(bounds) == 2 else bounds
            for n in numbers:
                if n in valid and n not in cited:
                    cited.append(n)
    return cited
