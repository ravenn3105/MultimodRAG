# hierarchical_chunker.py
# Hierarchical chunking for multimodal RAG:
#   document (level 0) -> sections -> subsections -> size-bounded pieces

import bisect
import io
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import PyPDF2


@dataclass
class HierarchicalChunk:
    """Represents a chunk in the hierarchical structure"""
    id: str
    content: str
    level: int
    parent_id: Optional[str]
    children_ids: List[str]
    metadata: Dict[str, Any]
    start_page: Optional[int] = None
    end_page: Optional[int] = None


# "3", "Page 3", "Page 3 of 10", "- 3 -"
_PAGE_NUMBER_RE = re.compile(
    r'^(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?$|^[-–]\s*\d{1,4}\s*[-–]$', re.IGNORECASE
)
_MARKDOWN_HEADING_RE = re.compile(r'^(#{1,6})\s+(\S.*)$')
# "1 Title", "1. Title", "2.1 Title", "2.1.3. Title"
_NUMBERED_HEADING_RE = re.compile(r'^(\d{1,2}(?:\.\d{1,2})*)\.?\s+(\S.*)$')

MAX_HEADING_CHARS = 100
MAX_HEADING_WORDS = 12
# Lines this close to the top/bottom of a page are candidates for running headers/footers
EDGE_LINES = 3


class HierarchicalChunker:
    """
    Splits a PDF into a tree of chunks that follows its headings.

    Level 0 is the whole document, then one level per heading depth, and sections
    whose own text is too long get size-bounded "chunk" pieces one level below them.
    """

    def __init__(self,
                 chunk_sizes: Sequence[int] = (2048, 1024, 512, 256),
                 overlap_ratios: Sequence[float] = (0.1, 0.15, 0.2, 0.25)):
        """
        Args:
            chunk_sizes: Maximum characters for a chunk at each hierarchy level
                (index = level; deeper levels reuse the last value). A section whose
                own text is longer than its level's size is also split into pieces
                of that size, one level below it.
            overlap_ratios: Fraction of a piece's size repeated from the previous
                piece, per level, so sentences cut at a boundary keep context.
        """
        self.chunk_sizes = list(chunk_sizes)
        self.overlap_ratios = list(overlap_ratios)
        # Tried in order when splitting: paragraph, line, sentence, word
        self.separators = [r'\n\s*\n', r'\n', r'(?<=[.!?])\s+', r'\s+']

    # ------------------------------------------------------------------ #
    # Structure extraction
    # ------------------------------------------------------------------ #
    def extract_pdf_structure(self, pdf_file) -> Dict[str, Any]:
        """
        Extract the heading tree from an uploaded PDF.

        Returns:
            {'sections': [section, ...], 'metadata': {...}} where each section is
            {'title', 'level', 'start_page', 'end_page', 'content' (own lines,
            excluding the heading and subsections), 'line_pages', 'subsections'}.
        """
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_file.getvalue()))
            pages = [(num, page.extract_text() or '') for num, page in enumerate(reader.pages, 1)]
        except Exception as e:
            print(f"Error extracting PDF structure: {e}")
            return {'sections': [], 'metadata': {'total_pages': 0, 'total_headers': 0}}

        return self.build_structure(pages)

    def build_structure(self, pages: List[Tuple[int, str]]) -> Dict[str, Any]:
        """Build the heading tree from (page_number, text) pairs."""
        lines = self._clean_lines(pages)

        root = self._new_section('', 0, None)
        stack = [root]
        numbering: Optional[Tuple[int, ...]] = None  # last accepted numbered heading
        list_last: Optional[int] = None  # last item number of a numbered list in progress
        previous = ''  # previous non-blank line
        total_headers = 0

        for page, line in lines:
            number = self._outline_number(line)
            # "Priorities:\n1. Grow\n2. Cut" is a list, not sections 1 and 2
            is_list_item = number is not None and (
                previous.endswith(':')
                or (list_last is not None and number == (list_last + 1,))
            )
            heading = None if is_list_item else self._match_heading(line, numbering)

            if number is not None and heading is None:
                list_last = number[0] if len(number) == 1 else None
            elif line:
                list_last = None
            if line:
                previous = line

            if heading:
                title, level, number = heading
                if number is not None:
                    numbering = number
                while stack[-1]['level'] >= level:
                    stack.pop()
                section = self._new_section(title, level, page)
                stack[-1]['subsections'].append(section)
                stack.append(section)
                total_headers += 1
            else:
                stack[-1]['content'].append(line)
                stack[-1]['line_pages'].append(page)

        # Text before the first heading becomes its own section
        if ''.join(root['content']).strip():
            preamble = self._new_section(
                'Preamble' if root['subsections'] else 'Document Content', 1, root['line_pages'][0]
            )
            preamble['content'] = root['content']
            preamble['line_pages'] = root['line_pages']
            preamble['synthetic_title'] = True  # label only; not text from the document
            root['subsections'].insert(0, preamble)

        for section in root['subsections']:
            self._set_end_pages(section)

        return {
            'sections': root['subsections'],
            'metadata': {
                'total_pages': len(pages),
                'total_headers': total_headers,
            },
        }

    def _clean_lines(self, pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        """Split pages into (page, line) pairs, dropping page numbers and running headers/footers.

        Blank lines are kept as '' so paragraph breaks survive for splitting.
        """
        page_lines = [(num, [line.strip() for line in text.splitlines()]) for num, text in pages]

        # A line (digits ignored) at the top/bottom of at least half the pages, and of
        # three or more, is a running header/footer such as "ACME Annual Report 2023".
        edge_pages = defaultdict(set)
        for num, lines in page_lines:
            non_blank = [line for line in lines if line]
            for line in non_blank[:EDGE_LINES] + non_blank[-EDGE_LINES:]:
                edge_pages[self._line_key(line)].add(num)
        content_pages = sum(1 for _, lines in page_lines if any(lines))
        running = {
            key for key, nums in edge_pages.items()
            if len(nums) >= 3 and len(nums) >= content_pages / 2
        }

        cleaned = []
        for num, lines in page_lines:
            for line in lines:
                if line and (_PAGE_NUMBER_RE.match(line) or self._line_key(line) in running):
                    continue
                cleaned.append((num, line))
            cleaned.append((num, ''))  # page break acts as a paragraph break
        return cleaned

    @staticmethod
    def _line_key(line: str) -> str:
        return re.sub(r'\d+', '#', line.lower())

    def _match_heading(self, line: str,
                       numbering: Optional[Tuple[int, ...]]) -> Optional[Tuple[str, int, Optional[Tuple[int, ...]]]]:
        """
        Decide whether a line is a heading.

        Recognised forms:
            - Markdown: "## Title" (level = number of #)
            - Numbered: "2.1 Title" (level = depth of the number). Accepted only if
              the number continues the document's numbering, so numbered list items
              ("1. Increase revenue" inside section 3) and table rows are not headings.
              build_structure also rules out items of a list in progress.
            - ALL CAPS short lines: "FINANCIAL RESULTS" (level 1)

        Returns:
            (title, level, number) or None. number is the parsed numbering tuple for
            numbered headings, else None.
        """
        if not line or len(line) > MAX_HEADING_CHARS:
            return None

        match = _MARKDOWN_HEADING_RE.match(line)
        if match:
            return match.group(2).strip(), len(match.group(1)), None

        match = _NUMBERED_HEADING_RE.match(line)
        if match:
            number = tuple(int(part) for part in match.group(1).split('.'))
            text = match.group(2)
            if text[0].isupper() and self._looks_like_title(text) and self._continues(numbering, number):
                return line, len(number), number
            return None

        letters = sum(ch.isalpha() for ch in line)
        if line.isupper() and letters >= 4 and self._looks_like_title(line):
            return line, 1, None

        return None

    @staticmethod
    def _outline_number(line: str) -> Optional[Tuple[int, ...]]:
        """(2, 1) for "2.1 Something", None if the line does not start with a number."""
        match = _NUMBERED_HEADING_RE.match(line) if line else None
        return tuple(int(part) for part in match.group(1).split('.')) if match else None

    @staticmethod
    def _looks_like_title(text: str) -> bool:
        """Short, mostly letters, and not ending like a sentence or a lead-in."""
        if len(text.split()) > MAX_HEADING_WORDS or text.endswith(('.', ',', ';', ':')):
            return False
        visible = [ch for ch in text if not ch.isspace()]
        return bool(visible) and sum(ch.isalpha() for ch in visible) / len(visible) >= 0.6

    @staticmethod
    def _continues(previous: Optional[Tuple[int, ...]], number: Tuple[int, ...]) -> bool:
        """True if `number` plausibly follows `previous` in a numbered outline.

        Allowed: the first child of `previous` (2.1 after 2), or the next sibling at
        any depth (2.2 after 2.1, 3 after 2.4). One skipped number is tolerated in
        case a heading was lost in text extraction.
        """
        if previous is None:
            return len(number) <= 2 and number[0] <= 3
        if number == previous + (1,):
            return True
        for depth in range(min(len(previous), len(number))):
            if (len(number) == depth + 1
                    and number[:depth] == previous[:depth]
                    and previous[depth] + 1 <= number[depth] <= previous[depth] + 2):
                return True
        return False

    @staticmethod
    def _new_section(title: str, level: int, page: Optional[int]) -> Dict[str, Any]:
        return {
            'title': title,
            'level': level,
            'start_page': page,
            'end_page': page,
            'content': [],
            'line_pages': [],
            'subsections': [],
        }

    def _set_end_pages(self, section: Dict[str, Any]) -> int:
        pages = [section['start_page']] + [
            page for page, line in zip(section['line_pages'], section['content']) if line
        ]
        for sub in section['subsections']:
            pages.append(self._set_end_pages(sub))
        section['end_page'] = max(page for page in pages if page is not None)
        return section['end_page']

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    def chunk_hierarchically(self, document_structure: Dict[str, Any]) -> List[HierarchicalChunk]:
        """
        Create hierarchical chunks from document structure.

        Every section becomes one chunk holding its heading and its own text (not its
        subsections', which get their own chunks). Sections with no text and no
        subsections are dropped, so no chunk is empty or heading-only.

        Returns:
            List of chunks, the level-0 document chunk first; [] if there is no text.
        """
        sections = document_structure.get('sections', [])
        full_content = self._extract_full_content(document_structure)
        if not full_content.strip():
            return []

        doc_chunk = HierarchicalChunk(
            id=str(uuid.uuid4()),
            content=full_content,
            level=0,
            parent_id=None,
            children_ids=[],
            metadata={'type': 'document', 'chunk_method': 'hierarchical'},
            start_page=min((s['start_page'] for s in sections), default=None),
            end_page=max((s['end_page'] for s in sections), default=None),
        )
        chunks = [doc_chunk]
        for section in sections:
            self._process_section(section, doc_chunk, chunks)
        return self._collapse_duplicate_children(chunks)

    @staticmethod
    def _collapse_duplicate_children(chunks: List[HierarchicalChunk]) -> List[HierarchicalChunk]:
        """Drop chunks whose text equals their parent's, giving their children to the parent.

        Happens when a document is a single section: the document and section chunks
        would hold the same text and be embedded twice. Relies on parents preceding
        their children in `chunks`.
        """
        by_id = {chunk.id: chunk for chunk in chunks}
        removed = set()
        for chunk in chunks:
            parent = by_id.get(chunk.parent_id)
            if parent is not None and chunk.content == parent.content:
                removed.add(chunk.id)
                position = parent.children_ids.index(chunk.id)
                parent.children_ids[position:position + 1] = chunk.children_ids
                for child_id in chunk.children_ids:
                    by_id[child_id].parent_id = parent.id
        if not removed:
            return chunks

        kept = [chunk for chunk in chunks if chunk.id not in removed]
        for chunk in kept:
            if chunk.parent_id is not None:
                chunk.level = by_id[chunk.parent_id].level + 1
        return kept

    def _extract_full_content(self, structure: Dict[str, Any]) -> str:
        """All headings and text in reading order, each line once."""
        parts = []

        def walk(section):
            if section.get('title') and not section.get('synthetic_title'):
                parts.append(section['title'])
            body = self._section_body(section)[0]
            if body:
                parts.append(body)
            for sub in section.get('subsections', []):
                walk(sub)

        for section in structure.get('sections', []):
            walk(section)
        return '\n'.join(parts)

    @staticmethod
    def _section_body(section: Dict[str, Any]) -> Tuple[str, List[int], List[int]]:
        """Join a section's own lines; also return each line's start offset and page."""
        text_parts, offsets, pages = [], [], []
        position = 0
        for line, page in zip(section.get('content', []), section.get('line_pages', [])):
            offsets.append(position)
            pages.append(page)
            text_parts.append(line)
            position += len(line) + 1
        body = '\n'.join(text_parts)
        stripped = body.strip()
        lead = len(body) - len(body.lstrip())
        offsets = [max(0, o - lead) for o in offsets]
        return stripped, offsets, pages

    def _process_section(self, section: Dict[str, Any], parent: HierarchicalChunk,
                         chunks: List[HierarchicalChunk]) -> None:
        title = section.get('title', '')
        body, offsets, pages = self._section_body(section)
        subsections = section.get('subsections', [])
        if not body and not subsections:
            return  # heading with nothing under it

        level = parent.level + 1
        # Prefix chunk text with the heading, unless the title is our own label
        heading = '' if section.get('synthetic_title') else title
        if body:
            content = f"{heading}\n{body}" if heading else body
        else:
            # Heading directly followed by subsections: describe what it contains
            content = title + '\n' + '\n'.join(sub['title'] for sub in subsections)

        section_chunk = HierarchicalChunk(
            id=str(uuid.uuid4()),
            content=content,
            level=level,
            parent_id=parent.id,
            children_ids=[],
            metadata={
                'type': 'section',
                'title': title,
                'start_page': section.get('start_page'),
                'end_page': section.get('end_page'),
            },
            start_page=section.get('start_page'),
            end_page=section.get('end_page'),
        )
        chunks.append(section_chunk)
        parent.children_ids.append(section_chunk.id)

        if len(body) > self._size_for(level):
            self._add_pieces(body, offsets, pages, heading, section_chunk, chunks)

        for sub in subsections:
            self._process_section(sub, section_chunk, chunks)

    def _size_for(self, level: int) -> int:
        return self.chunk_sizes[min(level, len(self.chunk_sizes) - 1)]

    def _add_pieces(self, body: str, offsets: List[int], pages: List[int], title: str,
                    parent: HierarchicalChunk, chunks: List[HierarchicalChunk]) -> None:
        """Split a section's own text into overlapping pieces one level below it.

        Each piece starts with the section title so it is retrievable on its own.
        """
        level = parent.level + 1
        size = self._size_for(parent.level)
        overlap = int(size * self.overlap_ratios[min(parent.level, len(self.overlap_ratios) - 1)])

        spans = self._split_spans(body, 0, len(body), size, self.separators)
        for index, (start, end) in enumerate(spans):
            if index > 0 and overlap:
                start = self._overlap_start(body, spans[index - 1][0], start, overlap)
            text = body[start:end].strip()
            if not text:
                continue
            start_page = self._page_at(start, offsets, pages, parent.start_page)
            end_page = self._page_at(max(start, end - 1), offsets, pages, start_page)
            piece = HierarchicalChunk(
                id=str(uuid.uuid4()),
                content=f"{title}\n{text}" if title else text,
                level=level,
                parent_id=parent.id,
                children_ids=[],
                metadata={
                    'type': 'chunk',
                    'chunk_index': index,
                    'section_title': title,
                    'start_page': start_page,
                    'end_page': end_page,
                },
                start_page=start_page,
                end_page=end_page,
            )
            chunks.append(piece)
            parent.children_ids.append(piece.id)

    def _split_spans(self, text: str, start: int, end: int, size: int,
                     separators: List[str]) -> List[Tuple[int, int]]:
        """Cut text[start:end] into consecutive spans of at most `size` characters.

        Prefers the earliest separator in the list (paragraph, then line, sentence,
        word) and only falls back to a finer one for segments that are still too long.
        """
        if end - start <= size:
            return [(start, end)]
        if not separators:
            return [(i, min(i + size, end)) for i in range(start, end, size)]

        cuts = [start + m.end() for m in re.finditer(separators[0], text[start:end])]
        cuts = [c for c in cuts if start < c < end]
        if not cuts:
            return self._split_spans(text, start, end, size, separators[1:])

        bounds = [start] + cuts + [end]
        spans: List[Tuple[int, int]] = []
        current: Optional[List[int]] = None
        for seg_start, seg_end in zip(bounds, bounds[1:]):
            if seg_end - seg_start > size:
                if current:
                    spans.append((current[0], current[1]))
                    current = None
                spans.extend(self._split_spans(text, seg_start, seg_end, size, separators[1:]))
            elif current is None:
                current = [seg_start, seg_end]
            elif seg_end - current[0] <= size:
                current[1] = seg_end
            else:
                spans.append((current[0], current[1]))
                current = [seg_start, seg_end]
        if current:
            spans.append((current[0], current[1]))
        return spans

    @staticmethod
    def _overlap_start(text: str, previous_start: int, start: int, overlap: int) -> int:
        """Move `start` back by up to `overlap` characters, snapped to a word boundary."""
        candidate = max(previous_start, start - overlap)
        boundary = re.search(r'\s', text[candidate:start])
        return candidate + boundary.end() if boundary else start

    @staticmethod
    def _page_at(position: int, offsets: List[int], pages: List[int], default: Optional[int]) -> Optional[int]:
        if not offsets:
            return default
        index = bisect.bisect_right(offsets, position) - 1
        return pages[max(0, index)]


# Enhanced search functionality for hierarchical chunks
class HierarchicalSearcher:
    """Enhanced search that leverages hierarchical structure"""

    def __init__(self, chunks: List[HierarchicalChunk]):
        self.chunks = chunks
        self.chunk_map = {chunk.id: chunk for chunk in chunks}

    def search_with_context(self, query_results: List[Dict], expand_context: bool = True) -> List[Dict]:
        """
        Enhance search results with hierarchical context

        Args:
            query_results: Initial search results
            expand_context: Whether to include parent context

        Returns:
            Enhanced results with hierarchical context
        """
        enhanced_results = []

        for result in query_results:
            chunk_id = result.get('doc_id')
            chunk = self.chunk_map.get(chunk_id)

            if chunk:
                enhanced_result = result.copy()

                # Add hierarchical metadata
                enhanced_result['hierarchical_info'] = {
                    'level': chunk.level,
                    'has_children': len(chunk.children_ids) > 0,
                    'has_parent': chunk.parent_id is not None
                }

                if expand_context and chunk.parent_id:
                    parent_chunk = self.chunk_map.get(chunk.parent_id)
                    if parent_chunk:
                        enhanced_result['parent_context'] = {
                            'content': parent_chunk.content[:200] + "...",
                            'title': parent_chunk.metadata.get('title', ''),
                            'level': parent_chunk.level
                        }

                enhanced_results.append(enhanced_result)

        return enhanced_results

    def get_section_summary(self, chunk_id: str) -> Optional[str]:
        """Get a summary of the section this chunk belongs to"""
        chunk = self.chunk_map.get(chunk_id)
        if not chunk:
            return None

        # Find the root section
        current = chunk
        while current.parent_id and current.level > 1:
            current = self.chunk_map.get(current.parent_id)
            if not current:
                break

        if current and current.metadata.get('type') == 'section':
            return f"Section: {current.metadata.get('title', 'Unknown')} (Page {current.start_page or 'Unknown'})"

        return None
