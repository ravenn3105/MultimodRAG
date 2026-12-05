# enhanced_document_utils.py
# Modified version of your document_utils.py with hierarchical chunking

import hashlib
import os
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from PIL import Image
import pdf2image
import pickle
import numpy as np
import faiss
from hierarchical_chunker import HierarchicalChunker
from rate_limiter import QuotaExceededError

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def pdf_to_images(pdf_file):
    """Convert PDF to images (unchanged from original)"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.getvalue())
        tmp_path = tmp.name
    
    images = pdf2image.convert_from_path(tmp_path, dpi=200)
    os.unlink(tmp_path)
    return images

def extract_text_hierarchically(pdf_file):
    """Extract hierarchical chunks from a PDF.

    Returns (chunks, structure); ([], {}) if the PDF has no extractable text
    (e.g. a scan) or extraction fails, so the caller can still index its images.
    """
    try:
        chunker = HierarchicalChunker()
        structure = chunker.extract_pdf_structure(pdf_file)
        return chunker.chunk_hierarchically(structure), structure
    except Exception as e:
        print(f"Hierarchical text extraction error: {e}")
        return [], {}

def save_image_preview(image, filename):
    """Save image preview (unchanged from original)"""
    path = os.path.join(DATA_DIR, filename)
    image.save(path)
    return path

def save_hierarchical_embeddings_and_info(embeddings_data, hierarchical_chunks, docs_info):
    """Add newly processed documents to the saved index.

    Entries already on disk are kept, except those whose source matches a newly
    processed file: re-uploading a file replaces its previous entries.

    docs_info[i] must describe embeddings_data[i]: FAISS returns row positions,
    and search_documents looks up metadata by that same position.
    """
    if not embeddings_data:
        return

    if len(embeddings_data) != len(docs_info):
        raise ValueError(
            f"embeddings_data ({len(embeddings_data)}) and docs_info "
            f"({len(docs_info)}) must have the same length"
        )
    for i, (item, info) in enumerate(zip(embeddings_data, docs_info)):
        if item["doc_id"] != info["doc_id"]:
            raise ValueError(
                f"Row {i}: embedding doc_id {item['doc_id']!r} does not match "
                f"docs_info doc_id {info['doc_id']!r}"
            )

    new_vectors = np.vstack([item["embedding"] for item in embeddings_data]).astype("float32")
    new_sources = {info.get("source") for info in docs_info}

    # Keep existing entries, minus those belonging to files being re-indexed
    old_index, old_docs_info, old_relationships = load_embeddings_and_info()
    kept_vectors = np.zeros((0, new_vectors.shape[1]), dtype="float32")
    kept_docs_info = []
    removed_ids = set()

    if old_index is not None:
        if old_index.ntotal != len(old_docs_info):
            raise ValueError(
                f"Saved index has {old_index.ntotal} vectors but docs_info has "
                f"{len(old_docs_info)} entries (likely written by an older version). "
                "Clear all data and re-index your documents."
            )
        if old_index.d != new_vectors.shape[1]:
            raise ValueError(
                f"Saved index has dimension {old_index.d} but new embeddings have "
                f"dimension {new_vectors.shape[1]}. Clear all data and re-index."
            )
        keep_rows = []
        for row, info in enumerate(old_docs_info):
            if info.get("source") in new_sources:
                removed_ids.add(info["doc_id"])
            else:
                keep_rows.append(row)
        if keep_rows:
            kept_vectors = old_index.reconstruct_n(0, old_index.ntotal)[keep_rows]
            kept_docs_info = [old_docs_info[row] for row in keep_rows]

    all_docs_info = kept_docs_info + list(docs_info)

    # Build the FAISS index; row i corresponds to all_docs_info[i]
    index = faiss.IndexFlatL2(new_vectors.shape[1])
    index.add(np.vstack([kept_vectors, new_vectors]))
    faiss.write_index(index, os.path.join(DATA_DIR, "faiss.index"))

    with open(os.path.join(DATA_DIR, "docs_info.pkl"), "wb") as f:
        pickle.dump(all_docs_info, f)

    # Save hierarchical relationships separately for easy access
    chunk_relationships = {
        chunk_id: rel for chunk_id, rel in old_relationships.items()
        if chunk_id not in removed_ids
        and rel.get('metadata', {}).get('source') not in new_sources
    }
    chunk_relationships.update({
        chunk.id: {
            'parent_id': chunk.parent_id,
            'children_ids': chunk.children_ids,
            'level': chunk.level,
            'metadata': chunk.metadata
        } for chunk in hierarchical_chunks
    })

    with open(os.path.join(DATA_DIR, "chunk_relationships.pkl"), "wb") as f:
        pickle.dump(chunk_relationships, f)

def save_embeddings_and_info(embeddings_data, docs_info):
    """Original save function for backward compatibility"""
    if not embeddings_data:
        return
        
    vectors = [item["embedding"].astype("float32") for item in embeddings_data]
    index = faiss.IndexFlatL2(len(vectors[0]))
    index.add(np.vstack(vectors))

    faiss.write_index(index, os.path.join(DATA_DIR, "faiss.index"))

    with open(os.path.join(DATA_DIR, "docs_info.pkl"), "wb") as f:
        pickle.dump(docs_info, f)

def load_embeddings_and_info():
    """Load embeddings with hierarchical support"""
    index_path = os.path.join(DATA_DIR, "faiss.index")
    docs_path = os.path.join(DATA_DIR, "docs_info.pkl")
    relationships_path = os.path.join(DATA_DIR, "chunk_relationships.pkl")

    if os.path.exists(index_path) and os.path.exists(docs_path):
        index = faiss.read_index(index_path)
        
        with open(docs_path, "rb") as f:
            docs_info = pickle.load(f)
        
        # Load relationships if available
        relationships = {}
        if os.path.exists(relationships_path):
            with open(relationships_path, "rb") as f:
                relationships = pickle.load(f)
        
        return index, docs_info, relationships
    else:
        return None, [], {}

@dataclass
class IndexingResult:
    """What process_documents_hierarchically did. embeddings[i] matches docs_info[i]."""
    embeddings: List[Dict] = field(default_factory=list)
    chunks: List = field(default_factory=list)
    docs_info: List[Dict] = field(default_factory=list)
    indexed: List[str] = field(default_factory=list)                # file names
    skipped: List[Tuple[str, str]] = field(default_factory=list)    # (file name, reason)
    failed: List[Tuple[str, str]] = field(default_factory=list)     # (file name, error)
    stopped: Optional[str] = None  # why the run stopped early (e.g. API quota used up)


def file_fingerprint(uploaded_file) -> str:
    """SHA-256 of the file's bytes: the same PDF gets the same fingerprint under any name."""
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def process_documents_hierarchically(
        uploaded_files,
        embed_texts_func: Callable[[List[str]], List],
        embed_images_func: Callable[[List], List],
        existing_docs_info: Sequence[Dict] = (),
        progress: Optional[Callable[[int, int, str], None]] = None) -> IndexingResult:
    """
    Chunk and embed uploaded PDFs: hierarchical text chunks plus one image per page.

    - Each file's texts and page images are embedded in batches (a few API calls per
      file instead of one per chunk/page).
    - A file is added only if all of its embeddings succeed, so a failure never
      leaves half a document in the index.
    - Files whose fingerprint is already in existing_docs_info (or earlier in this
      upload) are skipped without API calls.
    - On QuotaExceededError the run stops: remaining files are not attempted.

    Args:
        uploaded_files: Uploaded PDF files (with .name and .getvalue()).
        embed_texts_func: list of texts -> list of vectors, in order.
        embed_images_func: list of PIL images -> list of vectors, in order.
        existing_docs_info: docs_info already in the index, to skip unchanged files.
        progress: Optional callback(files_done, total_files, message).
    """
    result = IndexingResult()
    known = {doc["file_hash"]: doc.get("source", "") for doc in existing_docs_info if doc.get("file_hash")}
    total = len(uploaded_files)

    for position, uploaded_file in enumerate(uploaded_files):
        name = uploaded_file.name
        if progress:
            progress(position, total, f"Processing {name} ({position + 1}/{total})...")

        if result.stopped:
            result.skipped.append((name, "not processed: indexing stopped early"))
            continue

        fingerprint = file_fingerprint(uploaded_file)
        if fingerprint in known:
            reason = "unchanged since last indexed" if known[fingerprint] == name                 else f"same content already indexed as {known[fingerprint]}"
            result.skipped.append((name, reason))
            continue

        try:
            # May be empty (scanned PDF); its page images are still indexed below
            chunks, _ = extract_text_hierarchically(uploaded_file)
            chunks = [chunk for chunk in chunks if chunk.content.strip()]
            for chunk in chunks:
                chunk.metadata['source'] = name
            images = pdf_to_images(uploaded_file)

            text_vectors = embed_texts_func([chunk.content for chunk in chunks]) if chunks else []
            image_vectors = embed_images_func(images) if images else []
            if len(text_vectors) != len(chunks) or len(image_vectors) != len(images):
                raise RuntimeError("embedding count does not match chunk/page count")
        except QuotaExceededError as e:
            result.failed.append((name, str(e)))
            result.stopped = str(e)
            continue
        except Exception as e:
            print(f"Error processing {name}: {e}")
            result.failed.append((name, f"{type(e).__name__}: {e}"))
            continue

        for chunk, vector in zip(chunks, text_vectors):
            result.embeddings.append({"embedding": vector, "doc_id": chunk.id, "content_type": "hierarchical_text"})
            result.docs_info.append({
                "doc_id": chunk.id,
                "source": name,
                "file_hash": fingerprint,
                "content_type": "hierarchical_text",
                "content": chunk.content,
                "level": chunk.level,
                "parent_id": chunk.parent_id,
                "children_ids": chunk.children_ids,
                "metadata": chunk.metadata,
                "start_page": chunk.start_page,
                "preview": chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
            })

        for page_num, (image, vector) in enumerate(zip(images, image_vectors), 1):
            page_id = f"{name}_page_{page_num}"
            path = page_image_path(name, page_num)
            image.save(path)
            result.embeddings.append({"embedding": vector, "doc_id": page_id, "content_type": "image"})
            result.docs_info.append({
                "doc_id": page_id,
                "source": name,
                "file_hash": fingerprint,
                "content_type": "image",
                "page": page_num,
                "preview": path,
            })

        result.chunks.extend(chunks)
        result.indexed.append(name)
        known[fingerprint] = name

    if progress:
        progress(total, total, "Done")
    return result

def page_image_path(source: str, page: int) -> str:
    """Where the rendered image of a PDF page is saved (see process_documents_hierarchically)."""
    return os.path.join(DATA_DIR, f"{source}_page_{page}.png")
