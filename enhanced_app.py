# enhanced_app.py (UPDATED VERSION WITH RATE LIMITING DISPLAY)
# Add these modifications to your existing enhanced_app.py

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import os

# Import enhanced modules with rate limiting
from embedding_rate_limit import (
    embed_images,
    embed_texts,
    get_query_embedding,
    get_rate_limiter_stats,
    rerank_texts,
)
from enhanced_documents_utils import (
    load_embeddings_and_info,
    save_hierarchical_embeddings_and_info,
    process_documents_hierarchically,
    page_image_path,
)
from rate_limiter import QuotaExceededError
from retrieval import retrieve, cited_numbers
from search import answer_with_citations

# Load session state with hierarchical support
if 'faiss_index' not in st.session_state:
    index, docs_info, relationships = load_embeddings_and_info()
    st.session_state.faiss_index = index
    st.session_state.docs_info = docs_info
    st.session_state.chunk_relationships = relationships

if 'embedding_buffer' not in st.session_state:
    st.session_state.embedding_buffer = []

st.set_page_config(page_title="Enhanced Multimodal RAG", layout="wide")
st.title("🚀 Enhanced Multimodal RAG with Hierarchical Chunking")

# ADD THIS: App status and rate limiting info
col1, col2 = st.columns([3, 1])
with col1:
    st.success("✅ App is running! All systems operational.")
with col2:
    # Display rate limiter stats
    try:
        stats = get_rate_limiter_stats()
        remaining = stats['remaining_calls']
        total = stats['max_calls']
        
        if remaining > 20:
            st.info(f"🚦 API Calls: {remaining}/{total} remaining")
        elif remaining > 10:
            st.warning(f"🚦 API Calls: {remaining}/{total} remaining")
        else:
            st.error(f"🚦 API Calls: {remaining}/{total} remaining")
            
    except Exception:
        st.info("🚦 Rate limiter active")

# Add information about hierarchical chunking and rate limiting
with st.expander("ℹ️ About This Enhanced System"):
    st.markdown("""
    **Hierarchical Chunking** follows your documents' headings:
    - **Level 0**: Entire document
    - **Level 1, 2, ...**: Sections and subsections, one level per heading depth
    - **Pieces**: long sections are also split into overlapping passages one level below

    **Answering**: each question searches the index, reranks the matches with Cohere Rerank,
    and answers from the top passages and page images, citing them as [1], [2], ...

    **Rate Limiting**: Cohere trial keys are rate limited. Embedding calls wait for quota;
    reranking (10 calls/minute on trial keys) is skipped when its quota is used up.
    """)

tab1, tab2, tab3 = st.tabs(["📚 Index Documents", "🔍 Search", "📊 Hierarchical Analysis"])

# ------------------- Tab 1: Enhanced Indexing ------------------- #
with tab1:
    st.header("Index Your Documents with Hierarchical Chunking")
    
    # Display rate limit warning for document processing
    try:
        stats = get_rate_limiter_stats()
        if stats['remaining_calls'] < 10:
            st.warning("⚠️ Low API quota remaining. Document processing may be slow due to rate limiting.")
    except Exception:
        pass
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_files = st.file_uploader(
            "Upload PDF Reports", 
            type=["pdf"], 
            accept_multiple_files=True,
            help="Upload PDFs to create hierarchical chunks that preserve document structure"
        )
    
    with col2:
        use_hierarchical = st.checkbox(
            "Use Hierarchical Chunking", 
            value=True,
            help="Enable structure-aware chunking for better context preservation"
        )
    
    if uploaded_files and st.button("🔄 Process Documents", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_files = len(uploaded_files)
        
        if use_hierarchical:
            # Use enhanced hierarchical processing with rate limiting
            status_text.text("Using hierarchical chunking with rate limiting for API calls...")
            
            def show_progress(done, total, message):
                progress_bar.progress(done / total if total else 1.0)
                status_text.text(message)

            try:
                result = process_documents_hierarchically(
                    uploaded_files,
                    embed_texts,
                    embed_images,
                    existing_docs_info=st.session_state.docs_info,
                    progress=show_progress,
                )

                # Save the files that were fully embedded, even if a later one failed
                if result.embeddings:
                    save_hierarchical_embeddings_and_info(
                        result.embeddings,
                        result.chunks,
                        result.docs_info
                    )

                    # Update session state
                    index, docs_info, relationships = load_embeddings_and_info()
                    st.session_state.faiss_index = index
                    st.session_state.docs_info = docs_info
                    st.session_state.chunk_relationships = relationships

                if result.indexed:
                    st.success(f"✅ Indexed {len(result.indexed)} file(s): {', '.join(result.indexed)}")
                for name, reason in result.skipped:
                    st.info(f"⏭️ Skipped {name}: {reason}")
                for name, error in result.failed:
                    if not result.stopped or error != result.stopped:
                        st.error(f"❌ {name} was not indexed: {error}")
                if result.stopped:
                    st.error(f"🛑 Indexing stopped: {result.stopped}")

                if result.chunks:
                    # Show chunking statistics
                    level_counts = {}
                    for chunk in result.chunks:
                        level_counts[chunk.level] = level_counts.get(chunk.level, 0) + 1

                    st.info(f"Created {len(result.chunks)} hierarchical chunks across {len(level_counts)} levels")

                    # Display level distribution
                    df_levels = pd.DataFrame(
                        list(level_counts.items()),
                        columns=['Level', 'Count']
                    )
                    st.bar_chart(df_levels.set_index('Level'))

            except Exception as e:
                st.error(f"Error during processing: {e}")
            
        else:
            # Use original processing method
            status_text.text("Using standard chunking...")
            st.warning("Standard chunking selected. For better results, enable hierarchical chunking.")

# ------------------- Tab 2: Search with citations ------------------- #
def escape_markdown_dollars(text):
    """Streamlit renders $...$ as LaTeX; amounts like $4.2 billion must stay literal."""
    return text.replace("$", r"\$")


with tab2:
    st.header("🤖 Ask Your Documents")
    
    # Show rate limit status for search
    try:
        stats = get_rate_limiter_stats()
        if stats['remaining_calls'] < 5:
            st.warning("⚠️ Very low API quota. Search may trigger rate limiting delays.")
    except Exception:
        pass
    
    # Search configuration
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "Enter your query", 
            placeholder="e.g., What are the main findings about revenue growth?",
            help="The answer is built from several passages and page images, and cites them by number."
        )
    
    with col2:
        search_mode = st.selectbox(
            "Search Mode",
            ["Hierarchical", "Standard"],
            help=(
                "Hierarchical: when a matching passage is part of a longer section, "
                "the model reads the whole section. Standard: only the matching passages."
            )
        )
    
    if query:
        if st.session_state.faiss_index is None:
            st.warning("⚠️ No documents indexed yet. Please upload and process documents first.")
        else:
            quota_error = None
            with st.spinner("🔍 Searching and reranking..."):
                try:
                    sources = retrieve(
                        query,
                        st.session_state.faiss_index,
                        st.session_state.docs_info,
                        get_query_embedding,
                        rerank_texts,
                        mode=search_mode.lower(),
                        top_k=5,
                    )
                except QuotaExceededError as e:
                    sources, quota_error = [], str(e)
            
            if quota_error:
                st.error(f"🛑 {quota_error}")
            elif not sources:
                st.warning("🔍 No relevant results found. Try rephrasing your query.")
            else:
                with st.spinner("🧠 Generating answer..."):
                    answer = answer_with_citations(query, sources)
                
                st.markdown("### 🎯 Answer")
                st.markdown(escape_markdown_dollars(answer))
                
                cited = cited_numbers(answer, sources)
                text_sources = [s for s in sources if s.content_type == "text"]
                if text_sources and all(s.rerank_score is None for s in text_sources):
                    st.caption("Reranking was unavailable (rate limit or error); sources are in vector-search order.")
                
                st.markdown("### 📄 Sources")
                for source in sources:
                    status = "✅ cited" if source.number in cited else "not cited"
                    with st.expander(f"[{source.number}] {source.label()} · {status}"):
                        if source.rerank_score is not None:
                            st.caption(f"Rerank relevance: {source.rerank_score:.3f} · vector distance: {source.distance:.3f}")
                        else:
                            st.caption(f"Vector distance: {source.distance:.3f} (lower is closer)")
                        
                        if source.content_type == "image":
                            if source.image_path and os.path.exists(source.image_path):
                                st.image(source.image_path, width=600)
                        else:
                            text = source.text
                            st.text(text[:1500] + ("..." if len(text) > 1500 else ""))
                            if source.start_page is not None:
                                page_image = page_image_path(source.source, source.start_page)
                                if os.path.exists(page_image):
                                    st.image(page_image, caption=f"Page {source.start_page}", width=600)

# ------------------- Tab 3: Hierarchical Analysis ------------------- #
with tab3:
    st.header("📊 Hierarchical Document Analysis")
    
    if not st.session_state.docs_info:
        st.info("📚 No documents indexed yet. Upload documents to see hierarchical analysis.")
    else:
        # Filter hierarchical chunks
        hierarchical_docs = [doc for doc in st.session_state.docs_info if doc.get('content_type') == 'hierarchical_text']
        
        if not hierarchical_docs:
            st.warning("⚠️ No hierarchical chunks found. Enable hierarchical chunking when processing documents.")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Chunk Level Distribution")
                level_counts = {}
                for doc in hierarchical_docs:
                    level = doc.get('level', 0)
                    level_counts[level] = level_counts.get(level, 0) + 1
                
                if level_counts:
                    fig, ax = plt.subplots()
                    levels = list(level_counts.keys())
                    counts = list(level_counts.values())
                    ax.bar([f"Level {l}" for l in levels], counts)
                    ax.set_title("Distribution of Chunks by Hierarchy Level")
                    ax.set_xlabel("Hierarchy Level")
                    ax.set_ylabel("Number of Chunks")
                    st.pyplot(fig)
            
            with col2:
                st.subheader("🏗️ Document Structure")
                # Show document structure
                sources = {}
                for doc in hierarchical_docs:
                    source = doc.get('source', 'Unknown')
                    level = doc.get('level', 0)
                    if source not in sources:
                        sources[source] = {}
                    sources[source][level] = sources[source].get(level, 0) + 1
                
                for source, levels in sources.items():
                    st.write(f"**📄 {source}**")
                    for level, count in sorted(levels.items()):
                        st.write(f"  - Level {level}: {count} chunks")
            
            st.subheader("🔍 Explore Hierarchical Structure")
            
            # Document selector
            available_sources = list(set(doc.get('source', 'Unknown') for doc in hierarchical_docs))
            selected_source = st.selectbox("Select Document", available_sources)
            
            if selected_source:
                # Show hierarchical structure for selected document
                source_docs = [doc for doc in hierarchical_docs if doc.get('source') == selected_source]
                
                # Group by level
                levels = {}
                for doc in source_docs:
                    level = doc.get('level', 0)
                    if level not in levels:
                        levels[level] = []
                    levels[level].append(doc)
                
                for level in sorted(levels.keys()):
                    with st.expander(f"Level {level} ({len(levels[level])} chunks)"):
                        for doc in levels[level][:5]:  # Show first 5 chunks
                            title = doc.get('metadata', {}).get('title', f"Chunk {doc.get('doc_id', '')[:8]}")
                            preview = doc.get('preview', '')[:200]
                            st.write(f"**{title}**")
                            st.write(f"{preview}...")
                            st.write("---")

# ------------------- Enhanced Sidebar with Rate Limiting Stats ------------------- #
with st.sidebar:
    st.header("📊 Enhanced Index Stats")
    
    # Rate limiting status
    st.subheader("🚦 API Rate Limiting")
    try:
        stats = get_rate_limiter_stats()
        remaining = stats['remaining_calls']
        total = stats['max_calls']
        used_percentage = ((total - remaining) / total) * 100
        
        st.metric("Remaining API Calls", f"{remaining}/{total}")
        st.progress(used_percentage / 100)
        
        if remaining < 10:
            st.warning("⚠️ Low quota - operations will be slower")
        elif remaining < 30:
            st.info("ℹ️ Moderate quota remaining")
        else:
            st.success("✅ Good quota available")
            
    except Exception as e:
        st.error(f"Rate limiter error: {e}")
    
    if st.session_state.faiss_index is not None and st.session_state.docs_info:
        total_items = len(st.session_state.docs_info)
        st.metric("Total Indexed Items", total_items)
        
        # Content type distribution
        content_types = [doc.get("content_type", "unknown") for doc in st.session_state.docs_info]
        type_counts = pd.Series(content_types).value_counts()
        
        st.subheader("Content Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%')
        ax.set_title("Content Type Distribution")
        st.pyplot(fig)
        
        # Hierarchical stats
        hierarchical_docs = [doc for doc in st.session_state.docs_info if doc.get('content_type') == 'hierarchical_text']
        if hierarchical_docs:
            st.subheader("Hierarchical Stats")
            levels = [doc.get('level', 0) for doc in hierarchical_docs]
            avg_level = sum(levels) / len(levels) if levels else 0
            max_level = max(levels) if levels else 0
            
            st.metric("Hierarchical Chunks", len(hierarchical_docs))
            st.metric("Average Level", f"{avg_level:.1f}")
            st.metric("Max Depth", max_level)
        
        # Clear data option
        st.subheader("🗑️ Data Management")
        if st.button("Clear All Data", type="secondary"):
            try:
                # Clear all data files
                for file_name in ["faiss.index", "docs_info.pkl", "chunk_relationships.pkl"]:
                    file_path = os.path.join("data", file_name)
                    if os.path.exists(file_path):
                        os.remove(file_path)
                
                # Reset session state
                st.session_state.faiss_index = None
                st.session_state.docs_info = []
                st.session_state.chunk_relationships = {}
                
                st.success("✅ All data cleared successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error clearing data: {e}")
    else:
        st.write("📝 No documents indexed yet.")
        st.write("Upload documents to see statistics.")

# Footer
st.markdown("---")
st.markdown("🚀 **Enhanced Multimodal RAG** - Powered by Hierarchical Chunking & Rate Limiting")