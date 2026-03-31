"""
AI Tutor for NCERT Class 8 Science
Streamlit-based chat interface with RAG pipeline
"""

import streamlit as st
import json
import os
import numpy as np
from pathlib import Path
from typing import List, Dict
import time

# Core imports
from sentence_transformers import SentenceTransformer
import faiss

# Page configuration
st.set_page_config(
    page_title="Class 8 Science Tutor",
    page_icon="📚",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .response-box {
        background-color: #f0f8ff;
        border-left: 4px solid #1f77b4;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .source-box {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    .error-box {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None

if 'chunk_mapping' not in st.session_state:
    st.session_state.chunk_mapping = {}

if 'embedding_model' not in st.session_state:
    st.session_state.embedding_model = None

@st.cache_resource
def load_faiss_index():
    """Load FAISS index and chunk mapping from disk."""
    try:
        if os.path.exists("science_faiss.index"):
            index = faiss.read_index("science_faiss.index")
            with open("chunk_mapping.json", 'r', encoding='utf-8') as f:
                # Convert string keys back to int
                chunk_mapping = json.load(f)
                chunk_mapping = {int(k): v for k, v in chunk_mapping.items()}
            return index, chunk_mapping
    except Exception as e:
        st.error(f"Error loading FAISS index: {e}")
    return None, {}

@st.cache_resource
def load_embedding_model():
    """Load sentence-transformer embedding model."""
    try:
        return SentenceTransformer('all-MiniLM-L6-v2')
    except Exception as e:
        st.error(f"Error loading embedding model: {e}")
    return None

class RAGRetriever:
    """Retrieve relevant chunks using FAISS."""
    def __init__(self, faiss_index, chunk_mapping, embedding_model, top_k=5):
        self.index = faiss_index
        self.chunk_mapping = chunk_mapping
        self.embedding_model = embedding_model
        self.top_k = top_k
    
    def retrieve(self, query: str) -> List[Dict]:
        """Retrieve top-k relevant chunks."""
        if not self.index or not self.embedding_model:
            return []
        
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)[0]
        query_embedding = np.array([query_embedding]).astype('float32')
        
        distances, indices = self.index.search(query_embedding, self.top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            chunk_id = int(idx)
            if chunk_id in self.chunk_mapping:
                item = self.chunk_mapping[chunk_id].copy()
                item['similarity_score'] = float(1 / (1 + distance))
                results.append(item)
        
        return results

def generate_rag_response(question: str, retrieved_chunks: List[Dict]) -> str:
    """Generate specific, direct answer based on retrieved context."""
    if not retrieved_chunks:
        return "I'm focused on NCERT Class 8 Science. Could you please rephrase your question to relate to topics like Biology, Chemistry, or Physics?"
    
    # Extract the most relevant chunk (highest similarity)
    primary_chunk = retrieved_chunks[0]
    
    # Build a comprehensive answer from the top chunks
    answer_parts = []
    
    # Synthesize the most relevant content
    primary_text = primary_chunk['text']
    
    # Clean and format the response
    # Remove excessive whitespace and make it readable
    sentences = [s.strip() for s in primary_text.replace('\n', ' ').split('.') if s.strip()]
    
    # Take the first 2-3 sentences that form a coherent answer
    key_content = '. '.join(sentences[:3]) + '.'
    
    answer_parts.append(key_content)
    
    # Add supplementary information from other chunks
    if len(retrieved_chunks) > 1:
        supplementary = retrieved_chunks[1].get('text', '')
        if supplementary:
            supp_sentences = [s.strip() for s in supplementary.replace('\n', ' ').split('.') if s.strip()]
            if supp_sentences:
                answer_parts.append("\n\n**Additional Context:**\n")
                answer_parts.append('. '.join(supp_sentences[:2]) + '.')
    
    # Combine answer
    response = ''.join(answer_parts)
    
    # Ensure response is specific and complete
    if len(response) < 50:
        # If answer is too short, add more details
        all_text = ' '.join([chunk['text'][:200] for chunk in retrieved_chunks[:2]])
        sentences = [s.strip() for s in all_text.replace('\n', ' ').split('.') if s.strip() and len(s.strip()) > 20]
        response = '. '.join(sentences[:3]) + '.'
    
    return response

def log_interaction(question: str, answer: str, sources: List[Dict]):
    """Log user interactions."""
    st.session_state.conversation_history.append({
        'timestamp': time.time(),
        'question': question,
        'answer': answer,
        'sources': sources
    })

# Main UI
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<h1 class="main-header">📚 Class 8 Science AI Tutor</h1>', unsafe_allow_html=True)
with col2:
    if st.button("📥 Download Chat History"):
        if st.session_state.conversation_history:
            history_json = json.dumps(st.session_state.conversation_history, indent=2)
            st.download_button(
                label="Download JSON",
                data=history_json,
                file_name="tutor_chat_history.json",
                mime="application/json"
            )

st.markdown("---")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Tutor Settings")
    
    top_k = st.slider("Number of sources to retrieve", 1, 10, 5)
    temperature = st.slider("Answer creativity (0=factual, 1=creative)", 0.0, 1.0, 0.7)
    max_tokens = st.slider("Max answer length", 100, 500, 256)
    
    st.markdown("---")
    st.header("📊 Session Stats")
    st.metric("Questions Asked", len(st.session_state.conversation_history))
    
    if st.session_state.conversation_history:
        st.markdown("**Latest Question:**")
        st.caption(st.session_state.conversation_history[-1]['question'][:50] + "...")
    
    st.markdown("---")
    st.header("ℹ️ About")
    st.info("""
    This AI Tutor helps Class 8 students understand Science concepts:
    - **Biology**: Life processes, reproduction, health
    - **Chemistry**: Matter, reactions, acids/bases
    - **Physics**: Motion, forces, energy
    
    Uses RAG (Retrieval-Augmented Generation) for accurate, textbook-aligned responses.
    """)

# Load models
st.session_state.embedding_model = load_embedding_model()
faiss_index, chunk_mapping = load_faiss_index()

if faiss_index:
    st.session_state.faiss_index = faiss_index
    st.session_state.chunk_mapping = chunk_mapping
    retriever = RAGRetriever(faiss_index, chunk_mapping, st.session_state.embedding_model, top_k=top_k)
    system_ready = True
else:
    st.warning("⚠️ FAISS index not found. Please run the Jupyter notebook first to generate the index.")
    system_ready = False

# Main chat interface
st.markdown("**Ask your questions about Class 8 Science:**")

# Question input
user_question = st.text_input(
    "Your question:",
    placeholder="e.g., What is photosynthesis? How do cells divide? What are forces?",
    key="user_input"
)

col1, col2 = st.columns([4, 1])
with col1:
    ask_button = st.button("🔍 Get Answer", use_container_width=True)
with col2:
    clear_button = st.button("🗑️ Clear", use_container_width=True)

if clear_button:
    st.session_state.conversation_history = []
    st.rerun()

# Process question
if ask_button and user_question:
    if not system_ready:
        st.error("❌ System not ready. Please ensure FAISS index is loaded.")
    else:
        with st.spinner("🤔 Thinking..."):
            # Retrieve relevant chunks
            retrieved = retriever.retrieve(user_question)
            
            # Generate response
            answer = generate_rag_response(user_question, retrieved)
            
            # Log interaction
            log_interaction(user_question, answer, retrieved)
            
            # Display response
            st.markdown('<div class="response-box">', unsafe_allow_html=True)
            st.markdown("**Answer:**")
            st.markdown(answer)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display sources
            if retrieved:
                st.markdown("**📖 Source Material:**")
                for idx, source in enumerate(retrieved[:3], 1):
                    with st.expander(f"Source {idx}: {source['chapter']} (Relevance: {source['similarity_score']:.1%})"):
                        st.markdown(f"**Text:** {source['text']}")
                        st.caption(f"Chunk ID: {source['chunk_id']} | Tokens: {source.get('token_count', 'N/A')}")
            else:
                st.markdown('<div class="error-box">⚠️ No relevant sources found for this query.</div>', 
                           unsafe_allow_html=True)

# Display conversation history
if st.session_state.conversation_history:
    st.markdown("---")
    st.markdown("**💬 Conversation History:**")
    
    for idx, interaction in enumerate(st.session_state.conversation_history[-5:], 1):
        with st.expander(f"Q{idx}: {interaction['question'][:50]}..."):
            st.markdown(f"**Q:** {interaction['question']}")
            st.markdown(f"**A:** {interaction['answer'][:200]}...")
            if interaction['sources']:
                st.caption(f"Sources: {len(interaction['sources'])} chunks retrieved")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9rem;'>
    <p>NCERT Class 8 Science AI Tutor | Powered by RAG & Semantic Search</p>
    <p>For issues or feedback, please review the project documentation.</p>
</div>
""", unsafe_allow_html=True)
