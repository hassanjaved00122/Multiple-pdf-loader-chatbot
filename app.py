import gc
import os
import re
import shutil
import stat
import tempfile
import warnings
import logging
from pathlib import Path

# 1. Standard Python warnings ignore karein
warnings.filterwarnings("ignore")

# 2. Transformers library ke internal logs hide karein
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
try:
    from transformers import logging as tf_logging
    tf_logging.set_verbosity_error()
except ImportError:
    pass

# 3. HTTPX (Mistral API calls) ke extra INFO logs band karein
logging.getLogger("httpx").setLevel(logging.WARNING)

import streamlit as st
from dotenv import load_dotenv

# LangChain Imports
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Reranker Imports
from flashrank import Ranker

load_dotenv()

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

# ==========================================
# 🎨 STREAMLIT PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="AI Document Assistant", page_icon="🧠", layout="wide")
st.title("🧠 AI Document Assistant (RAG)")
st.caption("Chat with your documents using Mistral AI & Advanced Retrieval")

# ==========================================
# 🛠️ SESSION STATE INITIALIZATION
# ==========================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rerank_retriever" not in st.session_state:
    st.session_state.rerank_retriever = None
if "is_doc_loaded" not in st.session_state:
    st.session_state.is_doc_loaded = False

# ==========================================
# 🤖 MODELS & PROMPTS SETUP
# ==========================================
@st.cache_resource
def get_models():
    model = ChatMistralAI(model_name="mistral-small-latest", temperature=0.1)
    embed = MistralAIEmbeddings(model="mistral-embed")
    return model, embed

model, embed = get_models()

universal_rewrite_prompt = ChatPromptTemplate.from_template(
    """You are an expert AI search optimizer. Your task is to convert the user's question into an effective search query for a document retrieval system.
    
    Rules:
    1. If the user asks for a general summary of the documents (e.g., "tell me about the pdfs", "summarize files"), output broad search keywords like: "introduction overview abstract summary main topic conclusion".
    2. For specific questions, extract the core technical terms and key entities.
    3. Do NOT remove intent words if they completely change the meaning of the query.
    4. ONLY output the optimized search string without any explanation.

    Original User Query: {question}
    Optimized Search Query:"""
)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an intelligent AI assistant capable of analyzing multiple documents.
    Directives:
    1. Answer the user's query using ONLY the provided context from the uploaded documents.
    2. Context may contain information from multiple files. Clearly distinguish or compare information between files when asked.
    3. When referencing information, mention which document/file it came from if relevant.
    4. If the exact answer is not explicitly written, use logical reasoning based on the context. Never use outside knowledge."""),
    ("human", """Previous Conversation History:
{chat_history}
        
Context from Uploaded Files:
{context}
        
User Query: {question}""")
])

query_rewriter = universal_rewrite_prompt | model | StrOutputParser()
parser = StrOutputParser()

# ==========================================
# 🧹 HELPER FUNCTIONS
# ==========================================
def clean_text(text):
    if not text:
        return ""
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def format_chat_history(history):
    if not history:
        return "No previous history."
    return "\n\n".join([f"User: {u}\nAI: {a}" for u, a in history[-3:]])

def format_doc(docs):
    if not docs:
        return ""
    formatted_chunks = []
    for d in docs:
        source_path = d.metadata.get("source", "Unknown File")
        file_name = os.path.basename(source_path)
        formatted_chunks.append(f"📄 [Document: {file_name}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)

def remove_readonly(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)

# ==========================================
# 📁 SIDEBAR: FILE UPLOAD & PROCESSING
# ==========================================
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload files (PDF, DOCX, TXT, CSV, JSON, MD)", 
        type=["pdf", "docx", "txt", "csv", "json", "md"], 
        accept_multiple_files=True
    )
    
    if st.button("🚀 Process Documents", type="primary"):
        if uploaded_files:
            with st.status("🔄 Processing Documents...", expanded=True) as status:
                temp_dir = tempfile.mkdtemp()
                try:
                    docs = []
                    st.write("📥 Saving files temporarily...")
                    for uploaded_file in uploaded_files:
                        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_file_path, "wb") as f:
                            f.write(uploaded_file.read())
                        
                        ext = Path(temp_file_path).suffix.lower()
                        loaders = {
                            ".pdf": PyPDFLoader,
                            ".docx": Docx2txtLoader, 
                            ".txt": TextLoader,
                            ".csv": CSVLoader, 
                            ".md": UnstructuredMarkdownLoader,
                            ".json": TextLoader
                        }
                        
                        if ext in loaders:
                            st.write(f"📄 Loading `{uploaded_file.name}`...")
                            loader = loaders[ext](temp_file_path)
                            docs.extend(loader.load())
                            
                    st.write("🧹 Cleaning & Chunking Data...")
                    for page in docs:
                        page.page_content = clean_text(page.page_content)
                        
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=300)
                    chunks = text_splitter.split_documents(docs)
                    
                    st.write("🧠 Generating Vector Database (Chroma)...")
                    # Streamlit Cloud read-only fix: system temp directory path
                    db_dir = os.path.join(tempfile.gettempdir(), "chroma_db")
                    st.session_state.rerank_retriever = None
                    gc.collect()
                    
                    if os.path.exists(db_dir):
                        try:
                            shutil.rmtree(db_dir, onerror=remove_readonly)
                        except Exception:
                            pass
                    
                    vector_db = Chroma.from_documents(chunks, embed, persist_directory=db_dir)
                    
                    st.write("⚙️ Setting up BM25 & Ensemble Retrievers...")
                    base_retriever = vector_db.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 20, "fetch_k": 50, "lambda_mult": 0.5}
                    )
                    bm25_retriever = BM25Retriever.from_documents(chunks)
                    bm25_retriever.k = 20
                    
                    ensemble_retriever = EnsembleRetriever(
                        retrievers=[bm25_retriever, base_retriever],
                        weights=[0.5, 0.5]
                    )
                    
                    st.write("⚡ Initializing FlashRank Reranker...")
                    compressor = FlashrankRerank(client=Ranker(), top_n=20)
                    st.session_state.rerank_retriever = ContextualCompressionRetriever(
                        base_compressor=compressor,
                        base_retriever=ensemble_retriever
                    )
                    st.session_state.is_doc_loaded = True
                    
                    status.update(label="✅ Documents Processed Successfully!", state="complete", expanded=False)
                    
                except Exception as e:
                    status.update(label="❌ Error in Processing", state="error", expanded=True)
                    st.error(f"Error: {e}")
                finally:
                    # Clean up temporary upload files
                    shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            st.warning("⚠️ Please upload files first.")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# ==========================================
# 💬 MAIN CHAT INTERFACE
# ==========================================

# Display Chat History
for user_msg, ai_msg in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(user_msg)
    with st.chat_message("assistant"):
        st.write(ai_msg)

# Chat Input
if user_query := st.chat_input("Ask a question about your documents..."):
    with st.chat_message("user"):
        st.write(user_query)
        
    with st.chat_message("assistant"):
        if not st.session_state.is_doc_loaded or st.session_state.rerank_retriever is None:
            # GENERAL CHAT MODE (No files uploaded or initialized)
            with st.status("🧠 Thinking (General Mode)...", expanded=True) as status:
                st.write("Generating answer...")
                general_prompt = ChatPromptTemplate.from_messages([
                    ("system", "Previous History:\n{chat_history}"),
                    ("human", "{question}")
                ])
                chain = general_prompt | model | parser
                response = chain.invoke({
                    "question": user_query,
                    "chat_history": format_chat_history(st.session_state.chat_history)
                })
                status.update(label="✅ Answer Generated", state="complete", expanded=False)
            
            st.write(response)
            st.session_state.chat_history.append((user_query, response))
            
        else:
            # RAG MODE (Files uploaded)
            with st.status("⚙️ Analyzing Query & Searching Documents...", expanded=True) as status:
                # Step 1: Rewrite Query
                st.write("📝 Rewriting query for better results...")
                optimized_query = query_rewriter.invoke({"question": user_query})
                st.caption(f"*Optimized:* `{optimized_query}`")
                
                # Step 2: Retrieve & Rerank (Safe Access Check)
                st.write("🔎 Searching Vector DB & BM25...")
                retrieved_docs = st.session_state.rerank_retriever.invoke(optimized_query)
                st.write(f"⚡ Reranking Top Documents (Found {len(retrieved_docs)} chunks)...")
                formatted_context = format_doc(retrieved_docs)
                
                # Step 3: Generate Response
                st.write("✍️ Generating final answer...")
                rag_chain = rag_prompt | model | parser
                response = rag_chain.invoke({
                    "question": user_query,
                    "context": formatted_context,
                    "chat_history": format_chat_history(st.session_state.chat_history)
                })
                
                status.update(label="✅ Search & Generation Complete!", state="complete", expanded=False)
            
            st.write(response)
            st.session_state.chat_history.append((user_query, response))