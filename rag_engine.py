"""
RAG Engine — Core Logic
=======================

This module implements the full Retrieval-Augmented Generation (RAG) pipeline.

HOW RAG WORKS (know this for your interview!):
-----------------------------------------------
Traditional LLMs only know what they were trained on.
RAG gives the LLM access to YOUR documents at query time.

Pipeline:
  1. Load PDF          → Extract raw text from pages
  2. Chunk text        → Split into small overlapping pieces
  3. Embed chunks      → Convert each chunk to a vector (list of numbers)
  4. Store in FAISS    → Build a searchable vector index
  5. Query time:
       a. Embed the question
       b. Find the most similar chunks (semantic search)
       c. Send chunks + question to LLM
       d. LLM generates a grounded answer

Tech Stack:
  - LangChain          : Orchestration framework
  - HuggingFace        : Free local embedding model (all-MiniLM-L6-v2)
  - FAISS              : Facebook AI Similarity Search (vector database)
  - Groq               : Free LLM API (Llama 3.1 8B)
"""

import os
import tempfile
from typing import List

from dotenv import load_dotenv

# LangChain — document loading
from langchain_community.document_loaders import PyPDFLoader

# LangChain — text splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain — embeddings (runs locally, no API key needed)
from langchain_huggingface import HuggingFaceEmbeddings

# LangChain — vector store
from langchain_community.vectorstores import FAISS

# LangChain — LLM (Groq free API)
from langchain_groq import ChatGroq

# LangChain — QA chain and prompts
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate

load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Template
# This tells the LLM HOW to answer — a key concept called "prompt engineering"
# ─────────────────────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    template="""You are an intelligent document assistant. Your job is to answer
questions accurately based ONLY on the provided context from the document.

Rules:
- Answer ONLY from the context below.
- If the answer is not contained in the context, strictly reply with: "I don't have enough information to answer that based on the document."
- Do not invent or hallucinate information.
- Be clear, concise, and helpful.
- If quoting, mention the page number if available.

Context from document:
{context}

User Question: {question}

Answer:""",
    input_variables=["context", "question"],
)


# ─────────────────────────────────────────────────────────────────────────────
# RAGEngine Class
# ─────────────────────────────────────────────────────────────────────────────
class RAGEngine:
    """
    End-to-end RAG pipeline for PDF question answering.

    Usage:
        engine = RAGEngine()
        engine.process_pdfs(["doc1.pdf", "doc2.pdf"])
        result = engine.query("What is the main topic?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(self):
        self._vectorstore = None
        self._qa_chain = None
        self.chunks_count = 0
        self.page_count = 0
        self.doc_name = None

        # ── Embedding Model ───────────────────────────────────────────────
        # all-MiniLM-L6-v2: lightweight 80MB model, 384-dim vectors
        # Converts text → vector so we can do semantic (meaning-based) search
        # Runs entirely on your CPU — no API key needed!
        self._embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},  # cosine similarity
        )

        # ── LLM (Groq — Free API) ─────────────────────────────────────────
        # Groq runs Llama 3.1 with extremely fast inference (free tier)
        # temperature=0.1 → more factual, less creative (good for Q&A)
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. "
                "Get a free key at https://console.groq.com and add it to .env"
            )

        self._llm = ChatGroq(
            api_key=groq_key,
            model_name="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=1024,
        )

    # ─────────────────────────────────────────────────────────────────────
    # PDF Processing
    # ─────────────────────────────────────────────────────────────────────
    def process_pdfs(self, pdf_paths: List[str], doc_names: List[str], chunk_size: int = 600, chunk_overlap: int = 80) -> dict:
        """
        Load multiple PDFs, chunk them, embed all chunks, and build a unified FAISS index.

        Args:
            pdf_paths   : List of absolute paths to the PDF files
            doc_names   : List of original filenames for metadata
            chunk_size  : Max characters per chunk (default 600)
            chunk_overlap: Overlap between chunks to preserve context (default 80)

        Returns:
            dict with "chunks" count and "pages" count
        """
        all_documents = []
        for path, name in zip(pdf_paths, doc_names):
            loader = PyPDFLoader(path)
            docs = loader.load()
            # Inject document name into metadata so we know where it came from
            for doc in docs:
                doc.metadata["source_doc"] = name
            all_documents.extend(docs)
            
        self.page_count = len(all_documents)

        # Step 2: Split into overlapping chunks
        # RecursiveCharacterTextSplitter tries to split on paragraphs → sentences → words
        # so chunks stay semantically meaningful
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(all_documents)
        self.chunks_count = len(chunks)

        # Step 3 & 4: Embed chunks + build FAISS index
        # FAISS stores all vectors and enables fast nearest-neighbor search
        self._vectorstore = FAISS.from_documents(chunks, self._embeddings)

        # Step 5: Build QA retrieval chain
        # "stuff" chain type → stuffs all retrieved chunks into the prompt
        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},  # retrieve top-5 most relevant chunks
        )

        self._qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self._llm,
            retriever=retriever,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": RAG_PROMPT},
        )

        return {"chunks": self.chunks_count, "pages": self.page_count}

    # ─────────────────────────────────────────────────────────────────────
    # Querying
    # ─────────────────────────────────────────────────────────────────────
    def query(self, question: str, chat_history: list = None) -> dict:
        """
        Run a question through the full RAG pipeline.

        Pipeline at query time:
          1. Embed the question → query vector
          2. FAISS similarity search → top-5 relevant chunks
          3. Chunks + question → LLM prompt
          4. LLM generates grounded answer

        Returns:
            {
              "answer"  : str   — LLM-generated answer
              "sources" : list  — retrieved chunks with page numbers and scores
            }
        """
        if chat_history is None:
            chat_history = []

        if not self.is_ready():
            return {
                "answer": "⚠️ Please upload a PDF document first.",
                "sources": [],
            }

        # Get the actual distance scores for the raw question (L2 distance from FAISS)
        # Lower distance = more similar
        docs_and_scores = self._vectorstore.similarity_search_with_score(question, k=5)
        score_map = {doc.page_content: score for doc, score in docs_and_scores}

        result = self._qa_chain.invoke({"question": question, "chat_history": chat_history})

        # De-duplicate sources by content
        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            snippet = doc.page_content[:300]
            if snippet not in seen:
                seen.add(snippet)
                score = score_map.get(doc.page_content, 0.0)
                sources.append(
                    {
                        "content": doc.page_content,
                        "page": int(doc.metadata.get("page", 0)) + 1,  # 0→1 indexed
                        "doc_name": doc.metadata.get("source_doc", "Unknown"),
                        "score": round(float(score), 4) # Lower is better in FAISS L2
                    }
                )

        return {"answer": result["answer"], "sources": sources}

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────
    def is_ready(self) -> bool:
        """Returns True if a document has been processed and the index is built."""
        return self._qa_chain is not None

    def reset(self):
        """Clear the current index to load a new document."""
        self._vectorstore = None
        self._qa_chain = None
        self.chunks_count = 0
        self.page_count = 0
        self.doc_name = None

    def stats(self) -> dict:
        return {
            "ready": self.is_ready(),
            "chunks": self.chunks_count,
            "pages": self.page_count,
            "doc": self.doc_name,
        }
