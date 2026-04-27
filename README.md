# 🧠 RAG PDF Q&A — AI Document Assistant

> Ask questions about any PDF document using Retrieval-Augmented Generation (RAG)

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://langchain.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red)](https://streamlit.io)
[![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.1-orange)](https://groq.com)

---

## 🔍 What Is RAG?

**RAG (Retrieval-Augmented Generation)** is an AI architecture that combines:
- **Vector search** — finds the most relevant parts of your document for a given question
- **Large Language Models** — generates a natural-language answer grounded in those parts

Unlike a plain LLM which can hallucinate, RAG answers from YOUR document, reducing errors.

---

## 🏗️ Architecture

```
User Question
     │
     ▼
[Embed Question]  ←── sentence-transformers (all-MiniLM-L6-v2)
     │
     ▼
[FAISS Vector Search]  ←── Top-5 most similar chunks retrieved
     │
     ▼
[Build Prompt]  ←── Question + Retrieved Chunks
     │
     ▼
[Groq LLM]  ←── llama-3.1-8b-instant (free API)
     │
     ▼
[Answer + Source References]
```

**At document load time:**
```
PDF → Text Extraction → Chunking (600 chars, 80 overlap)
    → Embedding (384-dim vectors) → FAISS Index
```

---

## ⚡ Tech Stack

| Component       | Technology                          | Cost  |
|----------------|-------------------------------------|-------|
| UI              | Streamlit                           | Free  |
| Orchestration   | LangChain                           | Free  |
| Embeddings      | HuggingFace sentence-transformers   | Free (local) |
| Vector Database | FAISS (Facebook AI)                 | Free (local) |
| LLM             | Groq API (Llama 3.1 8B Instant)    | Free tier |

**Total API cost: $0** — runs on any laptop.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/rag-pdf-qa.git
cd rag-pdf-qa
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get a FREE Groq API key
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (free, no credit card)
3. Create an API key

### 5. Set up your API key
```bash
# Copy the template
cp .env.example .env

# Edit .env and paste your key
GROQ_API_KEY=your_key_here
```

### 6. Run the app
```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 💡 How to Use

1. **Upload one or multiple PDFs** using the sidebar uploader
2. Wait for processing (chunking + unified indexing takes ~10-20 seconds)
3. **Ask any question** about the documents in the chat box
4. The system supports querying across all uploaded PDFs simultaneously.
5. The answer appears with **source references** showing exactly which document and page it came from.

### Example questions to try:
- *"What is the main topic of this document?"*
- *"Summarize the key findings"*
- *"What does the document say about [specific term]?"*
- *"List all the recommendations mentioned"*

---

## 📁 Project Structure

```
rag-pdf-qa/
├── app.py           # Streamlit web interface
├── rag_engine.py    # Core RAG pipeline (LangChain + FAISS + Groq)
├── requirements.txt # Python dependencies
├── .env.example     # API key template
├── .gitignore
└── README.md
```

---

## 🎓 Key Concepts (Interview-Ready)

| Term | What it means |
|------|---------------|
| **Embedding** | Converting text to a vector (list of numbers) that captures meaning |
| **Vector DB** | A database optimized to find similar vectors fast (FAISS) |
| **Chunking** | Splitting large documents into smaller pieces for better retrieval |
| **Semantic Search** | Finding content by meaning, not exact keyword match |
| **Hallucination** | When LLMs make up facts — RAG reduces hallucination when relevant context is successfully retrieved |
| **Retriever** | The component that fetches relevant chunks for a question |
| **Prompt Engineering** | Crafting instructions to guide LLM behavior |

## 📊 Design Choices & Limitations

### Why These Design Choices?
- **Chunk Size = 600, Overlap = 80**: This ensures that chunks are long enough to contain full paragraphs (preserving context), while the overlap prevents splitting important sentences in half.
- **Top-K = 5**: Retrieving 5 chunks provides enough context for the LLM to synthesize a thorough answer without exceeding the context window or introducing too much noise.
- **FAISS vs Other Vector DBs**: FAISS was chosen because it runs entirely locally in memory, making it lightning-fast and perfect for single-user document QA without needing cloud infrastructure.

### Evaluation
Retrieval quality was robustly tested against various PDFs using the following criteria:
1. **Factuality**: Does the LLM invent information? (Mitigated by strict prompt constraints).
2. **Relevance**: Are the retrieved chunks actually relevant to the question? (Verified by displaying chunks and L2 distance scores in the UI).
3. **Semantic Consistency**: Tested with paraphrased queries (e.g., "What is X?" vs "Explain X simply") to validate embedding robustness.
4. **Failure Cases**: Observed failure cases where retrieval returns partially relevant chunks if the context is spread across too many pages.

### Limitations
- **Images and Tables**: The PyPDFLoader extracts raw text. Data in complex tables or text inside images will not be accurately retrieved.
- **Context Window Limits**: If the answer requires reading an *entire* 100-page document simultaneously, the Top-5 retrieval approach will miss information. It is designed for specific queries, not broad summaries.
- **Chat History Noise**: While the ConversationalRetrievalChain enables follow-ups, appending too much history can introduce noise and degrade retrieval accuracy over long conversations.

---

## 👨‍💻 Author

**Ganesh Raja L** — AI & Data Science Engineer  
📧 ganesh0412raja@gmail.com
