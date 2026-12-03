# 📚 RAG Document Q&A Assistant

A beginner-friendly **Retrieval-Augmented Generation (RAG)** web application built with **Python, PyMuPDF, LangChain Text Splitters, Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB, Gemini API (`google-genai`), and Streamlit**.

Upload any PDF documents, ask questions in natural language, and receive grounded answers with exact **file name + page number** citations and similarity scores.

---

## ✨ Features

- **PDF Upload & Indexing:** Extracts text page-by-page with PyMuPDF (`fitz`), splits into overlapping chunks (`chunk_size=800`, `chunk_overlap=100`), embeds locally with `all-MiniLM-L6-v2`, and persists vectors in `./chroma_db`.
- **Top-4 Semantic Retrieval:** Finds the 4 most relevant chunks with cosine similarity scores.
- **Strict / Explain Mode Toggle:**
  - **Strict Mode:** Answers *only* from retrieved chunks and replies `"I don't know based on the documents."` when unsupported.
  - **Explain Mode:** Answers from retrieved chunks with citations, plus beginner-friendly explanations clearly labeled as general knowledge.
- **Sources Expander:** Inspect the exact retrieved chunks, file names, page numbers, and similarity scores under every answer.
- **Conversation Memory:** Keeps recent chat history so follow-up questions work naturally.
- **Offline Retrieval Benchmark (`evaluate.py`):** Evaluates Hit Rate@4, MRR@4, and Top-1 similarity across 30 test questions comparing chunk sizes `500`, `800`, and `1000`.

---

## 📁 Project Structure

```text
.
├── app.py              # Streamlit chat UI, sidebar upload, Strict/Explain toggle, Sources expander
├── ingest.py           # PDF text extraction, chunking, embedding, and ChromaDB storage
├── retriever.py        # Query embedding and top-k cosine similarity search
├── generator.py        # Prompt construction, conversation memory, and Gemini Flash API calls
├── evaluate.py         # 30-question retrieval benchmark comparing chunk sizes 500 / 800 / 1000
├── data/               # Uploaded PDFs and auto-generated sample evaluation PDF
├── requirements.txt    # Python dependencies
├── .env.example        # Template for GEMINI_API_KEY
├── .gitignore          # Keeps .env, venv, and local ChromaDB files out of Git
└── README.md
```

---

## 🚀 Setup & Run Commands (Windows PowerShell)

### 1. Create and activate a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3 -m venv venv && source venv/bin/activate`)*

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure your Gemini API key
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
   *(On macOS/Linux: `cp .env.example .env`)*
3. Open `.env` and replace `your_gemini_api_key_here` with your actual key.

### 4. Run the Streamlit app
```powershell
streamlit run app.py
```

### 5. Run the retrieval evaluation script (no API key required!)
```powershell
python evaluate.py
```
This auto-creates `data/sample_cs_rag_guide.pdf` (if missing) and compares chunk sizes `500`, `800`, and `1000` on 30 test questions. You can also upload `data/sample_cs_rag_guide.pdf` inside the Streamlit app to try Q&A right away!
