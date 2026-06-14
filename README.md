# 🌾 AgriSeva — AI Crop Advisory Bot

> An LLM-powered chatbot for Indian farmers, built with **Google Gemini API**, **FastAPI**, and **RAG (Retrieval-Augmented Generation)**.
> Extended from the AgriBot ML project by integrating modern AI stack.

---

## 🚀 Features

| Feature | Tech Used |
|---|---|
| AI-powered crop Q&A chat | Google Gemini 1.5 Flash |
| Retrieval-Augmented Generation (RAG) | Custom knowledge base + keyword retrieval |
| Crop recommendation from soil parameters | Gemini structured output (JSON) |
| Plant disease diagnosis | Prompt engineering |
| REST API backend | FastAPI + Pydantic |
| Interactive web frontend | Vanilla JS + CSS |

---

## 🛠️ Tech Stack

```
Backend:  Python · FastAPI · Google Gemini API · Pydantic
Frontend: HTML · CSS · Vanilla JavaScript
AI/LLM:   Google Gemini 1.5 Flash · Prompt Engineering · RAG
Tools:    Git · uvicorn · REST APIs
```

---

## 📁 Project Structure

```
agri-advisory-bot/
├── backend/
│   ├── main.py            # FastAPI app with 3 endpoints
│   ├── knowledge_base.py  # RAG knowledge chunks + retrieval
│   └── requirements.txt
├── frontend/
│   └── index.html         # Full chat UI
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/agri-advisory-bot
cd agri-advisory-bot/backend
pip install -r requirements.txt
```

### 2. Set API Key
```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
```
Get your free key at: https://aistudio.google.com/app/apikey

### 3. Run Backend
```bash
uvicorn main:app --reload
# API running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 4. Open Frontend
Open `frontend/index.html` in your browser.
Set `DEMO_MODE = false` in the JS to connect to your backend.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/chat` | RAG-powered crop advisory chat |
| POST | `/recommend-crop` | Crop recommendation from soil params |
| POST | `/disease-advisory` | Disease diagnosis from symptoms |
| GET  | `/health` | Health check |

### Example: Chat Request
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Best crop for clay soil in monsoon?", "soil_type": "Clay", "season": "Kharif"}'
```

---

## 🧠 How RAG Works Here

1. User sends a question
2. `get_relevant_context()` searches the knowledge base for matching chunks
3. Top-3 relevant chunks are injected into the Gemini prompt
4. Gemini generates a grounded, accurate answer using that context
5. Response is returned with metadata about context used

> **Production upgrade:** Replace keyword retrieval with `sentence-transformers` embeddings + ChromaDB/FAISS vector database for semantic search.

---

## 📈 Resume Impact

This project demonstrates:
- ✅ **LLM integration** (Google Gemini API)
- ✅ **RAG systems** (knowledge retrieval + prompt augmentation)
- ✅ **REST API development** (FastAPI with 3 endpoints)
- ✅ **Prompt Engineering** (structured output, context injection)
- ✅ **Python** (backend, data structures, async)
- ✅ **Git/GitHub** (version control)
- ✅ **AI application development** (end-to-end product)

---

## 👩‍💻 Author

**Bhaswati Parashar**  
M.Tech Electronics & Instrumentation · NIT Silchar  
[LinkedIn](#) · [GitHub](#)
