📡 TeleAssist — RAG-Powered Telecom Customer Care Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot that answers telecom support queries by retrieving information from FAQs, resolved support tickets, and technical documentation before generating grounded, source-cited responses.

🔗 Live Demo
Frontend: https://tele-assist-one.vercel.app
API: https://rishavraj1-teleassist.hf.space

✨ Features
Source-cited AI responses
Multi-source retrieval (FAQ, Support Tickets, PDF Guide)
Confidence gating to prevent hallucinations
Real-time response streaming using Server-Sent Events (SSE)
Deployment with  Hugging Face Spaces, and Vercel

🛠 Tech Stack
Layer	Technology
Frontend	React, Vite
Backend	FastAPI, Uvicorn
Vector Database	ChromaDB
Embeddings	all-MiniLM-L6-v2
LLM	Qwen3-32B (Groq)
Framework	LangChain
Deployment	Hugging Face Spaces, Vercel
🏗 Architecture
User Query
      │
      ▼
 React Frontend
      │
      ▼
 FastAPI Backend
      │
      ▼
 Multi-Source Retrieval
 ├── FAQ
 ├── Support Tickets
 └── PDF Guide
      │
      ▼
 Confidence Gate
      │
      ├── No relevant context
      │      └── Safe fallback response
      │
      └── Relevant context
              │
              ▼
        Qwen3-32B (Groq)
              │
              ▼
       Response + Citations
🚀 Running Locally
Backend
cd backend
pip install -r requirements.txt

cp .env.example .env

python ingest_faq.py
python ingest_tickets.py
python ingest_pdf.py

uvicorn api:app --reload
Frontend
cd frontend
npm install
npm run dev
🔍 Key Engineering Decisions
Combined retrieval across three independent knowledge bases.
Added similarity-score confidence filtering to avoid hallucinated responses.
Preloaded embedding model and vector database during server startup to reduce latency.
