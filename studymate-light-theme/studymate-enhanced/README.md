# StudyMate AI - RAG Project

## Description
Simple RAG chatbot that answers questions from PDF course documents.

## Features
- PDF upload
- Chunking
- Embeddings
- FAISS vector database
- Retrieval
- Response generation with Groq

## Installation

### 1. Clone / extract project
### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

Copy:

```bash
.env.example
```

to:

```bash
.env
```

Add your Groq API key.

Get one from:
https://console.groq.com

### 4. Run the application

```bash
streamlit run app.py
```

## Example Questions
- Explain polymorphism
- Summarize chapter 2
- What is cloud computing?
- Explain TCP vs UDP