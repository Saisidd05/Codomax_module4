# Module 04 – RAG, Embeddings & Vector Databases

## Project: Chat With Your Documents

### Overview
This project implements a Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions based on their content.

The application extracts document text, splits it into smaller chunks, generates embeddings, stores them in a vector database, and retrieves relevant information to generate context-based answers using an LLM.

### Key Features
- PDF and TXT document processing
- Automatic text extraction and chunking
- Embedding generation using Sentence Transformers
- Vector storage using ChromaDB
- Semantic similarity search
- Context-based question answering using Google Gemini
- Retrieved context inspection

### Technologies Used
- Python
- Google Gemini API
- Sentence Transformers
- ChromaDB
- Streamlit
- PyPDF

### RAG Pipeline
1. Document Upload
2. Text Extraction
3. Text Chunking
4. Embedding Generation
5. Vector Database Storage
6. Similarity Search
7. LLM Response Generation

### Learning Outcomes
- Understanding Retrieval-Augmented Generation
- Working with embeddings and vector databases
- Implementing semantic search
- Connecting retrieved information with LLMs
- Developing document-based AI applications

### Installation

```bash
pip install -r requirements.txt
```

Configure your Gemini API key in the `.env` file.

Run the application:

```bash
streamlit run app.py
```

### Author
Sai Siddharth N

### Module
CodoMax – Intermediate

**Topic:** RAG, Embeddings & Vector Databases
