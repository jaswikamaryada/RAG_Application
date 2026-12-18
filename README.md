# RAG-Based Automatic Document Identification System

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) application that automatically identifies relevant PDF documents based on natural-language queries and extracts structured information from them.

The application currently works with four sample loan policy documents:
- Enterprise Loan
- Personal Loan
- Micro Loan
- Consumer Durable Loan

## Features

- PDF text extraction using PyMuPDF.
- Text chunking using LangChain.
- Vector embedding generation using Hugging Face.
- Semantic similarity search using FAISS.
- Rule-based loan category identification.
- Ambiguity detection for generic queries.
- Information extraction using a Groq-hosted LLM.
- Structured JSON output.
- Interactive Streamlit interface.

## Technologies Used

- Python
- Streamlit
- LangChain
- PyMuPDF
- Hugging Face Sentence Transformers
- FAISS
- Groq API

## System Architecture

1. Load PDF documents.
2. Extract text using PyMuPDF.
3. Split documents into chunks.
4. Generate embeddings using Hugging Face.
5. Store embeddings in FAISS.
6. Accept natural-language queries.
7. Retrieve relevant document chunks.
8. Identify loan categories and detect ambiguous queries.
9. Pass retrieved context to the Groq LLM.
10. Display extracted information in JSON format.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG_Application
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

## Run the Application

```bash
streamlit run RAG_APPLICATION.py
```

## Sample Queries

- What is the interest rate for an enterprise unsecured loan?
- What are the eligibility conditions for a rural micro loan?
- What is the personal loan interest rate?
- What is the loan interest rate?

## Future Enhancements

- OCR support for scanned PDFs.
- Direct PDF upload through the application.
- Improved document classification.
- Source page citations.
- Larger-scale retrieval evaluation.
- Cloud deployment.

# Disclaimer

The included loan policy documents are fictional sample documents created for demonstration and testing purposes. They do not represent actual financial products or lending policies.