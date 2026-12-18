MEG-RAG – Domain-Specific RAG Knowledge Assistant

Project Overview

MEG-RAG is an AI-powered Retrieval-Augmented Generation (RAG) Knowledge Assistant that allows users to upload PDF documents and ask questions based on their content.

It uses semantic search to retrieve relevant information and Google Gemini AI to generate context-based answers.

Features

- PDF document upload and text extraction.
- Automatic text chunking.
- Semantic search using Sentence Transformers.
- Context-based question answering.
- Source page references.
- Similarity scores for retrieved passages.
- Handles questions unrelated to the uploaded document.

Technologies Used

- Python
- Streamlit
- Google Gemini API
- Sentence Transformers
- PyPDF

How It Works

1. Upload a PDF document.
2. The application extracts its text.
3. Text is divided into smaller chunks.
4. Semantic search retrieves relevant passages.
5. Gemini generates an answer using the retrieved context.
6. Relevant source pages are displayed.

Installation

Install the required packages:

pip install streamlit pypdf sentence-transformers google-genai python-dotenv

Run the Application

streamlit run task2_rag_assistant.py

API Configuration

Create a ".env" file and add your Gemini API key:

GEMINI_API_KEY=your_api_key_here

Never upload your actual API key or ".env" file to GitHub.

Project Status

Developed as Task 2 of the MEGSYRA AI Internship.

Author

Kavin
