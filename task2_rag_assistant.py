import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai
from dotenv import load_dotenv
import os
import re

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="MEG-RAG | AI Knowledge Assistant",
    page_icon="📘",
    layout="wide"
)

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #101827;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.hero {
    padding: 28px;
    border-radius: 16px;
    background: linear-gradient(120deg, #172554, #164e63);
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 38px;
}
.hero p {
    color: #dbeafe;
    font-size: 16px;
}
div.stButton > button {
    width: 100%;
    border-radius: 9px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- PDF EXTRACTION ----------------

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages

# ---------------- TEXT CHUNKING ----------------

def create_chunks(pages, chunk_size=900, overlap=150):
    chunks = []

    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = end - overlap

    return chunks

# ---------------- SEMANTIC SEARCH ----------------

def search_document(question, chunks, model):
    chunk_texts = [chunk["text"] for chunk in chunks]

    document_embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True
    )

    question_embedding = model.encode(
        question,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        question_embedding,
        document_embeddings
    )[0]

    top_results = scores.topk(
        k=min(3, len(chunks))
    )

    results = []

    for score, index in zip(
        top_results.values,
        top_results.indices
    ):
        results.append({
            "text": chunks[int(index)]["text"],
            "page": chunks[int(index)]["page"],
            "score": float(score)
        })

    return results

# ---------------- GEMINI RESPONSE ----------------

def generate_answer(question, results, client):
    context = "\n\n".join(
        f"Page {item['page']}: {item['text']}"
        for item in results
    )

    prompt = f"""
You are MEG-RAG, a document-based AI assistant.

Answer the user's question using ONLY the provided document context.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If the answer is not available in the context, clearly say:
   "The uploaded document does not contain enough information to answer this question."
4. Give a clear and organized answer.
5. Keep the answer relevant to the question.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text

# ---------------- MAIN INTERFACE ----------------

st.markdown("""
<div class="hero">
    <h1>📘 MEG-RAG</h1>
    <p>AI-Powered Document Search and Knowledge Assistant</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("### MEG-RAG Dashboard")
st.sidebar.info(
    "Upload a PDF document and ask questions "
    "to retrieve information using AI."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF Document",
    type=["pdf"]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "pages" not in st.session_state:
    st.session_state.pages = []

# ---------------- PROCESS DOCUMENT ----------------

if uploaded_file is not None:
    if st.session_state.document_name != uploaded_file.name:

        with st.spinner("Processing your document..."):
            try:
                pages = extract_pdf(uploaded_file)
                chunks = create_chunks(pages)

                st.session_state.pages = pages
                st.session_state.chunks = chunks
                st.session_state.document_name = uploaded_file.name
                st.session_state.messages = []

            except Exception as error:
                st.error(f"Unable to process PDF: {error}")

    if st.session_state.chunks:
        st.sidebar.success("Document processed successfully!")

        st.sidebar.metric(
            "Total Pages",
            len(st.session_state.pages)
        )

        st.sidebar.metric(
            "Text Chunks",
            len(st.session_state.chunks)
        )

        st.sidebar.caption(
            f"File: {uploaded_file.name}"
        )

        if st.sidebar.button("Clear Conversation"):
            st.session_state.messages = []
            st.rerun()

# ---------------- MAIN CONTENT ----------------

left, right = st.columns([2, 1])

with left:
    st.subheader("💬 Ask Your Document")
    st.write(
        "Ask questions about the information "
        "available in your uploaded PDF."
    )

with right:
    st.subheader("📊 System Status")

    if st.session_state.chunks:
        st.success("Document Ready")
    else:
        st.warning("Waiting for PDF")

st.divider()

# ---------------- QUESTION INPUT ----------------

if st.session_state.chunks:

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What is the main topic of this document?"
    )

    if st.button("🔍 Search and Generate Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        elif not API_KEY:
            st.error(
                "Gemini API key not found. "
                "Please check your .env file."
            )

        else:
            try:
                with st.spinner("Searching document and generating answer..."):

                    client = genai.Client(api_key=API_KEY)
                    embedding_model = load_embedding_model()

                    results = search_document(
                        question,
                        st.session_state.chunks,
                        embedding_model
                    )

                    answer = generate_answer(
                        question,
                        results,
                        client
                    )

                    st.session_state.messages.append({
                        "question": question,
                        "answer": answer,
                        "sources": results
                    })

            except Exception as error:
                st.error(f"An error occurred: {error}")

    # ---------------- DISPLAY RESULTS ----------------

    for index, message in enumerate(
        reversed(st.session_state.messages)
    ):
        st.markdown("### 🧑 Your Question")
        st.write(message["question"])

        st.markdown("### 🤖 MEG-RAG Answer")
        st.write(message["answer"])

        with st.expander("📚 View Retrieved Sources"):
            for source_number, source in enumerate(
                message["sources"], start=1
            ):
                st.markdown(
                    f"**Source {source_number} — Page {source['page']}**"
                )
                st.caption(
                    f"Similarity: {source['score']:.3f}"
                )
                st.write(source["text"])

        st.divider()

else:
    st.info(
        "👈 Upload a PDF from the sidebar to begin."
    )

# ---------------- FOOTER ----------------

st.markdown("---")
st.caption(
    "MEG-RAG | AI Internship Task 2 | "
    "Built with Python, Streamlit, Sentence Transformers and Gemini"
)