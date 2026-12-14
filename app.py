import streamlit as st
from pypdf import PdfReader
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="centered")

st.title("📄 Chat with your PDF")
st.caption("Upload a PDF, search its contents, and ask questions.")

MODEL_NAME = "openai/gpt-oss-20b"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5


def extract_pdf_text(pdf_file):
    """Extract text page by page so answers can include page references."""
    reader = PdfReader(pdf_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))
    return pages


def split_into_chunks(pages):
    """Create overlapping text chunks while retaining their page numbers."""
    chunks = []
    for page_number, page_text in pages:
        text = " ".join(page_text.split())
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": page_number, "text": chunk_text})
            if end >= len(text):
                break
            start = end - CHUNK_OVERLAP
    return chunks


def find_relevant_chunks(question, chunks):
    texts = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    best_indices = scores.argsort()[::-1][:TOP_K]
    return [chunks[i] for i in best_indices if scores[i] > 0]


def ask_groq(question, relevant_chunks, api_key):
    client = Groq(api_key=api_key)
    context = "\n\n".join(
        f"[Page {chunk['page']}]\n{chunk['text']}"
        for chunk in relevant_chunks
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that answers questions about an uploaded PDF. "
                "Use only the supplied PDF context. If the answer is not present in the context, "
                "say that you could not find it in the uploaded PDF. Do not make up facts. "
                "Mention page numbers when useful."
            ),
        },
        {
            "role": "user",
            "content": f"PDF CONTEXT:\n{context}\n\nQUESTION:\n{question}",
        },
    ]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2,
        max_completion_tokens=1200,
    )
    return response.choices[0].message.content


# Read the API key from Streamlit Secrets. Never hard-code it in this file.
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    groq_api_key = None

if not groq_api_key:
    st.warning(
        "Add your Groq API key to `.streamlit/secrets.toml` before using the chatbot."
    )
    st.code('GROQ_API_KEY = "your_groq_api_key_here"', language="toml")

uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_pdf is not None:
    if (
        st.session_state.get("uploaded_file_name") != uploaded_pdf.name
        or st.session_state.get("uploaded_file_size") != uploaded_pdf.size
    ):
        with st.spinner("Reading and processing your PDF..."):
            try:
                extracted_pages = extract_pdf_text(uploaded_pdf)
                chunks = split_into_chunks(extracted_pages)
                st.session_state["pdf_chunks"] = chunks
                st.session_state["uploaded_file_name"] = uploaded_pdf.name
                st.session_state["uploaded_file_size"] = uploaded_pdf.size
                st.session_state["chat_history"] = []
            except Exception as error:
                st.error(f"Could not read this PDF: {error}")
                st.stop()

    chunks = st.session_state.get("pdf_chunks", [])
    if not chunks:
        st.error(
            "No selectable text was found in this PDF. If it is a scanned document, "
            "run OCR on it first and upload the searchable PDF."
        )
        st.stop()

    st.success(
        f"Loaded **{uploaded_pdf.name}** — {len(chunks)} text chunks ready to search."
    )

    st.subheader("Ask a question")
    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about your PDF...")
    if question:
        st.session_state["chat_history"].append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not groq_api_key:
                st.error("Groq API key is missing. Add it to Streamlit Secrets.")
            else:
                try:
                    with st.spinner("Searching the PDF and generating an answer..."):
                        relevant_chunks = find_relevant_chunks(question, chunks)
                        if not relevant_chunks:
                            answer = "I could not find relevant information for that question in the uploaded PDF."
                        else:
                            answer = ask_groq(
                                question, relevant_chunks, groq_api_key
                            )
                    st.markdown(answer)
                    st.session_state["chat_history"].append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as error:
                    st.error(f"Something went wrong: {error}")

    with st.expander("How does this work?"):
        st.write(
            "The app extracts text from the PDF, finds the most relevant passages "
            "using TF-IDF search, and sends those passages to Groq so the model can "
            "answer using the document."
        )
else:
    st.info("Upload a PDF to get started.")
