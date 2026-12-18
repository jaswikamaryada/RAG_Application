
import os
import json
import fitz
import streamlit as st

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DATA_FOLDER = "data"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
MAX_CHUNK_CHARS = 1500

TOP_K_RETRIEVAL = 10

# Smaller FAISS L2 distance means better similarity
SIMILARITY_THRESHOLD = 1.0

# Ambiguity detection threshold
AMBIGUITY_RELATIVE_GAP = 0.05

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"


# --------------------------------------------------
# 2. LOAD PDF DOCUMENTS
# --------------------------------------------------

def load_pdfs(folder_path: str) -> list[Document]:

    documents = []

    if not os.path.exists(folder_path):
        st.error(f"Folder '{folder_path}' not found.")
        return documents

    pdf_files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf")
    )

    if not pdf_files:
        st.error("No PDF files found.")
        return documents

    for file in pdf_files:

        path = os.path.join(folder_path, file)

        try:

            with fitz.open(path) as pdf:

                text = "\n".join(
                    page.get_text()
                    for page in pdf
                )

            if not text.strip():
                st.warning(f"{file} contains no readable text.")
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": file}
                )
            )

        except Exception as e:
            st.error(f"Error reading {file}: {e}")

    return documents


# --------------------------------------------------
# 3. RANK DOCUMENTS
# --------------------------------------------------

def rank_documents(results: list):

    doc_scores = {}
    doc_chunks = {}

    for doc, score in results:

        source = doc.metadata["source"]

        doc_scores.setdefault(source, []).append(float(score))
        doc_chunks.setdefault(source, []).append(doc.page_content)

    if not doc_scores:
        return None

    doc_mean_scores = {
        source: sum(scores) / len(scores)
        for source, scores in doc_scores.items()
    }

    ranked_docs = sorted(
        doc_mean_scores.items(),
        key=lambda item: item[1]
    )

    best_doc, best_distance = ranked_docs[0]

    confidence = 1 / (1 + best_distance)

    return (
        best_doc,
        best_distance,
        confidence,
        doc_chunks[best_doc],
        ranked_docs
    )


# --------------------------------------------------
# 4. CHECK QUERY AMBIGUITY
# --------------------------------------------------

def is_ambiguous(ranked_docs):

    if len(ranked_docs) < 2:
        return False

    best_distance = ranked_docs[0][1]
    second_distance = ranked_docs[1][1]

    relative_gap = (
        second_distance - best_distance
    ) / max(abs(best_distance), 1e-9)

    return relative_gap <= AMBIGUITY_RELATIVE_GAP


# --------------------------------------------------
# 5. IDENTIFY LOAN CATEGORY
# --------------------------------------------------

def detect_loan_category(query):

    q = query.lower()

    # Enterprise loan
    if any(word in q for word in [
        "enterprise",
        "business loan",
        "sme"
    ]):
        return "Enterprise_Loan.pdf"

    # Micro loan
    if any(word in q for word in [
        "micro",
        "rural"
    ]):
        return "Micro_Loan.pdf"

    # Personal loan
    if "personal" in q:
        return "Personal_Loan.pdf"

    # Consumer durable loan
    if any(word in q for word in [
        "consumer durable",
        "laptop",
        "electronics",
        "electronic",
        "appliance"
    ]):
        return "Consumer_Durable.pdf"

    # No explicit category identified
    return None


# --------------------------------------------------
# 6. BUILD LLM PROMPT
# --------------------------------------------------

def build_prompt(context, query, doc_name, confidence):

    safe_doc = json.dumps(doc_name)
    safe_conf = json.dumps(round(confidence, 2))

    return f"""
You are an intelligent financial document extraction system.

Instructions:
- Return ONLY valid JSON.
- Do not use Markdown.
- Extract information only from the supplied context.
- Never invent information.
- If a field is missing, return null.
- The snippet must be a relevant sentence from the context.
- Preserve interest rates and tenure exactly as stated.

Context:
{context}

User Query:
{query}

Extract these fields:
- product_type
- loan_type
- interest_rate
- tenure
- fees
- conditions

Return exactly this JSON structure:

{{
    "doc": {safe_doc},
    "snippet": "Relevant sentence from context",
    "confidence": {safe_conf},
    "extracted_fields": {{
        "product_type": null,
        "loan_type": null,
        "interest_rate": null,
        "tenure": null,
        "fees": null,
        "conditions": null
    }}
}}
"""


# --------------------------------------------------
# 7. INITIALIZE STREAMLIT
# --------------------------------------------------

st.set_page_config(
    page_title="PDF RAG System",
    page_icon="📄",
    layout="wide"
)

st.title("Automatic Document Identification by Query")

st.write(
    "Upload your loan policy PDFs into the data folder "
    "and search for relevant loan information."
)


# --------------------------------------------------
# 8. CHECK API KEY
# --------------------------------------------------

if not GROQ_API_KEY:

    st.error("GROQ_API_KEY not found in .env file.")
    st.stop()


# --------------------------------------------------
# 9. CREATE EMBEDDINGS AND FAISS INDEX
# --------------------------------------------------

if "vector_store" not in st.session_state:

    with st.spinner("Loading PDF documents..."):

        docs = load_pdfs(DATA_FOLDER)

    if not docs:
        st.stop()

    with st.spinner("Splitting documents and creating embeddings..."):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        split_docs = splitter.split_documents(docs)

        if not split_docs:
            st.error("No text chunks were generated.")
            st.stop()

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        vector_store = FAISS.from_documents(
            split_docs,
            embeddings
        )

        st.session_state.vector_store = vector_store
        st.session_state.doc_count = len(docs)
        st.session_state.chunk_count = len(split_docs)

    st.success(
        f"Indexed {len(docs)} PDFs with "
        f"{len(split_docs)} chunks."
    )


# --------------------------------------------------
# 10. REBUILD INDEX BUTTON
# --------------------------------------------------

if st.button("Rebuild Index"):

    st.session_state.pop("vector_store", None)
    st.session_state.pop("doc_count", None)
    st.session_state.pop("chunk_count", None)

    st.rerun()


# --------------------------------------------------
# 11. USER QUERY
# --------------------------------------------------

with st.form("search_form"):

    query = st.text_input(
        "Enter your query",
        placeholder="Example: Enterprise loan interest rate"
    )

    submitted = st.form_submit_button("Search")


if not submitted:
    st.stop()

query = query.strip()

if not query:

    st.warning("Please enter a query.")
    st.stop()

st.write("Query received:", query)


# --------------------------------------------------
# 12. IDENTIFY CATEGORY AND RETRIEVE CHUNKS
# --------------------------------------------------

try:

    vector_store = st.session_state.vector_store

    # Detect category from query
    category = detect_loan_category(query)

    # Search all indexed chunks
    results = vector_store.similarity_search_with_score(
        query,
        k=vector_store.index.ntotal
    )

    # If category is identified, filter by document
    if category is not None:

        st.info(f"Detected loan category: {category}")

        results = [
            (doc, score)
            for doc, score in results
            if doc.metadata["source"] == category
        ]

    else:

        # Generic query: retain globally best chunks
        results = results[:TOP_K_RETRIEVAL]

    if not results:

        st.warning("No matching chunks found.")
        st.stop()

    # Apply distance threshold
    filtered_results = [
        (doc, score)
        for doc, score in results
        if float(score) < SIMILARITY_THRESHOLD
    ]

    if not filtered_results:

        st.warning(
            "No sufficiently relevant documents found."
        )
        st.stop()


    # --------------------------------------------------
    # 13. RANK DOCUMENTS
    # --------------------------------------------------

    ranking = rank_documents(filtered_results)

    if ranking is None:

        st.warning("Unable to rank documents.")
        st.stop()

    (
        best_doc,
        best_distance,
        confidence,
        best_chunks,
        ranked_docs
    ) = ranking


    # --------------------------------------------------
    # 14. AMBIGUITY DETECTION
    # --------------------------------------------------

    # Only check ambiguity when no category was detected
    if category is None and is_ambiguous(ranked_docs):

        st.warning(
            "Your query may match multiple loan documents. "
            "Please specify the loan category."
        )

        st.subheader("Potentially relevant documents")

        for doc_name, distance in ranked_docs:

            st.write(
                f"- {doc_name} "
                f"(Mean distance: {distance:.4f})"
            )

        st.stop()


    # --------------------------------------------------
    # 15. CONFIDENCE CHECK
    # --------------------------------------------------

    if confidence < 0.50:

        st.warning(
            f"Match score too low ({confidence:.1%}). "
            "Please provide a more specific query."
        )

        st.stop()


    # --------------------------------------------------
    # 16. PREPARE CONTEXT
    # --------------------------------------------------

    combined_chunks = []

    for chunk in best_chunks[:5]:

        combined_chunks.append(
            chunk[:MAX_CHUNK_CHARS]
        )

    context = "\n\n---\n\n".join(combined_chunks)


    # --------------------------------------------------
    # 17. DISPLAY DOCUMENT RESULT
    # --------------------------------------------------

    st.subheader("Best Matching Document")

    col1, col2 = st.columns(2)

    col1.metric(
        "Document",
        best_doc
    )

    col2.metric(
        "Match Score (Heuristic)",
        f"{confidence:.1%}"
    )

    st.caption(
        f"Mean FAISS distance: {best_distance:.4f}"
    )


    # --------------------------------------------------
    # 18. DISPLAY RETRIEVED CHUNKS
    # --------------------------------------------------

    with st.expander("View Retrieved Chunks"):

        for i, chunk in enumerate(best_chunks[:5], 1):

            st.markdown(f"### Chunk {i}")

            st.text(chunk[:1000])

            st.divider()


    # --------------------------------------------------
    # 19. INITIALIZE GROQ LLM
    # --------------------------------------------------

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model=LLM_MODEL,
        temperature=0
    )

    prompt = build_prompt(
        context,
        query,
        best_doc,
        confidence
    )


    # --------------------------------------------------
    # 20. STRUCTURED INFORMATION EXTRACTION
    # --------------------------------------------------

    with st.spinner("Extracting structured information..."):

        response = llm.invoke(prompt)

        raw = response.content.strip()

        # Remove Markdown code fences
        if raw.startswith("```"):

            raw = raw.split("```", 2)[1].strip()

            if raw.lower().startswith("json"):
                raw = raw[4:].strip()

        try:

            parsed = json.loads(raw)

            st.subheader("Structured Output")

            st.json(parsed)

        except json.JSONDecodeError:

            st.error("Model returned invalid JSON.")

            st.code(raw)


# --------------------------------------------------
# 21. ERROR HANDLING
# --------------------------------------------------

except Exception as e:

    st.error(f"System Error: {e}")
    st.exception(e)
