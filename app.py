import streamlit as st
from rag_pipeline import RAGPipeline
import re


# ------------------------------
# TEXT CLEANING FOR RETRIEVED EVIDENCE
# ------------------------------
def clean_evidence_text(text: str) -> str:
    """
    Clean and format retrieved evidence for clearer display.
    Removes symbols like $, _, Input2, Cause_1, etc.
    Fixes spacing and formatting.
    """
    if not text:
        return ""

    # Remove $Input2, $Cause_1, $Intermedia, etc.
    text = re.sub(r"\$[A-Za-z0-9_]+", "", text)

    # Replace underscores with spaces
    text = text.replace("_", " ")

    # Remove curly braces
    text = text.replace("{", "").replace("}", "")

    # Add newlines before major section names for readability
    keywords = ["ACS", "STEMI", "NSTEMI", "Hypertension", "Aortic", "Cardiomyopathy"]
    for kw in keywords:
        text = text.replace(kw, f"\n{kw}")

    # Normalize spacing
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ------------------------------
# CACHE RAG PIPELINE
# ------------------------------
@st.cache_resource
def load_pipeline():
    """
    Load and cache RAG pipeline so FLAN-T5-Large + embeddings load only once.
    """
    return RAGPipeline(model_name="google/flan-t5-large")


# ------------------------------
# MAIN STREAMLIT APP
# ------------------------------
def main():
    st.set_page_config(
        page_title="Clinical RAG Assistant",
        page_icon="🩺",
        layout="centered",
    )

    st.title("🩺 Clinical RAG Assistant")

    st.write(
        """
This demo uses **Retrieval-Augmented Generation (RAG)** to answer clinical-style questions  
based on decision-tree diagnostic knowledge extracted from **MIMIC-IV-Ext Direct**.

### How it works:
1️⃣ Retrieves the most relevant documents from the knowledge base  
2️⃣ Passes them to a generator model (**FLAN-T5-Large**)  
3️⃣ Produces a short clinical-style answer  
        """
    )

    # Load pipeline lazily
    pipeline = load_pipeline()

    # ------------------------------
    # USER INPUT
    # ------------------------------
    query = st.text_area(
        "Enter your clinical question:",
        "What does high troponin with chest pain indicate?",
        height=100,
    )

    top_k = st.slider(
        "Number of documents to retrieve (top_k):",
        min_value=1,
        max_value=3,
        value=1,
    )

    # ------------------------------
    # PROCESS QUERY
    # ------------------------------
    if st.button("🔍 Generate Answer"):
        if not query.strip():
            st.warning("Please enter a question first.")
            return

        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                answer, docs = pipeline.answer(query, top_k=top_k)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                return

        # ------------------------------
        # SHOW GENERATED ANSWER
        # ------------------------------
        st.subheader("✅ Generated Answer")
        st.success(answer)

        # ------------------------------
        # SHOW RETRIEVED EVIDENCE
        # ------------------------------
        st.subheader("📄 Retrieved Evidence")

        if not docs:
            st.info("No evidence retrieved.")
        else:
            for i, doc in enumerate(docs):
                source = doc.get("source", "N/A")
                raw_text = doc.get("text", "")

                clean_text = clean_evidence_text(raw_text)

                with st.expander(f"📘 Document {i+1} (source: {source})", expanded=(i == 0)):
                    st.markdown(
                        f"""
                        <div style="
                            padding: 15px;
                            border-radius: 10px;
                            background-color: #f8f9fa;
                            border: 1px solid #e3e3e3;
                            font-size: 15px;
                            line-height: 1.6;
                            white-space: pre-wrap;
                        ">
                            {clean_text}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ------------------------------
# ENTRY POINT
# ------------------------------
if __name__ == "__main__":
    main()
