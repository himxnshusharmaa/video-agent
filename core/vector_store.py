from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(BASE_DIR / "vector_db")

COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ==========================================
# EMBEDDINGS
# ==========================================

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


# ==========================================
# BUILD VECTOR STORE
# ==========================================

def build_vector_store(transcript: str) -> Chroma:

    if not transcript or not transcript.strip():
        raise ValueError("Cannot build vector store from an empty transcript.")

    print("Building vector store...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(transcript)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    documents = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": index}
        )
        for index, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    # Remove the previous transcript collection so old video
    # content cannot appear in the current video's search results.
    existing_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    existing_store.delete_collection()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    print(f"Vector store created with {len(documents)} chunks.")

    return vector_store


# ==========================================
# LOAD VECTOR STORE
# ==========================================

def load_vector_store() -> Chroma:

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )


# ==========================================
# RETRIEVER
# ==========================================

def get_retriever(vector_store: Chroma, k: int = 4):

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
