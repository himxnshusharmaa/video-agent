import os
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)


load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

def get_secret(name, default=None):

    try:
        value = st.secrets.get(name)

        if value:
            return value

    except Exception:
        pass

    return os.getenv(name, default)


# ==========================================
# GROQ MODEL
# ==========================================

def get_llm():

    api_key = get_secret("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file "
            "or Streamlit Secrets."
        )

    model = get_secret(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    )

    return ChatGroq(
        model=model,
        groq_api_key=api_key,
        temperature=0.3,
        max_retries=0,
        timeout=60
    )


# ==========================================
# FORMAT DOCUMENTS
# ==========================================

def format_docs(docs):

    return "\n\n".join(
        document.page_content
        for document in docs
    )


# ==========================================
# CREATE RAG CHAIN
# ==========================================

def create_rag_chain(retriever):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an expert meeting assistant.

Answer the user's question based ONLY on the
meeting transcript context provided below.

If the answer is not found in the context, say:

"I could not find this information in the meeting transcript."

Rules:
- Be concise and precise.
- Do not invent information.
- Do not use outside knowledge.
- If quoting someone, make it clear.

Context from meeting transcript:
{context}
"""
        ),
        ("human", "{question}")
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ==========================================
# BUILD RAG CHAIN
# ==========================================

def build_rag_chain(transcript: str):

    if not transcript or not transcript.strip():
        raise ValueError(
            "Cannot create RAG chain from an empty transcript."
        )

    vector_store = build_vector_store(transcript)

    retriever = get_retriever(
        vector_store,
        k=4
    )

    return create_rag_chain(retriever)


# ==========================================
# LOAD EXISTING RAG CHAIN
# ==========================================

def load_rag_chain():

    vector_store = load_vector_store()

    # Fixed: pass vector_store to get_retriever().
    retriever = get_retriever(
        vector_store,
        k=4
    )

    return create_rag_chain(retriever)


# ==========================================
# ASK QUESTION
# ==========================================

def ask_question(rag_chain, question: str) -> str:

    if not question or not question.strip():
        return "Please enter a question."

    if rag_chain is None:
        return "RAG system is not initialized."

    try:

        print(f"Question: {question}")

        answer = rag_chain.invoke(question.strip())

        print(f"Answer: {answer}")

        return answer

    except Exception as e:

        print(f"RAG error: {e}")

        return f"Unable to answer your question: {str(e)}"
