
import os
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
        raise ValueError("GROQ_API_KEY is missing.")

    return ChatGroq(
        model=get_secret(
            "GROQ_MODEL",
            "openai/gpt-oss-120b"
        ),
        groq_api_key=api_key,
        temperature=0.3,
        max_retries=3,
        timeout=60
    )


# ==========================================
# TRANSCRIPT SPLITTER
# ==========================================

def split_transcript(transcript: str) -> list:

    if not transcript or not transcript.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


# ==========================================
# SUMMARIZATION
# ==========================================

def summarize(transcript: str) -> str:

    if not transcript or not transcript.strip():
        return "No transcript available to summarize."

    llm = get_llm()

    chunks = split_transcript(transcript)

    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this meeting transcript section. "
            "Preserve important decisions, tasks, deadlines, "
            "names and key discussion points. Be concise."
        ),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunk_summaries = []

    for i, chunk in enumerate(chunks):

        print(
            f"Summarizing transcript section "
            f"{i + 1}/{len(chunks)}..."
        )

        summary = map_chain.invoke({
            "text": chunk
        })

        chunk_summaries.append(summary)

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert meeting summarizer.

            Create a professional meeting summary using the
            provided partial summaries.

            Include:
            - Meeting overview
            - Key discussion points
            - Important decisions
            - Action items
            - Deadlines, if mentioned

            Use clear headings and bullet points.
            Do not invent information.
            """
        ),
        ("human", "{text}")
    ])

    final_chain = combined_prompt | llm | StrOutputParser()

    return final_chain.invoke({
        "text": combined
    })


# ==========================================
# MEETING TITLE GENERATION
# ==========================================

def generate_title(transcript: str) -> str:

    if not transcript or not transcript.strip():
        return "Untitled Meeting"

    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            Generate a short, professional meeting title.

            Rules:
            - Maximum 8 words.
            - Reflect the main meeting topic.
            - Return only the title.
            """
        ),
        ("human", "{text}")
    ])

    title_chain = title_prompt | llm | StrOutputParser()

    return title_chain.invoke({
        "text": transcript[:2000]
    }).strip().strip('"')
