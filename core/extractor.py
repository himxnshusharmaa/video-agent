import os
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from groq import RateLimitError


load_dotenv()


# ==========================================
# GROQ CONFIGURATION
# ==========================================

def get_secret(name, default=None):

    try:
        value = st.secrets.get(name)

        if value:
            return value

    except Exception:
        pass

    return os.getenv(name, default)


def get_llm():

    api_key = get_secret("GROQ_API_KEY")

    model = get_secret(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    )

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file "
            "or Streamlit Secrets."
        )

    return ChatGroq(
        model=model,
        groq_api_key=api_key,
        temperature=0.2,
        max_retries=0,
        timeout=60
    )


# ==========================================
# OUTPUT SECTION PARSER
# ==========================================

def extract_section(
    text: str,
    start_marker: str,
    end_marker: str = None
) -> str:

    start = text.find(start_marker)

    if start == -1:
        return "No information found."

    start += len(start_marker)

    if end_marker:

        end = text.find(
            end_marker,
            start
        )

        section = (
            text[start:end]
            if end != -1
            else text[start:]
        )

    else:

        section = text[start:]

    section = section.strip()

    return (
        section
        if section
        else "No information found."
    )


# ==========================================
# COMBINED MEETING EXTRACTION
# ==========================================

def extract_meeting_insights(transcript: str) -> dict:

    empty_result = {
        "action_items": "No transcript available.",
        "key_decisions": "No transcript available.",
        "open_questions": "No transcript available.",
        "full_analysis": None,
        "error": None
    }

    if not transcript or not transcript.strip():
        return empty_result

    system_prompt = """
You are an expert meeting analyst.

Analyze the provided meeting transcript and extract
three categories.

1. ACTION ITEMS

Extract all tasks assigned or agreed upon during the meeting.

For each action item include:
- Task description
- Owner (who is responsible)
- Deadline (if mentioned, otherwise write 'Not specified')

2. KEY DECISIONS

Extract all important decisions explicitly made during the meeting.

Include relevant context where useful.

Do not confuse suggestions, possibilities, or discussions
with final decisions.

3. OPEN QUESTIONS

Extract unresolved questions, unanswered questions,
and topics requiring further discussion or follow-up.

IMPORTANT RULES:
- Never invent tasks, owners, deadlines, or decisions.
- Only use information explicitly supported by the transcript.
- Do not interpret suggestions as confirmed decisions.
- Keep the output clear and concise.
- If a category has no results, state that clearly.

OUTPUT FORMAT:

ACTION ITEMS:
1. Task:
   Owner:
   Deadline:

KEY DECISIONS:
1. Decision:
   Context:

OPEN QUESTIONS:
1. Question:
   Follow-up:
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        (
            "human",
            "Analyze this meeting transcript:\n\n{transcript}"
        )
    ])

    try:

        llm = get_llm()

        chain = prompt | llm | StrOutputParser()

        result = chain.invoke({
            "transcript": transcript
        })

        return {
            "action_items": extract_section(
                result,
                "ACTION ITEMS:",
                "KEY DECISIONS:"
            ),

            "key_decisions": extract_section(
                result,
                "KEY DECISIONS:",
                "OPEN QUESTIONS:"
            ),

            "open_questions": extract_section(
                result,
                "OPEN QUESTIONS:"
            ),

            "full_analysis": result,
            "error": None
        }

    except RateLimitError:

        message = (
            "Groq API rate limit reached. "
            "Please wait before trying again."
        )

        return {
            "action_items": "API rate limit reached.",
            "key_decisions": "API rate limit reached.",
            "open_questions": "API rate limit reached.",
            "full_analysis": None,
            "error": message
        }

    except Exception as e:

        print(f"Extraction error: {e}")

        return {
            "action_items": "Extraction failed.",
            "key_decisions": "Extraction failed.",
            "open_questions": "Extraction failed.",
            "full_analysis": None,
            "error": str(e)
        }


# ==========================================
# BACKWARD COMPATIBILITY
# ==========================================

def extract_action_items(transcript: str) -> str:

    result = extract_meeting_insights(transcript)

    return result["action_items"]


def extract_key_decisions(transcript: str) -> str:

    result = extract_meeting_insights(transcript)

    return result["key_decisions"]


def extract_questions(transcript: str) -> str:

    result = extract_meeting_insights(transcript)

    return result["open_questions"]
