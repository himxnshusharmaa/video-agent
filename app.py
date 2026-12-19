import os
import sys
import tempfile

# Use pysqlite3 on Streamlit Cloud when available
try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_meeting_insights
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# SESSION STATE
# ==========================================

if "result" not in st.session_state:
    st.session_state.result = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==========================================
# HEADER
# ==========================================

st.title("🎬 AI Video Assistant")

st.caption(
    "Transcribe videos and audio, generate summaries, "
    "extract key points, and chat with your content."
)

st.divider()


# ==========================================
# SIDEBAR INPUT CONTROLS
# ==========================================

with st.sidebar:

    st.header("📥 Input")

    input_mode = st.radio(
        "Choose input type",
        ["YouTube URL", "Upload file"],
    )

    youtube_url = ""
    uploaded_file = None

    if input_mode == "YouTube URL":

        youtube_url = st.text_input(
            "YouTube link",
            placeholder="https://www.youtube.com/watch?v=...",
        )

        st.caption(
            "YouTube downloads may be blocked by Streamlit Cloud. "
            "Uploading a file is the reliable alternative."
        )

    else:

        uploaded_file = st.file_uploader(
            "Choose an audio or video file",
            type=[
                "mp3", "wav", "m4a", "ogg", "flac",
                "mp4", "mov", "mkv", "webm"
            ],
        )

    language = st.selectbox(
        "Language",
        ["english", "hinglish"],
        index=0,
    )

    analyse_clicked = st.button(
        "⚡ Analyse",
        type="primary",
        use_container_width=True,
    )

    st.divider()

    st.caption(
        "Supported uploads: MP3, WAV, M4A, OGG, FLAC, "
        "MP4, MOV, MKV, WEBM"
    )


# ==========================================
# ANALYSIS PIPELINE
# ==========================================

if analyse_clicked:

    input_source = None
    temporary_upload_path = None

    if input_mode == "YouTube URL":

        if youtube_url.strip():
            input_source = youtube_url.strip()
        else:
            st.sidebar.error("Please enter a YouTube URL.")

    elif uploaded_file is not None:

        try:

            os.makedirs("downloads", exist_ok=True)

            extension = (
                os.path.splitext(uploaded_file.name)[1].lower()
                or ".mp4"
            )

            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=extension,
                prefix="upload_",
                dir="downloads",
                delete=False,
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                temporary_upload_path = temp_file.name

            input_source = temporary_upload_path

        except Exception as error:

            st.error(f"Could not save the uploaded file: {error}")

    else:

        st.sidebar.error("Please upload an audio or video file.")

    if input_source:

        st.session_state.result = None
        st.session_state.chat_history = []

        try:

            with st.status(
                "Analysing your content...",
                expanded=True,
            ) as status:

                # STEP 1: AUDIO PROCESSING

                st.write("1/6 · Extracting and preparing audio")

                chunks = process_input(input_source)

                # STEP 2: TRANSCRIPTION

                st.write("2/6 · Transcribing audio")

                transcript = transcribe_all(chunks, language)

                if not transcript or not transcript.strip():

                    raise RuntimeError(
                        "No transcript was generated. "
                        "Check the audio file and selected language."
                    )

                # STEP 3: TITLE GENERATION

                st.write("3/6 · Generating title")

                title = generate_title(transcript)

                # STEP 4: SUMMARIZATION

                st.write("4/6 · Creating summary")

                summary = summarize(transcript)

                # STEP 5: COMBINED EXTRACTION
                # ONE Groq request for all three categories

                st.write(
                    "5/6 · Extracting action items, decisions, and questions"
                )

                insights = extract_meeting_insights(transcript)

                if insights.get("error"):

                    st.warning(
                        f"Meeting extraction issue: {insights['error']}"
                    )

                action_items = insights["action_items"]
                decisions = insights["key_decisions"]
                questions = insights["open_questions"]

                # STEP 6: RAG CHAT

                st.write("6/6 · Preparing chat")

                rag_chain = build_rag_chain(transcript)

                # SAVE RESULTS

                st.session_state.result = {
                    "title": title,
                    "transcript": transcript,
                    "summary": summary,
                    "action_items": action_items,
                    "key_decisions": decisions,
                    "open_questions": questions,
                    "full_analysis": insights.get("full_analysis"),
                    "rag_chain": rag_chain,
                }

                status.update(
                    label="Analysis complete!",
                    state="complete",
                    expanded=False,
                )

        except Exception as error:

            st.error(f"Analysis failed: {error}")

        finally:

            if (
                temporary_upload_path
                and os.path.exists(temporary_upload_path)
            ):

                try:
                    os.remove(temporary_upload_path)

                except OSError:
                    pass


# ==========================================
# RESULTS
# ==========================================

if st.session_state.result:

    result = st.session_state.result

    st.header(f"📌 {result['title']}")

    # SUMMARY

    st.subheader("📋 Summary")

    st.write(result["summary"])

    # TRANSCRIPT

    with st.expander("📝 Full transcript"):

        st.text_area(
            "Transcript",
            value=result["transcript"],
            height=350,
            disabled=True,
            label_visibility="collapsed",
        )

    st.divider()

    # KEY INFORMATION

    st.subheader("Key information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("#### ✅ Action items")

        st.write(result["action_items"])

    with col2:

        st.markdown("#### 🔑 Key decisions")

        st.write(result["key_decisions"])

    with col3:

        st.markdown("#### ❓ Open questions")

        st.write(result["open_questions"])

    # FULL EXTRACTION

    if result.get("full_analysis"):

        with st.expander("📄 Full meeting analysis"):

            st.markdown(result["full_analysis"])

    st.divider()

    # ==========================================
    # CHAT WITH CONTENT
    # ==========================================

    st.subheader("💬 Chat with your content")

    st.caption(
        "Ask questions about the transcript, summary, or discussion."
    )

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # CHAT INPUT

    prompt = st.chat_input(
        "Ask a question about your video or audio..."
    )

    if prompt:

        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    answer = ask_question(
                        result["rag_chain"],
                        prompt,
                    )

                except Exception as error:

                    answer = (
                        f"I couldn't answer that question: {error}"
                    )

            st.markdown(answer)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
        })

        st.rerun()

    # CLEAR CHAT

    if (
        st.session_state.chat_history
        and st.button("🗑️ Clear chat")
    ):

        st.session_state.chat_history = []

        st.rerun()


# ==========================================
# EMPTY STATE
# ==========================================

else:

    st.info(
        "👈 Choose a YouTube URL or upload an audio/video file "
        "from the sidebar, select the language, and click "
        "**Analyse** to get started."
    )
