
import os
import shutil
import tempfile
import requests
import whisper
import streamlit as st

from dotenv import load_dotenv
from pydub import AudioSegment


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_API_KEY = (
    st.secrets.get("SARVAM_API_KEY")
    if hasattr(st, "secrets")
    else None
) or os.getenv("SARVAM_API_KEY")

SARVAM_MODEL = (
    st.secrets.get("SARVAM_STT_MODEL")
    if hasattr(st, "secrets")
    else None
) or os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

SARVAM_API_URL = (
    "https://api.sarvam.ai/speech-to-text-translate"
)

SARVAM_PIECE_SECONDS = 25

# Whisper model cache
_model = None


# ==========================================
# WHISPER MODEL
# ==========================================

def load_model():

    global _model

    if _model is None:

        print(f"Loading Whisper model: {WHISPER_MODEL}")

        _model = whisper.load_model(WHISPER_MODEL)

        print("Whisper model loaded successfully.")

    return _model


# ==========================================
# WHISPER TRANSCRIPTION
# ==========================================

def transcribe_chunk_whisper(chunk_path: str) -> str:

    if not os.path.exists(chunk_path):
        raise FileNotFoundError(
            f"Audio file not found: {chunk_path}"
        )

    model = load_model()

    result = model.transcribe(
        chunk_path,
        task="transcribe"
    )

    return result.get("text", "").strip()


# ==========================================
# SARVAM API REQUEST
# ==========================================

def _send_to_sarvam(piece_path: str) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. "
            "Check Streamlit Secrets or your .env file."
        )

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    data = {
        "model": SARVAM_MODEL,
        "with_diarization": "false"
    }

    with open(piece_path, "rb") as audio_file:

        files = {
            "file": (
                os.path.basename(piece_path),
                audio_file,
                "audio/wav"
            )
        }

        try:

            response = requests.post(
                SARVAM_API_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=120
            )

        except requests.exceptions.Timeout:
            raise RuntimeError(
                "Sarvam API request timed out."
            )

        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Sarvam connection failed: {e}"
            )

    if not response.ok:

        raise RuntimeError(
            f"Sarvam API Error: {response.status_code}\n"
            f"{response.text}"
        )

    try:
        result = response.json()

    except ValueError:
        raise RuntimeError(
            "Sarvam returned an invalid JSON response."
        )

    transcript = result.get("transcript")

    if transcript is None:
        raise RuntimeError(
            f"Transcript missing in Sarvam response: {result}"
        )

    return transcript.strip()


# ==========================================
# SARVAM TRANSCRIPTION
# ==========================================

def transcribe_chunk_sarvam(chunk_path: str) -> str:

    if not os.path.exists(chunk_path):
        raise FileNotFoundError(
            f"Audio file not found: {chunk_path}"
        )

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is not configured."
        )

    print("Loading audio for Sarvam transcription...")

    audio = AudioSegment.from_file(chunk_path)

    piece_ms = SARVAM_PIECE_SECONDS * 1000

    total_pieces = (
        len(audio) + piece_ms - 1
    ) // piece_ms

    transcripts = []

    with tempfile.TemporaryDirectory() as temp_dir:

        for i, start in enumerate(
            range(0, len(audio), piece_ms)
        ):

            piece = audio[start:start + piece_ms]

            piece_path = os.path.join(
                temp_dir,
                f"sarvam_piece_{i}.wav"
            )

            piece.export(
                piece_path,
                format="wav"
            )

            print(
                f"Sarvam processing piece "
                f"{i + 1}/{total_pieces}..."
            )

            transcript = _send_to_sarvam(piece_path)

            if transcript:
                transcripts.append(transcript)

    return " ".join(transcripts).strip()


# ==========================================
# TRANSCRIPTION ROUTER
# ==========================================

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language == "hinglish":

        return transcribe_chunk_sarvam(chunk_path)

    return transcribe_chunk_whisper(chunk_path)


# ==========================================
# TRANSCRIBE ALL AUDIO CHUNKS
# ==========================================

def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    if not chunks:
        raise ValueError(
            "No audio chunks were provided."
        )

    engine = (
        "Sarvam AI"
        if language.lower() == "hinglish"
        else "Whisper"
    )

    print(f"Using {engine} for transcription.")

    full_transcript = []

    for i, chunk in enumerate(chunks):

        print(
            f"Transcribing chunk {i + 1}/{len(chunks)}..."
        )

        try:

            text = transcribe_chunk(
                chunk,
                language=language
            )

            if text:
                full_transcript.append(text)

        except Exception as e:

            raise RuntimeError(
                f"Transcription failed on chunk "
                f"{i + 1}/{len(chunks)}: {e}"
            ) from e

    print("Transcription completed successfully.")

    return " ".join(full_transcript).strip()
