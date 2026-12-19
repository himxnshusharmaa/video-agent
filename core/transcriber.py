
import os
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

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

# Read Streamlit Cloud secrets safely.
try:
    SARVAM_API_KEY = st.secrets.get(
        "SARVAM_API_KEY",
        SARVAM_API_KEY,
    )

    SARVAM_MODEL = st.secrets.get(
        "SARVAM_STT_MODEL",
        SARVAM_MODEL,
    )

except Exception:
    pass


SARVAM_API_URL = (
    "https://api.sarvam.ai/speech-to-text-translate"
)

SARVAM_PIECE_SECONDS = 25

# Whisper model cache.
_model = None


# ==========================================
# WHISPER MODEL
# ==========================================

def load_model():
    """Load Whisper model once and reuse it."""

    global _model

    if _model is None:

        print(f"Loading Whisper model: {WHISPER_MODEL}")

        try:
            _model = whisper.load_model(WHISPER_MODEL)

        except Exception as error:
            raise RuntimeError(
                f"Could not load Whisper model: {error}"
            ) from error

        print("Whisper model loaded successfully.")

    return _model


# ==========================================
# WHISPER TRANSCRIPTION
# ==========================================

def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe one audio chunk using Whisper."""

    if not os.path.isfile(chunk_path):
        raise FileNotFoundError(
            f"Audio file not found: {chunk_path}"
        )

    model = load_model()

    try:

        result = model.transcribe(
            chunk_path,
            task="transcribe",
            fp16=False,
        )

        return result.get("text", "").strip()

    except Exception as error:

        raise RuntimeError(
            f"Whisper transcription failed: {error}"
        ) from error


# ==========================================
# SARVAM API REQUEST
# ==========================================

def _send_to_sarvam(piece_path: str) -> str:
    """Send an audio piece to Sarvam API."""

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is missing. "
            "Add it to Streamlit Secrets."
        )

    if not os.path.isfile(piece_path):
        raise FileNotFoundError(piece_path)

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    data = {
        "model": SARVAM_MODEL,
        "with_diarization": "false",
    }

    try:

        with open(piece_path, "rb") as audio_file:

            files = {
                "file": (
                    os.path.basename(piece_path),
                    audio_file,
                    "audio/wav",
                )
            }

            response = requests.post(
                SARVAM_API_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=120,
            )

        if not response.ok:

            raise RuntimeError(
                f"Sarvam API Error "
                f"({response.status_code}): "
                f"{response.text[:1000]}"
            )

        try:
            result = response.json()

        except ValueError as error:
            raise RuntimeError(
                "Sarvam returned invalid JSON."
            ) from error

        transcript = result.get("transcript")

        if not isinstance(transcript, str):
            raise RuntimeError(
                f"Transcript missing in Sarvam response: {result}"
            )

        return transcript.strip()

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "Sarvam API request timed out."
        ) from error

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Sarvam connection failed: {error}"
        ) from error


# ==========================================
# SARVAM TRANSCRIPTION
# ==========================================

def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """Transcribe audio using Sarvam AI."""

    if not os.path.isfile(chunk_path):
        raise FileNotFoundError(
            f"Audio file not found: {chunk_path}"
        )

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is not configured."
        )

    try:

        audio = AudioSegment.from_file(chunk_path)

    except Exception as error:

        raise RuntimeError(
            f"Could not read audio file: {error}"
        ) from error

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
                f"sarvam_piece_{i}.wav",
            )

            piece.export(
                piece_path,
                format="wav",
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
    language: str = "english",
) -> str:
    """Choose transcription engine based on language."""

    language = language.lower().strip()

    if language == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)

    return transcribe_chunk_whisper(chunk_path)


# ==========================================
# TRANSCRIBE ALL AUDIO CHUNKS
# ==========================================

def transcribe_all(
    chunks: list,
    language: str = "english",
) -> str:
    """Transcribe all audio chunks and combine results."""

    if not chunks:
        raise ValueError(
            "No audio chunks were provided."
        )

    language = language.lower().strip()

    if language not in ("english", "hinglish"):
        raise ValueError(
            "Unsupported language. Choose english or hinglish."
        )

    engine = (
        "Sarvam AI"
        if language == "hinglish"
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
                language=language,
            )

            if text:
                full_transcript.append(text)

        except Exception as error:

            raise RuntimeError(
                f"Transcription failed on chunk "
                f"{i + 1}/{len(chunks)}: {error}"
            ) from error

    transcript = " ".join(full_transcript).strip()

    if not transcript:
        raise RuntimeError(
            "Transcription completed, but no speech was detected."
        )

    print("Transcription completed successfully.")

    return transcript
