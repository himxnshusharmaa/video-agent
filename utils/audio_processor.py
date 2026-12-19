
import os
import glob
import shutil
from pathlib import Path

import yt_dlp
from pydub import AudioSegment


# ==========================================
# DIRECTORY CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DOWNLOAD_DIR = BASE_DIR / "downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# FFMPEG CONFIGURATION
# ==========================================

FFMPEG_PATH = shutil.which("ffmpeg")
FFPROBE_PATH = shutil.which("ffprobe")
DENO_PATH = shutil.which("deno")

if FFMPEG_PATH:
    AudioSegment.converter = FFMPEG_PATH

if FFPROBE_PATH:
    AudioSegment.ffprobe = FFPROBE_PATH


# ==========================================
# YOUTUBE AUDIO DOWNLOAD
# ==========================================

def download_youtube_audio(url: str) -> str:
    """Download YouTube audio and convert it to WAV."""

    if not FFMPEG_PATH:
        raise RuntimeError(
            "FFmpeg not found. Add 'ffmpeg' to packages.txt "
            "and redeploy your Streamlit app."
        )

    if not FFPROBE_PATH:
        raise RuntimeError(
            "FFprobe not found. Check your FFmpeg installation."
        )

    output_template = str(
        DOWNLOAD_DIR / "%(id)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "ffmpeg_location": FFMPEG_PATH,

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],

        "noplaylist": True,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": False,
    }

    # Use Deno when available for yt-dlp JavaScript support.
    if DENO_PATH:
        ydl_opts["js_runtimes"] = {
            "deno": {
                "path": DENO_PATH,
            }
        }

    try:

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(
                url,
                download=True,
            )

        if not info:
            raise RuntimeError(
                "Could not retrieve YouTube video information."
            )

        video_id = info.get("id")

        if not video_id:
            raise RuntimeError(
                "Could not identify the downloaded video."
            )

        wav_files = glob.glob(
            str(DOWNLOAD_DIR / f"{video_id}*.wav")
        )

        if not wav_files:
            raise FileNotFoundError(
                "Download completed, but the WAV file "
                "could not be found."
            )

        return max(
            wav_files,
            key=os.path.getmtime,
        )

    except yt_dlp.utils.DownloadError as error:

        error_message = str(error)

        if "403" in error_message:
            raise RuntimeError(
                "YouTube returned HTTP 403 Forbidden. "
                "The hosting server may be blocked or restricted "
                "by YouTube. Updating yt-dlp may help, but "
                "this cannot be guaranteed. Try uploading "
                "the audio or video file instead."
            ) from error

        raise RuntimeError(
            f"YouTube download failed: {error_message}"
        ) from error

    except Exception as error:

        if isinstance(error, (RuntimeError, FileNotFoundError)):
            raise

        raise RuntimeError(
            f"Audio download error: {error}"
        ) from error


# ==========================================
# AUDIO CONVERSION
# ==========================================

def convert_to_wav(input_path: str) -> str:
    """Convert audio/video into mono 16 kHz WAV."""

    if not FFMPEG_PATH:
        raise RuntimeError(
            "FFmpeg is not installed or not available in PATH."
        )

    if not FFPROBE_PATH:
        raise RuntimeError(
            "FFprobe is not installed or not available in PATH."
        )

    if not os.path.isfile(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    try:

        audio = AudioSegment.from_file(input_path)

        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)

        output_path = (
            os.path.splitext(input_path)[0]
            + "_converted.wav"
        )

        audio.export(
            output_path,
            format="wav",
        )

        return output_path

    except Exception as error:

        raise RuntimeError(
            f"Audio conversion failed: {error}"
        ) from error


# ==========================================
# AUDIO CHUNKING
# ==========================================

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10,
) -> list:
    """Split WAV audio into smaller chunks."""

    if chunk_minutes <= 0:
        raise ValueError(
            "chunk_minutes must be greater than zero."
        )

    if not os.path.isfile(wav_path):
        raise FileNotFoundError(
            f"WAV file not found: {wav_path}"
        )

    try:

        audio = AudioSegment.from_wav(wav_path)

        chunk_ms = chunk_minutes * 60 * 1000

        chunks = []

        for i, start in enumerate(
            range(0, len(audio), chunk_ms)
        ):

            chunk = audio[start:start + chunk_ms]

            chunk_path = (
                f"{os.path.splitext(wav_path)[0]}"
                f"_chunk_{i}.wav"
            )

            chunk.export(
                chunk_path,
                format="wav",
            )

            chunks.append(chunk_path)

        if not chunks:
            raise RuntimeError(
                "No audio chunks were created."
            )

        return chunks

    except Exception as error:

        if isinstance(error, RuntimeError):
            raise

        raise RuntimeError(
            f"Audio chunking failed: {error}"
        ) from error


# ==========================================
# MAIN INPUT PROCESSOR
# ==========================================

def process_input(source: str) -> list:
    """
    Process a YouTube URL or local audio/video file.

    Returns:
        List of WAV chunk file paths.
    """

    source = str(source).strip()

    if not source:
        raise ValueError(
            "Please provide a YouTube URL or file path."
        )

    # STEP 1: Identify input source.

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL.")

        input_path = download_youtube_audio(source)

    else:

        print("Detected local audio/video file.")

        input_path = source

        if not os.path.isfile(input_path):
            raise FileNotFoundError(
                f"Local file not found: {input_path}"
            )

    # STEP 2: Convert audio.

    print("Converting audio to mono 16 kHz WAV...")

    wav_path = convert_to_wav(input_path)

    # STEP 3: Create chunks.

    print("Creating audio chunks...")

    chunks = chunk_audio(
        wav_path,
        chunk_minutes=10,
    )

    print(
        f"Audio processing complete. "
        f"{len(chunks)} chunk(s) created."
    )

    return chunks
