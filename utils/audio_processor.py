
import os
import glob
import shutil
import yt_dlp

from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# FFmpeg configuration
FFMPEG_PATH = shutil.which("ffmpeg")
FFPROBE_PATH = shutil.which("ffprobe")

if FFMPEG_PATH:
    AudioSegment.converter = FFMPEG_PATH

if FFPROBE_PATH:
    AudioSegment.ffprobe = FFPROBE_PATH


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

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(id)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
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

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        video_id = info.get("id")

        if not video_id:
            raise RuntimeError("Could not identify the downloaded video.")

        # Locate the final WAV file
        wav_files = glob.glob(
            os.path.join(DOWNLOAD_DIR, f"{video_id}*.wav")
        )

        if not wav_files:
            raise FileNotFoundError(
                "YouTube audio download completed, but the WAV file "
                "could not be found."
            )

        return max(wav_files, key=os.path.getmtime)

    except yt_dlp.utils.DownloadError as e:
        error_message = str(e)

        if "403" in error_message:
            raise RuntimeError(
                "YouTube returned HTTP 403 Forbidden. "
                "The hosting server may be blocked or restricted "
                "by YouTube. Updating yt-dlp may help, but this "
                "cannot be guaranteed."
            ) from e

        raise RuntimeError(
            f"YouTube download failed: {error_message}"
        ) from e


def convert_to_wav(input_path: str) -> str:
    """Convert audio/video into mono 16 kHz WAV."""

    if not os.path.isfile(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    audio = AudioSegment.from_file(input_path)

    # Normalize audio
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)

    output_path = (
        os.path.splitext(input_path)[0] + "_converted.wav"
    )

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10
) -> list:
    """Split WAV audio into smaller chunks."""

    if chunk_minutes <= 0:
        raise ValueError(
            "chunk_minutes must be greater than zero."
        )

    if not os.path.isfile(wav_path):
        raise FileNotFoundError(wav_path)

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):

        chunk = audio[start:start + chunk_ms]

        chunk_path = (
            f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        )

        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    if not chunks:
        raise RuntimeError("No audio chunks were created.")

    return chunks


def process_input(source: str) -> list:
    """Process a YouTube URL or local audio/video file."""

    source = source.strip()

    if not source:
        raise ValueError("Please provide a YouTube URL or file path.")

    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL. Downloading audio...")
        input_path = download_youtube_audio(source)

    else:
        print("Detected local file.")

        input_path = source

        if not os.path.isfile(input_path):
            raise FileNotFoundError(
                f"Local file not found: {input_path}"
            )

    print("Converting audio to mono 16 kHz WAV...")

    wav_path = convert_to_wav(input_path)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready — {len(chunks)} chunk(s) created.")

    return chunks
