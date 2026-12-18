
import os
import shutil
import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# FFmpeg configuration for Streamlit Linux
FFMPEG_PATH = shutil.which("ffmpeg")
FFPROBE_PATH = shutil.which("ffprobe")

if FFMPEG_PATH:
    AudioSegment.converter = FFMPEG_PATH

if FFPROBE_PATH:
    AudioSegment.ffprobe = FFPROBE_PATH

def download_youtube_audio(url: str) -> str:
    """Download audio and extract it as WAV."""

    if not FFMPEG_PATH:
        raise RuntimeError(
            "FFmpeg not found. Add ffmpeg to packages.txt "
            "and redeploy your Streamlit app."
        )

    output_path = os.path.join(
        DOWNLOAD_DIR, "%(id)s.%(ext)s"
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
        "retries": 3,
        "fragment_retries": 3,
        "extractor_retries": 2,
        "quiet": True,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

        # Find the final WAV output
        filename = os.path.join(
            DOWNLOAD_DIR,
            f"{info['id']}.wav"
        )

    if not os.path.isfile(filename):
        raise FileNotFoundError(
            f"Downloaded WAV file not found: {filename}"
        )

    return filename

def convert_to_wav(input_path: str) -> str:
    """Convert audio/video into mono 16 kHz WAV."""

    if not os.path.isfile(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # Avoid converting an already normalized WAV
    if input_path.lower().endswith(".wav"):
        audio = AudioSegment.from_wav(input_path)

        if audio.channels == 1 and audio.frame_rate == 16000:
            return input_path

    output_path = (
        os.path.splitext(input_path)[0] + "_converted.wav"
    )

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10
) -> list:
    """Split WAV audio into smaller chunks."""

    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be greater than zero.")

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

    return chunks

def process_input(source: str) -> list:
    """Process a YouTube URL or local audio/video file."""

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL. Downloading audio...")
        input_path = download_youtube_audio(source)

    else:

        print("Detected local file.")
        input_path = source

    print("Converting audio to mono 16 kHz WAV...")

    wav_path = convert_to_wav(input_path)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready — {len(chunks)} chunk(s) created.")

    return chunks
