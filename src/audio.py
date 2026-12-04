"""Speech-to-text and text-to-speech helpers."""
from pathlib import Path
from tempfile import NamedTemporaryFile

from openai import OpenAI


def transcribe_audio(client: OpenAI, audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Transcribe an audio recording into text."""
    with NamedTemporaryFile(suffix=suffix, delete=True) as audio_file:
        audio_file.write(audio_bytes)
        audio_file.flush()
        with open(audio_file.name, "rb") as audio:
            result = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio,
            )
    return result.text.strip()


def synthesize_speech(client: OpenAI, text: str) -> bytes:
    """Generate spoken audio for an assistant response."""
    response = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=text[:4000],
    )
    return response.read()
