"""Speech-to-text and text-to-speech helpers."""
from io import BytesIO

from openai import OpenAI


def transcribe_audio(client: OpenAI, audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Transcribe an in-memory audio recording into text."""
    audio_file = BytesIO(audio_bytes)
    audio_file.name = f"recording{suffix}"
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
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
