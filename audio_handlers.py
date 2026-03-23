from __future__ import annotations

import os
import tempfile
from typing import Optional

from dotenv import load_dotenv
from fastapi import UploadFile
from openai import OpenAI


def transcribe_audio(
    file: UploadFile,
    *,
    whisper_language: Optional[str] = None,
    model: str = "whisper-1",
) -> str:
    """
    Transcribe un archivo de audio a texto usando Whisper (OpenAI).
    """
    content_type = (file.content_type or "").lower()
    if content_type and not content_type.startswith("audio/"):
        raise ValueError(
            f"El archivo debe ser de audio (content-type: {file.content_type})."
        )

    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no está configurada.")

    audio_bytes = file.file.read()
    if not audio_bytes:
        raise ValueError("El archivo de audio está vacío.")

    tmp_path: Optional[str] = None
    try:
        # Windows a veces no permite re-abrir NamedTemporaryFile mientras está abierto.
        fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
        os.write(fd, audio_bytes)
        os.close(fd)

        client = OpenAI(api_key=api_key)
        with open(tmp_path, "rb") as f:
            kwargs = {}
            if whisper_language:
                kwargs["language"] = whisper_language
            transcript = client.audio.transcriptions.create(
                model=model,
                file=f,
                response_format="text",
                **kwargs,
            )

        # Según versión/forma de respuesta, puede ser string u objeto con ".text".
        if isinstance(transcript, str):
            return transcript
        if hasattr(transcript, "text"):
            return transcript.text  # type: ignore[return-value]
        return str(transcript)
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def synthesize_speech(
    text: str,
    *,
    model: str = "gpt-4o-mini-tts",
    voice: str = "cedar",
    speed: float = 1.25,
    response_format: str = "mp3",
) -> bytes:
    """
    Convierte el texto a audio con TTS (OpenAI) y devuelve bytes MP3.
    """
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no está configurada.")

    tts_text = " ".join((text or "").splitlines()).strip()
    if not tts_text:
        raise ValueError("El texto para TTS está vacío.")

    client = OpenAI(api_key=api_key)
    speech = client.audio.speech.create(
        model=model,
        voice=voice,
        input=tts_text,
        speed=speed,
        response_format=response_format,
    )
    return speech.read()

