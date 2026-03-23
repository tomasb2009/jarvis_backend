from typing import Annotated
import base64

from fastapi import FastAPI, HTTPException, Query, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api_handlers import get_time, get_weather
from llm_chain import get_history, responder
from audio_handlers import synthesize_speech, transcribe_audio
from schemas import normalize_question

app = FastAPI(
    title="Asistente Jarvis",
    description="Valida la pregunta, enruta a clima (Open-Meteo), hora o respuesta con LangChain.",
    version="1.0.0",
)


@app.exception_handler(RequestValidationError)
async def request_validation_handler(_, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Señor, revise los parámetros enviados.",
            "errors": exc.errors(),
        },
    )


@app.get("/ask")
def ask(
    question: Annotated[
        str,
        Query(
            ...,
            min_length=1,
            max_length=4000,
            description="Pregunta del usuario",
        ),
    ],
    language: Annotated[
        str,
        Query(
            min_length=2,
            max_length=10,
            description="Código de idioma (p. ej. es, en)",
        ),
    ] = "es",
):
    try:
        q = normalize_question(question)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    answer = responder(q, language.strip() or "es")
    return {"answer": answer}


@app.post("/ask-audio")
def ask_audio(
    file: UploadFile = File(...),
    language: Annotated[
        str,
        Query(
            min_length=2,
            max_length=10,
            description="Código de idioma para la respuesta (p. ej. es, en)",
        ),
    ] = "es",
    whisper_language: Annotated[
        str | None,
        Query(
            min_length=2,
            max_length=10,
            description="Código de idioma para Whisper (opcional; si se omite, detecta automáticamente)",
        ),
    ] = None,
):
    try:
        transcript = transcribe_audio(
            file,
            whisper_language=whisper_language.strip() if whisper_language else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"No pude transcribir el audio: {e}"
        ) from e

    try:
        answer = responder(transcript, language.strip() or "es")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        audio_bytes = synthesize_speech(answer)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"No pude generar el audio TTS: {e}"
        ) from e

    audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
    return {
        "transcript": transcript,
        "answer": answer,
        "audio_base64": audio_base64,
        "audio_mime_type": "audio/mpeg",
    }


@app.get("/weather")
def weather(
    location: Annotated[str, Query(min_length=1, max_length=200)] = "Buenos Aires",
):
    return {"weather": get_weather(location.strip())}


@app.get("/time")
def time_endpoint(
    location: Annotated[
        str | None,
        Query(max_length=200, description="Ciudad para hora local; vacío = servidor"),
    ] = None,
):
    loc = (location or "").strip() or None
    return {"time": get_time(loc)}


@app.get("/history")
def history():
    return {"history": get_history()}
