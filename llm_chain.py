"""Enrutamiento con LangChain (salida estructurada) y respuestas generales."""

from __future__ import annotations

import os
import re
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from api_handlers import get_time, get_weather
from schemas import AssistantRoute, normalize_question

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

chat_history: list[HumanMessage | AIMessage] = []

_router = None


def _extract_place(text: str) -> Optional[str]:
    patterns = [
        r"\ben\s+([A-Za-zÁÉÍÓÚÜáéíóúüÑñ][A-Za-zÁÉÍÓÚÜáéíóúüÑñ\s\-]{1,80}?)(?=\?|$|,|\.|\s+y\s|\s+por\s)",
        r"\bde\s+([A-Za-zÁÉÍÓÚÜáéíóúüÑñ][A-Za-zÁÉÍÓÚÜáéíóúüÑñ\s\-]{1,80}?)(?=\?|$|,|\.)",
        r"\bpara\s+([A-Za-zÁÉÍÓÚÜáéíóúüÑñ][A-Za-zÁÉÍÓÚÜáéíóúüÑñ\s\-]{1,80}?)(?=\?|$|,|\.)",
    ]
    for pat in patterns:
        m = re.search(pat, text.strip(), re.IGNORECASE)
        if m:
            s = m.group(1).strip()
            if len(s) >= 2:
                return s
    return None


def _fallback_route(question: str) -> AssistantRoute:
    """Si no hay API key o falla el modelo, clasificación mínima por palabras clave."""
    q = question.strip()
    low = q.lower()
    place = _extract_place(q)

    weather_hits = (
        "clima" in low
        or "temperatura" in low
        or "lluvia" in low
        or "soleado" in low
        or "nublado" in low
        or "pronóstico" in low
        or "pronostico" in low
        or "qué tiempo hace" in low
        or "que tiempo hace" in low
        or "cómo está el tiempo" in low
        or "como esta el tiempo" in low
    )
    time_hits = (
        "qué hora" in low
        or "que hora" in low
        or re.search(r"\bhora\b", low) is not None
        or "fecha y hora" in low
    )

    if weather_hits and not time_hits:
        return AssistantRoute(intent="weather", entity=place)
    if time_hits and not weather_hits:
        return AssistantRoute(intent="time", entity=place)
    if weather_hits and time_hits:
        pos_t = low.find("hora")
        pos_w = min(
            (low.find(k) for k in ("clima", "temperatura", "tiempo hace") if k in low),
            default=-1,
        )
        if pos_t != -1 and (pos_w == -1 or pos_t < pos_w):
            return AssistantRoute(intent="time", entity=place)
        return AssistantRoute(intent="weather", entity=place)
    return AssistantRoute(intent="general", entity=place)


def _router_llm() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY no está configurada.")
    return ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        temperature=0,
    )


def _chat_llm() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY no está configurada.")
    return ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        temperature=0.45,
    )


def _build_router_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Clasificas preguntas en una de tres intenciones: weather, time, general. "
                "weather: temperatura, clima, lluvia, sol, pronóstico, qué tiempo hace. "
                "time: hora actual, qué hora es, fecha y hora. "
                "general: todo lo demás (conversación, explicaciones, opiniones). "
                "En entity pon el nombre del lugar (ciudad/país) si el usuario lo menciona "
                "o es obvio; si pide clima/hora sin lugar, entity null.",
            ),
            (
                "human",
                "Idioma preferido para las respuestas al usuario: {language}\n"
                "Pregunta:\n{question}",
            ),
        ]
    )
    llm = _router_llm().with_structured_output(AssistantRoute)
    return prompt | llm


def _build_general_chain(language: str):
    lang = language or "es"
    system = (
        f"Eres un asistente profesional. Respondes en {lang} con claridad y buen tono. "
        "Trata al usuario de «señor» de forma natural y respetuosa (no abuses del término). "
        "Diríjase al usuario de usted cuando corresponda. Sea útil y completo cuando la pregunta lo requiera. "
        "Para que el texto sea fácil de leer en voz alta: usa puntuación natural, frases completas y un ritmo fluido; "
        "evita elipsis, repeticiones innecesarias y saltos de línea."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "{question}"),
        ]
    )
    return prompt | _chat_llm() | StrOutputParser()


def _get_router():
    global _router
    if _router is None and OPENAI_API_KEY:
        _router = _build_router_chain()
    return _router


def _classify(q: str, language: str) -> AssistantRoute:
    chain = _get_router()
    if chain is None:
        return _fallback_route(q)
    try:
        return chain.invoke({"question": q, "language": language})
    except Exception:
        return _fallback_route(q)


def responder(question: str, language: str = "es") -> str:
    global chat_history
    q = normalize_question(question)
    lang = (language or "es").strip() or "es"

    route = _classify(q, lang)

    if route.intent == "weather":
        loc = route.entity
        if not loc:
            answer = (
                "Señor, ¿para qué ciudad o lugar desea que consulte el clima? "
                "Indíquemelo en su próxima pregunta, por favor."
            )
        else:
            answer = get_weather(loc)
    elif route.intent == "time":
        answer = get_time(route.entity)
    else:
        if not OPENAI_API_KEY:
            answer = (
                "Señor, para elaborar una respuesta a esta consulta necesito la variable "
                "de entorno OPENAI_API_KEY configurada."
            )
        else:
            try:
                answer = _build_general_chain(lang).invoke({"question": q})
            except Exception:
                answer = (
                    "Señor, en este momento no pude obtener respuesta del modelo de lenguaje. "
                    "Compruebe su clave API y la conexión, por favor."
                )

    chat_history.append(HumanMessage(content=q))
    chat_history.append(AIMessage(content=answer))
    return answer


def get_history() -> list[dict[str, str]]:
    return [
        {
            "role": "assistant" if isinstance(msg, AIMessage) else "user",
            "content": msg.content,
        }
        for msg in chat_history
    ]
