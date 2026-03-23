"""Modelos Pydantic para enrutamiento y validación."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class AssistantRoute(BaseModel):
    """Clasificación de la pregunta del usuario."""

    intent: Literal["weather", "time", "general"] = Field(
        description=(
            "weather: clima, temperatura, lluvia, pronóstico en un lugar; "
            "time: hora actual, qué hora es; "
            "general: conversación u otra consulta de conocimiento"
        )
    )
    entity: Optional[str] = Field(
        default=None,
        description="Ciudad, país o lugar mencionado; null si no aplica o no se indica",
    )

    @field_validator("entity", mode="before")
    @classmethod
    def empty_to_none(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s if s else None


def normalize_question(text: str) -> str:
    q = (text or "").strip()
    if len(q) < 2:
        raise ValueError(
            "Señor, la pregunta debe tener al menos 2 caracteres tras quitar espacios."
        )
    if len(q) > 4000:
        raise ValueError(
            "Señor, la pregunta no puede superar los 4000 caracteres."
        )
    return q
