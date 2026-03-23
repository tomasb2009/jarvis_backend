"""Clima (Open-Meteo) y hora local por zona horaria de la ciudad."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

import httpx

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WMO_ES: dict[int, str] = {
    0: "cielo despejado",
    1: "mayormente despejado",
    2: "parcialmente nublado",
    3: "nublado",
    45: "niebla",
    48: "niebla con escarcha",
    51: "llovizna ligera",
    53: "llovizna moderada",
    55: "llovizna densa",
    56: "llovizna helada ligera",
    57: "llovizna helada densa",
    61: "lluvia ligera",
    63: "lluvia moderada",
    65: "lluvia fuerte",
    66: "lluvia helada ligera",
    67: "lluvia helada fuerte",
    71: "nieve ligera",
    73: "nieve moderada",
    75: "nieve fuerte",
    77: "granizo de nieve",
    80: "chubascos ligeros",
    81: "chubascos moderados",
    82: "chubascos violentos",
    85: "chubascos de nieve ligeros",
    86: "chubascos de nieve fuertes",
    95: "tormenta",
    96: "tormenta con granizo ligero",
    99: "tormenta con granizo fuerte",
}


def _weather_label(code: int) -> str:
    return _WMO_ES.get(code, f"condición meteorológica (código {code})")


def geocode(name: str) -> Optional[dict[str, Any]]:
    q = (name or "").strip()
    if not q:
        return None
    with httpx.Client(timeout=15.0) as client:
        r = client.get(
            GEO_URL,
            params={"name": q, "count": 1, "language": "es"},
        )
        r.raise_for_status()
        data = r.json()
    results = data.get("results") or []
    return results[0] if results else None


def get_weather(location: str) -> str:
    place = geocode(location)
    if not place:
        return (
            f'Señor, no he podido localizar «{location.strip()}». '
            "¿Podría indicar otra ciudad o comprobar la ortografía?"
        )
    lat, lon = place["latitude"], place["longitude"]
    label = place.get("name", location)
    country = place.get("country") or ""
    admin = place.get("admin1") or ""
    where = label
    if admin and admin != label:
        where = f"{label} ({admin})"
    if country:
        where = f"{where}, {country}"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "weather_code,wind_speed_10m,wind_direction_10m"
        ),
        "timezone": "auto",
        "wind_speed_unit": "kmh",
    }
    with httpx.Client(timeout=15.0) as client:
        r = client.get(FORECAST_URL, params=params)
        r.raise_for_status()
        data = r.json()

    cur = data.get("current") or {}
    temp = cur.get("temperature_2m")
    feels = cur.get("apparent_temperature")
    hum = cur.get("relative_humidity_2m")
    code = int(cur.get("weather_code") or 0)
    wind = cur.get("wind_speed_10m")

    parts = [
        f"Señor, en {where} ahora mismo hace {temp} °C "
        f"({_weather_label(code)})"
        if temp is not None
        else f"Señor, en {where}: {_weather_label(code)}."
    ]
    if feels is not None and temp is not None and abs(feels - temp) >= 0.5:
        parts.append(f"Sensación térmica aproximada: {feels} °C.")
    if hum is not None:
        parts.append(f"Humedad relativa: {hum} %.")
    if wind is not None:
        parts.append(f"Viento: {wind} km/h.")
    return " ".join(parts)


def get_time(location: Optional[str] = None) -> str:
    if not (location or "").strip():
        now = datetime.now().astimezone()
        tz_hint = now.strftime("%Z") or str(now.tzinfo)
        return (
            f"Señor, en la zona horaria de este servidor son las "
            f"{now.strftime('%H:%M:%S')} del {now.strftime('%d/%m/%Y')} "
            f"({tz_hint})."
        )

    place = geocode(location)
    if not place:
        return (
            f'Señor, no he podido determinar la hora en «{location.strip()}» '
            "porque no localicé el lugar."
        )

    tz_name = place.get("timezone")
    if not tz_name:
        return (
            f"Señor, encontré «{place.get('name', location)}» pero no dispongo "
            "de zona horaria para mostrar la hora local."
        )

    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        return "Señor, hubo un problema al interpretar la zona horaria del lugar."

    now = datetime.now(tz)
    label = place.get("name", location)
    country = place.get("country") or ""
    suffix = f", {country}" if country else ""
    return (
        f"Señor, en {label}{suffix} son las "
        f"{now.strftime('%H:%M:%S')} del {now.strftime('%d/%m/%Y')} "
        f"(zona {tz_name})."
    )
