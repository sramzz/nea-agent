"""Recordatorios de la cita que manda Vocero raíz (vocero-crm 070).

Los manda el CRM, nunca Nea: un barrido suyo los envía por WhatsApp con una
plantilla aprobada (origen «automatico»). A Nea le toca decirlo bien:

- **N1 — avisar al agendar.** Si salen de verdad, al proponer confirmar la
  cita Nea le avisa al lead que le llegarán recordatorios por WhatsApp, con los
  tiempos configurados. Es un aviso, no una pregunta (decisión del dueño, a
  diferencia del `reminderConsent` de Vocero Cloud). Quien no los quiere lo
  dice y la cita se reserva con `recordatoriosAceptados: false`.
- **N2 — entender la respuesta.** El historial del CRM no llega a Nea, así que
  el contexto trae en `booking.next.recordatoriosEnviados` qué recordatorio
  salió (eso vive en `app/prompt.py`, con las demás líneas de la cita).

Prometer de más es peor que callar, así que se promete solo con TODO a favor
(`tiempos_prometibles`): el perfil dice `activos: true`, el contexto dice
`contact.sinRecordatorios: false` (que falte no basta), la conversación es de
WhatsApp y el CRM es el raíz. Y de los tiempos, solo los que todavía alcanzan
antes de esa cita (`vigentes`): a una cita para mañana en la tarde no le llega
el de «1 semana».

Todo es puro: se prueba con fechas fijas.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta
from typing import Any

# Las unidades que escribe el CRM («1 semana», «90 minutos»), en singular y
# sin acentos; el plural y los acentos se quitan al leer.
_UNIDADES = {
    "minuto": timedelta(minutes=1),
    "hora": timedelta(hours=1),
    "dia": timedelta(days=1),
    "semana": timedelta(weeks=1),
}
_ANTES = re.compile(r"^(\d{1,4})\s*([a-z]+?)s?$")


def _plano(texto: str) -> str:
    sin = unicodedata.normalize("NFD", texto.strip().lower())
    return "".join(c for c in sin if unicodedata.category(c) != "Mn")


def antelacion(texto: Any) -> timedelta | None:
    """«1 semana» → 7 días; «90 minutos» → 90 min. None si no se entiende.

    Lo que no se entiende no se promete: sin saber cuánto es, no hay cómo
    saber si todavía alcanza antes de la cita.
    """
    if not isinstance(texto, str):
        return None
    m = _ANTES.match(" ".join(_plano(texto).split()))
    if not m or m.group(2) not in _UNIDADES or int(m.group(1)) <= 0:
        return None
    return int(m.group(1)) * _UNIDADES[m.group(2)]


def recordatorios_del_perfil(payload: Any) -> tuple[bool, tuple[str, ...]]:
    """`agenda.recordatorios` del perfil → (activos, antes).

    Falta la llave (un CRM anterior a la 070, o la agenda apagada) ⇒ apagados.
    `activos` vale solo si es `true` de verdad, no algo que lo parezca.
    """
    agenda = payload.get("agenda") if isinstance(payload, dict) else None
    bloque = agenda.get("recordatorios") if isinstance(agenda, dict) else None
    if not isinstance(bloque, dict):
        return False, ()
    antes = bloque.get("antes")
    tiempos = tuple(
        t.strip() for t in (antes if isinstance(antes, list) else []) if isinstance(t, str) and t.strip()
    )
    return bloque.get("activos") is True, tiempos


def tiempos_prometibles(
    *,
    activos: bool,
    antes: tuple[str, ...] | list[str],
    context: dict[str, Any] | None,
    canal: str | None,
    crm_raiz: bool,
) -> tuple[str, ...]:
    """Los tiempos que se le pueden prometer a ESTE lead; vacía ⇒ ni mencionarlos.

    - `activos`: el interruptor del negocio encendido y la plantilla aprobada
      (lo dice el perfil; `false` ⇒ en pausa, no se promete).
    - `contact.sinRecordatorios` tiene que venir y ser `false`: con `true` el
      equipo lo dio de baja; si falta, el CRM no lo está diciendo.
    - Solo WhatsApp: Instagram y Messenger no tienen plantillas.
    - Solo el CRM raíz: la agenda v2 de Vocero Cloud tiene su propio
      consentimiento por cita (`reminderConsent`) y no conoce
      `recordatoriosAceptados`.
    """
    if not activos or not crm_raiz:
        return ()
    contact = (context or {}).get("contact") or {}
    if contact.get("sinRecordatorios") is not False:
        return ()
    if (canal or "").strip().lower() != "whatsapp":
        return ()
    # Lo que no se entiende no se promete: ni en la línea general del prompt
    # ni en cada horario (así nunca se contradicen).
    return tuple(t for t in antes if antelacion(t) is not None)


def prometibles(crm: Any, profile: Any, context: dict[str, Any] | None, canal: str | None) -> tuple[str, ...]:
    """`tiempos_prometibles` con lo que hay en un turno o en el seguimiento.

    Sin `canal` (el seguimiento no viene de un despacho) vale el
    `contact.channel` del contexto. El CRM raíz se reconoce por
    `recordatorios_por_cita`; la agenda v2 de cloud manda su propio flujo.
    """
    contact = (context or {}).get("contact") or {}
    return tiempos_prometibles(
        activos=getattr(profile, "recordatorios_activos", False),
        antes=getattr(profile, "recordatorios_antes", ()),
        context=context,
        canal=canal or contact.get("channel"),
        crm_raiz=bool(getattr(crm, "recordatorios_por_cita", False))
        and not getattr(crm, "supports_agenda_v2", False),
    )


def vigentes(antes: tuple[str, ...] | list[str], inicio: datetime, ahora: datetime) -> list[str]:
    """Los tiempos cuya hora de envío (`inicio − antelación`) todavía no pasa.

    Es la misma regla del CRM: uno cuya hora ya pasó al agendar no sale. Se
    conserva el orden del perfil (de la más lejana a la más cercana).
    """
    out: list[str] = []
    for texto in antes:
        delta = antelacion(texto)
        if delta is not None and inicio - delta > ahora:
            out.append(texto)
    return out


# Margen al PROMETER antes de reservar: entre la oferta (o la propuesta) y el
# «sí» del lead pasan minutos, y un recordatorio cuya hora de envío queda
# antes de la reserva ya no sale. La línea de la confirmación se calcula al
# reservar, sin margen.
MARGEN_DE_PROPUESTA = timedelta(minutes=15)


def frase_de_tiempos(tiempos: list[str]) -> str:
    """["1 semana", "1 día", "1 hora"] → «1 semana, 1 día y 1 hora antes»."""
    if not tiempos:
        return ""
    if len(tiempos) == 1:
        return f"{tiempos[0]} antes"
    return f"{', '.join(tiempos[:-1])} y {tiempos[-1]} antes"


# Lo que sigue lo lee la persona: sin «tú» ni «usted» (077). El trato lo fija
# el perfil de cada negocio, y un texto fijo con trato propio lo contradice.


def linea_de_aviso(tiempos: list[str], segun_horario: bool = False) -> str:
    """La frase del aviso antes de confirmar (N1): un dato, no una pregunta.

    `segun_horario`: a no todos los horarios ofrecidos les alcanzan los mismos.
    """
    matiz = ", según el horario elegido" if segun_horario else ""
    return f"Llegarán recordatorios por WhatsApp {frase_de_tiempos(tiempos)}{matiz}."


def rechazo_creible(texto_reciente: str | None) -> bool:
    """¿El lead habló de recordatorios en lo último que escribió?

    Un «no los quiero» solo cuenta si el lead ya oyó el aviso o habló de
    ellos: si no, `recordatorios_aceptados=false` lo decidió el modelo, no él.
    """
    return "recordatorio" in _plano(texto_reciente or "")


def linea_de_confirmacion(tiempos: list[str], rechazados: bool) -> str | None:
    """La línea fija de la confirmación de la cita (N1, en código).

    Lo que el modelo olvide decir, el código lo dice. Sin tiempos que alcancen,
    nada: prometer un recordatorio que no va a salir es justo lo que no se hace.
    """
    if rechazados:
        return "No se enviarán recordatorios de esta cita."
    if not tiempos:
        return None
    return f"Llegarán recordatorios por WhatsApp {frase_de_tiempos(tiempos)} de la cita."

