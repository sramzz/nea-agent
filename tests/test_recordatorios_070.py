"""vocero-crm 070 — Recordatorios de la cita: lo que le toca a Nea.

El CRM los manda (origen «automatico»); Nea nunca. A Nea le toca:

- N1: avisar al proponer confirmar la cita —un aviso, no una pregunta— con
  los tiempos que todavía alcanzan antes de ESA cita, y repetirlo en una línea
  fija de la confirmación. Con cualquier campo ausente o en falso, callar.
  Quien no los quiere: `recordatoriosAceptados: false`.
- N2: entender a qué cita responde quien contesta un recordatorio
  (`booking.next.recordatoriosEnviados` + `sede`): confirma → gracias; no
  puede → horarios y mover; cancelar sin fecha → el equipo (handoff). Con el
  hilo en manos del equipo, no intervenir.

Todo opcional: contra un CRM sin los campos, Nea se porta como antes.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Any

import httpx
import pytest

from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.profile import BusinessProfile, profile_from_payload
from app.prompt import build_system_prompt
from app.recordatorios import (
    antelacion,
    frase_de_tiempos,
    linea_de_confirmacion,
    recordatorios_del_perfil,
    tiempos_prometibles,
    vigentes,
)
from app.state import Conversation, OfferedSlot
from app.tools import ToolRuntime, tool_schemas
from tests.conftest import (
    CRM_CONV_ID,
    CRM_URL,
    IDENTITY,
    crm_context,
    despachar,
    make_ctx,
    mock_crm_basics,
)

TIEMPOS = ("1 semana", "1 día", "1 hora")
CON_WHATSAPP = {"contact": {"sinRecordatorios": False, "channel": "whatsapp"}}
BOGOTA = "America/Bogota"


def _nombres(schemas: list[dict[str, Any]]) -> set[str]:
    return {t["function"]["name"] for t in schemas}


def _book_session(schemas: list[dict[str, Any]]) -> dict[str, Any]:
    return next(t for t in schemas if t["function"]["name"] == "book_session")["function"]["parameters"]


# --- Las antelaciones en palabras -----------------------------------------


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("1 semana", timedelta(weeks=1)),
        ("2 semanas", timedelta(weeks=2)),
        ("1 día", timedelta(days=1)),
        ("3 dias", timedelta(days=3)),
        ("1 Hora", timedelta(hours=1)),
        ("2 horas", timedelta(hours=2)),
        ("90 minutos", timedelta(minutes=90)),
        ("15 minuto", timedelta(minutes=15)),
        ("  1   día ", timedelta(days=1)),
    ],
)
def test_entiende_lo_que_escribe_el_crm(texto, esperado):
    assert antelacion(texto) == esperado


@pytest.mark.parametrize("texto", ["1 mes", "una hora", "0 horas", "", "horas", None, 60, "1 día y 2 horas"])
def test_lo_que_no_entiende_no_lo_promete(texto):
    assert antelacion(texto) is None


def test_a_la_cita_de_manana_en_la_tarde_no_le_llega_la_de_una_semana():
    ahora = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
    manana_tarde = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)
    assert vigentes(TIEMPOS, manana_tarde, ahora) == ["1 día", "1 hora"]


def test_a_tres_dias_sin_la_de_una_semana():
    ahora = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
    assert vigentes(TIEMPOS, ahora + timedelta(days=3), ahora) == ["1 día", "1 hora"]
    assert vigentes(TIEMPOS, ahora + timedelta(days=10), ahora) == list(TIEMPOS)


def test_a_media_hora_ninguno_y_lo_raro_no_cuenta():
    ahora = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
    assert vigentes(TIEMPOS, ahora + timedelta(minutes=30), ahora) == []
    assert vigentes(("1 mes", "90 minutos"), ahora + timedelta(hours=2), ahora) == ["90 minutos"]


def test_la_frase_en_espanol():
    assert frase_de_tiempos([]) == ""
    assert frase_de_tiempos(["1 hora"]) == "1 hora antes"
    assert frase_de_tiempos(["1 día", "1 hora"]) == "1 día y 1 hora antes"
    assert frase_de_tiempos(list(TIEMPOS)) == "1 semana, 1 día y 1 hora antes"


def test_la_linea_fija_de_la_confirmacion():
    assert linea_de_confirmacion(["1 día", "1 hora"], False) == (
        "Llegarán recordatorios por WhatsApp 1 día y 1 hora antes de la cita."
    )
    assert linea_de_confirmacion([], False) is None
    assert "No se enviarán recordatorios" in (linea_de_confirmacion(["1 día"], True) or "")


# --- El perfil ------------------------------------------------------------


def test_el_perfil_lee_agenda_recordatorios():
    perfil = profile_from_payload(
        {"profile": {"name": "Sofi"}, "agenda": {"recordatorios": {"activos": True, "antes": list(TIEMPOS)}}},
        "Nea",
    )
    assert perfil.recordatorios_activos is True
    assert perfil.recordatorios_antes == TIEMPOS


@pytest.mark.parametrize(
    "payload",
    [
        {},  # CRM anterior a la 070
        {"agenda": {}},
        {"agenda": None},
        {"agenda": {"recordatorios": {"activos": False, "antes": ["1 día"]}}},
        {"agenda": {"recordatorios": {"activos": "true", "antes": ["1 día"]}}},
        {"agenda": {"recordatorios": "sí"}},
    ],
)
def test_sin_el_bloque_o_en_falso_los_recordatorios_quedan_apagados(payload):
    activos, _ = recordatorios_del_perfil(payload)
    assert activos is False
    assert profile_from_payload({"profile": {}, **payload}, "Nea").recordatorios_activos is False


def test_antes_tolera_basura():
    _, antes = recordatorios_del_perfil(
        {"agenda": {"recordatorios": {"activos": True, "antes": ["1 día", 3, "", None, " 1 hora "]}}}
    )
    assert antes == ("1 día", "1 hora")


# --- ¿Se pueden prometer? -------------------------------------------------


def _prometibles(**cambios: Any) -> tuple[str, ...]:
    args: dict[str, Any] = dict(
        activos=True, antes=TIEMPOS, context=CON_WHATSAPP, canal="whatsapp", crm_raiz=True
    )
    args.update(cambios)
    return tiempos_prometibles(**args)


def test_con_todo_a_favor_se_prometen():
    assert _prometibles() == TIEMPOS


@pytest.mark.parametrize(
    "cambios",
    [
        {"activos": False},
        {"context": {"contact": {"sinRecordatorios": True}}},  # el equipo lo dio de baja
        {"context": {"contact": {}}},  # el contexto no lo dice
        {"context": None},
        {"canal": "instagram"},
        {"canal": "messenger"},
        {"canal": None},
        {"crm_raiz": False},  # Vocero Cloud: su consentimiento por cita
        {"antes": ()},
    ],
)
def test_con_cualquier_cosa_en_contra_no_se_mencionan(cambios):
    assert _prometibles(**cambios) == ()


# --- N1 en el prompt ------------------------------------------------------

AHORA = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)  # sáb 10:00 en Bogotá
MANANA_TARDE = datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)  # dom 15:00


def _prompt(
    prometibles: tuple[str, ...] = (),
    *,
    v2: bool = False,
    booking: dict[str, Any] | None = None,
    offered: list[OfferedSlot] | None = None,
) -> str:
    context: dict[str, Any] = {"contact": {"name": "Ana"}}
    if booking is not None:
        context["booking"] = booking
    return build_system_prompt(
        profile=BusinessProfile(),
        context=context,
        conv=Conversation(id=1, wa_identity=IDENTITY, greeted=True),
        offered=offered,
        now=AHORA,
        recordatorios=v2,
        recordatorios_por_whatsapp=prometibles,
    ).split("CONTEXTO ACTUAL:", 1)[1]


def _slot(inicio: datetime, label: str = "mañana domingo 6 de diciembre, 15:00") -> OfferedSlot:
    return OfferedSlot(conversation_id=1, start_utc=inicio, end_utc=None, label=label)


def test_n1_el_prompt_pide_avisar_sin_pedir_permiso():
    bloque = _prompt(TIEMPOS)
    assert "AVÍSALE" in bloque
    assert "1 semana, 1 día y 1 hora antes" in bloque
    assert "no una pregunta" in bloque
    assert "recordatorios_aceptados=false" in bloque
    assert "al equipo" in bloque and "handoff" in bloque
    assert "NO manda recordatorios" not in bloque
    # Sirve a cualquier negocio: ni palabras de clínica ni un trato impuesto.
    assert "recepción" not in bloque
    assert "en el trato del negocio" in bloque


def test_n1_cada_horario_dice_que_recordatorios_le_alcanzan():
    bloque = _prompt(TIEMPOS, offered=[_slot(MANANA_TARDE), _slot(AHORA + timedelta(minutes=30), "hoy 10:30")])
    assert "start_utc=2026-12-06T20:00:00Z, recordatorios: 1 día y 1 hora antes)" in bloque
    assert "recordatorios: ninguno)" in bloque
    assert "recordatorios: 1 semana" not in bloque


def test_n1_sin_recordatorios_el_prompt_queda_como_antes():
    bloque = _prompt(())
    assert "NO manda recordatorios" in bloque
    assert "AVÍSALE" not in bloque
    sin_nada = _prompt((), offered=[_slot(MANANA_TARDE)])
    assert "recordatorios:" not in sin_nada


def test_n1_la_agenda_v2_de_cloud_no_cambia():
    bloque = _prompt(TIEMPOS, v2=True, offered=[_slot(MANANA_TARDE)])
    assert "AVÍSALE" not in bloque
    assert "recordatorios:" not in bloque


# --- N2 en el prompt ------------------------------------------------------


def _cita(**extra: Any) -> dict[str, Any]:
    return {
        "id": "bk_1",
        "status": "agendada",
        "startUtc": "2026-12-06T20:00:00.000Z",
        "endUtc": "2026-12-06T20:30:00.000Z",
        "label": "mañana domingo, 6 de diciembre, 15:00",
        "meetingLink": None,
        "linkPending": False,
        **extra,
    }


def test_n2_sabe_a_que_cita_responde_quien_contesta_un_recordatorio():
    bloque = _prompt(
        booking={
            "timezone": BOGOTA,
            "next": _cita(
                sede="Norte",
                recordatoriosEnviados=[
                    {"antes": "1 semana", "enviadoAt": "2026-11-29T20:00:04.000Z"},
                    {"antes": "1 día", "enviadoAt": "2026-12-05T20:00:04.000Z"},
                ],
            ),
            "unresolved": None,
        }
    )
    assert "YA tiene cita agendada: mañana domingo, 6 de diciembre, 15:00 (sede Norte)." in bloque
    # El último que salió, con su hora local de Bogotá.
    assert "el de 1 día antes, que salió el sábado 5 de diciembre de 2026 a las 15:00" in bloque
    assert "agradécele" in bloque
    assert "propose_slots" in bloque and "reschedule_session" in bloque
    assert "el equipo le ayuda" in bloque and "llama handoff" in bloque
    assert "recepción" not in bloque
    assert "no le digas que ya quedó cancelada" in bloque


@pytest.mark.parametrize("extra", [{}, {"recordatoriosEnviados": []}, {"sede": None, "recordatoriosEnviados": None}])
def test_n2_sin_recordatorio_enviado_no_hay_linea(extra):
    bloque = _prompt(booking={"timezone": BOGOTA, "next": _cita(**extra), "unresolved": None})
    assert "ya le llegó el recordatorio" not in bloque
    assert "(sede" not in bloque


def test_n2_la_cita_en_curso_dice_su_sede():
    bloque = _prompt(
        booking={"timezone": BOGOTA, "next": None, "unresolved": _cita(sede="Centro", endUtc="2026-12-05T15:30:00Z")}
    )
    assert "(sede Centro)" in bloque


# --- N1 en las herramientas -----------------------------------------------


def test_book_session_gana_un_campo_opcional_solo_con_recordatorios():
    assert "recordatorios_aceptados" not in _book_session(tool_schemas(True))["properties"]
    params = _book_session(tool_schemas(True, recordatorios=True))
    assert "recordatorios_aceptados" in params["properties"]
    # Obligatorio sería una pregunta que el modelo le haría a todos.
    assert "recordatorios_aceptados" not in params["required"]
    # Sin agenda no hay book_session, con o sin recordatorios.
    assert "book_session" not in _nombres(tool_schemas(False, recordatorios=True))


def test_la_agenda_v2_conserva_su_consentimiento():
    params = _book_session(tool_schemas(True, agenda_v2=True, recordatorios=True))
    assert "recordatorios_aceptados" in params["required"]


SLOT_RESPUESTA = {"bookingId": "bk_1", "meetingLink": None, "linkPending": False, "label": "dom 6 dic, 15:00"}


async def _runtime(
    inicio: datetime,
    recordatorios: tuple[str, ...] = TIEMPOS,
    avisados: bool = True,
    conversacion: str | None = None,
):
    ctx = make_ctx()
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    await ctx.store.replace_offered_slots(conv.id, [_slot(inicio, "mañana domingo 6 de diciembre, 15:00")])
    runtime = ToolRuntime(
        ctx,
        conv,
        CRM_CONV_ID,
        conversacion_reciente=conversacion,
        recordatorios=recordatorios,
        recordatorios_avisados=avisados,
    )
    return runtime, ctx


def _iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


async def test_n1_la_confirmacion_repite_los_recordatorios(respx_mock):
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio)
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    resultado = await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí, el domingo"})
    assert resultado["ok"] is True
    assert resultado["recordatorios_por_whatsapp"] == "1 día y 1 hora antes"
    cuerpo = json.loads(ruta.calls[0].request.content)
    assert "recordatoriosAceptados" not in cuerpo  # omitido ⇒ sí
    texto = runtime.finalize_reply("¡Listo! Tu cita quedó agendada.")
    assert texto.endswith("Llegarán recordatorios por WhatsApp 1 día y 1 hora antes de la cita.")
    assert "1 semana" not in texto
    await ctx.crm.aclose()


async def test_n1_sin_aviso_todavia_no_reserva(respx_mock):
    """El dueño decidió avisar ANTES de confirmar. En la autoprueba con el
    modelo real, elegir un horario ofrecido bastaba para reservar y el aviso
    llegaba solo con la confirmación: el código lo impide."""
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, avisados=False)
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    resultado = await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "el domingo"})
    assert resultado["ok"] is False
    assert resultado["error"] == "avisa_recordatorios_primero"
    assert resultado["recordatorios"] == "1 día y 1 hora antes"
    assert "no como pregunta" in resultado["detalle"]
    assert not ruta.called and runtime.booked is False
    await ctx.crm.aclose()


@pytest.mark.parametrize(
    ("minutos", "args"),
    [
        (60 * 48, {"recordatorios_aceptados": False}),  # ya dijo que no los quiere
        (40, {}),  # a ese horario no le alcanza ninguno: no hay nada que avisar
    ],
    ids=["ya-los-rechazo", "ninguno-alcanza"],
)
async def test_n1_sin_nada_que_avisar_reserva(respx_mock, minutos, args):
    inicio = (datetime.now(timezone.utc) + timedelta(minutes=minutos)).replace(microsecond=0)
    runtime, ctx = await _runtime(
        inicio,
        recordatorios=("1 día", "1 hora"),
        avisados=False,
        conversacion="el domingo a las 3, y no me manden recordatorios por favor",
    )
    respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    resultado = await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí", **args})
    assert resultado["ok"] is True
    await ctx.crm.aclose()


async def test_n1_quien_no_los_quiere_reserva_con_false(respx_mock):
    inicio = (datetime.now(timezone.utc) + timedelta(days=10)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio)
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    await runtime.execute(
        "book_session",
        {"start_utc": _iso(inicio), "dia_confirmado": "sí", "recordatorios_aceptados": False},
    )
    assert json.loads(ruta.calls[0].request.content)["recordatoriosAceptados"] is False
    texto = runtime.finalize_reply("x")
    assert "Llegarán recordatorios" not in texto
    assert "No se enviarán recordatorios de esta cita." in texto
    await ctx.crm.aclose()


async def test_n1_sin_recordatorios_no_viaja_el_campo_ni_la_linea(respx_mock):
    """Contra un CRM sin la 070 (o con los recordatorios apagados), aunque el
    modelo mande el campo, nada cambia en el cable ni en la confirmación."""
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, recordatorios=())
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    resultado = await runtime.execute(
        "book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí", "recordatorios_aceptados": False}
    )
    assert "recordatorios_por_whatsapp" not in resultado
    assert json.loads(ruta.calls[0].request.content) == {"conversationId": CRM_CONV_ID, "startUtc": _iso(inicio)}
    assert "recordatorio" not in runtime.finalize_reply("x")
    await ctx.crm.aclose()


async def test_n1_si_ya_no_alcanza_ninguno_no_se_promete(respx_mock):
    inicio = (datetime.now(timezone.utc) + timedelta(minutes=40)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, recordatorios=("1 día", "1 hora"))
    respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí"})
    assert "recordatorio" not in runtime.finalize_reply("x")
    await ctx.crm.aclose()


async def test_n1_los_horarios_ofrecidos_traen_sus_recordatorios(respx_mock):
    manana = (datetime.now(timezone.utc) + timedelta(days=1, hours=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(manana)
    respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(
        return_value=httpx.Response(
            200,
            json={"slots": [{"startUtc": _iso(manana), "dayLabel": "mañana domingo 6 de diciembre", "time": "15:00"}]},
        )
    )
    resultado = await runtime.execute("propose_slots", {})
    assert resultado["slots"][0]["recordatorios"] == "1 día y 1 hora antes"
    await ctx.crm.aclose()


# --- De punta a punta por el despacho -------------------------------------

PERFIL_070 = {
    "profile": {"name": "Sofi"},
    "agenda": {"recordatorios": {"activos": True, "antes": list(TIEMPOS)}},
}


def _contexto(**contact: Any) -> dict[str, Any]:
    contexto = crm_context()
    contexto["contact"].update(contact)
    contexto["booking"] = {"timezone": BOGOTA, "next": None, "unresolved": None}
    return contexto


async def _turno_de_reserva(
    respx_mock,
    *,
    perfil: dict[str, Any],
    contexto: dict[str, Any],
    canal: str = "whatsapp",
    aviso_previo: bool = False,
):
    """El lead acepta un horario ofrecido y el modelo reserva.

    Con `aviso_previo`, primero va el turno en el que Nea le propone confirmar
    y le avisa de los recordatorios (el primer book_session se rechaza).
    """
    from app.profile import ProfileProvider

    ctx = make_ctx()
    ctx.profile = ProfileProvider(ctx.crm)
    rutas = mock_crm_basics(respx_mock)
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(return_value=httpx.Response(200, json=perfil))
    reserva = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    inicio = (datetime.now(timezone.utc) + timedelta(days=1, hours=3)).replace(minute=0, second=0, microsecond=0)
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    await ctx.store.replace_offered_slots(conv.id, [_slot(inicio)])
    reservar = LlmReply(
        content=None,
        tool_calls=[ToolCall(id="b1", name="book_session", arguments={"start_utc": _iso(inicio), "dia_confirmado": "sí, mañana"})],
    )
    ctx.llm.replies = [reservar, LlmReply(content="¡Listo! Quedó tu cita.")]
    if aviso_previo:
        ctx.llm.replies = [
            reservar,
            LlmReply(content="¿Te confirmo mañana a esa hora? Te llegarán recordatorios por WhatsApp 1 día y 1 hora antes."),
            *ctx.llm.replies,
        ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as client:
        if aviso_previo:
            await despachar(client, ctx, esperar=True, text="mañana a esa hora", channel=canal, wamid="wamid.aviso")
            assert reserva.call_count == 0
        await despachar(client, ctx, esperar=True, text="sí, mañana a esa hora", channel=canal)
    enviado = json.loads(rutas["messages"].calls[-1].request.content)["text"] if rutas["messages"].calls else ""
    await ctx.crm.aclose()
    return ctx, reserva, enviado


async def test_n1_de_punta_a_punta_avisa_y_confirma(respx_mock):
    ctx, reserva, enviado = await _turno_de_reserva(
        respx_mock,
        perfil=PERFIL_070,
        contexto=_contexto(sinRecordatorios=False, channel="whatsapp"),
        aviso_previo=True,
    )
    primera = ctx.llm.calls[0]
    rechazo = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert rechazo["error"] == "avisa_recordatorios_primero"
    assert "AVÍSALE" in primera["messages"][0]["content"]
    assert "recordatorios: 1 día y 1 hora antes" in primera["messages"][0]["content"]
    assert "recordatorios_aceptados" in _book_session(primera["tools"])["properties"]
    assert reserva.call_count == 1
    assert enviado.endswith("Llegarán recordatorios por WhatsApp 1 día y 1 hora antes de la cita.")


@pytest.mark.parametrize(
    ("perfil", "contact", "canal"),
    [
        ({"profile": {"name": "Sofi"}}, {"sinRecordatorios": False}, "whatsapp"),  # CRM sin la 070
        ({**PERFIL_070, "agenda": {"recordatorios": {"activos": False, "antes": list(TIEMPOS)}}}, {"sinRecordatorios": False}, "whatsapp"),
        (PERFIL_070, {}, "whatsapp"),  # el contexto no trae sinRecordatorios
        (PERFIL_070, {"sinRecordatorios": True}, "whatsapp"),  # dado de baja por el equipo
        (PERFIL_070, {"sinRecordatorios": False}, "instagram"),  # sin plantillas
    ],
    ids=["crm-sin-070", "apagados", "sin-campo-en-contexto", "dado-de-baja", "instagram"],
)
async def test_n1_con_algo_ausente_o_en_falso_no_dice_nada(respx_mock, perfil, contact, canal):
    ctx, reserva, enviado = await _turno_de_reserva(respx_mock, perfil=perfil, contexto=_contexto(**contact), canal=canal)
    primera = ctx.llm.calls[0]
    assert "AVÍSALE" not in primera["messages"][0]["content"]
    assert "recordatorios_aceptados" not in _book_session(primera["tools"])["properties"]
    assert reserva.call_count == 1
    assert "recordatoriosAceptados" not in json.loads(reserva.calls[0].request.content)
    assert enviado.startswith("Listo, la cita quedó confirmada")
    assert "recordatorio" not in enviado


# --- N2 de punta a punta --------------------------------------------------


def _contexto_con_recordatorio(inicio: datetime, *, ai_enabled: bool = True) -> dict[str, Any]:
    contexto = crm_context(ai_enabled=ai_enabled)
    contexto["contact"].update(sinRecordatorios=False, channel="whatsapp")
    contexto["booking"] = {
        "timezone": BOGOTA,
        "next": {
            "id": "bk_1",
            "status": "agendada",
            "startUtc": _iso(inicio),
            "endUtc": _iso(inicio + timedelta(minutes=30)),
            "label": "mañana domingo, 6 de diciembre, 15:00",
            "meetingLink": None,
            "linkPending": False,
            "sede": "Norte",
            "recordatoriosEnviados": [{"antes": "1 día", "enviadoAt": _iso(inicio - timedelta(days=1))}],
        },
        "unresolved": None,
    }
    return contexto


_MESES_ES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre")


def _dia_y_hora(instante: datetime) -> str:
    """«8 de diciembre a las 15:00» en la hora del negocio (Bogotá)."""
    local = instante.astimezone(ZoneInfo(BOGOTA))
    return f"{local.day} de {_MESES_ES[local.month - 1]} a las {local:%H:%M}"


async def _n2(respx_mock, replies: list[LlmReply], textos: list[str], *, ai_enabled: bool = True):
    from app.profile import ProfileProvider

    ctx = make_ctx()
    ctx.profile = ProfileProvider(ctx.crm)
    inicio = (datetime.now(timezone.utc) + timedelta(hours=20)).replace(minute=0, second=0, microsecond=0)
    nuevo = inicio + timedelta(days=2)
    rutas = mock_crm_basics(respx_mock)
    rutas["context"].mock(return_value=httpx.Response(200, json=_contexto_con_recordatorio(inicio, ai_enabled=ai_enabled)))
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(return_value=httpx.Response(200, json=PERFIL_070))
    rutas["availability"] = respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(
        return_value=httpx.Response(
            200, json={"slots": [{"startUtc": _iso(nuevo), "dayLabel": "martes 8 de diciembre", "time": "15:00"}]}
        )
    )
    rutas["mover"] = respx_mock.patch(f"{CRM_URL}/api/bot/bookings").mock(
        return_value=httpx.Response(200, json={"bookingId": "bk_1", "meetingLink": None, "label": "mar 8 dic, 15:00"})
    )
    rutas["reservar"] = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    ctx.llm.replies = [r(nuevo) if callable(r) else r for r in replies]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as client:
        for i, texto in enumerate(textos):
            await despachar(client, ctx, esperar=True, text=texto, wamid=f"wamid.n2.{i}")
    await ctx.crm.aclose()
    enviados = [json.loads(c.request.content)["text"] for c in rutas["messages"].calls]
    return ctx, rutas, enviados


async def test_n2_confirma_y_nea_agradece(respx_mock):
    ctx, rutas, enviados = await _n2(respx_mock, [LlmReply(content="¡Gracias por confirmar, Ana! Te esperamos.")], ["Confirmo"])
    sistema = ctx.llm.calls[0]["messages"][0]["content"]
    assert "ya le llegó el recordatorio de ESA cita (el de 1 día antes" in sistema
    assert "(sede Norte)" in sistema
    assert enviados == ["¡Gracias por confirmar, Ana! Te esperamos."]
    assert not rutas["mover"].called and not rutas["reservar"].called and not rutas["handoff"].called


async def test_n2_no_puede_ir_ofrece_horarios_y_mueve_la_cita(respx_mock):
    ctx, rutas, enviados = await _n2(
        respx_mock,
        [
            LlmReply(content=None, tool_calls=[ToolCall(id="p1", name="propose_slots", arguments={})]),
            # El horario que la agenda devolvió, dicho como lo diría el modelo.
            lambda nuevo: LlmReply(content=f"Claro, te puedo mover la cita al {_dia_y_hora(nuevo)}. ¿Te sirve?"),
            lambda nuevo: LlmReply(
                content=None,
                tool_calls=[
                    ToolCall(id="r1", name="reschedule_session", arguments={"start_utc": _iso(nuevo), "dia_confirmado": "sí, el martes"})
                ],
            ),
            LlmReply(content="Listo, tu cita quedó movida al martes 8 de diciembre a las 15:00."),
        ],
        ["No voy a poder ir mañana", "sí, el martes"],
    )
    assert rutas["availability"].calls[0].request.url.params["conversationId"] == CRM_CONV_ID
    assert rutas["mover"].call_count == 1
    assert not rutas["reservar"].called  # mover, no crear otra
    assert not rutas["handoff"].called
    assert enviados[-1].startswith("Listo, la cita quedó movida")


async def test_n2_quiere_cancelar_sin_fecha_y_pasa_al_equipo(respx_mock):
    despedida = "Entiendo. El equipo te ayuda con la cancelación; ya les dejé tu mensaje."
    ctx, rutas, enviados = await _n2(
        respx_mock,
        [
            LlmReply(content=None, tool_calls=[ToolCall(id="h1", name="handoff", arguments={"reason": "cliente"})]),
            LlmReply(content=despedida),
        ],
        ["Quiero cancelar la cita, no la voy a reagendar"],
    )
    assert enviados == [despedida]
    assert rutas["handoff"].call_count == 1
    assert json.loads(rutas["handoff"].calls[0].request.content)["reason"] == "cliente"
    assert not rutas["mover"].called and not rutas["reservar"].called
    orden = [str(c.request.url.path) for c in respx_mock.calls]
    assert orden.index("/api/bot/messages") < orden.index("/api/bot/handoff")


async def test_n2_con_el_equipo_en_el_hilo_nea_no_interviene(respx_mock):
    """El CRM raíz manda `aiEnabled: false` mientras hay traspaso
    (`aiEnabled && !handoffAt`): el recordatorio no reabre el hilo para Nea."""
    ctx, rutas, enviados = await _n2(respx_mock, [LlmReply(content="no debería salir")], ["Confirmo"], ai_enabled=False)
    assert ctx.llm.calls == []
    assert enviados == []
    assert not rutas["handoff"].called


def test_prometibles_reconoce_el_crm_raiz_y_cae_al_canal_del_contacto():
    """Lo que usan el turno y el seguimiento: el mismo criterio en los dos."""
    from app.crm import CrmClient
    from app.crm_brains import BrainsCrmClient
    from app.recordatorios import prometibles

    perfil = BusinessProfile(recordatorios_activos=True, recordatorios_antes=TIEMPOS)
    raiz = CrmClient(CRM_URL, "k")
    assert prometibles(raiz, perfil, CON_WHATSAPP, None) == TIEMPOS  # canal del contacto
    assert prometibles(raiz, perfil, CON_WHATSAPP, "instagram") == ()  # el del despacho manda
    assert prometibles(raiz, BusinessProfile(), CON_WHATSAPP, "whatsapp") == ()
    nube = BrainsCrmClient.__new__(BrainsCrmClient)
    nube.recordatorios_por_cita = False
    nube.supports_agenda_v2 = True
    assert prometibles(nube, perfil, CON_WHATSAPP, "whatsapp") == ()


def test_al_mover_una_cita_no_se_prometen_recordatorios():
    """Con una cita por delante, lo ofrecido es para moverla, y de esa cita no
    se sabe si el paciente rechazó los recordatorios al agendar (el CRM lo
    conserva al mover). En la autoprueba el modelo los prometía al mover."""
    bloque = _prompt(
        TIEMPOS,
        booking={"timezone": BOGOTA, "next": _cita(), "unresolved": None},
        offered=[_slot(MANANA_TARDE)],
    )
    assert "recordatorios: " not in bloque.split("Horarios YA ofrecidos", 1)[1].split("\n", 1)[0]
    assert "Al MOVER una cita que ya tiene, no hables de recordatorios" in bloque


async def test_al_mover_el_turno_no_avisa_ni_anota(respx_mock):
    ctx, rutas, _ = await _n2(
        respx_mock,
        [LlmReply(content=None, tool_calls=[ToolCall(id="p1", name="propose_slots", arguments={})]), LlmReply(content="Tengo el martes.")],
        ["No puedo ir, ¿la pasamos?"],
    )
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert "recordatorios" not in resultado["slots"][0]
    assert "recordatorios_aceptados" not in _book_session(ctx.llm.calls[0]["tools"])["properties"]


async def test_n1_el_false_que_no_dijo_el_paciente_no_cuenta(respx_mock):
    """Revisión: el gate se saltaba con recordatorios_aceptados=false, y el
    mensaje del gate enseñaba ese atajo. Sin aviso previo y sin que el
    paciente hablara de recordatorios, ese false lo puso el modelo."""
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, avisados=False, conversacion="el domingo a las 3")
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    resultado = await runtime.execute(
        "book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí", "recordatorios_aceptados": False}
    )
    assert resultado["error"] == "avisa_recordatorios_primero"
    assert not ruta.called
    await ctx.crm.aclose()


async def test_n1_tras_el_aviso_un_no_seco_si_cuenta(respx_mock):
    """Quien oyó el aviso puede decir solo «no, gracias»: con el aviso dado,
    el false del modelo vale aunque el paciente no repita la palabra."""
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, avisados=True, conversacion="sí, pero no, gracias, no los necesito")
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    respx_mock.put(f"{CRM_URL}/api/bot/ficha").mock(return_value=httpx.Response(200, json={}))
    await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí", "recordatorios_aceptados": False})
    assert json.loads(ruta.calls[0].request.content)["recordatoriosAceptados"] is False
    await ctx.crm.aclose()


async def test_n1_el_aviso_que_pidio_el_gate_sale_aunque_el_modelo_lo_olvide(respx_mock):
    """Revisión: «ya avisado» se lee del historial. Si el modelo parafraseaba
    sin la palabra, el gate volvía a frenar en el turno siguiente sin fin."""
    inicio = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
    runtime, ctx = await _runtime(inicio, avisados=False)
    primero = await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí"})
    segundo = await runtime.execute("book_session", {"start_utc": _iso(inicio), "dia_confirmado": "sí"})
    assert "Ya te lo dije" not in primero["detalle"] and "Ya te lo dije" in segundo["detalle"]
    assert runtime.finalize_reply("¿Te confirmo el domingo a las 3? Te avisamos un día antes.") == (
        "¿Te confirmo el domingo a las 3? Te avisamos un día antes.\n\n"
        "Llegarán recordatorios por WhatsApp 1 día y 1 hora antes."
    )
    # Si el modelo sí lo dijo, no se repite.
    ya = "¿Te confirmo el domingo? Te llegarán recordatorios por WhatsApp 1 día y 1 hora antes."
    assert runtime.finalize_reply(ya) == ya
    await ctx.crm.aclose()


def test_lo_que_no_se_entiende_no_se_promete_ni_en_la_linea_general():
    """Revisión: la línea general listaba tiempos que `antelacion` no lee
    mientras cada horario decía «ninguno»."""
    assert _prometibles(antes=("media hora", "1 día")) == ("1 día",)
    assert _prometibles(antes=("media hora",)) == ()


def test_el_cliente_de_cloud_nace_sin_recordatorios_por_cita():
    from app.crm_brains import BrainsCrmClient

    assert BrainsCrmClient(CRM_URL, "secreto", "org").recordatorios_por_cita is False


async def test_al_mover_la_confirmacion_es_fija_con_fecha_y_sin_recordatorios(respx_mock):
    """Autoprueba, modelo real: tras mover escribía «Te llegarán
    recordatorios…», y Nea no sabe si esa cita los tiene (el CRM conserva el
    rechazo al mover). La confirmación de una cita movida es fija: siempre
    trae la fecha nueva, sin recordatorios."""
    ctx, rutas, enviados = await _n2(
        respx_mock,
        [
            lambda nuevo: LlmReply(content=None, tool_calls=[ToolCall(id="p1", name="propose_slots", arguments={})]),
            lambda nuevo: LlmReply(
                content=None,
                tool_calls=[ToolCall(id="r1", name="reschedule_session", arguments={"start_utc": _iso(nuevo), "dia_confirmado": "el martes"})],
            ),
            LlmReply(content="Listo, quedó movida para el jueves 10 a las 9:00. Te llegarán recordatorios por WhatsApp antes de la cita. ¡Te esperamos!"),
        ],
        ["No puedo ir, pásala para el martes a la misma hora"],
    )
    assert rutas["mover"].call_count == 1
    # Lo fijo primero; del modelo queda solo lo que no repite la cita, no da
    # otra fecha («jueves 10 a las 9:00») ni habla de recordatorios.
    assert enviados == ["Listo, la cita quedó movida para martes 8 de diciembre, 15:00.\n\n¡Te esperamos!"]


# --- Una sola pregunta (vocero-crm 077) -----------------------------------

AVISO = "Llegarán recordatorios por WhatsApp 1 día y 1 hora antes."


def _huecos(respx_mock, *inicios: datetime) -> None:
    slots = [{"startUtc": _iso(i), "dayLabel": "domingo 6 de diciembre", "time": "15:00"} for i in inicios]
    respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(return_value=httpx.Response(200, json={"slots": slots}))


def _en(**delta: int) -> datetime:
    return (datetime.now(timezone.utc) + timedelta(**delta)).replace(microsecond=0)


async def _tras_ofrecer(respx_mock, *inicios: datetime, **runtime_kw: Any) -> ToolRuntime:
    runtime, ctx = await _runtime(inicios[0], **{"avisados": False, **runtime_kw})
    _huecos(respx_mock, *inicios)
    assert (await runtime.execute("propose_slots", {}))["ok"] is True
    await ctx.crm.aclose()
    return runtime


async def test_n6_al_ofrecer_horarios_el_codigo_avisa_una_vez(respx_mock):
    runtime = await _tras_ofrecer(respx_mock, _en(days=2), _en(days=3))
    assert runtime.finalize_reply("Tengo el domingo a las 15:00. ¿Te sirve?") == f"Tengo el domingo a las 15:00. ¿Te sirve?\n\n{AVISO}"
    ya = "Tengo el domingo. Te mandamos un recordatorio un día antes."
    assert runtime.finalize_reply(ya) == ya


async def test_n6_si_no_todas_las_horas_reciben_lo_mismo_no_se_promete_de_mas(respx_mock):
    """A la de hoy no le llega el de «1 día»: el aviso dice que depende."""
    runtime = await _tras_ofrecer(respx_mock, _en(hours=5), _en(days=3))
    assert runtime.finalize_reply("¿Cuál prefieres?").endswith(
        "Llegarán recordatorios por WhatsApp 1 día y 1 hora antes, según el horario elegido."
    )


@pytest.mark.parametrize(
    ("minutos", "kw"),
    [
        (60 * 48, {"recordatorios": ()}),
        (60 * 48, {"avisados": True}),
        (60 * 48, {"conversacion": "el domingo, y no me manden recordatorios"}),
        (40, {}),
    ],
    ids=["apagados", "ya-avisados", "los-rechazo", "ninguno-alcanza"],
)
async def test_n6_cuando_no_toca_no_se_anade_nada(respx_mock, minutos, kw):
    runtime = await _tras_ofrecer(respx_mock, _en(minutes=minutos), **kw)
    assert runtime.finalize_reply("Tengo el domingo a las 15:00.") == "Tengo el domingo a las 15:00."


async def test_n6_en_un_traspaso_no_se_avisa(respx_mock):
    runtime = await _tras_ofrecer(respx_mock, _en(days=2))
    runtime.handoff_reason = "modelo"
    assert runtime.finalize_reply("Te escribe una persona del equipo.") == "Te escribe una persona del equipo."


async def _dos_turnos(respx_mock, primer_texto: str = "¿Qué horarios tienen?", antes: tuple[str, ...] = ()):
    """Turno 1: ofrece horas sin hablar de recordatorios. Turno 2: la persona acepta."""
    from app.profile import ProfileProvider

    ctx = make_ctx()
    ctx.profile = ProfileProvider(ctx.crm)
    rutas = mock_crm_basics(respx_mock)
    contexto = _contexto(sinRecordatorios=False, channel="whatsapp")
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(return_value=httpx.Response(200, json=PERFIL_070))
    reserva = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(return_value=httpx.Response(201, json=SLOT_RESPUESTA))
    inicio = _en(days=2).replace(minute=0, second=0)
    _huecos(respx_mock, inicio)
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    for texto in antes:
        await ctx.store.add_message(conv.id, "user", texto)
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="p1", name="propose_slots", arguments={})]),
        LlmReply(content="Tengo un horario disponible. ¿Lo agendo?"),
        LlmReply(content=None, tool_calls=[ToolCall(id="b1", name="book_session", arguments={"start_utc": _iso(inicio), "dia_confirmado": "sí"})]),
        LlmReply(content="¡Listo!"),
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as client:
        await despachar(client, ctx, esperar=True, text=primer_texto, channel="whatsapp", wamid="wamid.ofrece")
        await despachar(client, ctx, esperar=True, text="sí", channel="whatsapp", wamid="wamid.acepta")
    enviados = [json.loads(c.request.content)["text"] for c in rutas["messages"].calls]
    await ctx.crm.aclose()
    return ctx, reserva, enviados


async def test_n6_de_punta_a_punta_la_persona_acepta_y_se_reserva_sin_otra_pregunta(respx_mock):
    ctx, reserva, enviados = await _dos_turnos(respx_mock)
    assert enviados[0] == f"Tengo un horario disponible. ¿Lo agendo?\n\n{AVISO}"
    assert len(enviados) == 2 and enviados[1].startswith("Listo, la cita quedó confirmada para")
    assert reserva.call_count == 1
    assert "avisa_recordatorios_primero" not in json.dumps([c["messages"] for c in ctx.llm.calls])


async def test_n6_quien_los_rechazo_hace_rato_no_oye_el_aviso(respx_mock):
    """El rechazo cuenta en toda la conversación, no solo en lo último que escribió."""
    antes = ("Hola, no me manden recordatorios", "Ana", "Primera visita", "por la tarde")
    _, _, enviados = await _dos_turnos(respx_mock, antes=antes)
    assert enviados[0] == "Tengo un horario disponible. ¿Lo agendo?"
