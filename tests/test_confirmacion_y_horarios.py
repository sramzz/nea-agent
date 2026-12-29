"""Oral 10 (dic-2026) — lo que el paciente leyó en WhatsApp y no debió leer.

1. **La confirmación perdía la dirección.** El negocio pide en sus
   instrucciones incluir la dirección y el mapa en las citas presenciales; el
   modelo los escribía, pero `finalize_reply` cambiaba TODO su texto por la
   confirmación fija. Ahora lo fijo va primero y manda, y después lo que el
   modelo agregó, sin nada que repita la cita o nombre otro día u otra hora.
2. **Horarios que la agenda nunca devolvió.** Con la ventana hasta el sábado
   12 (sin atención los sábados), a «después del 14 de dic» Nea ofreció
   «sábado 12 de diciembre, 09:00 · 09:30 · 10:00». El `beyond_horizon` le
   pedía «lo más lejano que sí haya» sin dárselo; ahora Nea lo consulta, y un
   candado pide otra respuesta si ofrece un día y una hora que no se ofrecieron.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.candados import horarios_inventados, lo_que_agrega
from app.llm import LlmReply, ToolCall
from app.main import create_app
from app.recordatorios import linea_de_aviso, linea_de_confirmacion
from app.state import OfferedSlot
from app.tools import DIAS_HACIA_ATRAS, ToolRuntime
from app.turn import ACUSE_TRASPASO
from tests.conftest import CRM_CONV_ID, CRM_URL, IDENTITY, crm_context, despachar, make_ctx, mock_crm_basics

BOGOTA = ZoneInfo("America/Bogota")
DIRECCION = "Carrera 48 #7-270, El Poblado, Medellín"
MAPA = "https://maps.app.goo.gl/5Le1UW15jNwY1KjL8"
INSTRUCCIONES_ORAL10 = (
    "Clínica odontológica en Medellín. Para citas presenciales en Oral 10, "
    f"incluye la dirección {DIRECCION}, y el enlace de Google Maps {MAPA}."
)
FIJA = "Listo, la cita quedó confirmada para lunes, 7 de diciembre, 09:00."
# De punta a punta la etiqueta es la del horario ofrecido (el espejo).
FIJA_E2E = "Listo, la cita quedó confirmada para lunes 7 de diciembre, 09:00."
FIJA_MOVIDA = "Listo, la cita quedó movida para martes, 8 de diciembre, 09:00."
LO_QUE_ESCRIBIO = (
    "¡Listo, Ana! Tu cita quedó confirmada para el lunes 7 de diciembre a las 9:00 a. m. 🦷\n\n"
    f"📍 Dirección: {DIRECCION}.\n"
    f"Google Maps: {MAPA}\n\n"
    "¡Te esperamos!"
)


@pytest.fixture
async def runtime():
    ctx = make_ctx()
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    yield ToolRuntime(ctx, conv, CRM_CONV_ID)
    await ctx.crm.aclose()


def _reservada(rt: ToolRuntime, **extra: Any) -> ToolRuntime:
    rt.booking_confirmation = {"label": "lunes, 7 de diciembre, 09:00", **extra}
    return rt


def _movida(rt: ToolRuntime) -> ToolRuntime:
    rt.movida_confirmacion = {"label": "martes, 8 de diciembre, 09:00"}
    return rt


# --- 1. La confirmación conserva lo que el negocio pidió -----------------


def test_oral10_la_confirmacion_lleva_la_direccion_y_el_mapa_una_vez(runtime):
    texto = _reservada(runtime).finalize_reply(LO_QUE_ESCRIBIO)
    assert texto == f"{FIJA}\n\n📍 Dirección: {DIRECCION}.\nGoogle Maps: {MAPA}\n\n¡Te esperamos!"
    assert texto.count(DIRECCION) == 1 and texto.count(MAPA) == 1
    assert texto.count("confirmada") == 1


def test_una_fecha_equivocada_del_modelo_nunca_llega(runtime):
    texto = _reservada(runtime).finalize_reply(
        "Perfecto, quedó agendada para el martes 8 de diciembre a las 10:00. "
        f"Te espero en {DIRECCION}. Trae tu documento de identidad."
    )
    assert texto.startswith(FIJA)
    for ajeno in ("martes", "8 de diciembre", "10:00", "agendada"):
        assert ajeno not in texto
    assert "Trae tu documento de identidad." in texto


@pytest.mark.parametrize(
    "solo_confirma",
    [
        "¡Listo! Tu cita quedó confirmada para el lunes 7 de diciembre a las 9:00.",
        "Listo, Ana. Quedó tu cita.",
        "¡Perfecto! 😊",
        "Te agendé el lunes a las 9:00 a. m.",
        "¡Agendada! 🎉",  # autoprueba con el modelo real
        "¡Cita confirmada, Ana!",  # ídem
    ],
)
def test_si_el_modelo_solo_confirma_sale_igual_que_antes(runtime, solo_confirma):
    assert _reservada(runtime).finalize_reply(solo_confirma) == FIJA


def test_lo_fijo_va_primero_con_el_enlace_y_los_recordatorios_070(runtime):
    texto = _reservada(
        runtime, meeting_url="https://meet.example/abc", recordatorios=["1 día", "1 hora"]
    ).finalize_reply(
        "Quedó confirmada. Te mando el enlace después. Te llegarán recordatorios por WhatsApp. "
        "Conéctate desde un lugar tranquilo."
    )
    assert texto == (
        f"{FIJA}\n\nEnlace de la reunión: https://meet.example/abc\n\n"
        "Llegarán recordatorios por WhatsApp 1 día y 1 hora antes de la cita.\n\n"
        "Conéctate desde un lugar tranquilo."
    )


def test_al_mover_tambien_se_conserva_la_direccion(runtime):
    texto = _movida(runtime).finalize_reply(
        "¡Hecho! Tu cita quedó movida al miércoles 9 a las 11:00.\n"
        f"Te esperamos en {DIRECCION}: {MAPA}"
    )
    assert texto == f"{FIJA_MOVIDA}\n\nTe esperamos en {DIRECCION}: {MAPA}"
    assert "miércoles" not in texto and "11:00" not in texto


def test_al_mover_si_solo_confirma_sale_igual_que_antes(runtime):
    assert _movida(runtime).finalize_reply("Listo, quedó movida para el martes a las 9:00.") == FIJA_MOVIDA


def test_lo_que_agrega_no_parte_los_enlaces_ni_la_direccion():
    assert lo_que_agrega(f"Cra. 48 #7-270. Mapa: {MAPA}. Llega 10 minutos antes.") == (
        f"Cra. 48 #7-270. Mapa: {MAPA}. Llega 10 minutos antes."
    )


async def _reserva_de_punta_a_punta(respx_mock, despues_de_reservar: list[str]) -> tuple[str, Any]:
    ctx = make_ctx()
    from app.profile import ProfileProvider

    ctx.profile = ProfileProvider(ctx.crm)
    rutas = mock_crm_basics(respx_mock)
    contexto = crm_context()
    contexto["booking"] = {"timezone": "America/Bogota", "next": None}
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json={"profile": {"name": "Sofi", "instructions": INSTRUCCIONES_ORAL10}})
    )
    reserva = respx_mock.post(f"{CRM_URL}/api/bot/bookings").mock(
        return_value=httpx.Response(201, json={"bookingId": "bk_1", "meetingLink": None, "label": "lunes, 7 de diciembre, 09:00"})
    )
    inicio = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)  # lunes 7, 09:00 en Medellín
    conv = await ctx.store.get_or_create_conversation(IDENTITY)
    await ctx.store.replace_offered_slots(
        conv.id, [OfferedSlot(conversation_id=conv.id, start_utc=inicio, end_utc=None, label="lunes 7 de diciembre, 09:00")]
    )
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[ToolCall(id="b1", name="book_session", arguments={"start_utc": "2026-12-07T14:00:00Z", "dia_confirmado": "el lunes 7 a las 9"})],
        ),
        *[LlmReply(content=t) for t in despues_de_reservar],
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as client:
        await despachar(client, ctx, esperar=True, text="sí, el lunes 7 a las 9")
    await ctx.crm.aclose()
    assert reserva.call_count == 1
    return json.loads(rutas["messages"].calls[-1].request.content)["text"], rutas


async def test_oral10_de_punta_a_punta_el_paciente_recibe_la_direccion(respx_mock):
    enviado, _ = await _reserva_de_punta_a_punta(respx_mock, [LO_QUE_ESCRIBIO])
    assert enviado == f"{FIJA_E2E}\n\n📍 Dirección: {DIRECCION}.\nGoogle Maps: {MAPA}\n\n¡Te esperamos!"
    assert enviado.count(DIRECCION) == 1 and enviado.count(MAPA) == 1


async def test_un_enlace_inventado_en_lo_que_agrega_no_llega(respx_mock):
    inventado = "https://maps.app.goo.gl/Inventado123"
    con_inventado = f"Quedó lista. Dirección: {DIRECCION}. Mapa: {inventado}"
    enviado, _ = await _reserva_de_punta_a_punta(respx_mock, [con_inventado, con_inventado])
    assert enviado.startswith(FIJA_E2E)
    assert inventado not in enviado
    assert DIRECCION in enviado


# --- 2. Horarios que la agenda nunca devolvió ----------------------------

AHORA = datetime(2026, 12, 5, 10, 0, tzinfo=BOGOTA)  # sábado 5 de diciembre
VIERNES_11 = [datetime(2026, 12, 11, h, m, tzinfo=BOGOTA) for h, m in ((16, 0), (16, 30), (17, 0))]
INVENTADA = (
    "Para el 14 en adelante la agenda todavía no está abierta… por ahora se puede "
    "agendar hasta el 12 de diciembre. Lo más cercano:\n"
    "1. Sábado 12 de diciembre, 09:00\n2. …09:30\n3. …10:00"
)
CORREGIDA = (
    "Para el 14 todavía no se abre agenda: por ahora se agenda hasta el 12 de diciembre. "
    "Lo más lejano que tengo es el viernes 11 de diciembre:\n"
    "1. 16:00\n2. 16:30\n3. 17:00\n¿Cuál te sirve?"
)


def test_el_candado_atrapa_el_sabado_que_la_agenda_no_devolvio():
    assert horarios_inventados(INVENTADA, VIERNES_11, AHORA) == [
        "Sábado 12 de diciembre, 09:00", "…09:30", "…10:00",
    ]


@pytest.mark.parametrize(
    "texto",
    [
        CORREGIDA,
        "El sábado 12 no abre ese día. ¿Te sirve el viernes 11 a las 4 de la tarde?",
        "Atendemos de lunes a viernes de 9:00 a 18:00.",
        "El sábado a las 9:00 no abrimos.",
        "Te espero a las 3:00.",  # una hora sin día no se juzga
        "Llega 10 minutos antes, en Carrera 48 #7-270.",
    ],
)
def test_el_candado_deja_pasar_lo_que_no_es_una_oferta_inventada(texto):
    assert horarios_inventados(texto, VIERNES_11, AHORA) == []


def test_el_candado_lee_horas_dichas_de_muchas_formas():
    assert horarios_inventados("El viernes 11 a las 5 de la tarde", VIERNES_11, AHORA) == []
    assert horarios_inventados("El viernes 11 a las 4:30 p. m.", VIERNES_11, AHORA) == []
    assert horarios_inventados("El viernes 11 a las 9:00 a. m.", VIERNES_11, AHORA) != []
    assert horarios_inventados("Mañana a las 10:00", VIERNES_11, AHORA) != []


def _availability(por_fecha: dict[str, dict[str, Any]]):
    def responder(request: httpx.Request) -> httpx.Response:
        fecha = request.url.params.get("date")
        cuerpo = por_fecha.get(fecha or "", {"slots": [], "query": {"date": fecha, "status": "closed"}})
        return httpx.Response(200, json=cuerpo)

    return responder


def _slot(inicio: datetime) -> dict[str, Any]:
    utc = inicio.astimezone(timezone.utc)
    return {
        "startUtc": utc.isoformat().replace("+00:00", "Z"),
        "label": f"viernes 11 de diciembre, {inicio:%H:%M}",
        "dayIso": "2026-12-11",
        "time": f"{inicio:%H:%M}",
    }


AGENDA_OCHO_DIAS = {
    "2026-12-14": {"slots": [], "query": {"date": "2026-12-14", "status": "beyond_horizon", "horizonEnd": "2026-12-12"}},
    "2026-12-12": {"slots": [], "query": {"date": "2026-12-12", "status": "closed"}},
    "2026-12-11": {"slots": [_slot(v) for v in VIERNES_11], "query": {"date": "2026-12-11", "status": "available"}},
}


async def test_mas_alla_de_la_ventana_nea_trae_lo_mas_lejano_de_verdad(runtime, respx_mock):
    ruta = respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(side_effect=_availability(AGENDA_OCHO_DIAS))
    resultado = await runtime.execute("propose_slots", {"fecha": "2026-12-14"})
    assert [c.request.url.params["date"] for c in ruta.calls] == ["2026-12-14", "2026-12-12", "2026-12-11"]
    assert resultado["estado"] == "beyond_horizon"
    assert resultado["se_agenda_hasta"] == "2026-12-12"
    assert resultado["lo_mas_lejano"] == "2026-12-11"
    assert [s["label"] for s in resultado["slots"]] == [
        "viernes 11 de diciembre, 16:00", "viernes 11 de diciembre, 16:30", "viernes 11 de diciembre, 17:00",
    ]
    assert "NUNCA ofrezcas un horario que no esté en esta lista" in resultado["detalle"]
    # La oferta del espejo es la que el CRM registró al consultar el viernes.
    ofrecidos = await runtime._ctx.store.get_offered_slots(runtime._conv.id)
    assert [o.start_utc.astimezone(BOGOTA) for o in ofrecidos] == VIERNES_11


async def test_sin_dias_con_horas_solo_dice_hasta_cuando_se_agenda(runtime, respx_mock):
    sin_nada = {"2026-12-14": AGENDA_OCHO_DIAS["2026-12-14"]}
    ruta = respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(side_effect=_availability(sin_nada))
    resultado = await runtime.execute("propose_slots", {"fecha": "2026-12-14"})
    assert ruta.call_count == 1 + DIAS_HACIA_ATRAS
    assert "slots" not in resultado
    assert "NO tienes horarios de esos días: no ofrezcas ninguno" in resultado["detalle"]
    assert "2026-12-12" in resultado["detalle"]


async def _transcripcion_del_5_de_diciembre(respx_mock, respuestas: list[str]):
    ctx = make_ctx()
    rutas = mock_crm_basics(respx_mock)
    contexto = crm_context()
    contexto["booking"] = {"timezone": "America/Bogota", "next": None}
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    disponibilidad = respx_mock.get(f"{CRM_URL}/api/bot/availability").mock(side_effect=_availability(AGENDA_OCHO_DIAS))
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="p1", name="propose_slots", arguments={"fecha": "2026-12-14"})]),
        *[LlmReply(content=t) for t in respuestas],
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test") as client:
        await despachar(client, ctx, esperar=True, text="Quiero una cita después del 14 de dic")
    await ctx.crm.aclose()
    enviados = [json.loads(c.request.content)["text"] for c in rutas["messages"].calls]
    return ctx, rutas, disponibilidad, enviados


async def test_transcripcion_del_5_de_diciembre_el_sabado_inventado_no_sale(respx_mock):
    ctx, rutas, _, enviados = await _transcripcion_del_5_de_diciembre(respx_mock, [INVENTADA, CORREGIDA])
    assert enviados == [CORREGIDA]
    correccion = ctx.llm.calls[2]["messages"][-1]["content"]
    assert "ofrecía horarios que la agenda no devolvió" in correccion
    assert "Sábado 12 de diciembre, 09:00" in correccion
    assert not rutas["handoff"].called


async def test_si_insiste_en_inventar_pasa_a_una_persona(respx_mock):
    _, rutas, _, enviados = await _transcripcion_del_5_de_diciembre(respx_mock, [INVENTADA, INVENTADA])
    # Acuse corto y traspaso (el cliente raíz manda `sin_respuesta` como `modelo`).
    assert enviados == [ACUSE_TRASPASO]
    assert rutas["handoff"].call_count == 1


# --- 3. La confirmación nombra el servicio (vocero-crm 077) ----------------


@pytest.mark.parametrize("preparar, verbo", [(_reservada, "confirmada"), (_movida, "movida")])
def test_n3_la_confirmacion_nombra_el_servicio(runtime, preparar, verbo):
    preparar(runtime)
    (runtime.booking_confirmation or runtime.movida_confirmacion)["servicio"] = "Sesión larga"
    assert runtime.finalize_reply("¡Listo!").startswith(f"Listo, la cita de Sesión larga quedó {verbo} para ")


@pytest.mark.parametrize("servicio", [None, {}, {"id": "s"}, {"name": " "}, "x"])
def test_n3_sin_servicio_no_hay_huecos_ni_none(servicio):
    from app.tools import _quien_y_donde

    assert _quien_y_donde({"servicio": servicio}) == {}


def test_n3_sin_servicio_la_frase_es_la_de_siempre(runtime):
    texto = _reservada(runtime).finalize_reply("¡Listo!")
    assert texto == FIJA and "None" not in texto and "()" not in texto


def test_n3_solo_con_servicio_no_se_anuncia_un_lugar_que_no_vino():
    from app.tools import _aviso_quien_y_donde

    assert _aviso_quien_y_donde({"servicio": "Sesión larga"}) == ""


def test_n3_el_nombre_del_servicio_no_se_parte(runtime):
    texto = _reservada(runtime, servicio="Rev. anual").finalize_reply("Tu cita de Rev. anual quedó confirmada. Trae tu documento.")
    assert texto == FIJA.replace("la cita quedó", "la cita de Rev. anual quedó") + "\n\nTrae tu documento."


# --- 4. Los textos fijos no tratan de «tú» ni de «usted» (vocero-crm 077) ----

# Pronombres y posesivos, y los verbos en pasado de «tú» («autorizaste»).
CON_TRATO = re.compile(
    r"\b(tú|tu|tus|te|ti|contigo|usted|ustedes|le|les|su|sus|dame|pediste|\w+(?:aste|iste))\b", re.I
)


def test_n7_ningun_texto_fijo_lleva_trato(runtime):
    textos = [ACUSE_TRASPASO, linea_de_aviso(["1 día"]), linea_de_aviso(["1 día"], segun_horario=True)]
    textos += [linea_de_confirmacion(["1 día"], False), linea_de_confirmacion([], True)]
    completos: list[dict[str, Any]] = [
        {},
        {"servicio": "Sesión larga", "con": "Ana Ruiz", "lugar": {"name": "Norte", "address": "Calle 1", "mapsUrl": MAPA}},
        {"meeting_url": "https://meet.example/abc", "recordatorios": ["1 día"]},
        {"link_pending": True, "reminder_consent": True, "recordatorios_rechazados": True},
    ]
    for datos in completos:
        for label in ("lunes, 7 de diciembre, 09:00", None):
            runtime.movida_confirmacion = {"label": label, **datos}
            runtime.booking_confirmation = None
            textos.append(runtime.finalize_reply(""))
            runtime.booking_confirmation = {"label": label, **datos}
            textos.append(runtime.finalize_reply(""))
    assert len(textos) == 21 and all(textos)
    assert [t for t in textos if CON_TRATO.search(t)] == []
    assert CON_TRATO.search("los recordatorios que autorizaste")  # la regla muerde
