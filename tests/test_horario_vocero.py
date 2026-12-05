"""vocero-crm 068 — el horario del equipo llega a la herramienta `handoff`.

Portado de vocero-crm `integraciones/nea/test_horario.py`, que acompañaba al
parche `aplicar-horario.py` aplicado al construir la imagen sobre Nea 2.0.2.
Ahora vive en el código (`ToolRuntime._handoff`, `routing` del contexto en
app/turn.py) y la prueba es la misma: con el equipo fuera de horario, la
herramienta devuelve cuándo puede retomar, la despedida lo dice y sale ANTES
del traspaso; en horario, o sin `routing` (un CRM que no lo manda), nada cambia.
"""
import asyncio
import json

import httpx
import pytest

from app.llm import LlmReply, ToolCall
from tests.conftest import crm_context, despachar, mock_crm_basics


DESDE = "el lunes 7 de diciembre a partir de las 9:00 a. m."


@pytest.mark.parametrize("horario", [
    None,
    {"staffOpen": True, "nextOpeningLabel": None},
    {"staffOpen": False, "nextOpeningLabel": DESDE},
])
async def test_despedida_usa_horario_antes_de_traspasar(ctx, client, respx_mock, horario):
    rutas = mock_crm_basics(respx_mock)
    contexto = crm_context()
    if horario is not None:
        contexto["routing"] = horario
    rutas["context"].mock(return_value=httpx.Response(200, json=contexto))
    desde = horario and horario["nextOpeningLabel"]
    despedida = "Con gusto le dejo tu consulta al equipo."
    if desde:
        despedida += f" Podrán retomar tu conversación {desde}"
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="tc1", name="handoff", arguments={"reason": "pidió humano"})]),
        LlmReply(content=despedida),
    ]

    await despachar(client, ctx, text="Quisiera hablar con alguien del equipo")
    await asyncio.sleep(0.25)

    mensajes = ctx.llm.calls[-1]["messages"]
    respuesta = next(json.loads(mensaje["content"]) for mensaje in mensajes if mensaje["role"] == "tool")
    assert respuesta.get("el_equipo_puede_retomar") == desde
    assert rutas["messages"].call_count == 1
    assert json.loads(rutas["messages"].calls[0].request.content)["text"] == despedida
    orden = [str(llamada.request.url.path) for llamada in respx_mock.calls]
    assert orden.index("/api/bot/messages") < orden.index("/api/bot/handoff")


def test_routing_sin_etiqueta_no_inventa_cuando():
    """`staffOpen: false` sin `nextOpeningLabel` no promete una hora."""
    from app.state import Conversation
    from app.tools import ToolRuntime
    from tests.conftest import CRM_CONV_ID, make_ctx

    for routing in ({"staffOpen": False, "nextOpeningLabel": None}, {"staffOpen": False, "nextOpeningLabel": ""}, "basura"):
        runtime = ToolRuntime(make_ctx(), Conversation(id=1, wa_identity="x"), CRM_CONV_ID, horario_humano=routing)
        resultado = runtime._handoff({"reason": "cliente"})
        assert resultado == {"ok": True, "nota": "el pase a humano se ejecutará después de tu mensaje de despedida"}
