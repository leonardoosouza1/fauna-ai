"""
Servidor HTTP para o Dashboard — Projeto Fauna.

Serve o dashboard web e fornece os dados da simulação via API REST.
Usa apenas a stdlib do Python (sem Flask/FastAPI).
"""


import asyncio
import threading
import logging
import json
from pathlib import Path
from typing import Callable, Any, Optional

import socketio
from aiohttp import web

logger = logging.getLogger("fauna.server")

# Diretório padrão - busca build do React em locais conhecidos
POSSIBLE_PATHS = [
    Path("/frontend_dist"),                                            # Docker volume mount
    Path(__file__).resolve().parent.parent.parent.parent / "frontend" / "dist",  # Local dev relative path
    Path(__file__).parent / "static",                                  # Legacy fallback
]

STATIC_DIR = None
for p in POSSIBLE_PATHS:
    if p.exists():
        STATIC_DIR = p
        logger.info(f"Serving frontend from: {STATIC_DIR}")
        break

if not STATIC_DIR:
    logger.warning("Frontend build directory not found! Dashboard will be API-only.")
    STATIC_DIR = Path("/tmp/empty_static")
    STATIC_DIR.mkdir(exist_ok=True)


# Setup Socket.IO
sio = socketio.AsyncServer(async_mode='aiohttp', cors_allowed_origins='*')
app = web.Application()
sio.attach(app)

# Global callbacks (set via start_server)
_data_provider = {
    "get_state": lambda: {},
    "get_agent": lambda id: {"error": "Not initialized"},
}

# ── Events ──

@sio.event
async def connect(sid, environ):
    # logger.info(f"Client connected: {sid}")
    # Enviar estado inicial imediatamente
    try:
        state = _data_provider["get_state"]()
        await sio.emit('init', state, to=sid)
    except Exception as e:
        logger.error(f"Error in connect: {e}")

@sio.event
async def disconnect(sid):
    pass
    # logger.info(f"Client disconnected: {sid}")

@sio.event
async def request_agent(sid, agent_id):
    """Frontend pede detalhes de um agente específico."""
    try:
        data = _data_provider["get_agent"](int(agent_id))
        await sio.emit('agent_details', data, to=sid)
    except Exception as e:
        logger.error(f"Error serving agent {agent_id}: {e}")
        await sio.emit('agent_details', {"error": str(e)}, to=sid)

# ── Static Files ──

async def index(request):
    """Serve index.html para qualquer rota (SPA)."""
    index_path = STATIC_DIR / 'index.html'
    if not index_path.exists():
        return web.Response(text="Frontend not built.", status=404)
    return web.FileResponse(index_path)

# Configurar rotas estáticas se existirem
if (STATIC_DIR / 'assets').exists():
    app.router.add_static('/assets', path=STATIC_DIR / 'assets', name='assets')

# Fallback para SPA (qualquer outra rota vai pro index)
app.router.add_get('/', index)
app.router.add_get('/{tail:.*}', index)


# ── Server Runner ──

class ServerController:
    """Controlador para interagir com o servidor rodando em outra thread."""
    def __init__(self, loop):
        self.loop = loop

    def broadcast(self, event: str, data: dict):
        """Envia evento para todos os clientes de forma thread-safe."""
        if not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(
                sio.emit(event, data), self.loop
            )

def _run_loop(port, loop):
    """Função interna que roda o loop do aiohttp."""
    asyncio.set_event_loop(loop)
    try:
        web.run_app(app, port=port, loop=loop, print=None, access_log=None)
    except Exception as e:
        logger.error(f"Server loop error: {e}")

def start_dashboard_server(
    port: int = 8765,
    get_state_callback: Callable[[], dict] = None,
    get_agent_callback: Callable[[int], dict] = None,
) -> ServerController:
    """
    Inicia servidor Socket.IO em uma thread separada.
    Retorna um controller para enviar broadcasts.
    """
    global _data_provider
    if get_state_callback:
        _data_provider["get_state"] = get_state_callback
    if get_agent_callback:
        _data_provider["get_agent"] = get_agent_callback

    loop = asyncio.new_event_loop()
    t = threading.Thread(
        target=_run_loop,
        args=(port, loop),
        daemon=True,
        name="socketio-server"
    )
    t.start()
    
    logger.info(f"🚀 Socket.IO Server running on port {port}")
    return ServerController(loop)

