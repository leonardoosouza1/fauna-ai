import socketio
from aiohttp import web
import logging

from src.service.controller import SimulationController

logger = logging.getLogger("fauna.socket")

sio = socketio.AsyncServer(async_mode='aiohttp', cors_allowed_origins='*')
controller = SimulationController()

# ──────────────────────────────────────────────
# Events
# ──────────────────────────────────────────────

@sio.event
async def connect(sid, environ):
    logger.info(f"Client connected: {sid}")
    # Send current status immediately
    await sio.emit('status:change', controller.get_status(), room=sid)

@sio.event
async def disconnect(sid):
    logger.info(f"Client disconnected: {sid}")

@sio.on("sim:start")
async def on_sim_start(sid, data):
    controller.start()

@sio.on("sim:pause")
async def on_sim_pause(sid, data):
    controller.pause()

@sio.on("sim:resume")
async def on_sim_resume(sid, data):
    controller.resume()

@sio.on("sim:reset")
async def on_sim_reset(sid, data):
    controller.stop()
    # If data has config, reload
    config = data.get("config", {})
    controller.load_simulation(config)

@sio.on("sim:config")
async def on_sim_config(sid, data):
    # Dynamic config update (e.g. target_tps)
    config = data.get("config", {})
    controller.update_config(config)

@sio.on("agent:inspect")
async def on_agent_inspect(sid, data):
    agent_id = data.get("id")
    if agent_id is None:
        return
    
    # We need a way to get detailed info from engine via controller
    # This might block if we are not careful, but engine.get_agent_details is sync
    # Controller doesn't expose engine directly for thread safety reasons ideally
    # But for MVP we can access it or add a method to controller.
    
    # Let's add get_agent_details to controller or access engine with lock
    if controller._engine:
        details = controller._engine.get_agent_details(agent_id)
        await sio.emit("agent:details", details, room=sid)

# ──────────────────────────────────────────────
# Controller Callbacks
# ──────────────────────────────────────────────

def broadcast_to_clients(event: str, data: dict):
    # This runs in the LoopThread usually
    # casting to async is tricky from thread.
    # sio.emit is async.
    # We need to run_coroutine_threadsafe or use a background task.
    # Since we are using aiohttp, the main loop is asyncio.
    # The simulation loop is a separate thread.
    # We must schedule the emit on the main event loop.
    
    # Check if loop defines "loop"
    # Note: Accessing the specific loop from another thread is needed.
    # We can store the main loop reference.
    
    pass 

async def broadcast_worker(event: str, data: dict):
    await sio.emit(event, data)

def setup_controller_bridge(loop):
    def callback(event, data):
        # Schedule emission on the asyncio loop
        if loop.is_running():
            asyncio.run_coroutine_threadsafe(
                sio.emit(event, data), loop
            )
            
    controller.set_broadcast_callback(callback)

# ──────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────

def attach_socket_api(app: web.Application):
    sio.attach(app)
    # We need to capture the running loop once started
    # Or we can do it in cleanup/startup
    app.on_startup.append(on_startup)

import asyncio

async def on_startup(app):
    loop = asyncio.get_running_loop()
    setup_controller_bridge(loop)
