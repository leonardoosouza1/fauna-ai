import argparse
import logging
from aiohttp import web

from src.engine.engine import SimulationEngine
from src.service.controller import SimulationController
from src.service.socket_api import attach_socket_api

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fauna.main")

def parse_args():
    parser = argparse.ArgumentParser(description="Projeto Fauna Service")
    parser.add_argument("--port", type=int, default=8765, help="Porta do servidor")
    parser.add_argument("--max-agents", type=int, default=500)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--biome-id", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.1)
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Config
    config = {
        "max_agents": args.max_agents,
        "grid_size": args.grid_size,
        "seed": args.seed,
        "biome_id": args.biome_id,
        "dt": args.dt
    }
    
    # 2. Initialize Engine
    try:
        engine = SimulationEngine(config)
    except Exception as e:
        logger.exception("Failed to initialize SimulationEngine")
        return

    # 3. Initialize Controller
    controller = SimulationController()
    controller.set_engine(engine)
    
    # 4. Setup Web App
    app = web.Application()
    attach_socket_api(app)
    
    # Add CORS default (SocketIO handles its own, but for static if needed)
    
    logger.info(f"Starting server on port {args.port}...")
    web.run_app(app, port=args.port)

if __name__ == "__main__":
    main()
