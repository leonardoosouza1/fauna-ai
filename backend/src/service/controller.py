import time
import threading
import logging
import asyncio
from typing import Optional, Dict, Any, Callable
from enum import Enum, auto

logger = logging.getLogger("fauna.controller")

class SimStatus(Enum):
    STOPPED = auto()
    IDLE = auto()
    RUNNING = auto()
    PAUSED = auto()
    ERROR = auto()

class SimulationController:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SimulationController, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
            
        self._status = SimStatus.STOPPED
        self._engine = None  # Will hold SimulationEngine instance
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.Lock()
        
        # Callbacks
        self._broadcast_callback: Optional[Callable[[str, Any], None]] = None
        
        self._config = {"target_tps": 30.0}
        self._stats = {"step": 0, "sps": 0.0}
        
        self._initialized = True
        logger.info("SimulationController initialized")

    def set_broadcast_callback(self, callback: Callable[[str, Any], None]):
        self._broadcast_callback = callback

    def set_engine(self, engine_instance):
        """Sets the engine instance. Called during initialization."""
        self._engine = engine_instance
        self._status = SimStatus.IDLE
        self._broadcast_status()

    def load_simulation(self, config: Dict[str, Any]):
        """Initializes a new simulation with config."""
        logger.info(f"Loading simulation with config: {config}")
        with self._lock:
            # Stop existing if running
            if self._status == SimStatus.RUNNING:
                self.stop()
            
            # Update config
            self._config = config
            
            # Re-initialize engine if needed (or just reset it)
            if self._engine:
                self._engine.reset(config)
            
            self._status = SimStatus.IDLE
            self._stats["step"] = 0
            self._broadcast_status()
            
            # Send initial state
            self._broadcast_update()

    def start(self):
        """Starts the simulation loop."""
        with self._lock:
            if self._status == SimStatus.RUNNING:
                return
            
            if self._status not in [SimStatus.IDLE, SimStatus.PAUSED]:
                logger.warning(f"Cannot start from {self._status}")
                return

            self._stop_event.clear()
            self._pause_event.set() # Set mean NOT paused (wait checks for is_set)
            
            self._status = SimStatus.RUNNING
            self._broadcast_status()

            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
            
            logger.info("Simulation started")

    def update_config(self, config: Dict[str, Any]):
        """Updates simulation configuration dynamically."""
        with self._lock:
            self._config.update(config)
            self._broadcast_status()
            logger.info(f"Config updated: {config}")

    def pause(self):
        """Pauses the simulation loop."""
        with self._lock:
            if self._status != SimStatus.RUNNING:
                return
            
            self._pause_event.clear() # Makes wait() block
            self._status = SimStatus.PAUSED
            self._broadcast_status()
            logger.info("Simulation paused")

    def resume(self):
        """Resumes from pause."""
        with self._lock:
            if self._status != SimStatus.PAUSED:
                return
            
            self._pause_event.set()
            self._status = SimStatus.RUNNING
            self._broadcast_status()
            logger.info("Simulation resumed")

    def stop(self):
        """Stops and resets the simulation."""
        with self._lock:
            self._stop_event.set()
            self._pause_event.set() # Unblock to allow loop to exit
            
            if self._thread:
                self._thread.join(timeout=1.0)
                self._thread = None
            
            self._status = SimStatus.IDLE
            self._broadcast_status()
            logger.info("Simulation stopped")

    def step_once(self):
        """Advance one step manually (debugging)."""
        with self._lock:
             if self._engine:
                 self._step_logic()
                 self._broadcast_update()

    def get_status(self):
        return {
            "status": self._status.name,
            "stats": self._stats,
            "config": self._config
        }

    def _loop(self):
        logger.info("Loop thread started")
        last_time = time.perf_counter()
        
        while not self._stop_event.is_set():
            # Handle Pause
            self._pause_event.wait()
            if self._stop_event.is_set():
                break

            # Execute Step
            try:
                start_step = time.perf_counter()
                
                with self._lock:
                    self._step_logic()
                
                # SPS Calculation
                elapsed = time.perf_counter() - start_step
                self._stats["sps"] = 1.0 / max(elapsed, 0.001)
                
                # Rate Limiting (Target TPS)
                target_tps = self._config.get("target_tps", 30.0)
                if target_tps > 0:
                    target_dt = 1.0 / target_tps
                    elapsed = time.perf_counter() - start_step
                    sleep_time = max(0.0, target_dt - elapsed)
                    time.sleep(sleep_time)

                # Broadcast (Throttled)
                if self._stats["step"] % 2 == 0: # Every 2 steps
                     self._broadcast_update()

            except Exception as e:
                logger.exception("Error in simulation loop")
                self._status = SimStatus.ERROR
                self._broadcast_status()
                # self._broadcast_error(str(e))
                break
        
        logger.info("Loop thread exited")

    def _step_logic(self):
        if self._engine:
            self._engine.step()
            self._stats["step"] += 1

    def _broadcast_status(self):
        if self._broadcast_callback:
            self._broadcast_callback("status:change", self.get_status())

    def _broadcast_update(self):
        if self._broadcast_callback and self._engine:
            # Get efficient state for transport
            state = self._engine.get_public_state()
            state["stats"] = self._stats
            self._broadcast_callback("sim:update", state)

