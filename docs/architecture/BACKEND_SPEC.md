# Backend Specification: Simulation Service

The backend is responsible for running the physics/ecological simulation loop and serving the state to connected clients. It must be robust, error-tolerant, and controllable.

## 1. Architecture: The `SimulationService`

Instead of a script that runs and dies, we implement a persistent service.

### Class: `SimulationController`
A singleton that orchestrates the simulation thread.

**Responsibilities:**
- Manage the background thread (`LoopThread`).
- Handle concurrency (Locking for state access).
- Process commands (`Start`, `Pause`, `Reset`).
- Broadcast updates via Socket.IO.

**State Machine:**
- `STOPPED`: No simulation loaded.
- `IDLE`: Simulation loaded, waiting for start.
- `RUNNING`: Simulation loop active.
- `PAUSED`: Simulation loop suspended, state preserved.
- `ERROR`: Crash occurred, awaiting reset.

### Class: `SimulationEngine` (The "Core")
Wraps the JAX/Flax logic. It is stateless regarding the "Application", but holds the "World State".

**Interface:**
```python
class SimulationEngine:
    def __init__(self, config: SimConfig): ...
    def step(self) -> WorldState: ...
    def get_state(self) -> dict: ... # Returns JSON-serializable snapshot
    def get_agent_details(self, agent_id: int) -> dict: ...
```

## 2. API Specification (Socket.IO)

### Client -> Server Events

| Event | Payload | Description |
|-------|---------|-------------|
| `sim:start` | `{ config: ... }` | Initialize and start a new simulation. |
| `sim:pause` | `{}` | Pause execution. |
| `sim:resume` | `{}` | Resume execution. |
| `sim:reset` | `{}` | Stop and clear current state. |
| `sim:step` | `{}` | (Debug) Advance exactly one step. |
| `agent:inspect` | `{ id: 123 }` | Request detailed data for specific agent. |

### Server -> Client Events

| Event | Payload | Description |
|-------|---------|-------------|
| `status:change` | `{ status: "RUNNING" }` | Broadcasts lifecycle state changes. |
| `sim:update` | `{ step: 10, agents: [...], metrics: {...} }` | High-frequency update (15-30Hz). Contains simplified data for rendering. |
| `agent:details` | `{ id: 123, brain: {...}, genetics: {...} }` | Response to `agent:inspect`. |
| `error` | `{ message: "..." }` | Notification of backend errors. |

## 3. Data Flow & Optimization

1. **JAX on GPU**: The `SimulationEngine` keeps state in JAX arrays on the GPU.
2. **Device -> Host**: Every N steps (e.g., every frame), we pull *only necessary rendering data* (X, Y, Species) to CPU (Host).
3. **Serialization**: Convert to optimized JSON (or binary buffer if performance requires).
4. **Broadcast**: `aiohttp` sends packet to all connected web clients.

## 4. Error Handling Strategy

- **Graceful Degradation**: If a step fails (e.g., NaN detected), the engine should catch it, log the state, and switch to `ERROR` or `PAUSED` mode, allowing the user to Inspect the crash state instead of the process dying.
- **Auto-Recovery**: Optional config to auto-reset on crash.
