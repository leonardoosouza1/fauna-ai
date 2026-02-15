# System Overview: Fauna Ecosytem Simulator v3 (Professional Edition)

This document defines the high-level architecture for the Fauna Ecosystem Simulator, emphasizing modularity, observability, and robust software engineering practices. The goal is to evolve the project from a "script-and-exit" simulation into a continuously running, interactive, and observable service.

## 1. Core Philosophy & Goals

- **Service-Oriented**: The backend is not a script; it is a service (`SimulationService`) that manages the lifecycle of the simulation (Start, Pause, Reset).
- **Observability First**: Every aspect of the simulation (agents, environment, neural activity) must be introspectable in real-time.
- **Robustness**: The simulation must not crash silently. It should handle errors, log them, and allow for recovery or automated restarts.
- **User Control**: The user (via Frontend) is in control. They decide when to start, stop, or reconfigure the simulation variables.

## 2. High-Level Architecture

The system follows a classic **Client-Server** architecture, communicating over **Persitent WebSockets (Socket.IO)** for real-time state synchronization.

```mermaid
graph TD
    Client[Frontend (React/Three.js)] <-->|Socket.IO (Events)| Server[Backend Service (Python/JAX)]
    Server -->|Controls| Sim[Simulation Engine]
    Sim -->|State Updates| Server
    Server -->|Persist (Optional)| DB[(Metrics Storage)]
```

### 3. Technology Stack

#### Backend (High-Performance Compute)
- **Language**: Python 3.10+
- **Core Engine**: `JAX` + `Flax` (GPU-accelerated vectorization).
- **Networking**: `python-socketio` + `aiohttp` (Async I/O).
- **State Management**: In-memory `SimulationState` class.

#### Frontend (Real-Time Visualization)
- **Framework**: React 18 + Vite + TypeScript.
- **3D Engine**: `@react-three/fiber` (Three.js wrapper).
- **UI/UX**: Custom CSS (responsive, dark-themed dashboard).
- **Data Viz**: `recharts` for time-series graphs (population, biomass).
- **State**: `zustand` for client-side store + `socket.io-client`.

## 4. Directory Structure (Proposed)

```text
iara-brain/
├── backend/
│   ├── src/
│   │   ├── engine/           # Core simulation logic (pure JAX)
│   │   │   ├── physics.py
│   │   │   ├── brains.py
│   │   │   ├── metabolism.py
│   │   │   └── ...
│   │   ├── service/          # Application layer
│   │   │   ├── main.py       # Service entry point
│   │   │   ├── controller.py # Manages simulation loop & thread
│   │   │   └── socket_api.py # Socket.IO event handlers
│   │   └── utils/            # Shared utilities
│   └── tests/                # Unit tests
├── frontend/
│   ├── src/
│   │   ├── components/       # UI Components
│   │   │   ├── world/        # 3D Canvas elements
│   │   │   ├── hudson/       # HUD & Overlays
│   │   │   └── inspector/    # Agent details panels
│   │   ├── hooks/            # Custom React Hooks
│   │   ├── store/            # State management (Zustand)
│   │   └── services/         # Socket services
│   └── public/
└── docs/                     # Architectural documentation
```

## 5. Execution Lifecycle

1. **Boot**: `docker compose up` starts the Backend Service. It enters an `IDLE` state, waiting for client connections.
2. **Connect**: Frontend connects via Socket.IO.
3. **Configure**: User selects biome/parameters on Frontend. Backend validates.
4. **Start**: User clicks "Start". Backend initializes `SimulationEngine` and starts the `LoopThread`.
5. **Running**:
    - `LoopThread` advances step `t -> t+1`.
    - `Controller` broadcasts `update` event with compressed state diff.
    - Frontend renders frame.
6. **Interact**: User clicks an agent. Frontend requests `agent_details`. Backend pauses specific thread-safe access to fetch deep state (neural activation).
7. **End/Reset**: Simulation reaches target steps or User clicks "Reset". System returns to `IDLE` or `READY`.
