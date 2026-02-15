# Frontend Specification: Observability Dashboard

The frontend transforms the raw simulation data into actionable insights. It is a "Mission Control" center for the ecosystem.

## 1. UI Layout & UX

**Theme**: Dark Mode (Professional/Sci-Fi aesthetic).
**Layout**:
- **Sidebar (Left)**: Global Controls & Configuration.
    - Start/Pause/Reset buttons.
    - Config Form (Biome, Map Size, Agent Count).
    - Global Metrics (Total Alive, Biomass, Temperature).
- **Viewport (Center)**: 3D Visualization.
    - Interactive Camera (Orbit).
    - Fog/Atmosphere/Lighting based on Simulation Time/Season.
- **Inspector (Right/Overlay)**: Context-aware details.
    - Selected Agent stats.
    - Neural Network real-time visualization.
- **Timeline/Graphs (Bottom - Collapsible)**:
    - Live charts of Population vs Time.
    - Biomass trends.

## 2. Component Architecture

```tsx
<App>
  <SimulationProvider> {/* Socket & Store Provider */}
    <Layout>
      <Sidebar>
        <ControlPanel />
        <GlobalStats />
      </Sidebar>
      
      <MainViewport>
        <WorldCanvas> {/* R3F */}
           <Terrain />
           <Agents />
           <EnvironmentEffects /> {/* Rain, Day/Night */}
        </WorldCanvas>
      </MainViewport>

      <InspectorPanel /> {/* Shows NeuralNetVisualizer when agent selected */}
      
      <TelemetryDock /> {/* Recharts Graphs */}
    </Layout>
  </SimulationProvider>
</App>
```

## 3. State Management

We use **Zustand** for transient UI state and **Socket.io** for Sync.

**Store Slices:**
- `uiStore`: Sidebar open/close, active panel, theme.
- `simStore`:
    - `status`: IDLE | RUNNING | PAUSED
    - `config`: Current configuration.
    - `metrics`: Latest global metrics.
    - `selectedAgent`: ID of agent being inspected.
- `dataStore` (Buffer):
    - recent interaction history for graphs (last 1000 pts).

## 4. Key Features

### 4.1 Neural Observability
When an agent is selected, we request `agent:details`. The backend sends the neural activation values.
- **Visualizer**: A dynamic graph showing Input Nodes (Sensors) -> Hidden -> Output Nodes (Actions).
- **Heatmap**: Nodes light up based on activation intensity.

### 4.2 Environmental Immersion
- **Seasonality**: The 3D world should reflect the season (Green for Summer/C4, Brown/Yellow for Winter/Scenario).
- **Day/Night**: If simulation has diel cycles, lighting should react.

### 4.3 Performance
- **InstancedMesh**: Use `InstancedCloud` or similar for rendering 1000+ agents efficiently.
- **Throttling**: React state updates throttled to 30fps to avoid UI lockup while Sim runs at max speed.
