import { useEffect } from "react";
import { Layout } from "./components/layout/Layout.tsx";
import { Sidebar } from "./components/layout/Sidebar.tsx";
import { ConfigPanel } from "./components/layout/ConfigPanel.tsx";
import { WorldCanvas } from "./components/world/WorldCanvas.tsx";
import { socketService } from "./services/socket.ts";
import {
  useStore,
  type AgentData,
  type SimMetrics,
  type SimStatus,
} from "./store/simulationStore.ts";

interface StatusPayload {
  status: SimStatus;
}

interface UpdatePayload {
  step: number;
  agents: AgentData[];
  metrics: SimMetrics;
}

function App() {
  const { setStatus, updateState } = useStore();

  useEffect(() => {
    // Connect socket
    socketService.connect();

    // Listeners
    socketService.on("connect", () => {
      console.log("Socket connected");
    });

    socketService.on("status:change", (data: unknown) => {
      const payload = data as StatusPayload;
      setStatus(payload.status);
    });

    socketService.on("sim:update", (data: unknown) => {
      const payload = data as UpdatePayload;
      console.log("Received update:", payload); // Debug logging
      if (payload.agents && payload.agents.length > 0) {
        console.log("First agent:", payload.agents[0]);
      } else {
        console.warn("Update received but no agents:", payload);
      }

      updateState({
        step: payload.step,
        agents: payload.agents,
        metrics: payload.metrics || {},
      });
    });

    return () => {
      socketService.disconnect();
    };
  }, [setStatus, updateState]);

  return (
    <Layout>
      <Sidebar />
      <div className="flex-1 relative h-full">
        <ConfigPanel />
        <WorldCanvas />
      </div>
    </Layout>
  );
}

export default App;
