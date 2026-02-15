
import { create } from 'zustand';

export type SimStatus = 'STOPPED' | 'IDLE' | 'RUNNING' | 'PAUSED' | 'ERROR';

export interface SimConfig {
  max_agents: number;
  grid_size: number;
  seed: number;
  biome_id: number;
  dt: number;
  target_tps: number;
}

export interface AgentData {
  id: number;
  x: number;
  y: number;
  sp: number; // Species ID
}

export interface SimMetrics {
  alive: number;
  biomass: number;
  temp: number;
  [key: string]: number;
}

interface SimulationState {
  status: SimStatus;
  config: SimConfig;
  metrics: SimMetrics;
  agents: AgentData[];
  step: number;
  
  // Actions
  setStatus: (status: SimStatus) => void;
  updateState: (data: { step: number; agents: AgentData[]; metrics: SimMetrics }) => void;
  setConfig: (config: Partial<SimConfig>) => void;
}

export const useStore = create<SimulationState>((set) => ({
  status: 'STOPPED',
  config: {
    max_agents: 500,
    grid_size: 128,
    seed: 42,
    biome_id: 1,
    dt: 0.1,
    target_tps: 30,
  },
  metrics: { alive: 0, biomass: 0, temp: 20 },
  agents: [],
  step: 0,

  setStatus: (status) => set({ status }),
  
  updateState: ({ step, agents, metrics }) => set({ 
    step, 
    agents, 
    metrics: { ...metrics } 
  }),
  
  setConfig: (newConfig) => set((state) => ({ 
    config: { ...state.config, ...newConfig } 
  })),
}));
