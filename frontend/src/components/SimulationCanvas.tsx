
import { useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Stars, Grid } from '@react-three/drei';
import { useSimulationState } from '../hooks/useSimulationState';
import { Agent3D } from './Agent3D';
import { InspectorUI } from './InspectorUI';

export const SimulationCanvas = () => {
    const { state, loading, error, socket } = useSimulationState();
    const [selectedAgentId, setSelectedAgentId] = useState<number | null>(null);

    if (error) {
        return <div className="absolute top-0 left-0 text-red-500 bg-white p-4">Error: {error}</div>;
    }

    if (loading || !state) {
        return <div className="absolute top-0 left-0 text-white bg-black p-4">Loading simulation...</div>;
    }

    return (
        <div className="simulation-container">
            {/* Overlay de HUD simples */}
            <div className="hud-overlay">
                <h1>Fauna Sim</h1>
                <p>Step: {state.step}</p>
                <p>Alive: {state.metrics.alive}</p>
                <p>Temp: {state.environment.temp.toFixed(1)}°C</p>
            </div>

            <InspectorUI 
                key={selectedAgentId} // Reset internal state on change
                agentId={selectedAgentId} 
                onClose={() => setSelectedAgentId(null)} 
                socket={socket}
            />

            <Canvas camera={{ position: [50, 50, 50], fov: 60 }} shadows>
                <color attach="background" args={['#111827']} />
                
                {/* Controles de Câmera */}
                <OrbitControls makeDefault minDistance={10} maxDistance={200} />
                
                {/* Iluminação */}
                <ambientLight intensity={0.5} />
                <directionalLight 
                    position={[50, 100, 50]} 
                    intensity={1.5} 
                    castShadow 
                    shadow-mapSize={[2048, 2048]} 
                />
                
                {/* Ambiente */}
                <Stars radius={300} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />
                <Grid position={[0, -0.1, 0]} args={[500, 500]} cellSize={1} cellThickness={0.5} cellColor="#374151" sectionSize={10} sectionThickness={1} sectionColor="#4b5563" fadeDistance={200} />

                {/* Agentes */}
                {state.agents.map((agent) => (
                    <Agent3D 
                        key={agent.id} 
                        agent={agent} 
                        onClick={(a) => setSelectedAgentId(a.id)}
                    />
                ))}
            </Canvas>
        </div>
    );
};
