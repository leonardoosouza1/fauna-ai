
import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Mesh } from 'three';
import type { Agent } from '../hooks/useSimulationState';

// Cores simples por espécie
const SPECIES_COLORS = [
    '#aaaaaa', // 0: Unknown
    '#22c55e', // 1: Preá (Verde)
    '#3b82f6', // 2: Veado (Azul)
    '#92400e', // 3: Capivara (Marrom)
    '#f97316', // 4: Graxaim (Laranja)
    '#eab308', // 5: Jaguatirica (Amarelo)
    '#ef4444', // 6: Puma (Vermelho)
];

interface Agent3DProps {
    agent: Agent;
    onClick?: (agent: Agent) => void;
}

export const Agent3D = ({ agent, onClick }: Agent3DProps) => {
    const meshRef = useRef<Mesh>(null);

    // Animações simples se necessário (pulso de energia)
    useFrame((state) => {
        if (meshRef.current) {
            // Pequena oscilação para "vida"
            meshRef.current.position.y = 0.5 + Math.sin(state.clock.elapsedTime + agent.id) * 0.1;
        }
    });

    const color = SPECIES_COLORS[agent.sp] || '#ff00ff';

    // Tamanho relativo à energia? Ou fixo por enquanto.
    // Vamos usar BoxGeometry para ser leve.
    return (
        <mesh 
            ref={meshRef} 
            position={[agent.x, 0.5, agent.y]} 
            castShadow 
            receiveShadow
            onClick={(e) => {
                e.stopPropagation();
                onClick?.(agent);
            }}
        >
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial color={color} />
        </mesh>
    );
};
