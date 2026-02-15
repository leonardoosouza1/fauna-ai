
import React, { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Stars } from '@react-three/drei';
import * as THREE from 'three';
import { useStore, type AgentData } from '../../store/simulationStore.ts';

const AgentMesh: React.FC<{ agents: AgentData[] }> = ({ agents }) => {
    const meshRef = useRef<THREE.InstancedMesh>(null);
    const dummy = useMemo(() => new THREE.Object3D(), []);

    useFrame(() => {
        if (!meshRef.current) return;
        
        // Dynamic resize if needed (expensive, prefer fixed max)
        // For now assume max 2000
        
        agents.forEach((agent, i) => {
            dummy.position.set(agent.x - 250, 0.5, agent.y - 250); // Center world
            dummy.scale.setScalar(2); // Make them bigger for visibility
            dummy.updateMatrix();
            meshRef.current!.setMatrixAt(i, dummy.matrix);
            
            // Color based on species (simple logic)
            const color = agent.sp === 1 ? new THREE.Color("orange") : 
                          agent.sp === 2 ? new THREE.Color("brown") :
                          new THREE.Color("red");
            meshRef.current!.setColorAt(i, color);
        });
        
        meshRef.current.count = agents.length;
        meshRef.current.instanceMatrix.needsUpdate = true;
        if (meshRef.current.instanceColor) meshRef.current.instanceColor.needsUpdate = true;
    });

    return (
        <instancedMesh ref={meshRef} args={[undefined, undefined, 2000]}>
            <sphereGeometry args={[0.5, 16, 16]} />
            <meshStandardMaterial />
        </instancedMesh>
    );
};

const Terrain: React.FC = () => {
    return (
         <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.1, 0]}>
             <planeGeometry args={[500, 500]} />
             <meshStandardMaterial color="#1a2e1a" />
             <gridHelper args={[500, 50]} position={[0, 0.1, 0]} rotation={[Math.PI/2, 0, 0]} />
         </mesh>
    );
}

export const WorldCanvas: React.FC = () => {
    const agents = useStore((state) => state.agents);
    // const metrics = useStore((state) => state.metrics); // Unused

    // Background color based on time/season could go here
    
    return (
        <div className="w-full h-full bg-black relative">
            <Canvas camera={{ position: [0, 300, 300], fov: 45, far: 2000 }}>
                <color attach="background" args={['#050505']} />
                <fog attach="fog" args={['#050505', 200, 1000]} />
                
                <OrbitControls maxPolarAngle={Math.PI / 2.1} />
                <ambientLight intensity={0.5} />
                <directionalLight position={[50, 100, 50]} intensity={1} castShadow />
                
                <Stars radius={300} depth={50} count={5000} factor={4} saturation={0} fade speed={1} />
                
                <Terrain />
                <axesHelper args={[50]} />
                <AgentMesh agents={agents} />
                
            </Canvas>
            
            <div className="absolute top-4 right-4 text-white/50 text-xs font-mono pointer-events-none">
                CAM: Orbit (LMB+Drag) | Zoom (Scroll)
            </div>
        </div>
    );
};
