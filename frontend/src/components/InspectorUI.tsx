
import { useState, useEffect } from 'react';
import { Socket } from 'socket.io-client';

interface AgentDetail {
    id: number;
    species_id: number;
    age: number;
    mass: number;
    energy: number;
    max_energy: number;
    pos: [number, number];
    vel: [number, number];
    genetics: {
        sex: number;
    };
    brain: {
        status: string;
    };
}

type AgentResponse = AgentDetail | { error: string };

interface InspectorUIProps {
    agentId: number | null;
    onClose: () => void;
    socket: Socket;
}

export const InspectorUI = ({ agentId, onClose, socket }: InspectorUIProps) => {
    const [data, setData] = useState<AgentResponse | null>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        if (agentId === null) {
            return;
        }

        socket.emit('request_agent', agentId);

        const onAgentDetails = (response: AgentResponse) => {
            // Verifica se a resposta é para o agente atual (embora socket seja sequencial, bom garantir visualmente)
            // Mas response não tem ID se for erro genérico. Assumimos ordem.
            // Ideal seria response incluir ID.
            if ('id' in response && response.id !== agentId) return; 
            
            setData(response);
            setLoading(false);
        };

        socket.on('agent_details', onAgentDetails);

        // Poll via socket? Ou server push? 
        // Vamos manter poll simples: front pede a cada X ms
        const interval = setInterval(() => {
            socket.emit('request_agent', agentId);
        }, 500);

        return () => {
            clearInterval(interval);
            socket.off('agent_details', onAgentDetails);
        };
    }, [agentId, socket]);

    if (agentId === null) return null;

    return (
        <div className="inspector-panel">
            <div className="inspector-header">
                <h2>Agent #{agentId}</h2>
                <button onClick={onClose} className="close-btn">✕</button>
            </div>

            {loading && !data && <p>Loading details...</p>}

            {data && 'error' in data ? (
                 <p className="error-text">{data.error}</p>
            ) : data ? (
                <div className="inspector-content">
                    <div>
                        <span className="field-label">SPECIES ID</span>
                        <span className="field-value" style={{ color: '#34d399' }}>{data.species_id}</span>
                    </div>

                    <div className="grid-2">
                        <div>
                            <span className="field-label">ENERGY</span>
                            <div className="energy-bar-bg">
                                <div 
                                    className="energy-bar-fill" 
                                    style={{ width: `${Math.min(100, (data.energy / data.max_energy) * 100)}%` }}
                                />
                            </div>
                            <span>{data.energy.toFixed(1)} / {data.max_energy.toFixed(0)}</span>
                        </div>
                        <div>
                            <span className="field-label">MASS</span>
                            <span className="field-value" style={{ fontSize: '1rem', color: 'white' }}>{data.mass.toFixed(2)} kg</span>
                        </div>
                    </div>

                    <div className="grid-2">
                        <div>
                             <span className="field-label">AGE</span>
                             <span>{data.age} steps</span>
                        </div>
                        <div>
                            <span className="field-label">SEX</span>
                            <span>{data.genetics.sex === 0 ? 'Female' : 'Male'}</span>
                        </div>
                    </div>

                    <div>
                        <span className="field-label">POSITION</span>
                        <span className="field-value" style={{ fontSize: '0.9rem', color: '#9ca3af' }}>X: {data.pos[0].toFixed(1)} Y: {data.pos[1].toFixed(1)}</span>
                    </div>

                    <div>
                         <span className="field-label">BRAIN STATUS</span>
                         <span style={{ fontStyle: 'italic', color: '#d1d5db' }}>{data.brain.status}</span>
                    </div>
                </div>
            ) : null}
        </div>
    );
};
