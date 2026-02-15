
import { useState, useEffect } from 'react';
import { io, Socket } from 'socket.io-client';

export interface Agent {
    id: number;
    x: number;
    y: number;
    sp: number;
    e?: number;
}

export interface SimulationState {
    step: number;
    metrics: {
        alive: number;
        biomass_total: number;
        [key: string]: number;
    };
    agents: Agent[];
    environment: {
        temp: number;
        season: number;
    };
    status?: string;
}

// Singleton socket connection
const socket: Socket = io('/', {
    path: '/socket.io',
    transports: ['websocket', 'polling'],
});

export const useSimulationState = () => {
    const [state, setState] = useState<SimulationState | null>(null);
    const [isConnected, setIsConnected] = useState(socket.connected);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        function onConnect() {
            setIsConnected(true);
            setError(null);
        }

        function onDisconnect() {
            setIsConnected(false);
        }
        
        function onUpdate(data: SimulationState) {
            setState(data);
        }
        
        function onInit(data: SimulationState) {
            setState(data);
        }

        socket.on('connect', onConnect);
        socket.on('disconnect', onDisconnect);
        socket.on('update', onUpdate);
        socket.on('init', onInit);
        socket.on('connect_error', (err) => {
             setError(`Socket Error: ${err.message}`);
        });

        // Request init if already connected (rare race condition)
        if (socket.connected) {
             socket.emit('request_init'); // Server needs to handle this if not auto-sending on connect
        }

        return () => {
            socket.off('connect', onConnect);
            socket.off('disconnect', onDisconnect);
            socket.off('update', onUpdate);
            socket.off('init', onInit);
            socket.off('connect_error');
        };
    }, []);

    return { state, loading: !state && isConnected, error: !isConnected ? "Disconnected" : error, socket };
};
