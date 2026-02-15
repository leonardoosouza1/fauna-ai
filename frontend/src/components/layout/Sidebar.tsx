
import React, { useEffect, useState } from 'react';
import { useStore } from '../../store/simulationStore.ts';
import { socketService } from '../../services/socket.ts';
import { Play, Pause, RotateCcw, Activity, Thermometer, Leaf } from 'lucide-react';
import { clsx } from 'clsx';

export const Sidebar: React.FC = () => {
    const { status, metrics, config } = useStore();
    const [isConnected, setIsConnected] = useState(socketService.isConnected());

    useEffect(() => {
        const interval = setInterval(() => {
            setIsConnected(socketService.isConnected());
        }, 1000);
        return () => clearInterval(interval);
    }, []);

    const handleStart = () => {
        socketService.emit('sim:start', { config });
    };

    const handlePause = () => {
        if (status === 'RUNNING') {
            socketService.emit('sim:pause');
        } else {
            socketService.emit('sim:resume');
        }
    };

    const handleReset = () => {
        // We use the current config from store to reload
        socketService.emit('sim:reset', { config });
    };

    return (
        <div className="w-80 h-full bg-gray-900 border-r border-gray-800 flex flex-col p-4">
            <h1 className="text-xl font-bold mb-6 text-green-400 flex items-center gap-2">
                <Leaf className="w-6 h-6" />
                Fauna Sim v3
            </h1>

            {/* Status Card */}
            <div className="mb-6 bg-gray-800 rounded-lg p-4 border border-gray-700">
                <div className="flex justify-between items-center mb-2">
                    <span className="text-gray-400 text-sm">Status</span>
                    <span className={clsx(
                        "px-2 py-0.5 rounded text-xs font-medium",
                        status === 'RUNNING' && "bg-green-500/20 text-green-400",
                        status === 'PAUSED' && "bg-yellow-500/20 text-yellow-400",
                        status === 'IDLE' && "bg-gray-500/20 text-gray-400",
                        status === 'STOPPED' && "bg-red-500/20 text-red-400",
                    )}>
                        {status}
                    </span>
                </div>
                <div className="flex justify-between items-center">
                    <span className="text-gray-400 text-sm">Connection</span>
                    <div className="flex items-center gap-1">
                        <div className={clsx("w-2 h-2 rounded-full", isConnected ? "bg-green-500" : "bg-red-500")} />
                        <span className="text-xs text-gray-400">{isConnected ? 'Online' : 'Offline'}</span>
                    </div>
                </div>
            </div>

            {/* Speed Control */}
            <div className="mb-6 bg-gray-800/50 p-3 rounded-lg border border-gray-700">
                <div className="flex justify-between items-center mb-2">
                    <span className="text-xs text-gray-400">Simulation Speed</span>
                    <span className="text-xs font-mono text-green-400">{config.target_tps} TPS</span>
                </div>
                <input
                    type="range"
                    min="1"
                    max="60"
                    step="1"
                    value={config.target_tps}
                    onChange={(e) => {
                        const val = parseInt(e.target.value);
                        useStore.getState().setConfig({ target_tps: val });
                    }}
                    className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-green-500"
                />
            </div>
            
            {/* Controls */}
            <div className="grid grid-cols-3 gap-2 mb-8">
                <button
                    onClick={handleStart}
                    disabled={status === 'RUNNING'}
                    className="flex flex-col items-center justify-center p-3 bg-green-600 hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                >
                    <Play className="w-5 h-5 mb-1" />
                    <span className="text-xs">Start</span>
                </button>
                <button
                    onClick={handlePause}
                    disabled={status === 'IDLE' || status === 'STOPPED'}
                    className="flex flex-col items-center justify-center p-3 bg-yellow-600 hover:bg-yellow-700 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                >
                    <Pause className="w-5 h-5 mb-1" />
                    <span className="text-xs">{status === 'PAUSED' ? 'Resume' : 'Pause'}</span>
                </button>
                <button
                    onClick={handleReset}
                    className="flex flex-col items-center justify-center p-3 bg-red-600 hover:bg-red-700 rounded-lg transition-colors"
                >
                    <RotateCcw className="w-5 h-5 mb-1" />
                    <span className="text-xs">Reset</span>
                </button>
            </div>

            {/* Metrics */}
            <div className="space-y-4">
                <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wider">Telemetry</h3>
                
                <div className="bg-gray-800/50 p-3 rounded-lg flex items-center gap-3">
                    <Activity className="w-5 h-5 text-blue-400" />
                    <div>
                        <div className="text-2xl font-mono leading-none">{metrics.alive}</div>
                        <div className="text-xs text-gray-500">Living Agents</div>
                    </div>
                </div>

                <div className="bg-gray-800/50 p-3 rounded-lg flex items-center gap-3">
                    <Leaf className="w-5 h-5 text-green-400" />
                    <div>
                        <div className="text-2xl font-mono leading-none">{metrics.biomass.toFixed(0)}</div>
                        <div className="text-xs text-gray-500">Total Biomass</div>
                    </div>
                </div>

                <div className="bg-gray-800/50 p-3 rounded-lg flex items-center gap-3">
                    <Thermometer className="w-5 h-5 text-orange-400" />
                    <div>
                        <div className="text-2xl font-mono leading-none">{metrics.temp.toFixed(1)}°C</div>
                        <div className="text-xs text-gray-500">Temperature</div>
                    </div>
                </div>
            </div>

            <div className="mt-auto">
                 <div className="text-xs text-gray-600 text-center">
                    System v3.0.1
                 </div>
            </div>
        </div>
    );
};
