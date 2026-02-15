
import React, { useEffect, useRef } from 'react';
import * as dat from 'dat.gui';
import { useStore } from '../../store/simulationStore';

export const ConfigPanel: React.FC = () => {
    const { config, setConfig } = useStore();
    const guiRef = useRef<dat.GUI | null>(null);
    const wrapperRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (guiRef.current) return;

        const gui = new dat.GUI({ autoPlace: false });
        guiRef.current = gui;

        if (wrapperRef.current) {
            wrapperRef.current.appendChild(gui.domElement);
        }

        // Folders
        const simFolder = gui.addFolder('Simulation');
        
        const params = { ...config };

        // Max Agents
        simFolder.add(params, 'max_agents', 100, 2000).step(50).name('Max Agents').onChange((v) => {
            // This requires restart usually, but we can set it
            setConfig({ max_agents: parseInt(v) });
        });

        // Grid Size
        simFolder.add(params, 'grid_size', 64, 512).step(32).name('Grid Size').onChange((v) => {
            setConfig({ grid_size: parseInt(v) });
        });
        
        // DT
        simFolder.add(params, 'dt', 0.01, 1.0).step(0.01).name('Time Step (dt)').onChange((v) => {
             setConfig({ dt: parseFloat(v) });
        });

        const viewFolder = gui.addFolder('Viewport');
        // We could add camera controls here if we had access, 
        // but for now let's just keep it simple

        simFolder.open();
        viewFolder.open();

        return () => {
             gui.destroy();
             guiRef.current = null;
        };
    }, []);

    // Sync GUI with store updates if needed (one-way for now is fine)

    return (
        <div ref={wrapperRef} className="absolute top-4 left-4 z-50" />
    );
};
