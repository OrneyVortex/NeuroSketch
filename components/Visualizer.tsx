
import React, { useRef, useEffect } from 'react';
import { VISUALIZER_WIDTH, VISUALIZER_HEIGHT, NEON_CYAN, NEON_PINK } from '../constants';

interface VisualizerProps {
  predictionData: number[] | null; // Array of 10 probs
  activations: number[] | null; // Array of 64 RNN unit activations
  isTraining: boolean;
  step: number; // Used for animation
}

const Visualizer: React.FC<VisualizerProps> = ({ predictionData, activations, isTraining, step }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // 3D Projection Constants
    const fov = 250;
    const viewDistance = 300;
    const centerX = VISUALIZER_WIDTH / 2;
    const centerY = VISUALIZER_HEIGHT / 2;

    const project = (x: number, y: number, z: number) => {
      const scale = fov / (viewDistance + z);
      const x2d = (x * scale) + centerX;
      const y2d = (y * scale) + centerY;
      return { x: x2d, y: y2d, scale };
    };

    // Clear
    ctx.fillStyle = '#020617';
    ctx.fillRect(0, 0, VISUALIZER_WIDTH, VISUALIZER_HEIGHT);

    // Helper to draw connections
    const drawLine = (x1: number, y1: number, x2: number, y2: number, alpha: number, color: string, width: number = 1) => {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.globalAlpha = Math.min(1, alpha);
      ctx.stroke();
      ctx.globalAlpha = 1.0;
      ctx.lineWidth = 1;
    };

    // --- 1. Input Layer (Left Plane) ---
    const inputNodes: {x: number, y: number, z: number}[] = [];
    for (let i = 0; i < 28; i++) {
       // Arranged vertically, slightly angled back
       inputNodes.push({
           x: -150,
           y: (i - 14) * 8,
           z: 50
       });
    }

    inputNodes.forEach((node, i) => {
       const p = project(node.x, node.y, node.z);
       
       // Input scanning effect
       let alpha = 0.2;
       if (isTraining) {
         const activeRow = Math.floor((Date.now() / 50) % 28);
         if (Math.abs(activeRow - i) < 3) alpha = 1.0;
       } else if (predictionData) {
         alpha = 0.6; // Static glow on predict
       }

       ctx.beginPath();
       ctx.arc(p.x, p.y, 2 * p.scale, 0, Math.PI * 2);
       ctx.fillStyle = NEON_CYAN;
       ctx.globalAlpha = alpha;
       ctx.fill();
       ctx.globalAlpha = 1.0;
    });


    // --- 2. RNN Hidden Layer (Rotating Cylinder) ---
    // We map 64 real units to 16 visual nodes for clarity
    const rnnVisualCount = 16;
    const rnnRadius = 80;
    const rnnNodes: {x: number, y: number, z: number, activation: number}[] = [];

    for (let i = 0; i < rnnVisualCount; i++) {
       const angle = (i / rnnVisualCount) * Math.PI * 2;
       const rotation = step * 0.02; // Rotate over time
       
       // Cylinder layout
       rnnNodes.push({
           x: Math.cos(angle + rotation) * rnnRadius,
           y: Math.sin(angle + rotation) * 20, // slight tilt
           z: Math.sin(angle + rotation) * rnnRadius, // depth
           activation: 0
       });
    }

    // Map activations if available
    if (activations) {
       // Simple mapping: average chunks of the 64 array into our 16 nodes
       const chunkSize = Math.floor(activations.length / rnnVisualCount);
       for(let i=0; i<rnnVisualCount; i++) {
          let sum = 0;
          for(let k=0; k<chunkSize; k++) {
             sum += Math.abs(activations[i*chunkSize + k] || 0);
          }
          // Normalize slightly for visuals
          rnnNodes[i].activation = Math.min(1, sum / chunkSize * 2); 
       }
    } else if (isTraining) {
       // Random activation effect
       rnnNodes.forEach(n => n.activation = Math.random() * 0.5);
    }

    // Sort by Z depth to draw back-to-front (Painter's algorithm)
    const projectedRnn = rnnNodes.map(n => ({ ...n, p: project(n.x, n.y, n.z) }));
    projectedRnn.sort((a, b) => b.z - a.z);

    projectedRnn.forEach(node => {
       const alpha = 0.3 + (node.activation * 0.7);
       const size = 3 + (node.activation * 5);
       const color = NEON_PINK;

       // Draw connections from input to this node
       // Only draw if this node is somewhat active to reduce clutter
       if (node.activation > 0.2) {
           // Connect to random input nodes
           for(let k=0; k<5; k++) {
               const inputIdx = Math.floor(Math.random() * 28);
               const inp = project(inputNodes[inputIdx].x, inputNodes[inputIdx].y, inputNodes[inputIdx].z);
               drawLine(inp.x, inp.y, node.p.x, node.p.y, 0.1 * alpha, NEON_CYAN);
           }
       }

       // Draw Recurrent connections (node to nearest neighbors)
       // Visual only
       ctx.beginPath();
       ctx.arc(node.p.x, node.p.y, size * node.p.scale, 0, Math.PI * 2);
       ctx.fillStyle = color;
       ctx.globalAlpha = alpha;
       ctx.fill();
       
       // Glow
       if (node.activation > 0.5) {
           ctx.shadowBlur = 10;
           ctx.shadowColor = color;
           ctx.stroke();
           ctx.shadowBlur = 0;
       }
       ctx.globalAlpha = 1.0;
    });


    // --- 3. Output Layer (Right Plane) ---
    const outputNodes: {x: number, y: number, z: number, label: number, val: number}[] = [];
    for (let i = 0; i < 10; i++) {
        outputNodes.push({
            x: 150,
            y: (i - 4.5) * 20,
            z: 0,
            label: i,
            val: predictionData ? predictionData[i] : 0
        });
    }

    outputNodes.forEach(out => {
        const p = project(out.x, out.y, out.z);
        
        const isTop = predictionData && out.val === Math.max(...predictionData);
        const color = isTop ? '#22c55e' : '#64748b';
        const alpha = 0.2 + out.val;
        const size = 4 + (out.val * 8);

        // Connections from RNN to Output
        projectedRnn.forEach(rnn => {
            if (rnn.activation > 0.3 && (out.val > 0.1 || isTraining)) {
                const lineAlpha = rnn.activation * alpha * 0.5;
                // If this is the predicted digit, highlight connections strongly
                if (isTop && rnn.activation > 0.5) {
                    drawLine(rnn.p.x, rnn.p.y, p.x, p.y, 0.6, NEON_PINK, 2);
                } else {
                    drawLine(rnn.p.x, rnn.p.y, p.x, p.y, lineAlpha, NEON_PINK, 0.5);
                }
            }
        });

        // Draw Node
        ctx.beginPath();
        ctx.arc(p.x, p.y, size * p.scale, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = 1; // alpha handled by color usually, but keeping solid for visibility
        if (isTop) {
            ctx.shadowBlur = 15;
            ctx.shadowColor = '#22c55e';
        }
        ctx.fill();
        ctx.shadowBlur = 0;

        // Label
        ctx.fillStyle = '#fff';
        ctx.font = `${Math.floor(12 * p.scale)}px monospace`;
        ctx.fillText(`${out.label}`, p.x + 15 * p.scale, p.y + 4 * p.scale);
        
        // Bar
        if (out.val > 0.01) {
            ctx.fillStyle = color;
            ctx.fillRect(p.x + 30 * p.scale, p.y - 4 * p.scale, out.val * 60 * p.scale, 8 * p.scale);
        }
    });
    
  }, [predictionData, activations, isTraining, step]);

  return (
    <div className="border border-slate-800 bg-black rounded-lg overflow-hidden relative shadow-2xl shadow-cyan-900/20">
      <canvas
        ref={canvasRef}
        width={VISUALIZER_WIDTH}
        height={VISUALIZER_HEIGHT}
        className="block"
      />
      <div className="absolute bottom-2 left-2 text-[10px] text-slate-600 font-mono">
        3D PROJECTION VIEW
      </div>
    </div>
  );
};

export default Visualizer;
