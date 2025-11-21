
import React, { useRef, useEffect, useState } from 'react';

interface DigitCanvasProps {
  onDraw: (imageData: ImageData) => void;
  onDrawEnd: (imageData: ImageData) => void;
  disabled: boolean;
}

const DigitCanvas: React.FC<DigitCanvasProps> = ({ onDraw, onDrawEnd, disabled }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const ctxRef = useRef<CanvasRenderingContext2D | null>(null);
  const lastEmitRef = useRef<number>(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      // Visual size
      canvas.width = 280; 
      canvas.height = 280;
      
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (ctx) {
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.lineWidth = 20;
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = 'white'; // Draw white on black (MNIST style)
        ctxRef.current = ctx;
      }
    }
  }, []);

  const startDrawing = (e: React.MouseEvent | React.TouchEvent) => {
    if (disabled) return;
    setIsDrawing(true);
    draw(e);
  };

  const stopDrawing = () => {
    setIsDrawing(false);
    if (ctxRef.current && canvasRef.current) {
      ctxRef.current.beginPath();
      // Extract image data and send up
      const imageData = ctxRef.current.getImageData(0, 0, canvasRef.current.width, canvasRef.current.height);
      onDrawEnd(imageData);
    }
  };

  const draw = (e: React.MouseEvent | React.TouchEvent) => {
    if (!isDrawing || disabled || !ctxRef.current || !canvasRef.current) return;

    let x = 0;
    let y = 0;

    if ('touches' in e) {
      const rect = canvasRef.current.getBoundingClientRect();
      x = e.touches[0].clientX - rect.left;
      y = e.touches[0].clientY - rect.top;
    } else {
      const mouseEvent = e as React.MouseEvent;
      x = mouseEvent.nativeEvent.offsetX;
      y = mouseEvent.nativeEvent.offsetY;
    }

    ctxRef.current.lineTo(x, y);
    ctxRef.current.stroke();
    ctxRef.current.beginPath();
    ctxRef.current.moveTo(x, y);

    // Real-time update (Throttled to ~20fps)
    const now = Date.now();
    if (now - lastEmitRef.current > 50) {
       const imageData = ctxRef.current.getImageData(0, 0, canvasRef.current.width, canvasRef.current.height);
       onDraw(imageData);
       lastEmitRef.current = now;
    }
  };

  const clearCanvas = () => {
    if (ctxRef.current && canvasRef.current) {
      ctxRef.current.fillStyle = 'black';
      ctxRef.current.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      
      // Update state immediately on clear
      const imageData = ctxRef.current.getImageData(0, 0, canvasRef.current.width, canvasRef.current.height);
      onDraw(imageData);
      onDrawEnd(imageData);
    }
  };

  return (
    <div className="flex flex-col gap-2 items-center">
      <div className="relative group">
        <div className="absolute -inset-1 bg-gradient-to-r from-cyan-500 to-blue-600 rounded-lg blur opacity-30 group-hover:opacity-75 transition duration-1000 group-hover:duration-200"></div>
        <canvas
          ref={canvasRef}
          className="relative bg-black border-2 border-slate-700 rounded-lg cursor-crosshair touch-none shadow-xl"
          onMouseDown={startDrawing}
          onMouseUp={stopDrawing}
          onMouseLeave={stopDrawing}
          onMouseMove={draw}
          onTouchStart={startDrawing}
          onTouchEnd={stopDrawing}
          onTouchMove={draw}
        />
      </div>
      <div className="flex gap-2 mt-2">
        <button 
          onClick={clearCanvas}
          className="px-4 py-1 bg-slate-800 text-xs uppercase tracking-widest text-slate-400 hover:text-white rounded border border-slate-700 hover:border-slate-500 transition"
        >
          Clear Canvas
        </button>
      </div>
    </div>
  );
};

export default DigitCanvas;
