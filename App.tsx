
import React, { useState, useEffect, useCallback, useRef } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Brain, Play, RotateCcw, FastForward, Activity, Terminal, Database, Plus, Trash2, Layers, Cpu } from 'lucide-react';
import { TrainingStatus, TrainingLog, PredictionResult, CustomExample, ModelArchitecture } from './types';
import { MnistData } from './services/mnistService';
import { createModel, trainModelStep, trainOnCustomData, predictDigit } from './services/modelService';
import DigitCanvas from './components/DigitCanvas';
import Visualizer from './components/Visualizer';
import ResultsChart from './components/ResultsChart';

const App: React.FC = () => {
  const [status, setStatus] = useState<TrainingStatus>(TrainingStatus.LOADING_DATA);
  const [modelType, setModelType] = useState<ModelArchitecture>(ModelArchitecture.LSTM);
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [logs, setLogs] = useState<TrainingLog[]>([]);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [mnistData, setMnistData] = useState<MnistData | null>(null);
  const [vizStep, setVizStep] = useState(0);
  const [slowMode, setSlowMode] = useState(false);
  
  // Custom Data Collection State
  const [customExamples, setCustomExamples] = useState<CustomExample[]>([]);
  const [labelInput, setLabelInput] = useState<string>('');
  const [lastDrawnImage, setLastDrawnImage] = useState<ImageData | null>(null);

  const vizIntervalRef = useRef<number | null>(null);
  const modelRef = useRef<tf.Sequential | null>(null);

  // 1. Initialize Data Only
  useEffect(() => {
    const loadData = async () => {
      setStatus(TrainingStatus.LOADING_DATA);
      const data = new MnistData();
      await data.load();
      setMnistData(data);
      setStatus(TrainingStatus.IDLE); // Temporary until model init picks up
    };
    loadData();
  }, []);

  // 2. Initialize Model when Data is ready or Type changes
  useEffect(() => {
    if (!mnistData) return;

    const initModel = async () => {
      // Dispose old model if it exists to free GPU memory
      if (modelRef.current) {
         modelRef.current.dispose();
         modelRef.current = null;
      }

      setStatus(TrainingStatus.INITIALIZING);
      setLogs([]);
      
      // Create new model based on selected architecture
      const newModel = createModel(modelType);
      modelRef.current = newModel;
      setModel(newModel);
      
      console.log(`Initializing ${modelType} model with fine-tuned weights...`);
      
      // Warmup: Run 50 batches (approx 3200 images) for better initial accuracy
      await trainModelStep(
        newModel, 
        mnistData, 
        () => {}, // No logging needed for initialization
        50, 
        false
      );
      
      setStatus(TrainingStatus.IDLE);
    };

    initModel();
  }, [mnistData, modelType]);

  // Visualizer animation loop
  useEffect(() => {
    vizIntervalRef.current = window.setInterval(() => {
        setVizStep(s => s + 1);
    }, 50); 
    return () => {
        if (vizIntervalRef.current) window.clearInterval(vizIntervalRef.current);
    }
  }, []);

  const handleTrain = async () => {
    if (!model) return;
    
    setStatus(TrainingStatus.TRAINING);
    setLogs([]);
    
    try {
      // Decide whether to train on Custom Data or MNIST
      if (customExamples.length > 0) {
          console.log("Training on custom data...");
          await trainOnCustomData(model, customExamples, (log) => setLogs(prev => [...prev, log]));
      } else if (mnistData) {
          console.log("Training on MNIST...");
          await trainModelStep(
            model, 
            mnistData, 
            (log) => setLogs(prev => [...prev, log]), 
            30, 
            slowMode
          );
      }
      setStatus(TrainingStatus.COMPLETED);
    } catch (err) {
      console.error("Training error", err);
      setStatus(TrainingStatus.IDLE);
    }
  };

  const handleReset = () => {
    // Triggering the effect again by toggling a refresh, 
    // but since we want to keep architecture, we can just manually re-trigger init logic
    // simpler way: just set modelType to itself but force an effect? 
    // No, let's just duplicate the init logic call essentially or rely on a force update.
    // Actually, easiest way is to set model to null and let effect run? 
    // No, effect depends on modelType.
    // Let's just re-run the init logic manually or force the effect.
    
    // Cleanest way:
    if (mnistData && modelType) {
        // The effect will re-run if we change something it depends on? No.
        // We will manually call the creation logic again.
        const reset = async () => {
           if (modelRef.current) {
              modelRef.current.dispose();
           }
           setStatus(TrainingStatus.INITIALIZING);
           setLogs([]);
           setPrediction(null);
           
           const newModel = createModel(modelType);
           modelRef.current = newModel;
           setModel(newModel);

           await trainModelStep(newModel, mnistData, () => {}, 50, false);
           setStatus(TrainingStatus.IDLE);
        };
        reset();
    }
  };

  const handleRealTimePrediction = useCallback((imageData: ImageData) => {
    if (!model || status === TrainingStatus.TRAINING || status === TrainingStatus.LOADING_DATA || status === TrainingStatus.INITIALIZING) return;
    const result = predictDigit(model, imageData);
    setPrediction(result);
  }, [model, status]);

  const handleDrawEnd = useCallback((imageData: ImageData) => {
    setLastDrawnImage(imageData);
    handleRealTimePrediction(imageData);
  }, [handleRealTimePrediction]);

  const addCustomExample = () => {
    if (!lastDrawnImage || labelInput === '') return;
    const label = parseInt(labelInput);
    if (isNaN(label) || label < 0 || label > 9) return;

    const newExample: CustomExample = {
        id: Date.now().toString(),
        imageData: lastDrawnImage,
        label,
        timestamp: Date.now()
    };

    setCustomExamples(prev => [...prev, newExample]);
    setLabelInput('');
  };

  const clearCustomData = () => {
      setCustomExamples([]);
      setLogs([]);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200 p-4 md:p-8 font-sans selection:bg-cyan-500/30">
      <header className="max-w-7xl mx-auto mb-8 flex items-center justify-between border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
           <div className="p-2 bg-cyan-900/30 rounded-lg border border-cyan-800">
             <Brain className="w-8 h-8 text-cyan-400" />
           </div>
           <div>
             <h1 className="text-2xl font-bold tracking-tight bg-gradient-to-r from-cyan-400 to-fuchsia-500 bg-clip-text text-transparent">
               NeuroSketch 3D
             </h1>
             <p className="text-slate-500 text-xs font-mono">RECURRENT NEURAL NETWORK VISUALIZER</p>
           </div>
        </div>
        <div className="flex items-center gap-4">
           {status === TrainingStatus.LOADING_DATA && <span className="text-xs animate-pulse text-cyan-500">LOADING MNIST...</span>}
           {status === TrainingStatus.INITIALIZING && <span className="text-xs animate-pulse text-fuchsia-500">INITIALIZING MODEL...</span>}
           <div className="flex items-center gap-2 text-xs font-mono px-3 py-1 bg-slate-900 rounded-full border border-slate-800">
              <div className={`w-2 h-2 rounded-full ${status === TrainingStatus.TRAINING || status === TrainingStatus.INITIALIZING ? 'bg-green-500 animate-pulse' : 'bg-slate-500'}`}></div>
              <span className="uppercase">{status}</span>
           </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto grid grid-cols-1 xl:grid-cols-12 gap-8">
        
        {/* Left Column: Input & Data Collection (4 cols) */}
        <div className="xl:col-span-4 flex flex-col gap-6">
          
          {/* Input Area */}
          <div className="bg-slate-900/50 p-6 rounded-xl border border-slate-800 shadow-lg">
             <h2 className="text-sm font-bold text-slate-300 mb-4 flex items-center gap-2">
               <Terminal className="w-4 h-4 text-cyan-400" />
               INPUT MATRIX
             </h2>
             <DigitCanvas 
               onDraw={handleRealTimePrediction} 
               onDrawEnd={handleDrawEnd} 
               disabled={status === TrainingStatus.TRAINING || status === TrainingStatus.INITIALIZING} 
             />
             
             {/* Data Collection Controls */}
             <div className="mt-6 pt-6 border-t border-slate-800">
                <h3 className="text-xs font-bold text-fuchsia-400 mb-3 flex items-center gap-2">
                    <Database className="w-3 h-3" />
                    DATA COLLECTION MODE
                </h3>
                <div className="flex gap-2">
                    <input 
                        type="number" 
                        min="0" 
                        max="9" 
                        placeholder="Label (0-9)"
                        value={labelInput}
                        onChange={(e) => setLabelInput(e.target.value)}
                        className="w-24 bg-slate-950 border border-slate-700 rounded px-3 py-2 text-sm text-white focus:border-fuchsia-500 outline-none"
                    />
                    <button 
                        onClick={addCustomExample}
                        disabled={!lastDrawnImage || labelInput === ''}
                        className="flex-1 bg-fuchsia-600/20 hover:bg-fuchsia-600/40 text-fuchsia-300 border border-fuchsia-600/50 rounded px-4 py-2 text-sm font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                    >
                        <Plus className="w-4 h-4" />
                        Add Sample
                    </button>
                </div>
                <div className="mt-3 flex items-center justify-between text-xs text-slate-500 bg-slate-950 p-2 rounded border border-slate-800">
                    <span>Collected Samples: <strong className="text-white">{customExamples.length}</strong></span>
                    {customExamples.length > 0 && (
                        <button onClick={clearCustomData} className="text-red-400 hover:text-red-300 flex items-center gap-1">
                            <Trash2 className="w-3 h-3" /> Clear
                        </button>
                    )}
                </div>
             </div>
          </div>

          {/* Control Panel */}
          <div className="bg-slate-900/50 p-6 rounded-xl border border-slate-800 shadow-lg">
            <h2 className="text-sm font-bold text-slate-300 mb-4 flex items-center gap-2">
               <Activity className="w-4 h-4 text-emerald-400" />
               CONTROLS
             </h2>
             
             <div className="space-y-4">
               {/* Model Architecture Selector */}
               <div className="flex flex-col gap-1">
                  <label className="text-xs text-slate-400 font-mono flex items-center gap-1">
                     <Cpu className="w-3 h-3" /> NETWORK ARCHITECTURE
                  </label>
                  <select 
                    value={modelType}
                    onChange={(e) => setModelType(e.target.value as ModelArchitecture)}
                    disabled={status === TrainingStatus.TRAINING || status === TrainingStatus.INITIALIZING}
                    className="w-full bg-slate-950 border border-slate-700 text-white text-sm rounded px-3 py-2 focus:border-cyan-500 outline-none"
                  >
                    <option value={ModelArchitecture.LSTM}>LSTM (Long Short-Term Memory)</option>
                    <option value={ModelArchitecture.GRU}>GRU (Gated Recurrent Unit)</option>
                    <option value={ModelArchitecture.SimpleRNN}>Simple RNN (Vanilla)</option>
                  </select>
                  <p className="text-[10px] text-slate-600">
                    {modelType === ModelArchitecture.LSTM && "Best for complex patterns & long dependencies."}
                    {modelType === ModelArchitecture.GRU && "Efficient alternative to LSTM, often faster."}
                    {modelType === ModelArchitecture.SimpleRNN && "Basic recurrent structure, fastest but less potent."}
                  </p>
               </div>

               <div className="flex items-center justify-between text-sm bg-slate-950 p-3 rounded border border-slate-800">
                 <span className="text-slate-400">Source</span>
                 <span className={`font-mono font-bold ${customExamples.length > 0 ? 'text-fuchsia-400' : 'text-cyan-400'}`}>
                    {customExamples.length > 0 ? 'CUSTOM DATASET' : 'MNIST DEFAULT'}
                 </span>
               </div>

               <label className="flex items-center gap-2 text-sm text-slate-300 cursor-pointer hover:text-white select-none">
                  <input 
                    type="checkbox" 
                    checked={slowMode} 
                    onChange={(e) => setSlowMode(e.target.checked)}
                    className="rounded border-slate-700 bg-slate-800 text-cyan-500 focus:ring-offset-0 focus:ring-1 focus:ring-cyan-500"
                  />
                  Step-by-Step Visualization (Slow)
               </label>

               <div className="grid grid-cols-2 gap-2">
                 <button
                   onClick={handleTrain}
                   disabled={status === TrainingStatus.TRAINING || status === TrainingStatus.LOADING_DATA || status === TrainingStatus.INITIALIZING || (customExamples.length === 0 && !mnistData)}
                   className="col-span-2 flex items-center justify-center gap-2 bg-cyan-600 hover:bg-cyan-500 disabled:bg-slate-800 disabled:text-slate-500 text-white py-3 px-4 rounded-lg transition font-semibold text-sm shadow-lg shadow-cyan-900/20"
                 >
                   {status === TrainingStatus.TRAINING || status === TrainingStatus.INITIALIZING ? (
                     <span className="animate-pulse">Training Network...</span>
                   ) : (
                     <>
                        {slowMode ? <FastForward className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                        {customExamples.length > 0 ? 'Train on My Data' : 'Refine Training'}
                     </>
                   )}
                 </button>
                 <button
                   onClick={handleReset}
                   disabled={status === TrainingStatus.TRAINING || status === TrainingStatus.INITIALIZING}
                   className="col-span-2 flex items-center justify-center gap-2 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 py-2 px-4 rounded-lg transition font-semibold text-sm border border-slate-700"
                 >
                   <RotateCcw className="w-3 h-3" />
                   Re-initialize
                 </button>
               </div>
             </div>
          </div>
        </div>

        {/* Right Column: Visualization (8 cols) */}
        <div className="xl:col-span-8 flex flex-col gap-6">
           {/* 3D Visualizer */}
           <div className="bg-slate-900 rounded-xl border border-slate-800 p-1 shadow-inner relative group">
              <div className="absolute top-4 left-4 z-10 flex flex-col gap-1 pointer-events-none">
                 <div className="text-[10px] font-bold text-cyan-500 bg-cyan-950/80 px-2 py-1 rounded border border-cyan-900 w-fit flex items-center gap-2">
                    <Activity className="w-3 h-3" />
                    {modelType} ARCHITECTURE LIVE VIEW
                 </div>
              </div>
              <Visualizer 
                predictionData={prediction ? prediction.distribution : null} 
                activations={prediction ? prediction.activations : null}
                isTraining={status === TrainingStatus.TRAINING}
                step={vizStep}
              />
           </div>

           {/* Stats & Results */}
           <div className="grid grid-cols-1 md:grid-cols-3 gap-6 h-full">
              <div className="md:col-span-2">
                 <ResultsChart data={logs} />
              </div>

              <div className="bg-slate-900/50 border border-slate-800 rounded-lg p-4 flex flex-col justify-center items-center relative overflow-hidden min-h-[200px]">
                 <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-cyan-500 to-fuchsia-500"></div>
                 <h3 className="text-xs font-mono text-slate-400 uppercase absolute top-4 left-4">Model Output</h3>
                 
                 {prediction ? (
                   <div className="text-center z-10">
                     <div className="text-7xl font-black text-white mb-2 drop-shadow-[0_0_25px_rgba(34,211,238,0.6)]">
                       {prediction.digit}
                     </div>
                     <div className="text-sm font-mono text-cyan-400 bg-cyan-950/50 px-3 py-1 rounded-full border border-cyan-900/50">
                       {(prediction.confidence * 100).toFixed(1)}% Confidence
                     </div>
                     <div className="mt-4 flex gap-1 justify-center opacity-50">
                        {prediction.distribution.map((p, i) => (
                            <div key={i} className="w-1 bg-white rounded-sm transition-all duration-300" style={{ height: `${Math.max(4, p * 24)}px`, opacity: p > 0.1 ? 1 : 0.3 }}></div>
                        ))}
                     </div>
                   </div>
                 ) : (
                   <div className="text-center text-slate-600 z-10 flex flex-col items-center gap-2">
                     <Layers className="w-12 h-12 opacity-20" />
                     <div className="text-xs font-mono">Waiting for input...</div>
                   </div>
                 )}
              </div>
           </div>
        </div>
      </main>
    </div>
  );
};

export default App;
