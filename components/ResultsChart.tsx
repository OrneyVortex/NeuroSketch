import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { TrainingLog } from '../types';

interface ResultsChartProps {
  data: TrainingLog[];
}

const ResultsChart: React.FC<ResultsChartProps> = ({ data }) => {
  return (
    <div className="h-48 w-full bg-slate-900/50 border border-slate-800 rounded-lg p-2">
      <h3 className="text-xs font-mono text-slate-400 mb-2 uppercase">Training Metrics</h3>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="batch" stroke="#475569" fontSize={10} />
          <YAxis stroke="#475569" fontSize={10} domain={[0, 1]} />
          <Tooltip 
            contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: '12px' }} 
            itemStyle={{ color: '#e2e8f0' }}
          />
          <Line type="monotone" dataKey="loss" stroke="#ec4899" strokeWidth={2} dot={false} animationDuration={300} />
          <Line type="monotone" dataKey="accuracy" stroke="#06b6d4" strokeWidth={2} dot={false} animationDuration={300} />
        </LineChart>
      </ResponsiveContainer>
      <div className="flex justify-center gap-4 text-xs font-mono mt-1">
        <span className="text-pink-500">● Loss</span>
        <span className="text-cyan-500">● Accuracy</span>
      </div>
    </div>
  );
};

export default ResultsChart;