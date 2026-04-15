import { useState, useEffect, useRef } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts';
import api from '../api/client';

export default function TrainingChart({ jobId, active }) {
  const [points, setPoints] = useState([]);
  const intervalRef = useRef(null);

  useEffect(() => {
    if (!jobId) return;

    setPoints([]);

    const poll = async () => {
      try {
        const res = await api.get(`/jobs/${jobId}/metrics`);
        setPoints(res.data.points ?? []);
      } catch {
        // silently ignore — job status component handles error display
      }
    };

    poll();
    intervalRef.current = setInterval(poll, 2000);
    return () => clearInterval(intervalRef.current);
  }, [jobId]);

  useEffect(() => {
    if (!active) clearInterval(intervalRef.current);
  }, [active]);

  if (!jobId) return null;

  return (
    <div style={{ width: '100%' }}>
      <p style={{
        fontSize: '0.75rem', fontWeight: 600, color: '#a0a8b8',
        textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '1rem',
      }}>
        Training Progress
      </p>

      {points.length === 0 ? (
        <div style={{
          height: 260, display: 'flex', alignItems: 'center', justifyContent: 'center',
          border: '1px dashed #1e3a5f', borderRadius: 8, color: '#4a5568', fontSize: '0.85rem',
        }}>
          waiting for first checkpoint...
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={points} margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
            <XAxis
              dataKey="epoch"
              stroke="#4a5568"
              tick={{ fill: '#a0a8b8', fontSize: 11 }}
              label={{ value: 'epoch', position: 'insideBottom', offset: -2, fill: '#4a5568', fontSize: 11 }}
            />
            <YAxis
              yAxisId="loss"
              orientation="left"
              stroke="#4a5568"
              tick={{ fill: '#a0a8b8', fontSize: 11 }}
              width={52}
              tickFormatter={(v) => v.toFixed(2)}
            />
            <YAxis
              yAxisId="rmse"
              orientation="right"
              stroke="#4a5568"
              tick={{ fill: '#a0a8b8', fontSize: 11 }}
              width={48}
              tickFormatter={(v) => v.toFixed(1)}
            />
            <Tooltip
              contentStyle={{ background: '#0d1b2a', border: '1px solid #1e3a5f', borderRadius: 6, fontSize: 12 }}
              labelStyle={{ color: '#a0a8b8' }}
              itemStyle={{ color: '#e0e6f0' }}
              formatter={(value, name) => [value.toFixed(4), name]}
            />
            <Legend wrapperStyle={{ fontSize: 12, color: '#a0a8b8', paddingTop: '0.5rem' }} />
            <Line
              yAxisId="loss"
              type="monotone"
              dataKey="loss"
              stroke="#3b82f6"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4 }}
            />
            <Line
              yAxisId="rmse"
              type="monotone"
              dataKey="rmse"
              stroke="#e94560"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4 }}
            />
          </LineChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}
