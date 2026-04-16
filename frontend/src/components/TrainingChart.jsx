import { useState, useEffect, useRef } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ReferenceLine, ResponsiveContainer,
} from 'recharts';
import api from '../api/client';

// Find step values where phase or fold changes (used for vertical separator lines).
function foldBoundaries(points) {
  const boundaries = [];
  for (let i = 1; i < points.length; i++) {
    if (points[i].fold !== points[i - 1].fold || points[i].phase !== points[i - 1].phase) {
      boundaries.push(points[i].step);
    }
  }
  return boundaries;
}

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const d = payload[0]?.payload ?? {};
  const phaseLabel = d.phase === 'final'
    ? 'final retrain'
    : d.fold != null ? `cv fold ${d.fold + 1}` : '';
  return (
    <div style={{
      background: '#0d1b2a', border: '1px solid #1e3a5f',
      borderRadius: 6, padding: '8px 12px', fontSize: 12,
    }}>
      <div style={{ color: '#a0a8b8', marginBottom: 4 }}>
        {phaseLabel}
        {d.epoch > 0 && <span style={{ marginLeft: 6 }}>epoch {d.epoch}</span>}
      </div>
      {payload.map((p) => (
        p.value != null && (
          <div key={p.name} style={{ color: p.color }}>
            {p.name}: {p.value.toFixed(4)}
          </div>
        )
      ))}
    </div>
  );
};

export default function TrainingChart({ jobId, active, nFolds }) {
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
        // silently ignore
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

  const boundaries = foldBoundaries(points);
  const hasVal = points.some((p) => p.val_rmse != null);
  const hasLoss = points.some((p) => p.train_loss != null);

  // label for current phase
  const lastPoint = points[points.length - 1];
  const phaseLabel = lastPoint
    ? lastPoint.phase === 'final'
      ? 'final retrain'
      : `fold ${lastPoint.fold + 1}${nFolds ? `/${nFolds}` : ''}`
    : null;

  return (
    <div style={{ width: '100%' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '1rem' }}>
        <p style={{
          fontSize: '0.75rem', fontWeight: 600, color: '#a0a8b8',
          textTransform: 'uppercase', letterSpacing: '0.05em', margin: 0,
        }}>
          Training Progress
        </p>
        {phaseLabel && (
          <span style={{
            fontSize: '0.7rem', color: '#3b82f6', background: '#0f2a4a',
            borderRadius: 4, padding: '2px 6px', fontFamily: 'monospace',
          }}>
            {phaseLabel}
          </span>
        )}
      </div>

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
              dataKey="step"
              stroke="#4a5568"
              tick={{ fill: '#a0a8b8', fontSize: 11 }}
              label={{ value: 'step', position: 'insideBottom', offset: -2, fill: '#4a5568', fontSize: 11 }}
            />
            {hasLoss && (
              <YAxis
                yAxisId="loss"
                orientation="left"
                stroke="#4a5568"
                tick={{ fill: '#a0a8b8', fontSize: 11 }}
                width={52}
                tickFormatter={(v) => v.toFixed(2)}
              />
            )}
            <YAxis
              yAxisId="rmse"
              orientation={hasLoss ? 'right' : 'left'}
              stroke="#4a5568"
              tick={{ fill: '#a0a8b8', fontSize: 11 }}
              width={48}
              tickFormatter={(v) => v.toFixed(1)}
            />
            <Tooltip content={<CustomTooltip />} cursor={{ strokeDasharray: '3 3' }} />
            <Legend wrapperStyle={{ fontSize: 12, color: '#a0a8b8', paddingTop: '0.5rem' }} />

            {/* fold boundary lines */}
            {boundaries.map((step) => (
              <ReferenceLine
                key={step}
                yAxisId="rmse"
                x={step}
                stroke="#2a4a6b"
                strokeDasharray="4 2"
                label={{ value: 'fold', position: 'top', fill: '#4a5568', fontSize: 10 }}
              />
            ))}

            {hasLoss && (
              <Line
                yAxisId="loss"
                type="monotone"
                dataKey="train_loss"
                name="train loss"
                stroke="#3b82f6"
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
                connectNulls
              />
            )}
            <Line
              yAxisId="rmse"
              type="monotone"
              dataKey="train_rmse"
              name="train rmse"
              stroke="#e94560"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4 }}
              connectNulls
            />
            {hasVal && (
              <Line
                yAxisId="rmse"
                type="monotone"
                dataKey="val_rmse"
                name="val rmse"
                stroke="#f97316"
                strokeWidth={2}
                strokeDasharray="5 3"
                dot={false}
                activeDot={{ r: 4 }}
                connectNulls
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}
