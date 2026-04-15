import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceArea,
} from 'recharts';

const SENSOR_COLORS = [
  '#e94560', '#06d6a0', '#118ab2', '#ffd166', '#a855f7',
  '#f97316', '#38bdf8', '#4ade80', '#fb7185', '#facc15',
  '#818cf8', '#34d399', '#f472b6', '#60a5fa', '#a3e635',
  '#fb923c', '#c084fc', '#22d3ee', '#86efac', '#fca5a5',
  '#93c5fd',
];

export default function HealthChart({ sensorData, sensors, highlightStart, highlightEnd }) {
  if (!sensorData || sensorData.length === 0) {
    return <p style={{ color: '#a0a8b8' }}>No sensor data to display.</p>;
  }

  const displaySensors = sensors || ['sensor_02', 'sensor_04', 'sensor_07', 'sensor_11', 'sensor_12'];

  const chartData = sensorData.map((row) => ({
    cycle: row.n_cycles,
    ...displaySensors.reduce((acc, s) => ({ ...acc, [s]: row[s] ?? null }), {}),
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
        <XAxis dataKey="cycle" stroke="#a0a8b8" tick={{ fontSize: 11 }} label={{ value: 'Cycle', position: 'insideBottom', offset: -2, fill: '#a0a8b8', fontSize: 11 }} />
        <YAxis stroke="#a0a8b8" tick={{ fontSize: 11 }} width={40} />
        <Tooltip
          contentStyle={{ background: '#1a1a2e', border: '1px solid #0f3460', borderRadius: 8, fontSize: 12 }}
          labelStyle={{ color: '#e0e6f0' }}
        />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        {highlightStart != null && highlightEnd != null && (
          <ReferenceArea x1={highlightStart} x2={highlightEnd} fill="#e94560" fillOpacity={0.08} />
        )}
        {displaySensors.map((s, i) => (
          <Line
            key={s}
            type="monotone"
            dataKey={s}
            stroke={SENSOR_COLORS[i % SENSOR_COLORS.length]}
            dot={false}
            strokeWidth={1.5}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
