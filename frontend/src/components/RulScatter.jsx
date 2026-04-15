import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip,
  ReferenceLine, ResponsiveContainer,
} from 'recharts';

const UNIT_COLORS = [
  '#e94560', '#06d6a0', '#118ab2', '#ffd166', '#a855f7',
  '#f97316', '#38bdf8', '#4ade80', '#fb7185', '#facc15',
  '#818cf8', '#34d399', '#f472b6', '#60a5fa', '#a3e635',
  '#fb923c', '#c084fc', '#22d3ee', '#86efac', '#fca5a5',
];

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const { unit_number, predicted_rul, true_rul } = payload[0].payload;
  return (
    <div style={{ background: '#1a1a2e', border: '1px solid #0f3460', borderRadius: 8, padding: '8px 12px', fontSize: 12 }}>
      <div style={{ color: '#e0e6f0', marginBottom: 4 }}>Engine #{unit_number}</div>
      <div style={{ color: '#a0a8b8' }}>True RUL: <span style={{ color: '#e0e6f0' }}>{true_rul}</span></div>
      <div style={{ color: '#a0a8b8' }}>Predicted: <span style={{ color: '#e0e6f0' }}>{predicted_rul}</span></div>
      <div style={{ color: '#a0a8b8' }}>Error: <span style={{ color: '#e94560' }}>{(predicted_rul - true_rul).toFixed(1)}</span></div>
    </div>
  );
};

export default function RulScatter({ predictions, rulClip }) {
  const withGroundTruth = predictions.filter((p) => p.true_rul != null);
  if (withGroundTruth.length === 0) {
    return <p style={{ color: '#a0a8b8' }}>No ground truth available for scatter plot.</p>;
  }

  const axisMax = 200;
  const ticks = Array.from({ length: axisMax / 25 + 1 }, (_, i) => i * 25);

  const refLineProps = { stroke: '#6b8cba', strokeDasharray: '6 3', strokeWidth: 1.5 };

  return (
    <ResponsiveContainer width="80%" aspect={1}>
      <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
        <XAxis
          type="number" dataKey="true_rul" name="True RUL"
          domain={[0, axisMax]} ticks={ticks} stroke="#a0a8b8" tick={{ fontSize: 11 }}
          label={{ value: 'True RUL', position: 'insideBottom', offset: -10, fill: '#a0a8b8', fontSize: 12 }}
        />
        <YAxis
          type="number" dataKey="predicted_rul" name="Predicted RUL"
          domain={[0, axisMax]} ticks={ticks} stroke="#a0a8b8" tick={{ fontSize: 11 }} width={45}
          label={{ value: 'Predicted RUL', angle: -90, position: 'insideLeft', offset: 10, fill: '#a0a8b8', fontSize: 12 }}
        />
        <Tooltip content={<CustomTooltip />} cursor={{ strokeDasharray: '3 3' }} />

        {/* rising segment */}
        <ReferenceLine
          segment={[{ x: 0, y: 0 }, { x: rulClip ?? axisMax, y: rulClip ?? axisMax }]}
          {...refLineProps}
        />
        {/* flat segment (only when clip is known and there are points beyond it) */}
        {rulClip != null && axisMax > rulClip && (
          <ReferenceLine
            segment={[{ x: rulClip, y: rulClip }, { x: axisMax, y: rulClip }]}
            {...refLineProps}
          />
        )}

        {withGroundTruth.map((p, i) => (
          <Scatter
            key={p.unit_number}
            name={`Engine #${p.unit_number}`}
            data={[p]}
            fill={UNIT_COLORS[i % UNIT_COLORS.length]}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
