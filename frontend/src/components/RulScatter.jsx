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

const METRIC_LABELS = { rmse: 'RMSE', phm_score: 'PHM Score', mape: 'MAPE', smape: 'sMAPE' };
const EPS = 1e-8;

function pointMetrics(pred, trueClipped, a1, a2) {
  const d = pred - trueClipped;
  const absErr = Math.abs(d);
  return {
    rmse:      absErr.toFixed(3),
    phm_score: (d < 0 ? Math.exp(-d / a1) - 1 : Math.exp(d / a2) - 1).toFixed(3),
    mape:      (absErr / Math.max(Math.abs(trueClipped), EPS)).toFixed(3),
    smape:     (2 * absErr / Math.max(Math.abs(trueClipped) + Math.abs(pred), EPS)).toFixed(3),
  };
}

const makeTooltip = (rulClip, phmA1, phmA2, selectedMetrics) => ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const { unit_number, _raw_predicted_rul, _raw_true_rul } = payload[0].payload;
  const predicted_rul = _raw_predicted_rul ?? payload[0].payload.predicted_rul;
  const true_rul = _raw_true_rul ?? payload[0].payload.true_rul;
  const true_rul_clipped = rulClip != null ? Math.min(true_rul, rulClip) : true_rul;
  const isClipped = true_rul !== true_rul_clipped;
  const metrics = pointMetrics(predicted_rul, true_rul_clipped, phmA1 ?? 13, phmA2 ?? 10);
  return (
    <div style={{ background: '#1a1a2e', border: '1px solid #0f3460', borderRadius: 8, padding: '8px 12px', fontSize: 12 }}>
      <div style={{ color: '#e0e6f0', marginBottom: 4 }}>Engine #{unit_number}</div>
      <div style={{ color: '#a0a8b8' }}>True RUL: <span style={{ color: '#e0e6f0' }}>{true_rul}</span></div>
      {isClipped && (
        <div style={{ color: '#a0a8b8' }}>True RUL (clipped): <span style={{ color: '#e0e6f0' }}>{true_rul_clipped}</span></div>
      )}
      <div style={{ color: '#a0a8b8' }}>Predicted: <span style={{ color: '#e0e6f0' }}>{predicted_rul}</span></div>
      <div style={{ color: '#a0a8b8', marginTop: 4 }}>Difference: <span style={{ color: '#e94560' }}>{(predicted_rul - true_rul_clipped).toFixed(1)}</span></div>
      {Object.keys(metrics).filter((m) => selectedMetrics?.has(m)).map((m) => (
        <div key={m} style={{ color: '#a0a8b8' }}>{METRIC_LABELS[m]}: <span style={{ color: '#e0e6f0' }}>{metrics[m]}</span></div>
      ))}
    </div>
  );
};

export default function RulScatter({ predictions, rulClip, phmA1, phmA2, selectedMetrics }) {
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
        <Tooltip content={makeTooltip(rulClip, phmA1, phmA2, selectedMetrics)} cursor={{ strokeDasharray: '3 3' }} />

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

        {(() => {
          // group by unit_number with stable color assignment (sorted ascending)
          const unitNums = [...new Set(withGroundTruth.map((p) => p.unit_number))].sort((a, b) => a - b);
          const colorByUnit = Object.fromEntries(
            unitNums.map((u, i) => [u, UNIT_COLORS[i % UNIT_COLORS.length]])
          );
          const grouped = unitNums.map((u) => ({
            unit: u,
            // clamp chart coords to axisMax; raw values preserved under _raw_* for tooltip
            data: withGroundTruth
              .filter((p) => p.unit_number === u)
              .map((p) => ({
                ...p,
                _raw_true_rul: p.true_rul,
                _raw_predicted_rul: p.predicted_rul,
                true_rul: Math.min(p.true_rul ?? 0, axisMax),
                predicted_rul: Math.min(p.predicted_rul ?? 0, axisMax),
              })),
            color: colorByUnit[u],
          }));
          return grouped.map(({ unit, data, color }) => (
            <Scatter
              key={unit}
              name={`Engine #${unit}`}
              data={data}
              fill={color}
              stroke={color}
              line={data.length > 1 ? { stroke: color, strokeWidth: 1.5, strokeOpacity: 0.5 } : false}
              lineType="joint"
            />
          ));
        })()}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
