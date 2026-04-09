import './RulGauge.css';

export default function RulGauge({ rul }) {
  if (rul == null) return null;

  const level = rul > 80 ? 'good' : rul > 40 ? 'warn' : 'danger';
  const labels = { good: 'Healthy', warn: 'Caution', danger: 'Critical' };

  return (
    <div className={`rul-gauge rul-gauge--${level}`}>
      <div className="rul-gauge-value">{Math.round(rul)}</div>
      <div className="rul-gauge-label">cycles remaining</div>
      <div className="rul-gauge-status">{labels[level]}</div>
    </div>
  );
}
