import './CycleRangeSlider.css';

export default function CycleRangeSlider({ min = 1, max, start, end, onChange, disabled = false }) {
  const clamp = (val, lo, hi) => Math.max(lo, Math.min(hi, val));

  const handleStartChange = (raw) => {
    const val = clamp(Number(raw), min, end);
    onChange({ start: val, end });
  };

  const handleEndChange = (raw) => {
    const val = clamp(Number(raw), start, max);
    onChange({ start, end: val });
  };

  const pct = (val) => ((val - min) / (max - min)) * 100;

  return (
    <div className={`crs${disabled ? ' crs--disabled' : ''}`}>
      <div className="crs-inputs">
        <div className="crs-input-group">
          <label className="crs-label">Start cycle</label>
          <input
            type="number"
            className="crs-number"
            value={start}
            min={min}
            max={end}
            disabled={disabled}
            onChange={(e) => handleStartChange(e.target.value)}
          />
        </div>
        <div className="crs-input-group">
          <label className="crs-label">End cycle</label>
          <input
            type="number"
            className="crs-number"
            value={end}
            min={start}
            max={max}
            disabled={disabled}
            onChange={(e) => handleEndChange(e.target.value)}
          />
        </div>
      </div>

      <div className="crs-track-wrapper">
        {/* filled track segment between start and end */}
        <div
          className="crs-fill"
          style={{ left: `${pct(start)}%`, width: `${pct(end) - pct(start)}%` }}
        />
        {/* start handle (lower z-index, behind when pushed to max) */}
        <input
          type="range"
          className="crs-range crs-range--start"
          min={min}
          max={max}
          value={start}
          disabled={disabled}
          onChange={(e) => handleStartChange(e.target.value)}
        />
        {/* end handle */}
        <input
          type="range"
          className="crs-range crs-range--end"
          min={min}
          max={max}
          value={end}
          disabled={disabled}
          onChange={(e) => handleEndChange(e.target.value)}
        />
      </div>

      <div className="crs-bounds">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}
