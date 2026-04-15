import { useState, useEffect } from 'react';
import api from '../api/client';
import './Selector.css';

export default function DatasetSelector({ onDatasetChange, onEngineChange, split = 'train' }) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [engines, setEngines] = useState([]);
  const [selectedEngines, setSelectedEngines] = useState([]);
  const [hoveredEngine, setHoveredEngine] = useState(null); // { unit, x, y } | null

  useEffect(() => {
    api.get('/datasets').then((res) => setDatasets(res.data.datasets || []));
  }, []);

  useEffect(() => {
    if (!selectedDataset) return;
    api.get(`/datasets/${selectedDataset}/engines?split=${split}`).then((res) => {
      setEngines(res.data.engines || []);
      setSelectedEngines([]);
      onEngineChange && onEngineChange([]);
    });
    onDatasetChange && onDatasetChange(Number(selectedDataset));
  }, [selectedDataset]);

  const handleEngineToggle = (unit) => {
    const next = selectedEngines.includes(unit)
      ? selectedEngines.filter((u) => u !== unit)
      : [...selectedEngines, unit];
    setSelectedEngines(next);
    onEngineChange && onEngineChange(next);
  };

  return (
    <div className="selector-group">
      <label className="selector-label">Dataset</label>
      <select
        className="selector-select"
        value={selectedDataset}
        onChange={(e) => setSelectedDataset(e.target.value)}
      >
        <option value="">-- select dataset --</option>
        {datasets.map((d) => (
          <option key={d.id} value={d.id}>
            {d.name} ({d.operating_conditions})
          </option>
        ))}
      </select>

      {engines.length > 0 && (
        <>
          <label className="selector-label" style={{ marginTop: '0.75rem' }}>
            Engines ({selectedEngines.length === 0 ? 'all' : selectedEngines.length + ' selected'})
          </label>
          <div className="engine-chips">
            {engines.map((e) => (
              <button
                key={e.unit_number}
                className={`engine-chip ${selectedEngines.includes(e.unit_number) ? 'selected' : ''}`}
                onClick={() => handleEngineToggle(e.unit_number)}
                type="button"
                onMouseEnter={(ev) => {
                  const r = ev.currentTarget.getBoundingClientRect();
                  setHoveredEngine({ unit: e.unit_number, x: r.left + r.width / 2, y: r.top });
                }}
                onMouseLeave={() => setHoveredEngine(null)}
              >
                #{e.unit_number}
              </button>
            ))}
          </div>
          {hoveredEngine && (() => {
            const eng = engines.find((e) => e.unit_number === hoveredEngine.unit);
            return eng ? (
              <div style={{
                position: 'fixed',
                top: hoveredEngine.y - 8,
                left: hoveredEngine.x,
                transform: 'translate(-50%, -100%)',
                background: '#1a1a2e',
                border: '1px solid #0f3460',
                borderRadius: 6,
                padding: '4px 8px',
                fontSize: '0.72rem',
                color: '#a0a8b8',
                whiteSpace: 'nowrap',
                pointerEvents: 'none',
                zIndex: 1000,
              }}>
                {eng.cycle_count} cycles
              </div>
            ) : null;
          })()}
        </>
      )}
    </div>
  );
}
