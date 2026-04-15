import { useState, useEffect } from 'react';
import api from '../api/client';
import './Selector.css';

export default function DatasetSelector({ onDatasetChange, onEngineChange, split = 'train' }) {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [engines, setEngines] = useState([]);
  const [selectedEngines, setSelectedEngines] = useState([]);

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
              >
                #{e.unit_number}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
