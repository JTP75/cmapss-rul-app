import { useState, useEffect } from 'react';
import api from '../api/client';
import './Selector.css';

export default function ModelSelector({ value, onChange, label = 'Model' }) {
  const [models, setModels] = useState([]);

  useEffect(() => {
    api.get('/models').then((res) => setModels(res.data.models || []));
  }, []);

  return (
    <div className="selector-group">
      <label className="selector-label">{label}</label>
      <select
        className="selector-select"
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value ? Number(e.target.value) : null)}
      >
        <option value="">-- active model --</option>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name} v{m.version} ({m.model_type}){m.is_active ? ' *' : ''}
          </option>
        ))}
      </select>
    </div>
  );
}
