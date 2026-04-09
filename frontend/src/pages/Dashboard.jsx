import { useState, useEffect } from 'react';
import api from '../api/client';
import './Page.css';

export default function Dashboard() {
  const [models, setModels] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [recent, setRecent] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      api.get('/models'),
      api.get('/datasets'),
    ]).then(([mRes, dRes]) => {
      setModels(mRes.data.models || []);
      setDatasets(dRes.data.datasets || []);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  const activeModel = models.find((m) => m.is_active);

  if (loading) return <p className="page-loading">Loading...</p>;

  return (
    <div className="page">
      <h1 className="page-title">Dashboard</h1>

      <div className="card-grid">
        <div className="stat-card">
          <div className="stat-value">{models.length}</div>
          <div className="stat-label">Registered Models</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">{datasets.length}</div>
          <div className="stat-label">CMAPSS Datasets</div>
        </div>
        {activeModel && (
          <div className="stat-card stat-card--active">
            <div className="stat-value">{activeModel.name}</div>
            <div className="stat-label">Active Model ({activeModel.model_type})</div>
            {activeModel.metrics && (
              <div className="stat-metrics">
                {Object.entries(activeModel.metrics).map(([k, v]) => (
                  <span key={k} className="mini-metric">{k.toUpperCase()}: {typeof v === 'number' ? v.toFixed(3) : v}</span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <h2 className="section-title">Datasets</h2>
      <div className="dataset-grid">
        {datasets.map((d) => (
          <div key={d.id} className="dataset-card">
            <div className="dataset-name">{d.name}</div>
            <div className="dataset-detail">Conditions: {d.operating_conditions}</div>
            <div className="dataset-detail">Faults: {d.fault_modes}</div>
            <div className="dataset-detail">Train engines: {d.train_engines} | Test engines: {d.test_engines}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
