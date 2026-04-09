import { useState, useEffect, useCallback } from 'react';
import api from '../api/client';
import './Page.css';

export default function Models() {
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.get('/models');
      setModels(res.data.models || []);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const activate = async (id) => {
    setMessage(''); setError('');
    try {
      await api.post(`/models/${id}/activate`);
      setMessage(`Model ${id} is now active.`);
      load();
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to activate model.');
    }
  };

  const remove = async (id) => {
    if (!window.confirm(`Delete model ${id}? This cannot be undone.`)) return;
    setMessage(''); setError('');
    try {
      await api.delete(`/models/${id}`);
      setMessage(`Model ${id} deleted.`);
      load();
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to delete model.');
    }
  };

  return (
    <div className="page">
      <h1 className="page-title">Model Registry</h1>
      {message && <p className="success-msg">{message}</p>}
      {error   && <p className="error-msg">{error}</p>}

      {loading ? (
        <p className="page-loading">Loading...</p>
      ) : models.length === 0 ? (
        <p style={{ color: '#a0a8b8' }}>No models registered yet. Go to Train to create one.</p>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table className="models-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Name</th>
                <th>Type</th>
                <th>Version</th>
                <th>Datasets</th>
                <th>RMSE</th>
                <th>MAPE</th>
                <th>sMAPE</th>
                <th>Status</th>
                <th>Created</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}>
                  <td>{m.id}</td>
                  <td>{m.name}</td>
                  <td>{m.model_type}</td>
                  <td>v{m.version}</td>
                  <td>{m.dataset_ids?.join(', ') || 'all'}</td>
                  <td>{m.metrics?.rmse?.toFixed(3) ?? '-'}</td>
                  <td>{m.metrics?.mape?.toFixed(3) ?? '-'}</td>
                  <td>{m.metrics?.smape?.toFixed(3) ?? '-'}</td>
                  <td>{m.is_active ? <span className="active-badge">active</span> : '-'}</td>
                  <td style={{ fontSize: '0.75rem', color: '#64748b' }}>{m.created_at?.slice(0, 10)}</td>
                  <td>
                    <div className="action-row">
                      {!m.is_active && (
                        <button className="btn btn-secondary" style={{ fontSize: '0.78rem', padding: '0.25rem 0.6rem' }} onClick={() => activate(m.id)}>
                          Activate
                        </button>
                      )}
                      <button className="btn btn-danger" style={{ fontSize: '0.78rem', padding: '0.25rem 0.6rem' }} onClick={() => remove(m.id)}>
                        Delete
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
