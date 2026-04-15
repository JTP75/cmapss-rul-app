import { useState, useEffect } from 'react';
import api from '../api/client';
import JobStatus from '../components/JobStatus';
import './Page.css';

const DATASETS = [
  { id: 1, name: 'FD001' },
  { id: 2, name: 'FD002' },
  { id: 3, name: 'FD003' },
  { id: 4, name: 'FD004' },
];

export default function Train() {
  const [modelTypes, setModelTypes] = useState([]);
  const [modelType, setModelType] = useState('random_forest');
  const [modelName, setModelName] = useState('');
  const [selectedDatasets, setSelectedDatasets] = useState([1, 2, 3, 4]);
  const [jobId, setJobId] = useState(null);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [jobDone, setJobDone] = useState(null);

  useEffect(() => {
    api.get('/config').then((r) => {
      const types = r.data.modelTypes ?? [];
      setModelTypes(types);
      if (!types.includes(modelType)) setModelType(types[0] ?? '');
    });
  }, []);

  const toggleDataset = (id) => {
    setSelectedDatasets((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]
    );
  };

  const submit = async () => {
    if (!modelName.trim()) { setError('Model name is required.'); return; }
    if (selectedDatasets.length === 0) { setError('Select at least one dataset.'); return; }
    setError(''); setSubmitting(true); setJobId(null); setJobDone(null);
    try {
      const res = await api.post('/train', {
        model_type: modelType,
        model_name: modelName.trim(),
        dataset_ids: selectedDatasets,
      });
      setJobId(res.data.job_id);
    } catch (err) {
      setError(
        err.response?.data?.errors?.join(', ') ||
        err.response?.data?.error ||
        'Failed to start training.'
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="page">
      <h1 className="page-title">Train a Model</h1>

      <div style={{ maxWidth: 480 }}>
        <div className="form-group">
          <label className="form-label">Model Type</label>
          <select className="form-select" value={modelType} onChange={(e) => setModelType(e.target.value)}>
            {modelTypes.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>

        <div className="form-group">
          <label className="form-label">Model Name</label>
          <input
            className="form-input"
            type="text"
            placeholder="e.g. rf_fd001_v1"
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
          />
        </div>

        <div className="form-group">
          <label className="form-label">Training Datasets</label>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            {DATASETS.map((d) => (
              <button
                key={d.id}
                type="button"
                className={`engine-chip ${selectedDatasets.includes(d.id) ? 'selected' : ''}`}
                style={{ fontSize: '0.85rem', padding: '0.35rem 0.75rem' }}
                onClick={() => toggleDataset(d.id)}
              >
                {d.name}
              </button>
            ))}
          </div>
        </div>

        {error && <p className="error-msg">{error}</p>}

        <button
          className="btn btn-primary"
          onClick={submit}
          disabled={submitting}
          style={{ marginTop: '0.5rem' }}
        >
          {submitting ? 'Starting...' : 'Start Training'}
        </button>
      </div>

      {jobId && (
        <JobStatus
          jobId={jobId}
          onComplete={(job) => setJobDone(job)}
        />
      )}

      {jobDone?.status === 'COMPLETED' && (
        <p className="success-msg" style={{ marginTop: '1rem' }}>
          Training complete. Model ID: {jobDone.result?.model_id}. Activate it from the Models page.
        </p>
      )}
    </div>
  );
}
