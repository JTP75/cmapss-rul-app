import { useState, useEffect } from 'react';
import api from '../api/client';
import JobStatus from '../components/JobStatus';
import TrainingChart from '../components/TrainingChart';
import './Page.css';

const DATASETS = [
  { id: 1, name: 'FD001' },
  { id: 2, name: 'FD002' },
  { id: 3, name: 'FD003' },
  { id: 4, name: 'FD004' },
];

function buildDefaults(schema) {
  const defaults = {};
  for (const p of schema) {
    if (p.default !== null && p.default !== undefined) {
      defaults[p.key] = p.default;
    }
  }
  return defaults;
}

function HyperparamField({ param, value, onChange }) {
  const handleChange = (raw) => {
    if (param.type === 'int') {
      const v = parseInt(raw, 10);
      onChange(param.key, isNaN(v) ? '' : v);
    } else if (param.type === 'float') {
      onChange(param.key, raw === '' ? '' : raw);
    } else {
      onChange(param.key, raw);
    }
  };

  if (param.type === 'enum') {
    return (
      <div className="form-group">
        <label className="form-label">{param.label}</label>
        <select
          className="form-select"
          value={value ?? param.default}
          onChange={(e) => onChange(param.key, e.target.value)}
        >
          {param.options.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      </div>
    );
  }

  const step = param.type === 'float' ? 'any' : 1;

  return (
    <div className="form-group">
      <label className="form-label">
        {param.label}
        <span style={{ color: '#4a5568', fontWeight: 400, marginLeft: '0.4rem' }}>
          ({param.min} – {param.max})
        </span>
      </label>
      <input
        className="form-input"
        type="number"
        step={step}
        min={param.min}
        max={param.max}
        value={value ?? param.default ?? ''}
        onChange={(e) => handleChange(e.target.value)}
      />
    </div>
  );
}

export default function Train() {
  const [modelTypes, setModelTypes] = useState([]);
  const [schemas, setSchemas] = useState({});
  const [modelType, setModelType] = useState('random_forest');
  const [hyperparams, setHyperparams] = useState({});
  const [modelName, setModelName] = useState('');
  const [selectedDatasets, setSelectedDatasets] = useState([1, 2, 3, 4]);
  const [nFolds, setNFolds] = useState(5);
  const [jobId, setJobId] = useState(null);
  const [jobActive, setJobActive] = useState(false);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [jobDone, setJobDone] = useState(null);

  useEffect(() => {
    api.get('/config').then((r) => {
      const types = r.data.modelTypes ?? [];
      const allSchemas = r.data.hyperparamSchemas ?? {};
      setModelTypes(types);
      setSchemas(allSchemas);
      const initial = types.includes('random_forest') ? 'random_forest' : (types[0] ?? '');
      setModelType(initial);
      setHyperparams(buildDefaults(allSchemas[initial] ?? []));
    });
  }, []);

  const handleModelTypeChange = (t) => {
    setModelType(t);
    setHyperparams(buildDefaults(schemas[t] ?? []));
  };

  const handleParamChange = (key, val) => {
    setHyperparams((prev) => ({ ...prev, [key]: val }));
  };

  const toggleDataset = (id) => {
    setSelectedDatasets((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]
    );
  };

  const coerceParams = (schema, values) => {
    const out = {};
    for (const p of schema) {
      const v = values[p.key];
      if (v === '' || v === null || v === undefined) continue;
      out[p.key] = p.type === 'float' ? parseFloat(v) : p.type === 'int' ? parseInt(v, 10) : v;
    }
    return out;
  };

  const submit = async () => {
    if (!modelName.trim()) { setError('Model name is required.'); return; }
    if (selectedDatasets.length === 0) { setError('Select at least one dataset.'); return; }
    setError(''); setSubmitting(true); setJobId(null); setJobDone(null);
    try {
      const schema = schemas[modelType] ?? [];
      const res = await api.post('/train', {
        model_type: modelType,
        model_name: modelName.trim(),
        dataset_ids: selectedDatasets,
        hyperparams: coerceParams(schema, hyperparams),
        n_folds: Math.max(2, parseInt(nFolds, 10) || 5),
      });
      setJobId(res.data.job_id);
      setJobActive(true);
      setJobDone(null);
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

  const currentSchema = schemas[modelType] ?? [];

  return (
    <div className="page">
      <h1 className="page-title">Train a Model</h1>

      <div style={{ maxWidth: 480 }}>
        <div className="form-group">
          <label className="form-label">Model Type</label>
          <select className="form-select" value={modelType} onChange={(e) => handleModelTypeChange(e.target.value)}>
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

        <div className="form-group">
          <label className="form-label">
            CV Folds
            <span style={{ color: '#4a5568', fontWeight: 400, marginLeft: '0.4rem' }}>(2 – 10)</span>
          </label>
          <input
            className="form-input"
            type="number"
            min={2}
            max={10}
            step={1}
            value={nFolds}
            onChange={(e) => setNFolds(Math.max(2, Math.min(10, parseInt(e.target.value, 10) || 5)))}
          />
        </div>

        {currentSchema.length > 0 && (
          <div style={{ borderTop: '1px solid #1e3a5f', paddingTop: '1rem', marginTop: '0.5rem' }}>
            <p className="form-label" style={{ marginBottom: '0.75rem' }}>Hyperparameters</p>
            {currentSchema.map((p) => (
              <HyperparamField
                key={p.key}
                param={p}
                value={hyperparams[p.key]}
                onChange={handleParamChange}
              />
            ))}
          </div>
        )}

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
        <div style={{ display: 'flex', gap: '2.5rem', alignItems: 'flex-start', marginTop: '1.5rem', flexWrap: 'wrap' }}>
          <div style={{ minWidth: 240 }}>
            <JobStatus
              jobId={jobId}
              onComplete={(job) => { setJobDone(job); setJobActive(false); }}
            />
            {jobDone?.status === 'COMPLETED' && (
              <p className="success-msg" style={{ marginTop: '1rem' }}>
                Training complete. Model ID: {jobDone.result?.model_id}. Activate it from the Models page.
              </p>
            )}
          </div>
          <div style={{ flex: 1, minWidth: 320 }}>
            <TrainingChart jobId={jobId} active={jobActive} nFolds={nFolds} />
          </div>
        </div>
      )}
    </div>
  );
}
