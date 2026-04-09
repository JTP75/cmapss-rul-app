import { useState, useEffect, useRef } from 'react';
import api from '../api/client';
import './JobStatus.css';

export default function JobStatus({ jobId, onComplete }) {
  const [job, setJob] = useState(null);
  const [error, setError] = useState(null);
  const intervalRef = useRef(null);

  useEffect(() => {
    if (!jobId) return;

    const poll = async () => {
      try {
        const res = await api.get(`/jobs/${jobId}`);
        setJob(res.data);
        if (res.data.status === 'COMPLETED' || res.data.status === 'FAILED') {
          clearInterval(intervalRef.current);
          if (onComplete) onComplete(res.data);
        }
      } catch (err) {
        setError('Failed to fetch job status.');
        clearInterval(intervalRef.current);
      }
    };

    poll();
    intervalRef.current = setInterval(poll, 2000);
    return () => clearInterval(intervalRef.current);
  }, [jobId]);

  if (!jobId) return null;
  if (error) return <p className="job-error">{error}</p>;
  if (!job) return <p className="job-polling">Loading job status...</p>;

  const statusClass = {
    PENDING: 'job-pending',
    RUNNING: 'job-running',
    COMPLETED: 'job-completed',
    FAILED: 'job-failed',
  }[job.status] || '';

  return (
    <div className={`job-status ${statusClass}`}>
      <div className="job-status-header">
        <span className="job-status-badge">{job.status}</span>
        <span className="job-id">Job #{job.id}</span>
      </div>
      {(job.status === 'PENDING' || job.status === 'RUNNING') && (
        <div className="job-spinner-row">
          <span className="spinner" /> Training in progress...
        </div>
      )}
      {job.status === 'COMPLETED' && job.result && (
        <div className="job-result">
          <p>Model ID: <strong>{job.result.model_id}</strong></p>
          {job.result.metrics && (
            <div className="job-metrics">
              {Object.entries(job.result.metrics).map(([k, v]) => (
                <span key={k} className="metric-chip">
                  {k.toUpperCase()}: {typeof v === 'number' ? v.toFixed(3) : v}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
      {job.status === 'FAILED' && (
        <p className="job-error-msg">{job.error_message || 'Training failed.'}</p>
      )}
    </div>
  );
}
