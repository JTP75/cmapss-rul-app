import { useState } from 'react';
import './SensorDataTable.css';

const PAGE_SIZE = 20;

export default function SensorDataTable({ data }) {
  const [page, setPage] = useState(0);

  if (!data || data.length === 0) {
    return <p style={{ color: '#a0a8b8', fontSize: '0.9rem' }}>No data.</p>;
  }

  const columns = Object.keys(data[0]).filter(
    (k) => !['id', 'dataset_id', 'split'].includes(k)
  );
  const start = page * PAGE_SIZE;
  const rows = data.slice(start, start + PAGE_SIZE);
  const totalPages = Math.ceil(data.length / PAGE_SIZE);

  return (
    <div className="sensor-table-wrapper">
      <div className="sensor-table-scroll">
        <table className="sensor-table">
          <thead>
            <tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {columns.map((c) => (
                  <td key={c}>
                    {typeof row[c] === 'number' ? row[c].toFixed(3) : row[c]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {totalPages > 1 && (
        <div className="sensor-table-pagination">
          <button onClick={() => setPage((p) => Math.max(0, p - 1))} disabled={page === 0}>Prev</button>
          <span>{page + 1} / {totalPages}</span>
          <button onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))} disabled={page === totalPages - 1}>Next</button>
        </div>
      )}
    </div>
  );
}
