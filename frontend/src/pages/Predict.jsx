import { useState, useEffect } from 'react';
import api from '../api/client';
import DatasetSelector from '../components/DatasetSelector';
import ModelSelector from '../components/ModelSelector';
import HealthChart from '../components/HealthChart';
import RulGauge from '../components/RulGauge';
import RulScatter from '../components/RulScatter';
import SensorDataTable from '../components/SensorDataTable';
import CycleRangeSlider from '../components/CycleRangeSlider';
import './Page.css';

export default function Predict() {
  const [tab, setTab] = useState('simulate');

  const [rulClip, setRulClip] = useState(null);
  const [phmA1, setPhmA1] = useState(null);
  const [phmA2, setPhmA2] = useState(null);
  const [scatterTrailDepth, setScatterTrailDepth] = useState(30);
  useEffect(() => {
    api.get('/config').then((r) => {
      setRulClip(r.data.rulClip);
      setPhmA1(r.data.phmA1);
      setPhmA2(r.data.phmA2);
      if (r.data.scatterTrailDepth) setScatterTrailDepth(r.data.scatterTrailDepth);
    });
  }, []);

  const [predictionsOpen, setPredictionsOpen] = useState(true);
  const ALL_METRICS = ['rmse', 'phm_score', 'mape', 'smape'];
  const METRIC_LABELS = { rmse: 'RMSE', phm_score: 'PHM Score', mape: 'MAPE', smape: 'sMAPE' };
  const [selectedMetrics, setSelectedMetrics] = useState(new Set(['rmse', 'phm_score']));

  // Simulate state
  const [simDatasetId, setSimDatasetId] = useState(null);
  const [simUnits, setSimUnits] = useState([]);
  const [simModelId, setSimModelId] = useState(null);
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState('');

  // Custom input state
  const [rawInput, setRawInput] = useState('');
  const [customModelId, setCustomModelId] = useState(null);
  const [customResult, setCustomResult] = useState(null);
  const [customError, setCustomError] = useState('');

  // Window tab state
  const [winDatasetId, setWinDatasetId] = useState(null);
  const [winSplit, setWinSplit] = useState('train');
  const [winUnits, setWinUnits] = useState([]);
  const [winModelId, setWinModelId] = useState(null);
  const [winLoading, setWinLoading] = useState(false);
  const [winLoaded, setWinLoaded] = useState(false);
  const [winEngineMaxCycles, setWinEngineMaxCycles] = useState({});
  const [winSensorCache, setWinSensorCache] = useState({});
  const [winCycleStart, setWinCycleStart] = useState(1);
  const [winCycleEnd, setWinCycleEnd] = useState(1);
  const [winSliderMax, setWinSliderMax] = useState(1);
  const [winFocusedUnit, setWinFocusedUnit] = useState(null);
  const [winCurrentResult, setWinCurrentResult] = useState(null);
  const [winScatterTrail, setWinScatterTrail] = useState([]);
  const [winError, setWinError] = useState('');
  const [winHoveredUnit, setWinHoveredUnit] = useState(null);

  // Sensor chart state for simulate
  const [chartData, setChartData] = useState(null);
  const [chartUnit, setChartUnit] = useState(null);
  const [selectedSensors, setSelectedSensors] = useState(
    new Set(['sensor_02', 'sensor_04', 'sensor_07', 'sensor_11', 'sensor_12'])
  );

  const loadChartData = async (datasetId, unit, resetSensors = false) => {
    const sRes = await api.get(`/datasets/${datasetId}/engines/${unit}/sensors?split=test`);
    const data = sRes.data.sensor_data || [];
    setChartData(data);
    setChartUnit(unit);
    if (resetSensors && data.length > 0) {
      const available = Object.keys(data[0]).filter((k) => k.startsWith('sensor_'));
      const defaults = ['sensor_02', 'sensor_04', 'sensor_07', 'sensor_11', 'sensor_12'];
      setSelectedSensors(new Set(defaults.filter((s) => available.includes(s))));
    }
  };

  const runSimulation = async () => {
    if (!simDatasetId) { setSimError('Select a dataset.'); return; }
    setSimLoading(true); setSimError(''); setSimResult(null); setChartData(null); setChartUnit(null); setPredictionsOpen(false);
    try {
      const body = { dataset_id: simDatasetId };
      if (simUnits.length > 0) body.unit_numbers = simUnits;
      if (simModelId) body.model_id = simModelId;
      const res = await api.post('/predict/simulate', body);
      setSimResult(res.data);

      const firstUnit = res.data.predictions[0]?.unit_number;
      if (firstUnit) await loadChartData(simDatasetId, firstUnit, true);
    } catch (err) {
      setSimError(err.response?.data?.error || 'Simulation failed.');
    } finally {
      setSimLoading(false);
    }
  };

  const runCustom = async () => {
    setCustomError(''); setCustomResult(null);
    let parsed;
    try { parsed = JSON.parse(rawInput); } catch {
      setCustomError('Invalid JSON. Provide a JSON object with a "sensor_data" array.');
      return;
    }
    try {
      const body = { sensor_data: Array.isArray(parsed) ? parsed : parsed.sensor_data };
      if (customModelId) body.model_id = customModelId;
      const res = await api.post('/predict', body);
      setCustomResult(res.data);
    } catch (err) {
      setCustomError(err.response?.data?.error || err.response?.data?.errors?.join(', ') || 'Prediction failed.');
    }
  };

  const loadWindow = async () => {
    if (!winDatasetId) { setWinError('Select a dataset.'); return; }
    setWinLoading(true);
    setWinError('');
    setWinLoaded(false);
    setWinCurrentResult(null);
    setWinScatterTrail([]);
    try {
      // fetch engines for the chosen split to get max cycles
      const engRes = await api.get(`/datasets/${winDatasetId}/engines?split=${winSplit}`);
      const allEngines = engRes.data.engines || [];

      // if user selected specific engines, filter; else use all
      const targetEngines = winUnits.length > 0
        ? allEngines.filter((e) => winUnits.includes(e.unit_number))
        : allEngines;

      if (targetEngines.length === 0) {
        setWinError('No engines found for this dataset/split.');
        setWinLoading(false);
        return;
      }

      // build max-cycle map from engine metadata
      const maxCyclesMap = {};
      targetEngines.forEach((e) => { maxCyclesMap[e.unit_number] = e.cycle_count; });
      setWinEngineMaxCycles(maxCyclesMap);

      const globalMax = Math.max(...Object.values(maxCyclesMap));
      setWinSliderMax(globalMax);
      setWinCycleStart(1);
      setWinCycleEnd(globalMax);

      // pre-fetch sensor data for each engine (for health chart)
      const cache = {};
      await Promise.all(
        targetEngines.map(async (e) => {
          const sRes = await api.get(
            `/datasets/${winDatasetId}/engines/${e.unit_number}/sensors?split=${winSplit}`
          );
          cache[e.unit_number] = sRes.data.sensor_data || [];
        })
      );
      setWinSensorCache(cache);
      setWinFocusedUnit(targetEngines[0].unit_number);
      setWinLoaded(true);
    } catch (err) {
      setWinError(err.response?.data?.error || 'Failed to load engine data.');
    } finally {
      setWinLoading(false);
    }
  };

  // debounced recalculate whenever cycle range changes (after data is loaded)
  useEffect(() => {
    if (!winLoaded || !winDatasetId) return;
    const t = setTimeout(async () => {
      try {
        const body = {
          dataset_id: winDatasetId,
          split: winSplit,
          cycle_start: winCycleStart,
          cycle_end: winCycleEnd,
        };
        if (winUnits.length > 0) body.unit_numbers = winUnits;
        if (winModelId) body.model_id = winModelId;
        const res = await api.post('/predict/window', body);
        setWinCurrentResult(res.data);
        setWinScatterTrail((prev) => {
          const entry = {
            cycle_end: winCycleEnd,
            predictions: res.data.predictions.filter((p) => p.true_rul != null),
          };
          const next = [...prev, entry];
          return next.slice(-scatterTrailDepth);
        });
        setWinError('');
      } catch (err) {
        setWinError(
          err.response?.data?.error ||
          (err.response?.data?.errors || []).join(', ') ||
          'Window prediction failed.'
        );
      }
    }, 300);
    return () => clearTimeout(t);
  }, [winCycleStart, winCycleEnd, winLoaded, winDatasetId, winSplit, winUnits, winModelId, scatterTrailDepth]);

  // flatten scatter trail into a single predictions array for RulScatter
  const winScatterPoints = winScatterTrail.flatMap((entry) => entry.predictions);

  // reset window state when dataset/split selection changes
  const handleWinDatasetChange = (id) => {
    setWinDatasetId(id);
    setWinLoaded(false);
    setWinCurrentResult(null);
    setWinScatterTrail([]);
  };

  const handleWinEngineChange = (units) => {
    setWinUnits(units);
    setWinLoaded(false);
    setWinCurrentResult(null);
    setWinScatterTrail([]);
  };

  const handleWinSplitToggle = (split) => {
    setWinSplit(split);
    setWinLoaded(false);
    setWinCurrentResult(null);
    setWinScatterTrail([]);
  };

  return (
    <div className="page">
      <h1 className="page-title">Predict RUL</h1>

      <div className="tabs">
        <button className={`tab ${tab === 'simulate' ? 'active' : ''}`} onClick={() => setTab('simulate')}>Simulate</button>
        <button className={`tab ${tab === 'window' ? 'active' : ''}`} onClick={() => setTab('window')}>Window</button>
        <button className={`tab ${tab === 'custom' ? 'active' : ''}`} onClick={() => setTab('custom')}>Custom Input</button>
      </div>

      {tab === 'simulate' && (
        <div>
          <div style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap', marginBottom: '1.5rem' }}>
            <DatasetSelector
              onDatasetChange={setSimDatasetId}
              onEngineChange={setSimUnits}
              split="test"
            />
            <ModelSelector value={simModelId} onChange={setSimModelId} label="Model (optional)" />
          </div>

          <button className="btn btn-primary" onClick={runSimulation} disabled={simLoading || !simDatasetId}>
            {simLoading ? 'Running...' : 'Run Simulation'}
          </button>

          {simError && <p className="error-msg">{simError}</p>}

          {simResult && (
            <>
              {simResult.metrics && Object.keys(simResult.metrics).length > 0 && (
                <div style={{ marginTop: '1.5rem' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.75rem' }}>
                    {ALL_METRICS.filter((m) => m in simResult.metrics).map((m) => {
                      const active = selectedMetrics.has(m);
                      return (
                        <button
                          key={m}
                          onClick={() => setSelectedMetrics((prev) => {
                            const next = new Set(prev);
                            next.has(m) ? next.delete(m) : next.add(m);
                            return next;
                          })}
                          style={{
                            padding: '2px 10px',
                            fontSize: '0.75rem',
                            borderRadius: 12,
                            border: '1px solid',
                            cursor: 'pointer',
                            background: active ? '#0f3460' : 'transparent',
                            borderColor: active ? '#e94560' : '#3a4a6b',
                            color: active ? '#e0e6f0' : '#a0a8b8',
                          }}
                        >
                          {METRIC_LABELS[m]}
                        </button>
                      );
                    })}
                  </div>
                  <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                    {ALL_METRICS.filter((m) => selectedMetrics.has(m) && m in simResult.metrics).map((m) => (
                      <div key={m} className="stat-card" style={{ minWidth: 100 }}>
                        <div className="stat-value" style={{ fontSize: '1.4rem' }}>{simResult.metrics[m]}</div>
                        <div className="stat-label">{METRIC_LABELS[m]}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <h2
                className="section-title"
                style={{ marginTop: '1.5rem', cursor: 'pointer', userSelect: 'none' }}
                onClick={() => setPredictionsOpen((v) => !v)}
              >
                {predictionsOpen ? '▾' : '▸'} RUL Predictions
              </h2>
              {predictionsOpen && (
                <div className="results-grid">
                  {simResult.predictions.map((p) => (
                    <div key={p.unit_number} className="result-card">
                      <div className="result-unit">Engine #{p.unit_number} RUL</div>
                      <div className="result-rul">{Math.round(p.predicted_rul)}</div>
                      {p.true_rul != null && <div className="result-true">True: {p.true_rul}</div>}
                    </div>
                  ))}
                </div>
              )}

              {simResult.predictions.some((p) => p.true_rul != null) && (
                <>
                  <h2 className="section-title" style={{ marginTop: '1.5rem' }}>Predicted vs True RUL</h2>
                  <RulScatter predictions={simResult.predictions} rulClip={rulClip} phmA1={phmA1} phmA2={phmA2} selectedMetrics={selectedMetrics} />
                </>
              )}

              {chartData && chartData.length > 0 && (() => {
                const availableSensors = Object.keys(chartData[0]).filter((k) => k.startsWith('sensor_'));
                const toggleSensor = (s) => setSelectedSensors((prev) => {
                  const next = new Set(prev);
                  next.has(s) ? next.delete(s) : next.add(s);
                  return next;
                });
                const chipStyle = (active) => ({
                  padding: '2px 10px',
                  fontSize: '0.75rem',
                  borderRadius: 12,
                  border: '1px solid',
                  cursor: 'pointer',
                  background: active ? '#0f3460' : 'transparent',
                  borderColor: active ? '#e94560' : '#3a4a6b',
                  color: active ? '#e0e6f0' : '#a0a8b8',
                });
                return (
                  <>
                    <h2 className="section-title">Sensor Degradation</h2>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.75rem' }}>
                      {simResult.predictions.map((p) => (
                        <button
                          key={p.unit_number}
                          onClick={() => chartUnit !== p.unit_number && loadChartData(simDatasetId, p.unit_number)}
                          style={chipStyle(chartUnit === p.unit_number)}
                        >
                          #{p.unit_number}
                        </button>
                      ))}
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.75rem' }}>
                      {availableSensors.map((s) => (
                        <button
                          key={s}
                          onClick={() => toggleSensor(s)}
                          style={chipStyle(selectedSensors.has(s))}
                        >
                          {s.replace('sensor_', 's')}
                        </button>
                      ))}
                    </div>
                    <HealthChart sensorData={chartData} sensors={[...selectedSensors]} />
                  </>
                );
              })()}
            </>
          )}
        </div>
      )}

      {tab === 'window' && (
        <div>
          {/* split toggle */}
          <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem' }}>
            {['train', 'test'].map((s) => (
              <button
                key={s}
                onClick={() => handleWinSplitToggle(s)}
                style={{
                  padding: '4px 14px',
                  fontSize: '0.8rem',
                  borderRadius: 12,
                  border: '1px solid',
                  cursor: 'pointer',
                  background: winSplit === s ? '#0f3460' : 'transparent',
                  borderColor: winSplit === s ? '#e94560' : '#3a4a6b',
                  color: winSplit === s ? '#e0e6f0' : '#a0a8b8',
                  textTransform: 'capitalize',
                }}
              >
                {s}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap', marginBottom: '1.5rem' }}>
            <DatasetSelector
              key={winSplit}
              onDatasetChange={handleWinDatasetChange}
              onEngineChange={handleWinEngineChange}
              split={winSplit}
            />
            <ModelSelector value={winModelId} onChange={setWinModelId} label="Model (optional)" />
          </div>

          <button
            className="btn btn-primary"
            onClick={loadWindow}
            disabled={winLoading || !winDatasetId}
          >
            {winLoading ? 'Loading...' : 'Load'}
          </button>

          {winError && <p className="error-msg">{winError}</p>}

          {winLoaded && (
            <>
              <div style={{ marginTop: '1.5rem' }}>
                <CycleRangeSlider
                  min={1}
                  max={winSliderMax}
                  start={winCycleStart}
                  end={winCycleEnd}
                  onChange={({ start, end }) => { setWinCycleStart(start); setWinCycleEnd(end); }}
                />
              </div>

              {winCurrentResult && winCurrentResult.metrics && Object.keys(winCurrentResult.metrics).length > 0 && (
                <div style={{ marginTop: '1.5rem' }}>
                  <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
                    {ALL_METRICS.filter((m) => m in winCurrentResult.metrics).map((m) => {
                      const active = selectedMetrics.has(m);
                      return (
                        <button
                          key={m}
                          onClick={() => setSelectedMetrics((prev) => {
                            const next = new Set(prev);
                            next.has(m) ? next.delete(m) : next.add(m);
                            return next;
                          })}
                          style={{
                            padding: '2px 10px',
                            fontSize: '0.75rem',
                            borderRadius: 12,
                            border: '1px solid',
                            cursor: 'pointer',
                            background: active ? '#0f3460' : 'transparent',
                            borderColor: active ? '#e94560' : '#3a4a6b',
                            color: active ? '#e0e6f0' : '#a0a8b8',
                          }}
                        >
                          {METRIC_LABELS[m]}
                        </button>
                      );
                    })}
                  </div>
                  <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                    {ALL_METRICS.filter((m) => selectedMetrics.has(m) && m in winCurrentResult.metrics).map((m) => (
                      <div key={m} className="stat-card" style={{ minWidth: 100 }}>
                        <div className="stat-value" style={{ fontSize: '1.4rem' }}>{winCurrentResult.metrics[m]}</div>
                        <div className="stat-label">{METRIC_LABELS[m]}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {winScatterPoints.length > 0 && (
                <>
                  <h2 className="section-title" style={{ marginTop: '1.5rem' }}>
                    Predicted vs True RUL
                    <span style={{ fontSize: '0.75rem', color: '#6b7a99', fontWeight: 'normal', marginLeft: '0.75rem' }}>
                      ({winScatterTrail.length} position{winScatterTrail.length !== 1 ? 's' : ''} in trail)
                    </span>
                  </h2>
                  <RulScatter
                    predictions={winScatterPoints}
                    rulClip={rulClip}
                    phmA1={phmA1}
                    phmA2={phmA2}
                    selectedMetrics={selectedMetrics}
                  />
                </>
              )}

              {winFocusedUnit != null && winSensorCache[winFocusedUnit] && (() => {
                const focusedData = winSensorCache[winFocusedUnit];
                const availableSensors = focusedData.length > 0
                  ? Object.keys(focusedData[0]).filter((k) => k.startsWith('sensor_'))
                  : [];
                const toggleSensor = (s) => setSelectedSensors((prev) => {
                  const next = new Set(prev);
                  next.has(s) ? next.delete(s) : next.add(s);
                  return next;
                });
                const chipStyle = (active) => ({
                  padding: '2px 10px',
                  fontSize: '0.75rem',
                  borderRadius: 12,
                  border: '1px solid',
                  cursor: 'pointer',
                  background: active ? '#0f3460' : 'transparent',
                  borderColor: active ? '#e94560' : '#3a4a6b',
                  color: active ? '#e0e6f0' : '#a0a8b8',
                });
                return (
                  <>
                    <h2 className="section-title" style={{ marginTop: '1.5rem' }}>Sensor Degradation</h2>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.75rem' }}>
                      {Object.keys(winSensorCache).map((unit) => (
                        <div
                          key={unit}
                          style={{ position: 'relative' }}
                          onMouseEnter={() => setWinHoveredUnit(unit)}
                          onMouseLeave={() => setWinHoveredUnit(null)}
                        >
                          <button
                            onClick={() => setWinFocusedUnit(Number(unit))}
                            style={chipStyle(winFocusedUnit === Number(unit))}
                          >
                            #{unit}
                          </button>
                          {winHoveredUnit === unit && (
                            <div style={{
                              position: 'absolute',
                              bottom: 'calc(100% + 6px)',
                              left: '50%',
                              transform: 'translateX(-50%)',
                              background: '#1a1a2e',
                              border: '1px solid #0f3460',
                              borderRadius: 6,
                              padding: '4px 8px',
                              fontSize: '0.72rem',
                              color: '#a0a8b8',
                              whiteSpace: 'nowrap',
                              pointerEvents: 'none',
                              zIndex: 10,
                            }}>
                              {winEngineMaxCycles[Number(unit)] ?? '?'} cycles
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.75rem' }}>
                      {availableSensors.map((s) => (
                        <button
                          key={s}
                          onClick={() => toggleSensor(s)}
                          style={chipStyle(selectedSensors.has(s))}
                        >
                          {s.replace('sensor_', 's')}
                        </button>
                      ))}
                    </div>
                    <HealthChart
                      sensorData={focusedData}
                      sensors={[...selectedSensors]}
                      highlightStart={winCycleStart}
                      highlightEnd={winCycleEnd}
                    />
                  </>
                );
              })()}
            </>
          )}
        </div>
      )}

      {tab === 'custom' && (
        <div>
          <div style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
            <ModelSelector value={customModelId} onChange={setCustomModelId} label="Model (optional)" />
          </div>

          <div className="form-group">
            <label className="form-label">Sensor Data (JSON)</label>
            <textarea
              className="form-textarea"
              style={{ maxWidth: '100%', minHeight: 180 }}
              value={rawInput}
              onChange={(e) => setRawInput(e.target.value)}
              placeholder={'[{"unit_number":1,"n_cycles":149,"op_setting_01":0.0,"sensor_01":518.67,...},{"unit_number":1,"n_cycles":150,...}]\n// windowed models need window_size consecutive cycles per engine; flat models need 1 row per engine'}
            />
          </div>

          <button className="btn btn-primary" onClick={runCustom} disabled={!rawInput.trim()}>
            Predict
          </button>

          {customError && <p className="error-msg">{customError}</p>}

          {customResult && (
            <>
              <h2 className="section-title" style={{ marginTop: '1.5rem' }}>Results</h2>
              <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap', alignItems: 'flex-start' }}>
                {customResult.predictions.map((p) => (
                  <div key={p.unit_number}>
                    <p style={{ color: '#a0a8b8', fontSize: '0.8rem', marginBottom: '0.5rem' }}>
                      Engine #{p.unit_number}
                    </p>
                    <RulGauge rul={p.predicted_rul} />
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
