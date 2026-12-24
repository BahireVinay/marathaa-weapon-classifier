import React, { useEffect, useRef, useState } from 'react';
import type { PredictionLog, PredictionResult } from './types';

type AnalysisTab = 'distribution' | 'telemetry' | 'logs';

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [activeTab, setActiveTab] = useState<AnalysisTab>('distribution');
  const [logs, setLogs] = useState<PredictionLog[]>([]);

  useEffect(() => {
    void fetchLogs();
  }, []);

  async function fetchLogs() {
    try {
      const response = await fetch('/api/logs');
      if (!response.ok) return;
      const data = (await response.json()) as { logs: PredictionLog[] };
      setLogs(data.logs);
    } catch {
      // Keep current logs view unchanged if background fetch fails
    }
  }

  function handleSelectedFile(file: File | undefined) {
    if (!file) return;
    if (!['image/png', 'image/jpeg', 'image/jpg', 'image/webp'].includes(file.type)) {
      setErrorMessage('Please upload a PNG or JPG image.');
      return;
    }

    setErrorMessage(null);
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      if (!dataUrl) {
        setErrorMessage('Could not read the selected image file.');
        return;
      }
      setPreviewUrl(dataUrl);
      void runPrediction(file.name, dataUrl);
    };
    reader.onerror = () => {
      setErrorMessage('Could not read the selected image file.');
    };
    reader.readAsDataURL(file);
  }

  async function runPrediction(filename: string, imageDataUrl: string) {
    setIsAnalyzing(true);
    setErrorMessage(null);
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename, imageDataUrl }),
      });
      const data = (await response.json()) as PredictionResult & { error?: string };
      if (!response.ok) {
        setErrorMessage(data.error || 'Classification request failed.');
        setResult(null);
        return;
      }
      setResult(data);
      setActiveTab('distribution');
      await fetchLogs();
    } catch {
      setErrorMessage('Unable to reach the classification server.');
      setResult(null);
    } finally {
      setIsAnalyzing(false);
    }
  }

  function onDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    handleSelectedFile(event.dataTransfer.files?.[0]);
  }

  function onDragOver(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (!isDragging) setIsDragging(true);
  }

  function onDragLeave(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
  }

  function onFileInputChange(event: React.ChangeEvent<HTMLInputElement>) {
    handleSelectedFile(event.target.files?.[0]);
    event.target.value = '';
  }

  const maxScore = result
    ? Math.max(100, ...result.top5.map((item) => Math.ceil(item.percentage / 10) * 10))
    : 100;

  return (
    <main className="app-shell">
      <header className="title-banner">
        <h1>⚔️ Maratha Warfield Weapon Classifier</h1>
        <p>Digital Heritage Preservation &amp; Artifact Intelligence System</p>
      </header>

      <div className="runtime-notice" role="note">
        Note: Running in Node.js compatibility mode with a deterministic stub classifier and
        in-memory telemetry logs (PyTorch/Ultralytics weights in <code>models/best.pt</code> are
        preserved in the repository but cannot execute directly without Python/PyTorch).
      </div>

      <section className="dashboard-grid">
        <div>
          <h2 className="section-heading">📸 Artifact Scanner</h2>
          <label className="uploader-label" htmlFor="artifact-file-input">
            Upload an artifact image for identification
          </label>

          <div
            className={`upload-dropzone${isDragging ? ' dragging' : ''}`}
            onDrop={onDrop}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <div className="upload-dropzone-text">
              <strong>Drag and drop file here</strong>
              <span>Limit 10MB per file • PNG, JPG, JPEG</span>
            </div>
            <button
              type="button"
              className="browse-btn"
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
            >
              Browse files
            </button>
            <input
              id="artifact-file-input"
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
              className="sr-only-input"
              onChange={onFileInputChange}
            />
          </div>

          {errorMessage && (
            <div className="alert-error" role="alert">
              {errorMessage}
            </div>
          )}

          {previewUrl && (
            <div className="preview-block">
              <div className="preview-frame">
                <img src={previewUrl} alt="Uploaded Artifact" />
              </div>
              <p className="preview-caption">Uploaded Artifact</p>
            </div>
          )}

          {isAnalyzing && (
            <div className="spinner-row" role="status" aria-live="polite">
              <span className="spinner-ring" aria-hidden="true" />
              <span>Extracting structural blade and hilt contours...</span>
            </div>
          )}
        </div>

        <div>
          {result ? (
            <>
              <h2 className="section-heading">🎯 Analysis Results</h2>

              {result.isNonWeapon ? (
                <>
                  <div className="alert-error" role="alert">
                    🚨 Alert: Non-weapon detected. Please frame a recognized Maratha warfield
                    artifact.
                  </div>
                  <div className="metric-block" style={{ marginTop: 16 }}>
                    <div className="metric-label">Identification Status</div>
                    <div className="metric-value">NON WEAPON</div>
                  </div>
                </>
              ) : (
                <>
                  <div className="metric-block">
                    <div className="metric-label">Weapon Class Identified</div>
                    <div className="metric-value">{result.displayName}</div>
                    <div className="metric-delta">
                      ↑ {(result.confidence * 100).toFixed(1)}% Confidence Match
                    </div>
                  </div>

                  <div className="weapon-card">
                    <h3>Historical Significance</h3>
                    <p>{result.description ?? 'Description unavailable.'}</p>
                  </div>
                </>
              )}

              <div className="tabs-container">
                <div className="tabs-bar" role="tablist" aria-label="Analysis Views">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'distribution'}
                    className={`tab-btn${activeTab === 'distribution' ? ' active' : ''}`}
                    onClick={() => setActiveTab('distribution')}
                  >
                    📊 Confidence Distribution
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'telemetry'}
                    className={`tab-btn${activeTab === 'telemetry' ? ' active' : ''}`}
                    onClick={() => setActiveTab('telemetry')}
                  >
                    ⚙️ Hardware Telemetry
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'logs'}
                    className={`tab-btn${activeTab === 'logs' ? ' active' : ''}`}
                    onClick={() => setActiveTab('logs')}
                  >
                    🗄️ Admin Logs
                  </button>
                </div>

                {activeTab === 'distribution' && (
                  <div className="tab-panel" role="tabpanel">
                    <div className="bar-chart" aria-label="Top 5 weapon confidence scores">
                      {result.top5.map((candidate) => {
                        const widthPct = Math.max(0, Math.min(100, (candidate.percentage / maxScore) * 100));
                        const labelInside = widthPct >= 16;
                        return (
                          <div className="bar-row" key={candidate.classKey}>
                            <div className="bar-label" title={candidate.name}>
                              {candidate.name}
                            </div>
                            <div className="bar-track">
                              <div className="bar-fill" style={{ width: `${widthPct}%` }}>
                                {labelInside && (
                                  <span className="bar-value-inside">
                                    {candidate.percentage.toFixed(1)}
                                  </span>
                                )}
                              </div>
                              {!labelInside && (
                                <span className="bar-value-outside">
                                  {candidate.percentage.toFixed(1)}
                                </span>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    <div className="chart-axis-row" aria-hidden="true">
                      <div />
                      <div className="chart-axis-ticks">
                        <span>0</span>
                        <span>25</span>
                        <span>50</span>
                        <span>75</span>
                        <span>{maxScore}</span>
                      </div>
                    </div>
                    <div className="chart-axis-title">Score (%)</div>
                  </div>
                )}

                {activeTab === 'telemetry' && (
                  <div className="tab-panel" role="tabpanel">
                    <ul className="telemetry-list">
                      <li>
                        <strong>Pre-processing Time:</strong>{' '}
                        <code>{result.speed.preprocess.toFixed(1)} ms</code>
                      </li>
                      <li>
                        <strong>Inference Speed:</strong>{' '}
                        <code>{result.speed.inference.toFixed(1)} ms</code>
                      </li>
                      <li>
                        <strong>Post-processing Time:</strong>{' '}
                        <code>{result.speed.postprocess.toFixed(1)} ms</code>
                      </li>
                    </ul>
                    <p className="telemetry-engine-note">{result.engineNote}</p>
                  </div>
                )}

                {activeTab === 'logs' && (
                  <div className="tab-panel" role="tabpanel">
                    <h3 className="logs-heading">Production Telemetry Database</h3>
                    <div className="table-scroll">
                      {logs.length === 0 ? (
                        <div className="logs-empty">No predictions logged yet in this session.</div>
                      ) : (
                        <table className="logs-table">
                          <thead>
                            <tr>
                              <th>id</th>
                              <th>timestamp</th>
                              <th>filename</th>
                              <th>predicted_class</th>
                              <th>confidence</th>
                              <th>inference_time_ms</th>
                            </tr>
                          </thead>
                          <tbody>
                            {logs.map((row) => (
                              <tr key={row.id}>
                                <td>{row.id}</td>
                                <td>{row.timestamp}</td>
                                <td>{row.filename}</td>
                                <td>{row.predicted_class}</td>
                                <td>{row.confidence.toFixed(4)}</td>
                                <td>{row.inference_time_ms.toFixed(1)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="empty-analysis-hint" aria-hidden="true" />
          )}
        </div>
      </section>
    </main>
  );
}
export default App;
