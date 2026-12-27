import { useEffect, useMemo, useRef, useState } from 'react';
import AnnotatedEssay from './components/AnnotatedEssay.jsx';
import ModuleTabs from './components/ModuleTabs.jsx';
import { FALLBACK_SAMPLES } from './samples.js';

function countWords(text) {
  const trimmed = (text || '').trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function normalizeSamples(payload) {
  const list = Array.isArray(payload)
    ? payload
    : Array.isArray(payload?.samples)
      ? payload.samples
      : null;

  if (!list || list.length === 0) return null;

  const valid = list
    .filter((s) => s && typeof s.prompt === 'string' && typeof s.essay === 'string')
    .map((s, idx) => ({
      id: s.id || `sample-${idx}`,
      label: s.label || s.title || `Load ${s.task_type === 'task1' ? 'Task 1' : 'Task 2'} Sample`,
      task_type: s.task_type === 'task1' ? 'task1' : 'task2',
      prompt: s.prompt,
      essay: s.essay,
    }));

  return valid.length > 0 ? valid : null;
}

const CRITERION_META = [
  { key: 'task_response', code: 'TR', label: 'Task Response', tab: 'task_response' },
  { key: 'coherence_cohesion', code: 'CC', label: 'Coherence & Cohesion', tab: 'coherence' },
  { key: 'lexical_resource', code: 'LR', label: 'Lexical Resource', tab: 'lexical' },
  { key: 'grammatical_range', code: 'GRA', label: 'Grammatical Range & Accuracy', tab: 'grammar' },
];

const TASK1_HINT_RE =
  /\b(bar chart|line graph|pie chart|table|diagram|process|map|chart below|graph below)\b/i;

function bandTone(score) {
  if (score >= 7.0) return { text: 'band-high', bar: '' };
  if (score >= 5.5) return { text: 'band-mid', bar: 'band-mid-bar' };
  return { text: 'band-low', bar: 'band-low-bar' };
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('ielts-theme') || 'dark';
    } catch {
      return 'dark';
    }
  });
  const [taskType, setTaskType] = useState('task2');
  const [scoringMode, setScoringMode] = useState('rule');
  const [prompt, setPrompt] = useState('');
  const [promptImageUrl, setPromptImageUrl] = useState('');
  const [uploadingImage, setUploadingImage] = useState(false);
  const fileInputRef = useRef(null);
  const [essay, setEssay] = useState('');
  const [samples, setSamples] = useState(FALLBACK_SAMPLES);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [analyzedEssay, setAnalyzedEssay] = useState('');
  const [history, setHistory] = useState([]);
  const [activeTab, setActiveTab] = useState('task_response');
  const [editorExpanded, setEditorExpanded] = useState(true);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('ielts-theme', theme);
    } catch {
      // Ignore storage failures.
    }
  }, [theme]);

  function refreshHistory() {
    fetch('/api/history?limit=10')
      .then((res) => (res.ok ? res.json() : null))
      .then((items) => {
        if (Array.isArray(items)) setHistory(items);
      })
      .catch(() => {});
  }

  useEffect(() => {
    let active = true;
    fetch('/api/samples')
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (!active || !json) return;
        const normalized = normalizeSamples(json);
        if (normalized) setSamples(normalized);
      })
      .catch(() => {});
    refreshHistory();
    return () => {
      active = false;
    };
  }, []);

  const wordCount = useMemo(() => countWords(essay), [essay]);
  const targetWords = taskType === 'task1' ? 150 : 250;
  const meetsTarget = wordCount >= targetWords;
  const looksLikeTask1 =
    taskType === 'task2' && (TASK1_HINT_RE.test(prompt) || Boolean(promptImageUrl));

  function handleSelectSample(sampleId) {
    const sample = samples.find((s) => s.id === sampleId);
    if (!sample) return;
    setTaskType(sample.task_type);
    setPrompt(sample.prompt);
    setPromptImageUrl('');
    setEssay(sample.essay);
    setError('');
    setEditorExpanded(true);
  }

  function handleSelectHistory(historyId) {
    const item = history.find((h) => String(h.id) === String(historyId));
    if (!item) return;
    setTaskType(item.task_type);
    setScoringMode(item.scoring_mode);
    setPrompt(item.prompt);
    setPromptImageUrl(item.prompt_image_url || '');
    setEssay(item.essay);
    setAnalyzedEssay(item.essay);
    setResult(item.result);
    setEditorExpanded(false);
    setError('');
  }

  function handleNewEssay() {
    setPrompt('');
    setPromptImageUrl('');
    setEssay('');
    setResult(null);
    setAnalyzedEssay('');
    setError('');
    setEditorExpanded(true);
  }

  async function uploadImageFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please choose an image file (PNG, JPG, WEBP, or GIF).');
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setError('Prompt image must be 5 MB or smaller.');
      return;
    }
    setUploadingImage(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/upload-prompt-image', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errJson = await res.json().catch(() => null);
        throw new Error(errJson?.detail || `Image upload failed (${res.status})`);
      }
      const data = await res.json();
      setPromptImageUrl(data.url);
    } catch (err) {
      setError(err?.message || 'Unable to upload prompt image.');
    } finally {
      setUploadingImage(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  function handlePromptPaste(e) {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          uploadImageFile(file);
          return;
        }
      }
    }
  }

  async function handleAnalyze(e) {
    e.preventDefault();
    setError('');

    if (prompt.trim().length < 10 && !promptImageUrl) {
      setError('Please enter a writing prompt (at least 10 characters) or upload a prompt image.');
      return;
    }
    if (essay.trim().length < 20) {
      setError('Please enter an essay response (at least 20 characters).');
      return;
    }

    setLoading(true);
    try {
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          task_type: taskType,
          prompt: prompt.trim(),
          prompt_image_url: promptImageUrl || null,
          essay,
          scoring_mode: scoringMode,
        }),
      });

      if (!response.ok) {
        let detail = `Request failed (${response.status})`;
        try {
          const errJson = await response.json();
          if (typeof errJson?.detail === 'string') {
            detail = errJson.detail;
          } else if (Array.isArray(errJson?.detail) && errJson.detail[0]?.msg) {
            detail = errJson.detail[0].msg;
          }
        } catch {
          // Keep status message.
        }
        throw new Error(detail);
      }

      const data = await response.json();
      setAnalyzedEssay(essay);
      setResult(data);
      setEditorExpanded(false);
      refreshHistory();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setError(
        err?.message ||
          'Unable to reach the analysis server. Make sure the FastAPI backend is running on port 8000.'
      );
    } finally {
      setLoading(false);
    }
  }

  const promptSnippet = prompt.trim()
    ? prompt.trim().slice(0, 110) + (prompt.trim().length > 110 ? '…' : '')
    : 'Uploaded prompt image';

  return (
    <>
      <header className="top-nav">
        <div className="top-nav-inner">
          <div className="brand-lockup">
            <span className="brand-tiles" aria-hidden="true">
              <span className="brand-tile t1">N</span>
              <span className="brand-tile t2">L</span>
              <span className="brand-tile t3">P</span>
            </span>
            <span className="brand-wordmark">IELTS Analyzer</span>
            <span className="brand-subtag">Explainable NLP</span>
          </div>

          <div className="nav-controls">
            {history.length > 0 && (
              <select
                className="select-control nav-history-select"
                aria-label="Recent analyses"
                value=""
                onChange={(e) => handleSelectHistory(e.target.value)}
              >
                <option value="" disabled>
                  Recent ({history.length})
                </option>
                {history.map((item) => (
                  <option key={item.id} value={item.id}>
                    #{item.id} {item.task_type.toUpperCase()} · Band {item.overall_band.toFixed(1)} (
                    {item.word_count}w)
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              className="icon-btn"
              onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-label="Toggle color theme"
            >
              {theme === 'dark' ? '☀' : '☾'}
            </button>
          </div>
        </div>
      </header>

      <div className="app-container">
        <main className="page-shell">
          {!result && (
            <div className="workspace-intro">
              <div>
                <h1 className="workspace-title">
                  Grade IELTS Writing <span>with Explainable NLP</span>
                </h1>
                <p className="workspace-subtitle">
                  Instant band estimation, inline grammar fixes, syntactic parsing, and Sentence-BERT
                  coherence analysis.
                </p>
              </div>
            </div>
          )}

          {result && !editorExpanded ? (
            <div className="panel collapsed-editor-bar">
              <div className="collapsed-meta">
                {promptImageUrl && (
                  <a
                    href={promptImageUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="collapsed-thumb"
                    title="Open uploaded prompt image"
                  >
                    <img src={promptImageUrl} alt="Prompt thumbnail" />
                  </a>
                )}
                <div className="collapsed-text">
                  <div className="chip-row">
                    <span className="chip chip-emerald">
                      {result.task_type === 'task1' ? 'Task 1' : 'Task 2'}
                    </span>
                    <span className="chip">{result.lexical.word_count} words</span>
                    <span className="chip">
                      {result.band_prediction.scoring_mode === 'ml' ? 'ML Model' : 'Rule-based'}
                    </span>
                  </div>
                  <p className="collapsed-prompt">{promptSnippet}</p>
                </div>
              </div>
              <div className="chip-row">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setEditorExpanded(true)}
                >
                  Edit Essay
                </button>
                <button type="button" className="btn-secondary" onClick={handleNewEssay}>
                  New Essay
                </button>
              </div>
            </div>
          ) : (
            <form className="workspace-split" onSubmit={handleAnalyze}>
              {/* Left Pane: Task Switcher, Prompt, Image Upload, Quick Dropdowns */}
              <div className="split-pane split-pane-left">
                <div className="task-segmented" role="group" aria-label="Task Type">
                  <button
                    type="button"
                    className={taskType === 'task1' ? 'active' : ''}
                    onClick={() => setTaskType('task1')}
                  >
                    <span>Task 1</span>
                    <small>Chart / Graph · 150w</small>
                  </button>
                  <button
                    type="button"
                    className={taskType === 'task2' ? 'active' : ''}
                    onClick={() => setTaskType('task2')}
                  >
                    <span>Task 2</span>
                    <small>Essay · 250w</small>
                  </button>
                </div>

                {looksLikeTask1 && (
                  <div className="task-hint-banner">
                    <span>This prompt looks like an IELTS Task 1 chart/diagram.</span>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setTaskType('task1')}
                    >
                      Switch to Task 1
                    </button>
                  </div>
                )}

                <div className="dropdown-row">
                  <select
                    className="select-control"
                    aria-label="Load sample essay"
                    value=""
                    onChange={(e) => handleSelectSample(e.target.value)}
                  >
                    <option value="" disabled>
                      Load sample essay…
                    </option>
                    {samples.map((sample) => (
                      <option key={sample.id} value={sample.id}>
                        {sample.label}
                      </option>
                    ))}
                  </select>

                  {history.length > 0 && (
                    <select
                      className="select-control"
                      aria-label="Load recent history"
                      value=""
                      onChange={(e) => handleSelectHistory(e.target.value)}
                    >
                      <option value="" disabled>
                        Recent history…
                      </option>
                      {history.map((item) => (
                        <option key={item.id} value={item.id}>
                          #{item.id} {item.task_type.toUpperCase()} · Band{' '}
                          {item.overall_band.toFixed(1)} ({item.word_count}w)
                        </option>
                      ))}
                    </select>
                  )}
                </div>

                <div className="field">
                  <div className="field-header">
                    <label htmlFor="prompt-input" className="field-label">
                      Topic / Prompt
                    </label>
                    <div className="prompt-upload-actions">
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/png,image/jpeg,image/webp,image/gif"
                        style={{ display: 'none' }}
                        onChange={(e) => uploadImageFile(e.target.files?.[0])}
                      />
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={uploadingImage}
                        onClick={() => fileInputRef.current?.click()}
                      >
                        {uploadingImage
                          ? 'Uploading…'
                          : promptImageUrl
                            ? 'Replace image'
                            : '+ Upload image'}
                      </button>
                      {promptImageUrl && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => setPromptImageUrl('')}
                        >
                          Remove
                        </button>
                      )}
                    </div>
                  </div>
                  <textarea
                    id="prompt-input"
                    rows={4}
                    placeholder="Paste the IELTS prompt here, or Ctrl+V / upload a Task 1 chart screenshot..."
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    onPaste={handlePromptPaste}
                  />
                  {promptImageUrl && (
                    <div className="prompt-image-preview">
                      <a
                        href={promptImageUrl}
                        target="_blank"
                        rel="noreferrer"
                        title="Open full image"
                      >
                        <img src={promptImageUrl} alt="Uploaded IELTS task prompt" />
                      </a>
                    </div>
                  )}
                </div>
              </div>

              {/* Right Pane: Essay Editor & Scoring Controls next to Check Score */}
              <div className="split-pane split-pane-right">
                <div className="field field-grow">
                  <div className="field-header">
                    <label htmlFor="essay-input" className="field-label">
                      Your Essay
                    </label>
                    <div className="chip-row">
                      <span
                        className={`word-counter ${
                          wordCount === 0 ? '' : meetsTarget ? 'ok' : 'short'
                        }`}
                      >
                        {wordCount} / {targetWords} words
                      </span>
                      {result && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => setEditorExpanded(false)}
                        >
                          Collapse
                        </button>
                      )}
                      {essay && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => setEssay('')}
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                  <textarea
                    id="essay-input"
                    className="essay-textarea"
                    placeholder="Write or paste your IELTS response here..."
                    value={essay}
                    onChange={(e) => setEssay(e.target.value)}
                  />
                </div>

                {error && (
                  <div className="error-banner" role="alert">
                    <span>{error}</span>
                    <button type="button" onClick={() => setError('')} aria-label="Dismiss error">
                      ×
                    </button>
                  </div>
                )}

                <div className="editor-footer">
                  <span className="helper-text">
                    Target: ≥ {targetWords} words ({taskType === 'task1' ? 'Task 1' : 'Task 2'})
                  </span>

                  <div className="editor-actions">
                    <div className="nav-scoring-pill" role="group" aria-label="Scoring mode">
                      <button
                        type="button"
                        className={scoringMode === 'rule' ? 'active' : ''}
                        onClick={() => setScoringMode('rule')}
                      >
                        Rule-based
                      </button>
                      <button
                        type="button"
                        className={scoringMode === 'ml' ? 'active' : ''}
                        onClick={() => setScoringMode('ml')}
                      >
                        ML Model
                      </button>
                    </div>

                    <button type="submit" className="btn-primary" disabled={loading}>
                      {loading && <span className="spinner" aria-hidden="true" />}
                      {loading ? 'Checking score…' : 'Check Score'}
                    </button>
                  </div>
                </div>
              </div>
            </form>
          )}

          {result && (
            <div className="results-stack">
              <section className="panel eval-hero-card">
                <div className="eval-top-grid">
                  <div className="overall-band-box">
                    <span className="overall-label">Overall Band</span>
                    <span className="overall-value">
                      {Number(result.band_prediction.scores.overall).toFixed(1)}
                    </span>
                    <span className="overall-meta">
                      ±0.5 · {result.task_type === 'task1' ? 'Task 1' : 'Task 2'} ·{' '}
                      {result.band_prediction.scoring_mode === 'ml' ? 'ML Model' : 'Rule-based'}
                    </span>
                    {scoringMode === 'ml' && !result.band_prediction.ml_available && (
                      <span className="chip chip-amber" style={{ marginTop: 6 }}>
                        ML fallback to rules
                      </span>
                    )}
                  </div>

                  <div className="criteria-selector-grid">
                    {CRITERION_META.map(({ key, code, label, tab }) => {
                      const val = Number(result.band_prediction.scores[key] || 0);
                      const tone = bandTone(val);
                      const pctWidth = Math.max(0, Math.min(100, (val / 9) * 100));
                      return (
                        <button
                          key={key}
                          type="button"
                          className={`criterion-card ${activeTab === tab ? 'selected' : ''}`}
                          onClick={() => setActiveTab(tab)}
                        >
                          <div className="criterion-head">
                            <span className="criterion-code">{code}</span>
                            <span className={`criterion-score ${tone.text}`}>
                              {val.toFixed(1)}
                            </span>
                          </div>
                          <span className="criterion-name">{label}</span>
                          <div className="progress-track">
                            <div
                              className={`progress-fill ${tone.bar}`}
                              style={{ width: `${pctWidth}%` }}
                            />
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {result.band_prediction.summary_feedback?.length > 0 && (
                  <div className="summary-feedback">
                    <h3 className="section-heading">Key Actions to Improve</h3>
                    <ul className="feedback-list">
                      {result.band_prediction.summary_feedback.map((line, i) => (
                        <li key={i}>{line}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <p className="disclaimer-note">{result.band_prediction.disclaimer}</p>
              </section>

              <AnnotatedEssay
                essay={analyzedEssay}
                errors={result.grammar.errors}
                wordCount={result.lexical.word_count}
              />

              <ModuleTabs
                data={result}
                activeTab={activeTab}
                onTabChange={setActiveTab}
                theme={theme}
              />
            </div>
          )}
        </main>
      </div>
    </>
  );
}
