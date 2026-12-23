import { useEffect, useMemo, useState } from 'react';
import AnnotatedEssay from './components/AnnotatedEssay.jsx';
import ChartsSection from './components/ChartsSection.jsx';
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
  { key: 'task_response', label: 'Task Response' },
  { key: 'coherence_cohesion', label: 'Coherence & Cohesion' },
  { key: 'lexical_resource', label: 'Lexical Resource' },
  { key: 'grammatical_range', label: 'Grammatical Range & Accuracy' },
];

export default function App() {
  const [taskType, setTaskType] = useState('task2');
  const [scoringMode, setScoringMode] = useState('rule');
  const [prompt, setPrompt] = useState('');
  const [essay, setEssay] = useState('');
  const [samples, setSamples] = useState(FALLBACK_SAMPLES);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [analyzedEssay, setAnalyzedEssay] = useState('');
  const [history, setHistory] = useState([]);

  function refreshHistory() {
    fetch('/api/history?limit=6')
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
      .catch(() => {
        // Keep built-in fallback samples when backend isn't running.
      });
    refreshHistory();
    return () => {
      active = false;
    };
  }, []);

  const wordCount = useMemo(() => countWords(essay), [essay]);
  const targetWords = taskType === 'task1' ? 150 : 250;
  const meetsTarget = wordCount >= targetWords;

  function loadSample(sample) {
    setTaskType(sample.task_type);
    setPrompt(sample.prompt);
    setEssay(sample.essay);
    setError('');
  }

  async function handleAnalyze(e) {
    e.preventDefault();
    setError('');

    if (prompt.trim().length < 10) {
      setError('Please enter a writing prompt (at least 10 characters).');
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
      refreshHistory();
    } catch (err) {
      setError(
        err?.message ||
          'Unable to reach the analysis server. Make sure the FastAPI backend is running on port 8000.'
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-shell">
      <header className="site-header">
        <div className="brand-group">
          <span className="brand-eyebrow">Academic Writing Diagnostics</span>
          <h1 className="brand-title">IELTS Writing Analyzer</h1>
          <p className="brand-subtitle">
            Automated NLP feedback across Lexical Resource, Grammar, Syntax, Coherence, and Task
            Response.
          </p>
        </div>
        <div className="disclaimer-pill" role="note">
          Estimated score for learning purposes only
        </div>
      </header>

      <main>
        <form className="card input-panel" onSubmit={handleAnalyze}>
          <div className="controls-bar">
            <div className="control-groups">
              <div className="control-group">
                <span className="control-label">Task</span>
                <div className="segmented" role="group" aria-label="Task Type">
                  <button
                    type="button"
                    className={taskType === 'task1' ? 'active' : ''}
                    onClick={() => setTaskType('task1')}
                  >
                    Task 1
                  </button>
                  <button
                    type="button"
                    className={taskType === 'task2' ? 'active' : ''}
                    onClick={() => setTaskType('task2')}
                  >
                    Task 2
                  </button>
                </div>
              </div>

              <div className="control-group">
                <span className="control-label">Scoring</span>
                <div className="segmented" role="group" aria-label="Scoring Mode">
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
              </div>
            </div>

            <div className="sample-buttons">
              {samples.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className="btn-ghost"
                  onClick={() => loadSample(sample)}
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          {history.length > 0 && (
            <div className="sample-buttons" style={{ marginBottom: '0.75rem' }}>
              <span className="control-label" style={{ alignSelf: 'center', marginRight: '0.25rem' }}>
                Recent:
              </span>
              {history.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    setTaskType(item.task_type);
                    setScoringMode(item.scoring_mode);
                    setPrompt(item.prompt);
                    setEssay(item.essay);
                    setAnalyzedEssay(item.essay);
                    setResult(item.result);
                    setError('');
                  }}
                >
                  #{item.id} {item.task_type.toUpperCase()} · Band {item.overall_band.toFixed(1)} ({item.word_count}w)
                </button>
              ))}
            </div>
          )}

          <div className="field-grid">
            <div className="field">
              <label htmlFor="prompt-input" className="field-label">
                Task Prompt
              </label>
              <textarea
                id="prompt-input"
                rows={3}
                placeholder="Paste the IELTS Writing Task 1 or Task 2 prompt here..."
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
              />
            </div>

            <div className="field">
              <div className="field-header">
                <label htmlFor="essay-input" className="field-label">
                  Essay Response
                </label>
                <span
                  className={`word-counter ${
                    wordCount === 0 ? '' : meetsTarget ? 'ok' : 'short'
                  }`}
                >
                  {wordCount} / {targetWords} words
                </span>
              </div>
              <textarea
                id="essay-input"
                rows={10}
                placeholder="Write or paste your essay here..."
                value={essay}
                onChange={(e) => setEssay(e.target.value)}
              />
            </div>
          </div>

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button type="button" onClick={() => setError('')} aria-label="Dismiss error">
                ×
              </button>
            </div>
          )}

          <div className="input-footer">
            <span className="helper-text">
              Target length: at least {targetWords} words for{' '}
              {taskType === 'task1' ? 'Task 1' : 'Task 2'}.
            </span>
            <button type="submit" className="btn-primary" disabled={loading}>
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? 'Analyzing Essay...' : 'Analyze Essay'}
            </button>
          </div>
        </form>

        {result && (
          <div className="results-stack">
            <section className="card">
              <div className="score-overview">
                <div className="overall-band-box">
                  <span className="overall-label">Estimated Overall Band</span>
                  <span className="overall-score">
                    {Number(result.band_prediction.scores.overall).toFixed(1)}
                  </span>
                  <span className="overall-meta">
                    {result.task_type === 'task1' ? 'Task 1' : 'Task 2'} · Mode:{' '}
                    {result.band_prediction.scoring_mode}
                  </span>
                </div>

                <div className="overview-right">
                  <div className="criteria-grid">
                    {CRITERION_META.map(({ key, label }) => {
                      const val = Number(result.band_prediction.scores[key] || 0);
                      return (
                        <div className="criterion-card" key={key}>
                          <span className="criterion-name">{label}</span>
                          <span className="criterion-score">{val.toFixed(1)}</span>
                          <div className="criterion-bar">
                            <span style={{ width: `${Math.min(100, (val / 9) * 100)}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {result.band_prediction.summary_feedback?.length > 0 && (
                    <div className="summary-box">
                      <h4>Summary Feedback</h4>
                      <ul className="summary-list">
                        {result.band_prediction.summary_feedback.map((line, i) => (
                          <li key={i}>{line}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <p className="disclaimer-note">
                    {result.band_prediction.disclaimer}
                    {scoringMode === 'ml' && !result.band_prediction.ml_available
                      ? ' (ML model unavailable on server — fell back to rule-based scoring.)'
                      : ''}
                  </p>
                </div>
              </div>
            </section>

            <ChartsSection data={result} />

            <AnnotatedEssay essay={analyzedEssay} errors={result.grammar.errors} />

            <ModuleTabs data={result} />
          </div>
        )}
      </main>
    </div>
  );
}
