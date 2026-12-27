import { useMemo, useState } from 'react';

function buildSegments(text, errors) {
  if (!text) return [];
  const len = text.length;

  const valid = (errors || [])
    .map((err, idx) => ({
      ...err,
      _id: idx,
      start: Math.max(0, Math.min(len, Number(err.start_char) || 0)),
      end: Math.max(0, Math.min(len, Number(err.end_char) || 0)),
    }))
    .filter((e) => e.end > e.start)
    .sort((a, b) => a.start - b.start || b.end - a.end);

  if (valid.length === 0) {
    return [{ type: 'text', key: 'all', content: text }];
  }

  const merged = [];
  for (const err of valid) {
    const prev = merged[merged.length - 1];
    if (prev && err.start < prev.end) {
      prev.end = Math.max(prev.end, err.end);
      prev.errors.push(err);
    } else {
      merged.push({ start: err.start, end: err.end, errors: [err] });
    }
  }

  const segments = [];
  let cursor = 0;
  merged.forEach((span, idx) => {
    if (span.start > cursor) {
      segments.push({
        type: 'text',
        key: `t-${idx}`,
        content: text.slice(cursor, span.start),
      });
    }
    segments.push({
      type: 'error',
      key: `e-${idx}`,
      content: text.slice(span.start, span.end),
      errors: span.errors,
    });
    cursor = span.end;
  });

  if (cursor < len) {
    segments.push({
      type: 'text',
      key: 't-end',
      content: text.slice(cursor),
    });
  }

  return segments;
}

export default function AnnotatedEssay({ essay, errors, wordCount }) {
  const segments = useMemo(() => buildSegments(essay, errors), [essay, errors]);
  const [selectedKey, setSelectedKey] = useState(null);
  const [hoveredKey, setHoveredKey] = useState(null);
  const [showFixes, setShowFixes] = useState(false);

  const activeKey = hoveredKey ?? selectedKey;
  const activeSegment = useMemo(
    () => segments.find((s) => s.type === 'error' && s.key === activeKey) || null,
    [segments, activeKey]
  );

  const issueCount = errors?.length || 0;

  return (
    <section className="panel card-padded">
      <div className="card-header-row">
        <div>
          <h3 className="card-title">Annotated Essay</h3>
          <p className="card-subtitle">
            {issueCount
              ? `${wordCount || 0} words · ${issueCount} issue${issueCount === 1 ? '' : 's'} detected. Click any highlight to inspect or toggle inline fixes.`
              : `${wordCount || 0} words · No inline grammar errors flagged.`}
          </p>
        </div>

        <div className="chip-row">
          {issueCount > 0 && (
            <>
              <span className="chip chip-purple">GRA · {issueCount} to fix</span>
              <button
                type="button"
                className={`btn-secondary ${showFixes ? 'active-toggle' : ''}`}
                onClick={() => setShowFixes((prev) => !prev)}
              >
                {showFixes ? 'Hide fixes' : 'Show fixes'}
              </button>
            </>
          )}
        </div>
      </div>

      <div className="annotated-layout">
        <div className="essay-canvas" aria-label="Annotated essay text">
          {segments.map((seg) => {
            if (seg.type === 'text') {
              return <span key={seg.key}>{seg.content}</span>;
            }
            const firstSuggestion = seg.errors.find((e) => e.suggestion)?.suggestion;
            const isSelected = selectedKey === seg.key;

            if (showFixes && firstSuggestion) {
              return (
                <span
                  key={seg.key}
                  className={`diff-wrap ${isSelected ? 'selected' : ''}`}
                  role="button"
                  tabIndex={0}
                  onMouseEnter={() => setHoveredKey(seg.key)}
                  onMouseLeave={() => setHoveredKey(null)}
                  onClick={() => setSelectedKey((prev) => (prev === seg.key ? null : seg.key))}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelectedKey((prev) => (prev === seg.key ? null : seg.key));
                    }
                  }}
                >
                  <span className="diff-del">{seg.content}</span>
                  <span className="diff-ins">{firstSuggestion}</span>
                </span>
              );
            }

            return (
              <mark
                key={seg.key}
                className={`error-mark ${isSelected ? 'selected' : ''}`}
                role="button"
                tabIndex={0}
                title={seg.errors.map((e) => `${e.category}: ${e.message}`).join('\n')}
                onMouseEnter={() => setHoveredKey(seg.key)}
                onMouseLeave={() => setHoveredKey(null)}
                onClick={() => setSelectedKey((prev) => (prev === seg.key ? null : seg.key))}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedKey((prev) => (prev === seg.key ? null : seg.key));
                  }
                }}
              >
                {seg.content}
              </mark>
            );
          })}
        </div>

        <aside className="inspector-panel" aria-live="polite">
          <h4 className="section-heading">Review</h4>
          {!activeSegment ? (
            <p className="inspector-empty">
              {issueCount
                ? 'Hover or click a highlighted phrase in the essay to review its rule explanation and suggested correction.'
                : 'No inline grammar issues to review.'}
            </p>
          ) : (
            activeSegment.errors.map((err) => (
              <div className="inspector-item" key={err._id}>
                <div className="inspector-meta">
                  <span className="chip chip-purple">{err.category.replace(/_/g, ' ')}</span>
                  <span className="chip">{err.source}</span>
                </div>
                <p style={{ margin: '0 0 6px', fontSize: 13.5, color: 'var(--text-body)' }}>
                  {err.message}
                </p>
                <div className="diff-preview-box">
                  <span className="diff-del">{err.error_text || activeSegment.content}</span>
                  {err.suggestion ? (
                    <span className="diff-ins">{err.suggestion}</span>
                  ) : null}
                </div>
              </div>
            ))
          )}
        </aside>
      </div>
    </section>
  );
}
