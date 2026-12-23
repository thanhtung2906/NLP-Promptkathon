import { useMemo, useState } from 'react';

/**
 * Safely splits essay text into plain and highlighted segments,
 * clamping out-of-bounds spans and merging overlapping grammar errors.
 */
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

export default function AnnotatedEssay({ essay, errors }) {
  const segments = useMemo(() => buildSegments(essay, errors), [essay, errors]);
  const [selectedKey, setSelectedKey] = useState(null);
  const [hoveredKey, setHoveredKey] = useState(null);

  const activeKey = hoveredKey ?? selectedKey;
  const activeSegment = useMemo(
    () => segments.find((s) => s.type === 'error' && s.key === activeKey) || null,
    [segments, activeKey]
  );

  return (
    <section className="card">
      <div className="field-header">
        <div>
          <h3 className="card-title">Annotated Essay Viewer</h3>
          <p className="card-subtitle">
            {errors?.length
              ? `Click or hover any highlighted span (${errors.length} issue${errors.length === 1 ? '' : 's'} detected) to inspect details.`
              : 'No inline grammar spans were flagged in this essay.'}
          </p>
        </div>
        {errors?.length > 0 && (
          <span className="chip chip-rose">
            {errors.length} highlight{errors.length === 1 ? '' : 's'}
          </span>
        )}
      </div>

      <div className="annotated-layout">
        <div className="essay-canvas" aria-label="Annotated essay text">
          {segments.map((seg) =>
            seg.type === 'text' ? (
              <span key={seg.key}>{seg.content}</span>
            ) : (
              <mark
                key={seg.key}
                className={`error-mark ${selectedKey === seg.key ? 'selected' : ''}`}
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
            )
          )}
        </div>

        <aside className="inspector-panel" aria-live="polite">
          <h4 className="section-heading">Issue Inspector</h4>
          {!activeSegment ? (
            <p className="inspector-empty">
              {errors?.length
                ? 'Hover or click a highlighted phrase in the essay to view its category, explanation, and suggested correction.'
                : 'Great work — no inline grammar issues to inspect.'}
            </p>
          ) : (
            activeSegment.errors.map((err) => (
              <div className="inspector-item" key={err._id}>
                <div className="inspector-meta">
                  <span className="chip chip-rose">{err.category}</span>
                  <span className="chip">{err.source}</span>
                </div>
                <p style={{ margin: '0 0 6px', fontSize: 13.5 }}>{err.message}</p>
                <div className="inspector-quote">{err.error_text || activeSegment.content}</div>
                {err.suggestion && (
                  <div className="inspector-suggestion">
                    <strong>Suggestion:</strong> {err.suggestion}
                  </div>
                )}
              </div>
            ))
          )}
        </aside>
      </div>
    </section>
  );
}
