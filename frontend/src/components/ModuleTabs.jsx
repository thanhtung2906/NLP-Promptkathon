import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js';
import { Bar, Doughnut } from 'react-chartjs-2';

ChartJS.register(ArcElement, BarElement, CategoryScale, LinearScale, Tooltip, Legend);

const FONT_FAMILY = "'Be Vietnam Pro', system-ui, -apple-system, sans-serif";
const pct = (v) => `${(Number(v || 0) * 100).toFixed(1)}%`;
const num = (v, d = 2) => Number(v || 0).toFixed(d);

function FeedbackList({ items }) {
  if (!items?.length) return null;
  return (
    <div className="section-block">
      <h4 className="section-heading">Module Feedback</h4>
      <ul className="feedback-list">
        {items.map((line, i) => (
          <li key={i}>{line}</li>
        ))}
      </ul>
    </div>
  );
}

function TaskResponseTab({ taskResponse }) {
  return (
    <div>
      {taskResponse.off_topic_warning && (
        <div className="alert-card alert-danger" style={{ marginBottom: 16 }}>
          <strong>Off-topic warning:</strong> Low semantic alignment with the prompt. Review prompt
          keywords and paragraph relevance below.
        </div>
      )}

      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Prompt Similarity</div>
          <div className="metric-value">{pct(taskResponse.prompt_essay_similarity)}</div>
          <div className="metric-hint">{taskResponse.embedding_method}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Keyword Coverage</div>
          <div className="metric-value">{pct(taskResponse.keyword_coverage_ratio)}</div>
          <div className="metric-hint">
            {taskResponse.covered_keywords?.length || 0} /{' '}
            {taskResponse.prompt_keywords?.length || 0} keywords
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Min Word Target</div>
          <div className="metric-value">{taskResponse.min_word_target}</div>
          <div className="metric-hint">
            {taskResponse.meets_word_count ? 'Target met' : 'Below target'}
          </div>
        </div>
      </div>

      <div className="check-grid">
        <div className="check-pill">
          <span>Word Count Target</span>
          <span className={`chip ${taskResponse.meets_word_count ? 'chip-emerald' : 'chip-amber'}`}>
            {taskResponse.meets_word_count ? 'Met' : 'Short'}
          </span>
        </div>
        <div className="check-pill">
          <span>Thesis / Overview</span>
          <span className={`chip ${taskResponse.has_thesis_signal ? 'chip-emerald' : 'chip-amber'}`}>
            {taskResponse.has_thesis_signal ? 'Detected' : 'Missing'}
          </span>
        </div>
        <div className="check-pill">
          <span>Supporting Details</span>
          <span
            className={`chip ${taskResponse.has_supporting_examples ? 'chip-emerald' : 'chip-amber'}`}
          >
            {taskResponse.has_supporting_examples ? 'Detected' : 'Missing'}
          </span>
        </div>
      </div>

      <div className="two-col">
        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">
            Covered Keywords ({taskResponse.covered_keywords?.length || 0})
          </h4>
          {taskResponse.covered_keywords?.length ? (
            <div className="chip-list">
              {taskResponse.covered_keywords.map((w, i) => (
                <span className="chip chip-emerald" key={`${w}-${i}`}>
                  {w}
                </span>
              ))}
            </div>
          ) : (
            <p className="muted-empty">None of the key prompt terms were matched.</p>
          )}
        </div>

        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">
            Missing Keywords ({taskResponse.missing_keywords?.length || 0})
          </h4>
          {taskResponse.missing_keywords?.length ? (
            <div className="chip-list">
              {taskResponse.missing_keywords.map((w, i) => (
                <span className="chip chip-rose" key={`${w}-${i}`}>
                  {w}
                </span>
              ))}
            </div>
          ) : (
            <p className="muted-empty">All key prompt terms are covered.</p>
          )}
        </div>
      </div>

      {taskResponse.paragraph_relevances?.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Paragraph Relevance to Prompt</h4>
          {taskResponse.paragraph_relevances.map((score, i) => (
            <div className="relevance-row" key={i}>
              <span>Paragraph {i + 1}</span>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.max(0, Math.min(100, Number(score || 0) * 100))}%` }}
                />
              </div>
              <strong style={{ textAlign: 'right' }}>{pct(score)}</strong>
            </div>
          ))}
        </div>
      )}

      <FeedbackList items={taskResponse.feedback} />
    </div>
  );
}

function CoherenceTab({ coherence, theme }) {
  const isDark = theme === 'dark';
  const linkingGroups = Object.entries(coherence.linking_words_by_category || {}).filter(
    ([, words]) => words?.length > 0
  );
  const pairs = coherence.adjacent_similarities || [];
  const subscores = coherence.coherence_subscores || {};

  const subscoreMeta = [
    { key: 'paragraph_structure', label: 'Paragraph Structure (20%)' },
    { key: 'linking_words', label: 'Linking Words (20%)' },
    { key: 'semantic_similarity', label: 'Semantic Similarity (30%)' },
    { key: 'logical_flow', label: 'Logical Flow (30%)' },
  ];

  const simData = {
    labels: pairs.map((p) => `S${p.sent_a_index + 1}→S${p.sent_b_index + 1}`),
    datasets: [
      {
        label: 'Cosine Similarity',
        data: pairs.map((p) => p.similarity),
        backgroundColor: isDark ? '#00d4a4' : '#00785a',
        borderRadius: 5,
      },
    ],
  };

  const simOptions = {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      y: {
        beginAtZero: true,
        max: 1,
        ticks: { stepSize: 0.25, color: isDark ? '#8f9ea8' : '#5d6c7a' },
        grid: { color: isDark ? 'rgba(255,255,255,0.07)' : 'rgba(15,23,42,0.08)' },
      },
      x: {
        ticks: { color: isDark ? '#8f9ea8' : '#5d6c7a' },
        grid: { display: false },
      },
    },
    plugins: { legend: { display: false } },
  };

  return (
    <div>
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Paragraphs</div>
          <div className="metric-value">{coherence.paragraph_count}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Linking Words</div>
          <div className="metric-value">{coherence.linking_word_count}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Intra-Paragraph Sim</div>
          <div className="metric-value">
            {pct(coherence.intra_paragraph_similarity || coherence.avg_adjacent_similarity)}
          </div>
          <div className="metric-hint">{coherence.embedding_method}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Logical Flow</div>
          <div className="metric-value">{pct(coherence.logical_flow_score)}</div>
          <div className="metric-hint">{coherence.alerts?.length || 0} alert(s)</div>
        </div>
      </div>

      {coherence.paragraph_roles?.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Detected Paragraph Roles</h4>
          <div className="chip-list">
            {coherence.paragraph_roles.map((role, idx) => (
              <span className="chip chip-emerald" key={`${role}-${idx}`}>
                P{idx + 1}: {role}
              </span>
            ))}
          </div>
        </div>
      )}

      {Object.keys(subscores).length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Coherence Sub-scores (4 NLP Groups)</h4>
          {subscoreMeta.map(({ key, label }) => {
            const val = Number(subscores[key] || 0);
            return (
              <div className="relevance-row" key={key}>
                <span>{label}</span>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.max(0, Math.min(100, val * 100))}%` }}
                  />
                </div>
                <strong style={{ textAlign: 'right' }}>{pct(val)}</strong>
              </div>
            );
          })}
        </div>
      )}

      {coherence.alerts?.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Coherence Signals</h4>
          {coherence.alerts.map((alert, i) => (
            <div className="alert-card" key={i}>
              <strong>{alert.alert_type.replace('_', ' ')}:</strong> {alert.message}
            </div>
          ))}
        </div>
      )}

      <div className="two-col" style={{ marginTop: 18 }}>
        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Linking Words by Category</h4>
          {linkingGroups.length ? (
            linkingGroups.map(([cat, words]) => (
              <div className="linking-group" key={cat}>
                <div className="linking-group-label">{cat.replace('_', ' ')}</div>
                <div className="chip-list">
                  {words.map((w, i) => (
                    <span className="chip chip-emerald" key={`${w}-${i}`}>
                      {w}
                    </span>
                  ))}
                </div>
              </div>
            ))
          ) : (
            <p className="muted-empty">No cohesive linking devices detected.</p>
          )}
        </div>

        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Adjacent Sentence Similarity</h4>
          {pairs.length ? (
            <div className="similarity-chart-wrap">
              <Bar data={simData} options={simOptions} />
            </div>
          ) : (
            <p className="muted-empty">Not enough sentences to compute adjacent similarity.</p>
          )}
        </div>
      </div>

      <FeedbackList items={coherence.feedback} />
    </div>
  );
}

function LexicalTab({ lexical }) {
  return (
    <div>
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Word Count</div>
          <div className="metric-value">{lexical.word_count}</div>
          <div className="metric-hint">{lexical.unique_words} unique lemmas</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">AWL Ratio</div>
          <div className="metric-value">{pct(lexical.academic_word_ratio)}</div>
          <div className="metric-hint">{lexical.academic_word_count} academic words</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">TTR / MTLD</div>
          <div className="metric-value">{num(lexical.ttr)}</div>
          <div className="metric-hint">MTLD: {num(lexical.mtld, 1)}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Vocab Diversity</div>
          <div className="metric-value">{num(lexical.vocabulary_diversity)}</div>
          <div className="metric-hint">{lexical.advanced_word_count} advanced words</div>
        </div>
      </div>

      <div className="two-col">
        <div className="section-block">
          <h4 className="section-heading">
            Academic Words ({lexical.academic_words_found?.length || 0})
          </h4>
          {lexical.academic_words_found?.length ? (
            <div className="chip-list">
              {lexical.academic_words_found.map((w, i) => (
                <span className="chip chip-blue" key={`${w}-${i}`}>
                  {w}
                </span>
              ))}
            </div>
          ) : (
            <p className="muted-empty">No Academic Word List terms detected.</p>
          )}
        </div>

        <div className="section-block">
          <h4 className="section-heading">TF-IDF Keywords</h4>
          {lexical.tfidf_keywords?.length ? (
            <div className="chip-list">
              {lexical.tfidf_keywords.map((w, i) => (
                <span className="chip" key={`${w}-${i}`}>
                  {w}
                </span>
              ))}
            </div>
          ) : (
            <p className="muted-empty">No TF-IDF keywords returned.</p>
          )}
        </div>
      </div>

      {lexical.advanced_words_found?.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">
            Advanced Vocabulary ({lexical.advanced_words_found.length})
          </h4>
          <div className="chip-list">
            {lexical.advanced_words_found.map((w, i) => (
              <span className="chip chip-emerald" key={`${w}-${i}`}>
                {w}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="two-col" style={{ marginTop: 18 }}>
        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Repeated Words & Synonyms</h4>
          {lexical.repeated_words?.length ? (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Word</th>
                    <th>POS</th>
                    <th>Count</th>
                    <th>Suggestions</th>
                  </tr>
                </thead>
                <tbody>
                  {lexical.repeated_words.map((item, i) => (
                    <tr key={`${item.word}-${i}`}>
                      <td>
                        <strong>{item.word}</strong>
                      </td>
                      <td>{item.pos}</td>
                      <td>{item.count}</td>
                      <td>{item.suggestions?.length ? item.suggestions.join(', ') : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted-empty">No excessive word repetitions flagged.</p>
          )}
        </div>

        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Top Collocations</h4>
          {lexical.top_collocations?.length ? (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Phrase</th>
                    <th>Count</th>
                  </tr>
                </thead>
                <tbody>
                  {lexical.top_collocations.map((item, i) => (
                    <tr key={`${item.phrase}-${i}`}>
                      <td>{item.phrase}</td>
                      <td>{item.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted-empty">No recurring collocations identified.</p>
          )}
        </div>
      </div>

      <FeedbackList items={lexical.feedback} />
    </div>
  );
}

function GrammarAndSyntaxTab({ grammar, syntax, theme }) {
  const isDark = theme === 'dark';
  const labelColor = isDark ? '#c5cfd6' : '#3e4c59';
  const tickColor = isDark ? '#8f9ea8' : '#5d6c7a';
  const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(15,23,42,0.08)';

  const errorEntries = Object.entries(grammar.errors_by_category || {});
  const errorChartData = {
    labels: errorEntries.map(([k]) => k.replace(/_/g, ' ')),
    datasets: [
      {
        label: 'Errors',
        data: errorEntries.map(([, v]) => v),
        backgroundColor: isDark ? '#9c86e0' : '#7658d1',
        borderRadius: 6,
      },
    ],
  };
  const errorChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    indexAxis: 'y',
    scales: {
      x: {
        beginAtZero: true,
        ticks: { precision: 0, color: tickColor, font: { family: FONT_FAMILY, size: 11 } },
        grid: { color: gridColor },
      },
      y: {
        ticks: { color: labelColor, font: { family: FONT_FAMILY, size: 11 } },
        grid: { display: false },
      },
    },
    plugins: { legend: { display: false } },
  };

  const structureChartData = {
    labels: ['Simple', 'Compound', 'Complex'],
    datasets: [
      {
        data: [syntax.simple_count, syntax.compound_count, syntax.complex_count],
        backgroundColor: isDark
          ? ['#4d5c69', '#6699e6', '#00d4a4']
          : ['#94a3b8', '#3b82f6', '#00785a'],
        borderColor: isDark ? '#181f25' : '#ffffff',
        borderWidth: 2,
      },
    ],
  };
  const structureChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    cutout: '62%',
    plugins: {
      legend: {
        position: 'bottom',
        labels: {
          color: labelColor,
          font: { family: FONT_FAMILY, size: 12 },
          boxWidth: 12,
          padding: 12,
        },
      },
    },
  };

  return (
    <div>
      {/* Combined Grammar + Syntactic Complexity metrics */}
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Grammar Fixes</div>
          <div className="metric-value">{grammar.total_errors}</div>
          <div className="metric-hint">{num(grammar.error_rate_per_100_words)} / 100 words</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Total Sentences</div>
          <div className="metric-value">{syntax.total_sentences}</div>
          <div className="metric-hint">Avg {num(syntax.avg_sentence_length, 1)} words</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Complex Ratio</div>
          <div className="metric-value">{pct(syntax.complex_ratio)}</div>
          <div className="metric-hint">{syntax.subordinate_clause_count} subordinate clauses</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Passive Voice</div>
          <div className="metric-value">{pct(syntax.passive_voice_ratio)}</div>
          <div className="metric-hint">{syntax.passive_voice_count} instances</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Structure Diversity</div>
          <div className="metric-value">{num(syntax.structure_diversity)}</div>
        </div>
      </div>

      {/* Embedded Charts (moved from redundant bottom row right into GRA!) */}
      <div className="two-col">
        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Grammar Issues by Type</h4>
          {errorEntries.length > 0 ? (
            <div className="chart-wrap">
              <Bar data={errorChartData} options={errorChartOptions} />
            </div>
          ) : (
            <div className="empty-chart">No grammar errors detected in this essay.</div>
          )}
        </div>

        <div className="section-block" style={{ marginTop: 0 }}>
          <h4 className="section-heading">Sentence Structure Distribution</h4>
          <div className="chart-wrap">
            <Doughnut data={structureChartData} options={structureChartOptions} />
          </div>
        </div>
      </div>

      {/* Sentence type table */}
      <div className="section-block">
        <h4 className="section-heading">Syntactic Complexity Breakdown</h4>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Structure Type</th>
                <th>Count</th>
                <th>Ratio</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Simple</td>
                <td>{syntax.simple_count}</td>
                <td>{pct(syntax.simple_ratio)}</td>
              </tr>
              <tr>
                <td>Compound</td>
                <td>{syntax.compound_count}</td>
                <td>{pct(syntax.compound_ratio)}</td>
              </tr>
              <tr>
                <td>Complex</td>
                <td>{syntax.complex_count}</td>
                <td>{pct(syntax.complex_ratio)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Detailed Fixes List */}
      <div className="section-block">
        <h4 className="section-heading">Suggested Fixes ({grammar.errors?.length || 0})</h4>
        {grammar.errors?.length ? (
          <div>
            {grammar.errors.map((err, i) => (
              <div className="fix-row-card" key={i}>
                <div className="inspector-meta">
                  <div className="chip-list">
                    <span className="chip chip-purple">{err.category.replace(/_/g, ' ')}</span>
                    <span className="chip">Sentence {err.sentence_index + 1}</span>
                  </div>
                  <span className="chip">GRA · {err.source}</span>
                </div>
                <p style={{ margin: '4px 0 6px', fontSize: 13.5, color: 'var(--text-body)' }}>
                  {err.message}
                </p>
                {err.error_text && (
                  <div className="diff-preview-box">
                    <span className="diff-del">{err.error_text}</span>
                    {err.suggestion ? <span className="diff-ins">{err.suggestion}</span> : null}
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="muted-empty">No grammar errors detected.</p>
        )}
      </div>

      <FeedbackList items={[...(grammar.feedback || []), ...(syntax.feedback || [])]} />
    </div>
  );
}

export default function ModuleTabs({ data, activeTab, onTabChange, theme = 'dark' }) {
  const errorCount = data.grammar?.errors?.length || 0;
  // Exact 1-to-1 order matching TR -> CC -> LR -> GRA criterion cards
  const tabs = [
    { id: 'task_response', label: 'Task Response' },
    { id: 'coherence', label: 'Coherence & Cohesion' },
    { id: 'lexical', label: 'Lexical Resource' },
    { id: 'grammar', label: 'Grammar & Syntax', count: errorCount },
  ];

  return (
    <section className="panel card-padded">
      <div className="tabs-bar" role="tablist" aria-label="IELTS criteria breakdown">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            role="tab"
            type="button"
            aria-selected={activeTab === tab.id}
            className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
            onClick={() => onTabChange(tab.id)}
          >
            <span>{tab.label}</span>
            {typeof tab.count === 'number' && <span className="tab-count">{tab.count}</span>}
          </button>
        ))}
      </div>

      <div role="tabpanel">
        {activeTab === 'task_response' && <TaskResponseTab taskResponse={data.task_response} />}
        {activeTab === 'coherence' && <CoherenceTab coherence={data.coherence} theme={theme} />}
        {activeTab === 'lexical' && <LexicalTab lexical={data.lexical} />}
        {activeTab === 'grammar' && (
          <GrammarAndSyntaxTab grammar={data.grammar} syntax={data.syntax} theme={theme} />
        )}
      </div>
    </section>
  );
}
