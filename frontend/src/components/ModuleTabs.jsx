import { useState } from 'react';
import { Bar } from 'react-chartjs-2';

const TABS = [
  { id: 'lexical', label: 'Lexical Resource' },
  { id: 'grammar', label: 'Grammar' },
  { id: 'syntax', label: 'Syntactic Complexity' },
  { id: 'coherence', label: 'Coherence & Cohesion' },
  { id: 'task_response', label: 'Task Response' },
];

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

function LexicalTab({ lexical }) {
  return (
    <div>
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Word Count</div>
          <div className="metric-value">{lexical.word_count}</div>
          <div className="metric-hint">{lexical.unique_words} unique words</div>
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
            Academic Words Found ({lexical.academic_words_found?.length || 0})
          </h4>
          {lexical.academic_words_found?.length ? (
            <div className="chip-list">
              {lexical.academic_words_found.map((w, i) => (
                <span className="chip chip-indigo" key={`${w}-${i}`}>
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

function GrammarTab({ grammar }) {
  const categories = Object.entries(grammar.errors_by_category || {});

  return (
    <div>
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Total Errors</div>
          <div className="metric-value">{grammar.total_errors}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Error Rate / 100 Words</div>
          <div className="metric-value">{num(grammar.error_rate_per_100_words)}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Categories Flagged</div>
          <div className="metric-value">{categories.length}</div>
        </div>
      </div>

      {categories.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Error Counts by Category</h4>
          <div className="chip-list">
            {categories.map(([cat, count]) => (
              <span className="chip chip-rose" key={cat}>
                {cat}: <strong>{count}</strong>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="section-block">
        <h4 className="section-heading">Detected Issues ({grammar.errors?.length || 0})</h4>
        {grammar.errors?.length ? (
          <div>
            {grammar.errors.map((err, i) => (
              <div className="error-list-item" key={i}>
                <div className="inspector-meta">
                  <span className="chip chip-rose">{err.category}</span>
                  <span className="chip">Sentence {err.sentence_index + 1}</span>
                  <span className="chip">{err.source}</span>
                </div>
                <p style={{ margin: '4px 0 6px', fontSize: 13.5 }}>{err.message}</p>
                {err.error_text && (
                  <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                    Found: <strong style={{ color: 'var(--rose)' }}>“{err.error_text}”</strong>
                    {err.suggestion ? (
                      <>
                        {' '}
                        → Suggestion:{' '}
                        <strong style={{ color: 'var(--emerald)' }}>“{err.suggestion}”</strong>
                      </>
                    ) : null}
                  </div>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="muted-empty">No grammar errors detected.</p>
        )}
      </div>

      <FeedbackList items={grammar.feedback} />
    </div>
  );
}

function SyntaxTab({ syntax }) {
  return (
    <div>
      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Total Sentences</div>
          <div className="metric-value">{syntax.total_sentences}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Avg Sentence Length</div>
          <div className="metric-value">{num(syntax.avg_sentence_length, 1)}</div>
          <div className="metric-hint">words per sentence</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Subordinate Clauses</div>
          <div className="metric-value">{syntax.subordinate_clause_count}</div>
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

      <div className="section-block">
        <h4 className="section-heading">Sentence Type Breakdown</h4>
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

      <FeedbackList items={syntax.feedback} />
    </div>
  );
}

function CoherenceTab({ coherence }) {
  const linkingGroups = Object.entries(coherence.linking_words_by_category || {}).filter(
    ([, words]) => words?.length > 0
  );
  const pairs = coherence.adjacent_similarities || [];

  const simData = {
    labels: pairs.map((p) => `S${p.sent_a_index + 1}→S${p.sent_b_index + 1}`),
    datasets: [
      {
        label: 'Cosine Similarity',
        data: pairs.map((p) => p.similarity),
        backgroundColor: '#4f46e5',
        borderRadius: 5,
      },
    ],
  };

  const simOptions = {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      y: { beginAtZero: true, max: 1, ticks: { stepSize: 0.25 } },
      x: { grid: { display: false } },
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
          <div className="metric-label">Avg Adjacent Similarity</div>
          <div className="metric-value">{pct(coherence.avg_adjacent_similarity)}</div>
          <div className="metric-hint">Method: {coherence.embedding_method}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Coherence Alerts</div>
          <div className="metric-value">{coherence.alerts?.length || 0}</div>
        </div>
      </div>

      {coherence.alerts?.length > 0 && (
        <div className="section-block">
          <h4 className="section-heading">Alerts</h4>
          {coherence.alerts.map((alert, i) => (
            <div className="alert-card" key={i}>
              <strong>{alert.alert_type.replace('_', ' ')}:</strong> {alert.message}
              {alert.sentence_indices?.length > 0 && (
                <span>
                  {' '}
                  (Sentences: {alert.sentence_indices.map((n) => n + 1).join(', ')})
                </span>
              )}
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
                    <span className="chip chip-indigo" key={`${w}-${i}`}>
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

function TaskResponseTab({ taskResponse }) {
  return (
    <div>
      {taskResponse.off_topic_warning && (
        <div className="alert-card alert-danger" style={{ marginBottom: 16 }}>
          <strong>Off-topic warning:</strong> This essay has low alignment with the prompt. Review
          the prompt keywords and paragraph relevance below.
        </div>
      )}

      <div className="metrics-grid">
        <div className="metric-box">
          <div className="metric-label">Prompt Similarity</div>
          <div className="metric-value">{pct(taskResponse.prompt_essay_similarity)}</div>
          <div className="metric-hint">Method: {taskResponse.embedding_method}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Keyword Coverage</div>
          <div className="metric-value">{pct(taskResponse.keyword_coverage_ratio)}</div>
          <div className="metric-hint">
            {taskResponse.covered_keywords?.length || 0} / {taskResponse.prompt_keywords?.length || 0}{' '}
            keywords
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
          <span>Thesis Signal</span>
          <span className={`chip ${taskResponse.has_thesis_signal ? 'chip-emerald' : 'chip-amber'}`}>
            {taskResponse.has_thesis_signal ? 'Detected' : 'Missing'}
          </span>
        </div>
        <div className="check-pill">
          <span>Supporting Examples</span>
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

export default function ModuleTabs({ data }) {
  const [activeTab, setActiveTab] = useState('lexical');

  return (
    <section className="card">
      <div className="tabs-bar" role="tablist" aria-label="Detailed analysis modules">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            role="tab"
            type="button"
            aria-selected={activeTab === tab.id}
            className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div role="tabpanel">
        {activeTab === 'lexical' && <LexicalTab lexical={data.lexical} />}
        {activeTab === 'grammar' && <GrammarTab grammar={data.grammar} />}
        {activeTab === 'syntax' && <SyntaxTab syntax={data.syntax} />}
        {activeTab === 'coherence' && <CoherenceTab coherence={data.coherence} />}
        {activeTab === 'task_response' && <TaskResponseTab taskResponse={data.task_response} />}
      </div>
    </section>
  );
}
