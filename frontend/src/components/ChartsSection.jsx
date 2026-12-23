import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  RadialLinearScale,
  Tooltip,
} from 'chart.js';
import { Bar, Doughnut, Radar } from 'react-chartjs-2';

ChartJS.register(
  RadialLinearScale,
  PointElement,
  LineElement,
  Filler,
  ArcElement,
  CategoryScale,
  LinearScale,
  BarElement,
  Tooltip,
  Legend
);

const FONT_FAMILY = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

export default function ChartsSection({ data }) {
  const { scores } = data.band_prediction;
  const { syntax, grammar } = data;

  const radarData = {
    labels: [
      'Task Response',
      'Coherence & Cohesion',
      'Lexical Resource',
      'Grammatical Range',
    ],
    datasets: [
      {
        label: 'Estimated Band',
        data: [
          scores.task_response,
          scores.coherence_cohesion,
          scores.lexical_resource,
          scores.grammatical_range,
        ],
        backgroundColor: 'rgba(55, 48, 163, 0.16)',
        borderColor: '#3730a3',
        borderWidth: 2,
        pointBackgroundColor: '#3730a3',
        pointRadius: 4,
      },
    ],
  };

  const radarOptions = {
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      r: {
        min: 0,
        max: 9,
        ticks: { stepSize: 3, backdropColor: 'transparent', font: { family: FONT_FAMILY, size: 11 } },
        pointLabels: { font: { family: FONT_FAMILY, size: 11, weight: '600' }, color: '#334155' },
        grid: { color: '#e2e8f0' },
        angleLines: { color: '#e2e8f0' },
      },
    },
    plugins: {
      legend: { display: false },
    },
  };

  const structureData = {
    labels: ['Simple', 'Compound', 'Complex'],
    datasets: [
      {
        data: [syntax.simple_count, syntax.compound_count, syntax.complex_count],
        backgroundColor: ['#94a3b8', '#6366f1', '#312e81'],
        borderColor: '#ffffff',
        borderWidth: 2,
      },
    ],
  };

  const structureOptions = {
    responsive: true,
    maintainAspectRatio: false,
    cutout: '58%',
    plugins: {
      legend: {
        position: 'bottom',
        labels: { font: { family: FONT_FAMILY, size: 12 }, boxWidth: 12, padding: 12 },
      },
    },
  };

  const errorEntries = Object.entries(grammar.errors_by_category || {});
  const errorData = {
    labels: errorEntries.map(([k]) => k),
    datasets: [
      {
        label: 'Errors',
        data: errorEntries.map(([, v]) => v),
        backgroundColor: '#e11d48',
        borderRadius: 6,
      },
    ],
  };

  const errorOptions = {
    responsive: true,
    maintainAspectRatio: false,
    indexAxis: 'y',
    scales: {
      x: {
        beginAtZero: true,
        ticks: { precision: 0, font: { family: FONT_FAMILY, size: 11 } },
        grid: { color: '#f1f5f9' },
      },
      y: {
        ticks: { font: { family: FONT_FAMILY, size: 11 }, color: '#334155' },
        grid: { display: false },
      },
    },
    plugins: {
      legend: { display: false },
    },
  };

  return (
    <div className="charts-grid">
      <div className="card chart-card">
        <div>
          <h3 className="card-title">Criteria Profile</h3>
          <p className="card-subtitle">Estimated band scores across IELTS criteria (0–9).</p>
        </div>
        <div className="chart-wrap">
          <Radar data={radarData} options={radarOptions} />
        </div>
      </div>

      <div className="card chart-card">
        <div>
          <h3 className="card-title">Sentence Structure</h3>
          <p className="card-subtitle">Distribution of simple, compound, and complex sentences.</p>
        </div>
        <div className="chart-wrap">
          <Doughnut data={structureData} options={structureOptions} />
        </div>
      </div>

      <div className="card chart-card">
        <div>
          <h3 className="card-title">Grammar Errors by Category</h3>
          <p className="card-subtitle">Breakdown of detected language issues.</p>
        </div>
        {errorEntries.length > 0 ? (
          <div className="chart-wrap">
            <Bar data={errorData} options={errorOptions} />
          </div>
        ) : (
          <div className="empty-chart">No grammar errors detected in this essay.</div>
        )}
      </div>
    </div>
  );
}
