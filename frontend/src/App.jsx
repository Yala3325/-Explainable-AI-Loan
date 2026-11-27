
import { useState, useEffect } from "react";
import "./App.css";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
  PieChart,
  Pie,
  Legend,
} from "recharts";

const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

const initialForm = {
  no_of_dependents: 0,
  education: "Graduate",
  self_employed: "No",
  income_annum: 5000000,
  loan_amount: 15000000,
  loan_term: 10,
  cibil_score: 750,
  residential_assets_value: 5000000,
  commercial_assets_value: 2500000,
  luxury_assets_value: 2000000,
  bank_asset_value: 3000000,
};

// =====================================
// PROBABILITY AND RISK HELPERS
// =====================================

function getApprovalProbability(result) {
  const value = Number(
    result?.probability ?? result?.approval_probability
  );

  if (
    result?.probability == null &&
    result?.approval_probability == null
  ) {
    return null;
  }

  if (!Number.isFinite(value)) return null;

  return Math.min(100, Math.max(0, value));
}

function getRiskDetails(probability) {
  if (probability === null || probability === undefined) {
    return {
      category: "Not Available",
      message: "Risk information is not available.",
    };
  }

  if (probability >= 80) {
    return {
      category: "Low Risk",
      message:
        "The model assigns a high probability to loan approval. This is a project-defined probability category, not an independently validated credit-risk score.",
    };
  }

  if (probability >= 50) {
    return {
      category: "Medium Risk",
      message:
        "The model assigns a moderate probability to loan approval. Further assessment may be required.",
    };
  }

  return {
    category: "High Risk",
    message:
      "The model assigns a low probability to loan approval. Review the applicant information and model explanation.",
  };
}

function getRiskClass(riskCategory) {
  if (riskCategory === "Low Risk") return "low-risk";
  if (riskCategory === "Medium Risk") return "medium-risk";
  if (riskCategory === "High Risk") return "high-risk";
  return "unknown-risk";
}

function formatProbability(result) {
  const probability = getApprovalProbability(result);

  return probability === null
    ? "Not Available"
    : `${probability.toFixed(2)}%`;
}

function formatCurrency(value) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(value) || 0);
}

function formatCompactCurrency(value) {
  const number = Number(value) || 0;

  if (number >= 10000000) {
    return `₹${(number / 10000000).toFixed(1)} Cr`;
  }

  if (number >= 100000) {
    return `₹${(number / 100000).toFixed(1)} L`;
  }

  return formatCurrency(number);
}

function formatDate(dateValue) {
  if (!dateValue) return "Not available";

  const date = new Date(dateValue);

  if (Number.isNaN(date.getTime())) {
    return "Not available";
  }

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

async function readResponse(response, fallbackMessage) {
  let data = {};

  try {
    data = await response.json();
  } catch {
    throw new Error(fallbackMessage);
  }

  if (!response.ok) {
    throw new Error(data.detail || fallbackMessage);
  }

  return data;
}

// =====================================
// SECTION HEADING
// =====================================

function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  );
}

// =====================================
// SUMMARY CARD
// =====================================

function StatCard({ icon, label, value, note, color = "blue" }) {
  return (
    <article className={`stat-card stat-${color}`}>
      <div className="stat-card-top">
        <span className="stat-icon">{icon}</span>
        <span className="stat-label">{label}</span>
      </div>

      <h3>{value}</h3>

      {note && <p>{note}</p>}
    </article>
  );
}

// =====================================
// SHAP AND LIME CHART
// =====================================

function ExplanationChart({ title, description, data, icon }) {
  const chartData = (data || [])
    .map((item) => ({
      feature: item.feature,
      contribution: Number(item.contribution),
    }))
    .filter(
      (item) =>
        item.feature &&
        Number.isFinite(item.contribution)
    );

  if (chartData.length === 0) {
    return (
      <article className="panel-card explanation-card">
        <div className="panel-title">
          <span className="panel-icon">{icon}</span>
          <h3>{title}</h3>
        </div>

        <p className="empty-state">
          No explanation data available.
        </p>
      </article>
    );
  }

  return (
    <article className="panel-card explanation-card">
      <div className="panel-title">
        <span className="panel-icon">{icon}</span>

        <div>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
      </div>

      <div className="explanation-chart">
        <ResponsiveContainer width="100%" height={380}>
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{
              top: 8,
              right: 24,
              left: 12,
              bottom: 8,
            }}
          >
            <CartesianGrid
              stroke="#edf0f6"
              strokeDasharray="4 4"
              horizontal={false}
            />

            <XAxis
              type="number"
              tick={{ fill: "#8992a6", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />

            <YAxis
              type="category"
              dataKey="feature"
              width={145}
              tick={{ fill: "#606b80", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />

            <Tooltip
              contentStyle={{
                borderRadius: 12,
                border: "1px solid #e8ebf2",
                boxShadow: "0 8px 24px rgba(20,30,60,0.08)",
              }}
              formatter={(value) => [
                Number(value).toFixed(5),
                "Contribution",
              ]}
            />

            <ReferenceLine x={0} stroke="#aab2c2" />

            <Bar
              dataKey="contribution"
              barSize={17}
              radius={[0, 5, 5, 0]}
              animationDuration={900}
            >
              {chartData.map((item, index) => (
                <Cell
                  key={`${item.feature}-${index}`}
                  fill={
                    item.contribution >= 0
                      ? "#20a779"
                      : "#ee6577"
                  }
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-legend">
        <span>
          <i className="legend-dot positive-dot" />
          Supports approval
        </span>

        <span>
          <i className="legend-dot negative-dot" />
          Opposes approval
        </span>
      </div>
    </article>
  );
}

// =====================================
// DECISION REASONS
// =====================================

function DecisionReasons({ explanation, prediction }) {
  const shapData = explanation?.shap_explanation || [];
  const limeData = explanation?.lime_explanation || [];

  const source = shapData.length > 0 ? shapData : limeData;

  const reasons = source
    .map((item) => ({
      feature: item.feature,
      contribution: Number(item.contribution),
    }))
    .filter(
      (item) =>
        item.feature &&
        Number.isFinite(item.contribution) &&
        item.contribution !== 0
    );

  const approved = prediction === "Approved";

  const displayFeature = (feature) =>
    feature
      .replaceAll("_", " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());

  if (reasons.length === 0) {
    return (
      <article className="panel-card decision-reasons">
        <h3>Decision Reasons</h3>

        <p>
          No feature-level reasons are available for this prediction.
        </p>
      </article>
    );
  }

  const positiveReasons = reasons
    .filter((item) => item.contribution > 0)
    .sort((a, b) => b.contribution - a.contribution)
    .slice(0, 3);

  const negativeReasons = reasons
    .filter((item) => item.contribution < 0)
    .sort((a, b) => a.contribution - b.contribution)
    .slice(0, 3);

  const ReasonItem = ({ item, positive }) => (
    <div className="decision-reason-item">
      <span
        className={`decision-reason-icon ${
          positive ? "reason-positive" : "reason-negative"
        }`}
      >
        {positive ? "✓" : "!"}
      </span>

      <div className="decision-reason-content">
        <strong>{displayFeature(item.feature)}</strong>

        <p>
          {positive
            ? "This factor increased the model's support for loan approval."
            : "This factor decreased the model's support for loan approval."}
        </p>
      </div>

      <span
        className={`reason-value ${
          positive ? "positive" : "negative"
        }`}
      >
        {item.contribution > 0 ? "+" : ""}
        {item.contribution.toFixed(5)}
      </span>
    </div>
  );

  return (
    <article className="panel-card decision-reasons">
      <div className="panel-title">
        <span className="panel-icon">✧</span>

        <div>
          <h3>Why Was This Loan {prediction}?</h3>
          <p>
            Important factors influencing the machine-learning decision.
          </p>
        </div>
      </div>

      <div
        className={`decision-summary ${
          approved ? "summary-approved" : "summary-rejected"
        }`}
      >
        <strong>
          {approved
            ? "Predicted outcome: Approved"
            : "Predicted outcome: Rejected"}
        </strong>

        <p>
          {approved
            ? "The model predicted approval based on the combined influence of the applicant's information."
            : "The model predicted rejection because the combined influence of the applicant's information did not sufficiently support approval."}
        </p>
      </div>

      {positiveReasons.length > 0 && (
        <div className="decision-group">
          <h4 className="positive-heading">
            ✓ Factors supporting approval
          </h4>

          {positiveReasons.map((item, index) => (
            <ReasonItem
              key={`positive-${item.feature}-${index}`}
              item={item}
              positive={true}
            />
          ))}
        </div>
      )}

      {negativeReasons.length > 0 && (
        <div className="decision-group">
          <h4 className="negative-heading">
            ! Factors opposing approval
          </h4>

          {negativeReasons.map((item, index) => (
            <ReasonItem
              key={`negative-${item.feature}-${index}`}
              item={item}
              positive={false}
            />
          ))}
        </div>
      )}

      <div className="decision-method-note">
        Explanation source: {shapData.length > 0 ? "SHAP" : "LIME"}

        <p>
          Positive contributions support the Approved class, while
          negative contributions oppose it. These are model explanations,
          not guaranteed reasons a real bank would approve or reject
          an application.
        </p>
      </div>
    </article>
  );
}

// =====================================
// ANALYTICS CHARTS
// =====================================

function AnalyticsCharts({ analytics }) {
  const predictionData = [
    {
      name: "Approved",
      value: Number(analytics.approved) || 0,
    },
    {
      name: "Rejected",
      value: Number(analytics.rejected) || 0,
    },
  ];

  const riskData = [
    {
      name: "Low Risk",
      value: Number(
        analytics.risk_distribution?.["Low Risk"]
      ) || 0,
    },
    {
      name: "Medium Risk",
      value: Number(
        analytics.risk_distribution?.["Medium Risk"]
      ) || 0,
    },
    {
      name: "High Risk",
      value: Number(
        analytics.risk_distribution?.["High Risk"]
      ) || 0,
    },
  ];

  return (
    <div className="analytics-charts-grid">
      <article className="panel-card">
        <div className="panel-title">
          <div>
            <h3>Approval Overview</h3>
            <p>Approved and rejected applications</p>
          </div>

          <span className="panel-icon">▥</span>
        </div>

        <ResponsiveContainer width="100%" height={290}>
          <BarChart
            data={predictionData}
            margin={{
              top: 20,
              right: 12,
              left: -15,
              bottom: 0,
            }}
          >
            <CartesianGrid
              stroke="#edf0f6"
              strokeDasharray="4 4"
              vertical={false}
            />

            <XAxis
              dataKey="name"
              tick={{ fill: "#7d879b", fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />

            <YAxis
              allowDecimals={false}
              tick={{ fill: "#7d879b", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />

            <Tooltip />

            <Bar
              dataKey="value"
              name="Applications"
              radius={[8, 8, 0, 0]}
              maxBarSize={65}
              animationDuration={900}
            >
              <Cell fill="#20a779" />
              <Cell fill="#ee6577" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </article>

      <article className="panel-card">
        <div className="panel-title">
          <div>
            <h3>Risk Distribution</h3>
            <p>Applications grouped by risk category</p>
          </div>

          <span className="panel-icon">◉</span>
        </div>

        <ResponsiveContainer width="100%" height={290}>
          <PieChart>
            <Pie
              data={riskData}
              dataKey="value"
              nameKey="name"
              cx="50%"
              cy="45%"
              innerRadius={63}
              outerRadius={100}
              paddingAngle={4}
              stroke="none"
              animationDuration={900}
            >
              <Cell fill="#20a779" />
              <Cell fill="#f2ad45" />
              <Cell fill="#ee6577" />
            </Pie>

            <Tooltip />

            <Legend
              verticalAlign="bottom"
              iconType="circle"
            />
          </PieChart>
        </ResponsiveContainer>
      </article>
    </div>
  );
}

// =====================================
// MAIN APPLICATION
// =====================================

function App() {
  const [form, setForm] = useState(initialForm);

  const [prediction, setPrediction] = useState(null);
  const [explanation, setExplanation] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  const [analytics, setAnalytics] = useState(null);
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [analyticsError, setAnalyticsError] = useState("");

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const approvedCount = history.filter(
    (item) => item.prediction === "Approved"
  ).length;

  const rejectedCount = history.filter(
    (item) => item.prediction === "Rejected"
  ).length;

  const approvalProbability = getApprovalProbability(prediction);

  const riskDetails = getRiskDetails(approvalProbability);

  // =====================================
  // FETCH HISTORY
  // =====================================

  const fetchHistory = async () => {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await fetch(`${API_URL}/history`);

      const data = await readResponse(
        response,
        "Unable to fetch prediction history"
      );

      setHistory(data.history || []);
    } catch (err) {
      setHistoryError(
        err.message || "Unable to connect to history API"
      );
    } finally {
      setHistoryLoading(false);
    }
  };

  // =====================================
  // FETCH ANALYTICS
  // =====================================

  const fetchAnalytics = async () => {
    setAnalyticsLoading(true);
    setAnalyticsError("");

    try {
      const response = await fetch(`${API_URL}/analytics`);

      const data = await readResponse(
        response,
        "Unable to fetch analytics"
      );

      setAnalytics(data);
    } catch (err) {
      setAnalyticsError(
        err.message || "Unable to connect to analytics API"
      );
    } finally {
      setAnalyticsLoading(false);
    }
  };

  // =====================================
  // LOAD DATA ON STARTUP
  // =====================================

  useEffect(() => {
    fetchHistory();
    fetchAnalytics();
  }, []);

  // =====================================
  // FORM INPUT CHANGES
  // =====================================

  const handleChange = (event) => {
    const { name, value } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]:
        name === "education" || name === "self_employed"
          ? value
          : Number(value),
    }));
  };

  // =====================================
  // SUBMIT APPLICATION
  // =====================================

  const handleSubmit = async (event) => {
    event.preventDefault();

    setLoading(true);
    setError("");
    setPrediction(null);
    setExplanation(null);

    try {
      const predictionResponse = await fetch(
        `${API_URL}/predict`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(form),
        }
      );

      const predictionData = await readResponse(
        predictionResponse,
        "Prediction failed"
      );

      if (
        !predictionData.prediction ||
        !["Approved", "Rejected"].includes(
          predictionData.prediction
        )
      ) {
        throw new Error(
          "The backend returned an invalid prediction."
        );
      }

      setPrediction(predictionData);

      await Promise.all([
        fetchHistory(),
        fetchAnalytics(),
      ]);

      // FETCH SHAP AND LIME EXPLANATIONS

      try {
        const explanationResponse = await fetch(
          `${API_URL}/explain`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify(form),
          }
        );

        const explanationData = await readResponse(
          explanationResponse,
          "Explanation could not be generated"
        );

        setExplanation(explanationData);
      } catch (explanationError) {
        console.error(
          "Explanation error:",
          explanationError
        );

        setExplanation(null);
      }

      // SCROLL TO RESULT

      setTimeout(() => {
        document
          .getElementById("prediction-result")
          ?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          });
      }, 100);
    } catch (err) {
      setError(
        err.message || "Unable to connect to backend"
      );
    } finally {
      setLoading(false);
    }
  };

  // =====================================
  // NAVIGATION
  // =====================================

  const navigateTo = (id) => {
    setMobileMenuOpen(false);

    document.getElementById(id)?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  };

  const refreshAll = () => {
    fetchHistory();
    fetchAnalytics();
  };

  // =====================================
  // MAIN UI
  // =====================================

  return (
    <div className="app-shell">

      {mobileMenuOpen && (
        <button
          className="mobile-overlay"
          aria-label="Close navigation menu"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* SIDEBAR */}

      <aside
        className={`sidebar ${
          mobileMenuOpen ? "sidebar-open" : ""
        }`}
      >
        <div className="brand">
          <div className="brand-logo">L</div>

          <div>
            <strong>LoanWise</strong>
            <span>INTELLIGENCE PLATFORM</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="sidebar-nav">
          <button
            className="nav-link active"
            onClick={() => navigateTo("overview")}
          >
            <span>▦</span> Overview
          </button>

          <button
            className="nav-link"
            onClick={() => navigateTo("application")}
          >
            <span>＋</span> Loan Prediction
          </button>

          <button
            className="nav-link"
            onClick={() => navigateTo("explanations")}
          >
            <span>✧</span> AI Explainability
          </button>

          <button
            className="nav-link"
            onClick={() => navigateTo("history")}
          >
            <span>▤</span> Application History
          </button>

          <button
            className="nav-link"
            onClick={() => navigateTo("analytics")}
          >
            <span>◷</span> Analytics
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-help-icon">✦</div>

          <strong>AI-powered decisions</strong>

          <p>
            Understand every prediction with explainable AI.
          </p>

          <span className="sidebar-version">
            FINAL YEAR AIML PROJECT · 2026
          </span>
        </div>
      </aside>

      {/* MAIN AREA */}

      <div className="main-area">

        {/* TOP NAVIGATION */}

        <header className="topbar">
          <button
            className="mobile-menu-button"
            onClick={() =>
              setMobileMenuOpen(!mobileMenuOpen)
            }
            aria-label="Toggle navigation"
          >
            ☰
          </button>

          <div className="breadcrumb">
            Workspace <span>/</span>{" "}
            <strong>Dashboard</strong>
          </div>

          <div className="topbar-right">
            <span className="system-indicator">
              <i /> AI SYSTEM
            </span>

            <div className="profile-avatar">AI</div>
          </div>
        </header>

        <main className="dashboard-content">

          {/* OVERVIEW */}

          <section id="overview" className="page-section">
            <div className="welcome-row">
              <div>
                <span className="eyebrow">
                  LOAN INTELLIGENCE DASHBOARD
                </span>

                <h1>Good day! Welcome back.</h1>

                <p>
                  Monitor applications, predict outcomes and
                  understand AI decisions.
                </p>
              </div>

              <button
                className="primary-button"
                onClick={() => navigateTo("application")}
              >
                <span>＋</span> New Application
              </button>
            </div>

            <div className="overview-banner">
              <div className="banner-content">
                <span className="banner-tag">
                  SMART DECISION SUPPORT
                </span>

                <h2>
                  Smarter loan decisions.
                  <br />
                  Clearer AI explanations.
                </h2>

                <p>
                  Analyze applicant information using machine
                  learning and understand the factors behind
                  every prediction.
                </p>

                <button
                  className="banner-button"
                  onClick={() => navigateTo("application")}
                >
                  Analyze an application <span>→</span>
                </button>
              </div>

              <div className="banner-art" aria-hidden="true">
                <div className="art-circle art-circle-one" />
                <div className="art-circle art-circle-two" />

                <div className="art-document">
                  <div className="art-document-icon">✓</div>
                  <div className="art-line art-line-long" />
                  <div className="art-line" />
                  <div className="art-line art-line-short" />

                  <div className="art-chart-bars">
                    <i />
                    <i />
                    <i />
                    <i />
                    <i />
                  </div>

                  <span>AI ANALYSIS</span>
                </div>

                <div className="art-floating-check">✓</div>
              </div>
            </div>

            <SectionHeading
              eyebrow="PERFORMANCE SNAPSHOT"
              title="Application overview"
              description="A quick look at your saved loan prediction records."
              action={
                <button
                  className="text-button"
                  onClick={refreshAll}
                >
                  ↻ Refresh data
                </button>
              }
            />

            {analyticsError && (
              <div className="error-message">
                {analyticsError}
              </div>
            )}

            <div className="stats-grid">
              <StatCard
                icon="▤"
                label="Total Applications"
                value={
                  analytics
                    ? analytics.total_applications
                    : history.length
                }
                note="Saved prediction records"
                color="blue"
              />

              <StatCard
                icon="✓"
                label="Approved Applications"
                value={
                  analytics
                    ? analytics.approved
                    : approvedCount
                }
                note="Predicted as approved"
                color="green"
              />

              <StatCard
                icon="×"
                label="Rejected Applications"
                value={
                  analytics
                    ? analytics.rejected
                    : rejectedCount
                }
                note="Predicted as rejected"
                color="red"
              />

              <StatCard
                icon="◷"
                label="Approval Rate"
                value={
                  analytics &&
                  Number.isFinite(
                    Number(analytics.approval_rate)
                  )
                    ? `${Number(
                        analytics.approval_rate
                      ).toFixed(2)}%`
                    : "—"
                }
                note="Based on saved predictions"
                color="purple"
              />
            </div>
          </section>

          {/* ANALYTICS */}

          <section id="analytics" className="page-section">
            <SectionHeading
              eyebrow="DATA INSIGHTS"
              title="Analytics & performance"
              description="Visual summaries of application outcomes and risk categories."
              action={
                <button
                  className="secondary-button"
                  onClick={fetchAnalytics}
                  disabled={analyticsLoading}
                >
                  {analyticsLoading
                    ? "Refreshing..."
                    : "↻ Refresh"}
                </button>
              }
            />

            {analyticsLoading && !analytics && (
              <div className="panel-card empty-state">
                Loading analytics...
              </div>
            )}

            {analytics && (
              <AnalyticsCharts analytics={analytics} />
            )}

            {!analytics &&
              !analyticsLoading &&
              !analyticsError && (
                <div className="panel-card empty-state">
                  Analytics will appear when data is available.
                </div>
              )}
          </section>

          {/* APPLICATION FORM */}

          <section id="application" className="page-section">
            <SectionHeading
              eyebrow="NEW APPLICATION"
              title="Loan prediction"
              description="Enter applicant details to generate a machine-learning prediction."
            />

            <form
              className="panel-card application-form"
              onSubmit={handleSubmit}
            >
              <div className="form-intro">
                <div className="form-intro-icon">＋</div>

                <div>
                  <h3>Applicant information</h3>

                  <p>
                    Complete all required fields to analyze
                    this application.
                  </p>
                </div>
              </div>

              <div className="form-section-title">
                <span>01</span>

                <div>
                  <h3>Personal information</h3>
                  <p>
                    Basic applicant details and employment status
                  </p>
                </div>
              </div>

              <div className="form-grid">
                <div className="form-group">
                  <label htmlFor="dependents">
                    Number of dependents
                  </label>

                  <input
                    id="dependents"
                    type="number"
                    name="no_of_dependents"
                    min="0"
                    value={form.no_of_dependents}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="education">Education</label>

                  <select
                    id="education"
                    name="education"
                    value={form.education}
                    onChange={handleChange}
                  >
                    <option value="Graduate">Graduate</option>
                    <option value="Not Graduate">
                      Not Graduate
                    </option>
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="self-employed">
                    Self employed
                  </label>

                  <select
                    id="self-employed"
                    name="self_employed"
                    value={form.self_employed}
                    onChange={handleChange}
                  >
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="cibil">CIBIL score</label>

                  <input
                    id="cibil"
                    type="number"
                    name="cibil_score"
                    min="300"
                    max="900"
                    value={form.cibil_score}
                    onChange={handleChange}
                    required
                  />

                  <small>
                    Enter a score between 300 and 900.
                  </small>
                </div>
              </div>

              <div className="form-section-title">
                <span>02</span>

                <div>
                  <h3>Financial information</h3>
                  <p>
                    Income, requested loan and repayment period
                  </p>
                </div>
              </div>

              <div className="form-grid">
                <div className="form-group">
                  <label htmlFor="income">
                    Annual income (₹)
                  </label>

                  <input
                    id="income"
                    type="number"
                    name="income_annum"
                    min="1"
                    value={form.income_annum}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="loan">Loan amount (₹)</label>

                  <input
                    id="loan"
                    type="number"
                    name="loan_amount"
                    min="1"
                    value={form.loan_amount}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="term">
                    Loan term (years)
                  </label>

                  <input
                    id="term"
                    type="number"
                    name="loan_term"
                    min="1"
                    value={form.loan_term}
                    onChange={handleChange}
                    required
                  />
                </div>
              </div>

              <div className="form-section-title">
                <span>03</span>

                <div>
                  <h3>Asset information</h3>
                  <p>
                    Applicant's declared asset values
                  </p>
                </div>
              </div>

              <div className="form-grid">
                <div className="form-group">
                  <label htmlFor="residential">
                    Residential assets (₹)
                  </label>

                  <input
                    id="residential"
                    type="number"
                    name="residential_assets_value"
                    min="0"
                    value={form.residential_assets_value}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="commercial">
                    Commercial assets (₹)
                  </label>

                  <input
                    id="commercial"
                    type="number"
                    name="commercial_assets_value"
                    min="0"
                    value={form.commercial_assets_value}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="luxury">
                    Luxury assets (₹)
                  </label>

                  <input
                    id="luxury"
                    type="number"
                    name="luxury_assets_value"
                    min="0"
                    value={form.luxury_assets_value}
                    onChange={handleChange}
                    required
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="bank-assets">
                    Bank assets (₹)
                  </label>

                  <input
                    id="bank-assets"
                    type="number"
                    name="bank_asset_value"
                    min="0"
                    value={form.bank_asset_value}
                    onChange={handleChange}
                    required
                  />
                </div>
              </div>

              <div className="form-submit-row">
                <p>
                  <span>ⓘ</span> Check all details before submitting.
                </p>

                <button
                  type="submit"
                  className="primary-button predict-submit"
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <span className="button-spinner" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      Predict & explain decision <span>→</span>
                    </>
                  )}
                </button>
              </div>

              {error && (
                <div className="error-message">{error}</div>
              )}
            </form>
          </section>

          {/* PREDICTION RESULT */}

          {prediction && (
            <section
              id="prediction-result"
              className="page-section result-section"
            >
              <SectionHeading
                eyebrow="MODEL OUTPUT"
                title="Prediction result"
                description="The machine-learning model has analyzed the submitted application."
              />

              <div className="panel-card result-panel">
                <div className="result-main">
                  <div
                    className={`result-symbol ${
                      prediction.prediction === "Approved"
                        ? "result-approved"
                        : "result-rejected"
                    }`}
                  >
                    {prediction.prediction === "Approved"
                      ? "✓"
                      : "×"}
                  </div>

                  <div>
                    <span className="eyebrow">
                      PREDICTED OUTCOME
                    </span>

                    <h2
                      className={
                        prediction.prediction === "Approved"
                          ? "approved"
                          : "rejected"
                      }
                    >
                      {prediction.prediction}
                    </h2>

                    <p>
                      {prediction.message ||
                        "Prediction completed."}
                    </p>
                  </div>
                </div>

                <div className="result-metrics">
                  <div>
                    <span>Model approval probability</span>

                    <strong>
                      {approvalProbability !== null
                        ? `${approvalProbability.toFixed(2)}%`
                        : "Not Available"}
                    </strong>
                  </div>

                  <div>
                    <span>Risk classification</span>

                    <strong>
                      <span
                        className={`risk-badge ${getRiskClass(
                          riskDetails.category
                        )}`}
                      >
                        {riskDetails.category}
                      </span>
                    </strong>
                  </div>
                </div>

                <div
                  className={`risk-explanation ${getRiskClass(
                    riskDetails.category
                  )}`}
                >
                  <strong>Risk assessment</strong>

                  <p>{riskDetails.message}</p>
                </div>

                <p className="disclaimer">
                  This result is a machine-learning prediction,
                  not an actual bank approval. Risk categories
                  use project-defined probability thresholds.
                </p>
              </div>
            </section>
          )}

          {/* AI EXPLAINABILITY */}

          {explanation && prediction && (
            <section
              id="explanations"
              className="page-section"
            >
              <SectionHeading
                eyebrow="MODEL TRANSPARENCY"
                title="AI explainability"
                description="Understand why the model predicted approval or rejection."
              />

              <div className="explainability-note">
                <span>✧</span>

                <p>
                  SHAP and LIME provide different views of feature
                  contributions. Positive contributions support
                  the Approved class; negative contributions oppose it.
                </p>
              </div>

              <DecisionReasons
                explanation={explanation}
                prediction={prediction.prediction}
              />

              <div className="explanations-grid">
                <ExplanationChart
                  icon="✧"
                  title="SHAP feature contributions"
                  description="Feature contributions for this prediction."
                  data={explanation.shap_explanation}
                />

                <ExplanationChart
                  icon="⌁"
                  title="LIME local explanations"
                  description="Local explanation of the submitted applicant's prediction."
                  data={explanation.lime_explanation}
                />
              </div>
            </section>
          )}

          {/* HISTORY */}

          <section id="history" className="page-section">
            <SectionHeading
              eyebrow="SAVED RECORDS"
              title="Application history"
              description="Review previously submitted loan prediction records."
              action={
                <button
                  className="secondary-button"
                  onClick={fetchHistory}
                  disabled={historyLoading}
                >
                  {historyLoading
                    ? "Refreshing..."
                    : "↻ Refresh"}
                </button>
              }
            />

            <div className="history-mini-stats">
              <div>
                <span>Total records</span>
                <strong>{history.length}</strong>
              </div>

              <div>
                <span>Approved</span>
                <strong className="approved">
                  {approvedCount}
                </strong>
              </div>

              <div>
                <span>Rejected</span>
                <strong className="rejected">
                  {rejectedCount}
                </strong>
              </div>
            </div>

            {historyError && (
              <div className="error-message">
                {historyError}
              </div>
            )}

            <div className="panel-card history-panel">
              <div className="history-table-wrap">
                <table className="history-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Annual income</th>
                      <th>Loan amount</th>
                      <th>CIBIL</th>
                      <th>Prediction</th>
                      <th>Probability</th>
                      <th>Risk</th>
                      <th>Date</th>
                    </tr>
                  </thead>

                  <tbody>
                    {historyLoading &&
                      history.length === 0 && (
                        <tr>
                          <td colSpan="8" className="table-empty">
                            Loading prediction history...
                          </td>
                        </tr>
                      )}

                    {!historyLoading &&
                      history.length === 0 &&
                      !historyError && (
                        <tr>
                          <td colSpan="8" className="table-empty">
                            No records found. Submit your first
                            loan application.
                          </td>
                        </tr>
                      )}

                    {history.map((record) => {
                      const recordProbability =
                        getApprovalProbability(record);

                      const recordRisk =
                        getRiskDetails(recordProbability);

                      return (
                        <tr key={record.id}>
                          <td className="record-id">
                            #{record.id}
                          </td>

                          <td>
                            {formatCompactCurrency(
                              record.income_annum
                            )}
                          </td>

                          <td>
                            {formatCompactCurrency(
                              record.loan_amount
                            )}
                          </td>

                          <td>{record.cibil_score}</td>

                          <td>
                            <span
                              className={`status-pill ${
                                record.prediction === "Approved"
                                  ? "status-approved"
                                  : "status-rejected"
                              }`}
                            >
                              {record.prediction}
                            </span>
                          </td>

                          <td>
                            {formatProbability(record)}
                          </td>

                          <td>
                            <span
                              className={`risk-badge ${getRiskClass(
                                recordRisk.category
                              )}`}
                            >
                              {recordRisk.category}
                            </span>
                          </td>

                          <td>
                            {formatDate(record.created_at)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="history-footer">
                <span>
                  Showing {history.length} saved record(s)
                </span>

                <span>
                  Data retrieved from the FastAPI backend
                </span>
              </div>
            </div>
          </section>

          {/* FOOTER */}

          <footer className="dashboard-footer">
            <div>
              <strong>LoanWise</strong>

              <span>
                Explainable AI Loan Approval Decision Support System
              </span>
            </div>

            <p>Final Year AIML Project · 2026</p>
          </footer>
        </main>
      </div>
    </div>
  );
}

export default App;
