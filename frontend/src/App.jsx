import React, { useEffect, useState } from "react";
import { api } from "./api";
import { ForecastChart } from "./components/ForecastChart";

function StatusBadge({ status }) {
  const norm = String(status || "").toLowerCase();
  return <span className={`badge badge-${norm}`}>{status}</span>;
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem("ccg_token") || "");
  const [authMode, setAuthMode] = useState("login");
  const [email, setEmail] = useState("sahithi@example.com");
  const [fullName, setFullName] = useState("Sahithi Manda");
  const [password, setPassword] = useState("cloudcost123");

  const [dashboard, setDashboard] = useState(null);
  const [accounts, setAccounts] = useState([]);
  const [notif, setNotif] = useState({
    email_enabled: true,
    email_address: "",
    slack_enabled: false,
    slack_webhook_url: "",
    telegram_enabled: false,
    telegram_chat_id: "",
    min_severity: "medium",
  });
  const [accountForm, setAccountForm] = useState({
    aws_account_id: "123456789012",
    account_alias: "aws-student-free",
    role_arn: "arn:aws:iam::123456789012:role/CloudCostGuardReadOnly",
    free_tier_type: "12_month_free",
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");

  async function refreshAll(activeToken = token) {
    if (!activeToken) return;
    setBusy(true);
    setError("");
    try {
      const [dash, accts, settings] = await Promise.all([
        api.getDashboard(activeToken),
        api.listAccounts(activeToken),
        api.getNotificationSettings(activeToken),
      ]);
      setDashboard(dash);
      setAccounts(accts);
      setNotif(settings);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    if (token) {
      refreshAll(token);
    }
  }, [token]);

  async function handleAuth(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const res =
        authMode === "register"
          ? await api.register({ email, full_name: fullName, password })
          : await api.login({ email, password });
      localStorage.setItem("ccg_token", res.access_token);
      setToken(res.access_token);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleConnectAndSync(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    setToast("");
    try {
      const acct = await api.connectAccount(token, accountForm);
      const sync = await api.syncPipeline(token, {
        cloud_account_id: acct.id,
        use_demo_data: true,
        days: 14,
      });
      setToast(
        `Synced ${sync.records_ingested} daily snapshots (${sync.alerts_generated} alerts detected).`
      );
      await refreshAll(token);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSyncExisting(accountId) {
    setBusy(true);
    setError("");
    setToast("");
    try {
      const sync = await api.syncPipeline(token, {
        cloud_account_id: accountId,
        use_demo_data: true,
        days: 14,
      });
      setToast(`Re-synced account: ${sync.alerts_generated} alert(s), risk tier ${sync.risk_tier}.`);
      await refreshAll(token);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveNotifs(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api.updateNotificationSettings(token, {
        email_enabled: Boolean(notif.email_enabled),
        email_address: notif.email_address || null,
        slack_enabled: Boolean(notif.slack_enabled),
        slack_webhook_url: notif.slack_webhook_url || null,
        telegram_enabled: Boolean(notif.telegram_enabled),
        telegram_chat_id: notif.telegram_chat_id || null,
        min_severity: notif.min_severity,
      });
      setToast("Notification preferences saved.");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  function logout() {
    localStorage.removeItem("ccg_token");
    setToken("");
    setDashboard(null);
  }

  if (!token) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <h1>Cloud Cost Guard</h1>
          <p className="subtitle">
            AWS Free Tier Exhaustion Forecasting, Anomaly Detection & FinOps Intelligence
          </p>
          {error && <div className="banner banner-error">{error}</div>}
          <form onSubmit={handleAuth} className="stack">
            {authMode === "register" && (
              <label>
                Full Name
                <input value={fullName} onChange={(e) => setFullName(e.target.value)} required />
              </label>
            )}
            <label>
              Email
              <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
            </label>
            <label>
              Password
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
              />
            </label>
            <button type="submit" disabled={busy}>
              {busy ? "Please wait..." : authMode === "register" ? "Create Account" : "Sign In"}
            </button>
          </form>
          <button
            type="button"
            className="link-btn"
            onClick={() => setAuthMode(authMode === "login" ? "register" : "login")}
          >
            {authMode === "login" ? "Need an account? Register" : "Already registered? Sign In"}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>Cloud Cost Guard</h1>
          <span className="subtitle">
            ML Engine Status: <strong>{dashboard?.ml_service_status || "checking..."}</strong>
          </span>
        </div>
        <div className="actions">
          {accounts[0] && (
            <button type="button" onClick={() => handleSyncExisting(accounts[0].id)} disabled={busy}>
              {busy ? "Syncing..." : "Sync Usage"}
            </button>
          )}
          <button type="button" className="secondary" onClick={logout}>
            Sign Out
          </button>
        </div>
      </header>

      {error && <div className="banner banner-error">{error}</div>}
      {toast && <div className="banner banner-ok">{toast}</div>}

      <section className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Observed Spend</span>
          <strong className="kpi-value">${dashboard?.total_spend_usd ?? 0}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Peak Free Tier Used</span>
          <strong className="kpi-value">{dashboard?.overall_utilization_pct ?? 0}%</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Predicted Exhaustion</span>
          <strong className="kpi-value">
            {dashboard?.predicted_exhaustion_days != null
              ? `${dashboard.predicted_exhaustion_days} days`
              : "Safe"}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">ML Risk Score</span>
          <strong className="kpi-value">
            {dashboard?.risk_score ?? 0}/100 ({dashboard?.risk_tier || "low"})
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Est. Monthly Savings</span>
          <strong className="kpi-value">${dashboard?.estimated_monthly_savings_usd ?? 0}</strong>
        </div>
      </section>

      <div className="main-grid">
        <section className="panel wide">
          <h2>Daily Spend & 7-Day ARIMA Forecast</h2>
          <ForecastChart
            history={dashboard?.daily_spend_trend || []}
            forecast={dashboard?.cost_forecast || []}
          />
          {dashboard?.cost_forecast_explanation && (
            <p className="xai-note">{dashboard.cost_forecast_explanation}</p>
          )}
        </section>

        <section className="panel">
          <h2>Free Tier Exhaustion Trackers</h2>
          <div className="stack">
            {(dashboard?.free_tier_forecasts || []).map((item) => (
              <div key={item.service} className="quota-row">
                <div className="row-head">
                  <strong>{item.service}</strong>
                  <StatusBadge status={item.status} />
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.min(100, item.utilization_pct || 0)}%` }}
                  />
                </div>
                <small>{item.alert_message}</small>
              </div>
            ))}
            {(!dashboard || dashboard.free_tier_forecasts.length === 0) && (
              <p className="muted">No service quota forecasts yet.</p>
            )}
          </div>
        </section>

        <section className="panel">
          <h2>Connect Read-Only AWS Account</h2>
          <form onSubmit={handleConnectAndSync} className="stack">
            <label>
              AWS Account ID (12 digits)
              <input
                value={accountForm.aws_account_id}
                onChange={(e) => setAccountForm({ ...accountForm, aws_account_id: e.target.value })}
              />
            </label>
            <label>
              Account Alias
              <input
                value={accountForm.account_alias}
                onChange={(e) => setAccountForm({ ...accountForm, account_alias: e.target.value })}
              />
            </label>
            <label>
              Read-Only IAM Role ARN
              <input
                value={accountForm.role_arn}
                onChange={(e) => setAccountForm({ ...accountForm, role_arn: e.target.value })}
              />
            </label>
            <button type="submit" disabled={busy}>
              Connect & Run First Sync
            </button>
          </form>
        </section>

        <section className="panel">
          <h2>Active Alerts ({dashboard?.active_alerts_count ?? 0})</h2>
          <div className="stack">
            {(dashboard?.alerts || []).slice(0, 6).map((alert) => (
              <div key={alert.id} className="item-card">
                <div className="row-head">
                  <strong>{alert.title}</strong>
                  <StatusBadge status={alert.severity} />
                </div>
                <p>{alert.message}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <h2>FinOps Recommendations ({dashboard?.recommendations_count ?? 0})</h2>
          <div className="stack">
            {(dashboard?.recommendations || []).slice(0, 5).map((rec) => (
              <div key={rec.id} className="item-card">
                <div className="row-head">
                  <strong>
                    {rec.service}: {rec.title}
                  </strong>
                  <StatusBadge status={rec.severity} />
                </div>
                <p>{rec.explanation}</p>
                <small>
                  Action: {rec.action} | Est. Savings:{" "}
                  {rec.savings_estimated ? `$${rec.estimated_monthly_savings_usd}/mo` : "Billing delayed"}
                </small>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <h2>Alert Notifications</h2>
          <form onSubmit={handleSaveNotifs} className="stack">
            <label className="checkbox">
              <input
                type="checkbox"
                checked={Boolean(notif.email_enabled)}
                onChange={(e) => setNotif({ ...notif, email_enabled: e.target.checked })}
              />
              Enable Email Alerts
            </label>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={Boolean(notif.slack_enabled)}
                onChange={(e) => setNotif({ ...notif, slack_enabled: e.target.checked })}
              />
              Enable Slack Webhook
            </label>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={Boolean(notif.telegram_enabled)}
                onChange={(e) => setNotif({ ...notif, telegram_enabled: e.target.checked })}
              />
              Enable Telegram Bot Alerts
            </label>
            <label>
              Minimum Severity
              <select
                value={notif.min_severity || "medium"}
                onChange={(e) => setNotif({ ...notif, min_severity: e.target.value })}
              >
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="critical">Critical</option>
              </select>
            </label>
            <button type="submit" disabled={busy}>
              Save Alert Preferences
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
