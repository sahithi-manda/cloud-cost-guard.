const runtimeOrigin =
  typeof window !== "undefined" &&
  window.location.protocol.startsWith("http") &&
  window.location.port !== "5173" &&
  window.location.port !== "3000"
    ? window.location.origin
    : "http://127.0.0.1:8000";

const API_BASE = import.meta.env.VITE_API_BASE_URL || runtimeOrigin;

async function apiRequest(path, { method = "GET", token = null, body = null } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const resp = await fetch(`${API_BASE}${path}`, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

export const api = {
  register: (payload) => apiRequest("/auth/register", { method: "POST", body: payload }),
  login: (payload) => apiRequest("/auth/login", { method: "POST", body: payload }),
  listAccounts: (token) => apiRequest("/accounts", { token }),
  connectAccount: (token, payload) =>
    apiRequest("/accounts/connect", { method: "POST", token, body: payload }),
  syncPipeline: (token, payload) =>
    apiRequest("/pipeline/sync", { method: "POST", token, body: payload }),
  getDashboard: (token) => apiRequest("/dashboard", { token }),
  getNotificationSettings: (token) => apiRequest("/notifications/settings", { token }),
  updateNotificationSettings: (token, payload) =>
    apiRequest("/notifications/settings", { method: "PUT", token, body: payload }),
};
