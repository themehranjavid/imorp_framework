import type { GraphData, OptimizationRun, PairCandidate, ProjectSummary, Requirement } from '../types';

const BASE = '/api';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'خطای ارتباط با سرور');
  }
  return res.json() as Promise<T>;
}

export const api = {
  listProjects: () => request<ProjectSummary[]>('/projects'),
  createProject: (name: string, description: string, data_source: 'real' | 'synthetic' = 'real') =>
    request<{ id: number; name: string }>('/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description, data_source }),
    }),
  createSyntheticProject: (n_reqs: number, seed: number) =>
    request<{ id: number; name: string }>('/projects/synthetic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ n_reqs, seed }),
    }),
  getRequirements: (pid: number, q = '') =>
    request<Requirement[]>(`/projects/${pid}/requirements?q=${encodeURIComponent(q)}`),
  addRequirement: (pid: number, req: Requirement) =>
    request(`/projects/${pid}/requirements`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),
  updateRequirement: (pid: number, reqId: string, req: Requirement) =>
    request(`/projects/${pid}/requirements/${encodeURIComponent(reqId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }),
  deleteRequirement: (pid: number, reqId: string) =>
    request(`/projects/${pid}/requirements/${encodeURIComponent(reqId)}`, { method: 'DELETE' }),
  importFile: async (pid: number, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return request<{ status: string; count: number }>(`/projects/${pid}/import`, {
      method: 'POST',
      body: fd,
    });
  },
  getGraphs: (pid: number) => request<GraphData>(`/projects/${pid}/graphs`),
  getPreferences: (pid: number) => request<{ history: any[]; edges: any[]; conflicts: string[][]; total_asked: number }>(`/projects/${pid}/preferences`),
  addPreference: (pid: number, payload: { req_a: string; req_b: string; decision: string; confidence: number }) =>
    request<{ has_conflict: boolean; conflicts: string[][] }>(`/projects/${pid}/preferences`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  resolveConflict: (pid: number, source: string, target: string) =>
    request(`/projects/${pid}/preferences/resolve-conflict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source, target }),
    }),
  getNextPairs: (pid: number, criterion = 'information_gain') =>
    request<PairCandidate[]>(`/projects/${pid}/next-pair?criterion=${criterion}&top_k=5`),
  runOptimization: (pid: number, config: Record<string, unknown>) =>
    request<OptimizationRun>(`/projects/${pid}/optimize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),
  listRuns: (pid: number) => request<OptimizationRun[]>(`/projects/${pid}/runs`),
  getExperimentResults: () => request<any[]>('/experiments/results'),
  exportUrl: (pid: number, runId: number, solIdx: number, fmt: 'csv' | 'xlsx' | 'pdf') =>
    `${BASE}/projects/${pid}/runs/${runId}/export?solution_index=${solIdx}&fmt=${fmt}`,
};
