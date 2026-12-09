export type Feature = number | string | null
export type Row = Record<string, Feature>
export type ModelMetrics = Record<'accuracy' | 'precision' | 'recall' | 'f1' | 'roc_auc' | 'cv_f1' | 'duration_seconds', number>

export interface Dataset {
  id: string; name: string; target: string; rows: number; features: number; schema: Record<string, 'number' | 'category'>
  labels: Record<string, number>; missing: number; duplicates: number; train_rows: number; test_rows: number
  sha256: string; dvc_hash: string; data_git_commit: string; preview: Row[]; created_at: string; state: string
}

export interface Run {
  id: string; name: string; state: string; created: number; metrics: Partial<ModelMetrics>
  params: Record<string, string>; dataset_id?: string; dataset_hash?: string; git_commit?: string; job_id?: string; artifact_uri: string
}

export interface Version {
  id: string; version: number; algorithm: string; state: string; job_id: string; run_id: string
  dataset_id: string; dvc_hash: string; dataset_hash: string; data_git_commit: string; git_commit?: string
  schema: Dataset['schema']; target: string; labels: string[]; approved: boolean; gate: string[]
  incumbent_f1: number | null; metrics: ModelMetrics; params: Record<string, Feature>; created_at: string
}

export type Step = {key: string; label: string; status: string; message?: string; started?: number; finished?: number}
export interface Job {
  id: string; dataset_id: string; dataset_name: string; state: string; message: string; stage: string
  algorithms: string[]; auto_deploy: boolean; stages: Step[]; created_at: string; reason: string
  results?: Pick<Version, 'algorithm' | 'metrics' | 'run_id' | 'params'>[]; duration_seconds?: number; model_id?: string
}

export interface Release {
  id: string; action: string; version: number; previous_version?: number; source: string
  model_id: string; job_id: string; f1: number; message: string; state: string; created_at: string
}

export interface RequestMetrics {
  requests: number; p50_ms: number | null; p95_ms: number | null; error_rate: number | null; window_hours: number
}

export interface Overview {
  datasets: number; production: Version | null; events: Release[]; jobs: Job[]
  services: Record<string, string>; request_metrics: RequestMetrics; git_commit: string | null
}

export interface Policy {
  min_f1: number; drift_threshold: number; window_size: number; min_samples: number; cooldown_minutes: number
  auto_retrain: boolean; retrain_dataset: string | null; performance_drop: number; missing_increase: number
}

export interface DriftField {
  name: string; prediction: boolean; score: number | null; drifted: boolean | null; method: string | null
  threshold: number | null; missing_current: number; missing_reference: number
  distribution: {label: string; reference: number; current: number}[]
}

export interface Drift {
  state: string; rows: number; minimum: number; threshold: number; features: DriftField[]
  drift_share: number | null; reference_rows?: number; prediction_drift?: boolean | null
  performance?: {labeled_rows: number; accuracy: number; f1: number; reference_f1: number} | null
  quality?: Record<string, Record<string, number>>; performance_degraded?: boolean | null; missing_warnings?: string[]
}

export interface Prediction {
  model_id: string; version: number; latency_ms: number
  predictions: {label: string; confidence: number; probabilities: Record<string, number>}[]
}

export interface Deployments {
  releases: Release[]; actions_message: string; actions: {
    id: number; name: string; status: string; conclusion: string | null; html_url: string; created_at: string; head_sha: string
  }[]
}

export function pct(value?: number | null, digits = 1) {
  return value == null ? '—' : `${(value * 100).toFixed(digits)}%`
}

export function date(value: string | number) {
  return new Intl.DateTimeFormat(undefined, {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'})
    .format(typeof value === 'number' ? value * 1000 : new Date(value))
}

export const names: Record<string, string> = {
  logistic: 'Logistic Regression', forest: 'Random Forest', xgboost: 'XGBoost',
}

export async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const key = sessionStorage.getItem('modelops-key')
  const headers = new Headers(options?.headers)
  if (key) headers.set('X-API-Key', key)
  if (typeof options?.body === 'string') headers.set('Content-Type', 'application/json')
  const response = await fetch(url, {...options, headers})
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail :
      Array.isArray(body.detail) ? body.detail.map((item: {msg: string}) => item.msg).join('. ') :
      `Request failed with HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}
