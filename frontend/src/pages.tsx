import {useEffect, useState, type FormEvent} from 'react'
import {Activity, ArrowDownToLine, ArrowRight, Blocks, Box, CircleGauge, CloudUpload, Code2, Database, FlaskConical, GitBranch,
  GitCommitHorizontal, Layers, Play, Radio, RefreshCw, RotateCcw, ShieldCheck, Sparkles, UploadCloud, Workflow, Zap} from 'lucide-react'
import {Action, Badge, Card, CardHeader, Distribution, Empty, Failure, LinkButton, Loading, Page, Performance, Pipeline, RunTable, Services, Stat, Status, useResource} from './components'
import {api, date, names, pct, type Dataset, type Deployments, type Drift, type Job, type Overview, type Policy, type Prediction, type Run, type Version} from './types'

export type Access = {write: boolean; uploads: boolean; notify: (text: string, error?: boolean) => void; unlock: () => void}

const json = (value: unknown) => ({method: 'POST', body: JSON.stringify(value)})
const details = (value: unknown) => JSON.stringify(value, null, 2)
const ms = (value?: number | null) => value == null ? '—' : `${value.toFixed(1)} ms`
const title = (value: string) => value.charAt(0).toUpperCase() + value.slice(1)

export function Dashboard({overview}: {overview?: Overview}) {
  const runs = useResource<Run[]>('/api/experiments', 7000)
  const drift = useResource<Drift>('/api/monitoring/drift', 18000)
  const production = overview?.production
  const metrics = overview?.request_metrics
  const monitor = drift.data
  return <>
    <Page title="Overview" description="Track model performance, experiments, and production health."
      action={<a className="btn primary" href="/training"><Play size={16}/> New training run</a>}/>
    <div className="stats-grid">
      <Stat icon={Box} color="purple" label="Production model" value={production ? `v${production.version}` : '—'}
        note={production ? names[production.algorithm] : 'Awaiting first deployment'} tag={production && <Badge tone="green">Serving</Badge>}/>
      <Stat icon={FlaskConical} color="blue" label="Experiments" value={runs.data?.length ?? '—'}
        note={`${overview?.datasets ?? 0} versioned dataset${overview?.datasets === 1 ? '' : 's'}`}/>
      <Stat icon={CircleGauge} color="green" label="Model accuracy" value={pct(production?.metrics.accuracy)}
        note={production ? 'Production holdout set' : 'Available after training'}/>
      <Stat icon={Zap} color="gold" label="Prediction latency" value={ms(metrics?.p95_ms)}
        note={metrics?.requests ? `p95 · ${metrics.requests.toLocaleString()} requests in 24h` : 'p95 · Waiting for traffic'}/>
    </div>
    <div className="dashboard-grid">
      <Performance runs={runs.data ?? []}/>
      <Card className="health-card">
        <CardHeader title="System health" right={overview && <Badge tone={Object.values(overview.services).every(s => s === 'online') ? 'green' : 'amber'}>
          {Object.values(overview.services).every(s => s === 'online') ? 'Operational' : 'Degraded'}</Badge>}/>
        <Services services={overview?.services}/>
        <div className="health-drift"><span className="service-icon"><Activity size={16}/></span><div><strong>Data drift</strong>
          <small>{monitor?.drift_share == null ? (drift.error ? 'Report unavailable' : 'Collecting inference data') : `${pct(monitor.drift_share)} of features shifted`}</small></div>
          <a className="icon-button" href="/monitoring" aria-label="Open monitoring"><ArrowRight size={16}/></a></div>
      </Card>
    </div>
    <Card className="pipeline-card"><CardHeader title="Training pipeline"
      detail={overview?.jobs[0] ? `${overview.jobs[0].dataset_name} · ${title(overview.jobs[0].reason)} run` : 'Latest pipeline execution'}
      right={<LinkButton to="/pipeline">View pipeline</LinkButton>}/>
      <Pipeline job={overview?.jobs[0]}/></Card>
    <Card><CardHeader title="Recent experiments" detail="Latest runs recorded in MLflow" right={<LinkButton to="/experiments">All experiments</LinkButton>}/>
      {runs.error && <Failure message={runs.error} retry={runs.refresh}/>}
      {runs.data ? <RunTable runs={runs.data.slice(0,5)}/> : !runs.error && <Loading/>}</Card>
  </>
}

export function Datasets({access}: {access: Access}) {
  const resources = useResource<Dataset[]>('/api/datasets', 12000)
  const [selected, setSelected] = useState('')
  const [file, setFile] = useState<File>()
  const [target, setTarget] = useState('diagnosis')
  const [busy, setBusy] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const current = resources.data?.find(item => item.id === selected) ?? resources.data?.[0]
  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) return setUploadError('Choose a CSV file.')
    const form = new FormData()
    form.set('file', file); form.set('target', target)
    setBusy(true); setUploadError('')
    try {
      const result = await api<Dataset>('/api/datasets/upload', {method: 'POST', body: form})
      setSelected(result.id); resources.refresh()
      access.notify(`Validated and versioned ${result.name}`)
    } catch (err) {setUploadError((err as Error).message)} finally {setBusy(false)}
  }
  return <>
    <Page title="Dataset Manager" description="Validate CSV files and keep immutable snapshots with DVC."
      action={<a className="btn secondary" href="/api/sample.csv"><ArrowDownToLine size={16}/> Sample CSV</a>}/>
    <div className="dashboard-grid two-equal">
      <Card><CardHeader title="Versioned datasets" detail="Each snapshot is linked to a DVC hash and data commit." icon={Database}/>
        {resources.error && <Failure message={resources.error} retry={resources.refresh}/>}
        {!resources.data && !resources.error && <Loading/>}
        <div className="compact-list">{resources.data?.map(item => <button key={item.id} onClick={() => setSelected(item.id)}
          className={`list-item ${current?.id === item.id ? 'selected' : ''}`}><Database size={17}/><span><strong>{item.name}</strong>
            <small>{item.rows.toLocaleString()} rows · {item.features} features</small></span><Status value={item.state}/></button>)}</div>
        {resources.data?.length === 0 && <Empty>No datasets yet.</Empty>}
      </Card>
      <Card><CardHeader title="Upload a dataset" detail="UTF-8 classification CSV, up to 5 MB and 20,000 rows." icon={CloudUpload}/>
        {access.uploads ? <form className="form-body" onSubmit={upload}>
          <label className="file-zone"><UploadCloud size={21}/><span>{file?.name ?? 'Choose a CSV file'}</span>
            <input type="file" accept=".csv,text/csv" aria-label="CSV file" onChange={e => setFile(e.target.files?.[0])}/></label>
          <label>Target column<input value={target} onChange={e => setTarget(e.target.value)} required/></label>
          {uploadError && <Failure message={uploadError}/>}
          {access.write ? <button type="submit" className="btn primary" disabled={busy}><UploadCloud size={16}/>{busy ? 'Validating…' : 'Validate and version'}</button> :
            <Action onClick={access.unlock}>Unlock uploads</Action>}
        </form> : <Empty>Custom uploads are restricted in this public workspace. Run locally to use your own data.</Empty>}
      </Card>
    </div>
    {current && <Card><CardHeader title={current.name} detail={`Target: ${current.target} · ${current.train_rows} training / ${current.test_rows} holdout rows`}
      right={<a href={`/training?dataset=${current.id}`} className="text-button">Train on this dataset <ArrowRight size={14}/></a>}/>
      <div className="facts form-body"><Fact label="SHA-256" value={current.sha256}/><Fact label="DVC MD5" value={current.dvc_hash}/>
        <Fact label="Data commit" value={current.data_git_commit}/><Fact label="Quality" value={`${current.missing} missing cells · ${current.duplicates} duplicate rows excluded`}/></div>
      <div className="table-wrap"><table><thead><tr>{[current.target, ...Object.keys(current.schema)].map(key => <th key={key}>{key}</th>)}</tr></thead>
        <tbody>{current.preview.map((row, i) => <tr key={i}>{[current.target, ...Object.keys(current.schema)].map(key =>
          <td key={key}>{row[key] ?? <span className="muted">null</span>}</td>)}</tr>)}</tbody></table></div>
    </Card>}
  </>
}

function Fact({label, value}: {label: string; value?: string | number | null}) {
  return <div className="fact"><span>{label}</span><code>{value ?? '—'}</code></div>
}

export function Training({access}: {access: Access}) {
  const datasets = useResource<Dataset[]>('/api/datasets', 9000)
  const jobs = useResource<Job[]>('/api/jobs', 2200)
  const [dataset, setDataset] = useState(new URLSearchParams(location.search).get('dataset') ?? '')
  const [algos, setAlgos] = useState(Object.keys(names))
  const [trials, setTrials] = useState(3)
  const [grids, setGrids] = useState<Record<string,string>>({})
  const [deploy, setDeploy] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const selected = datasets.data?.find(item => item.id === dataset) ?? datasets.data?.[0]
  async function launch() {
    if (!selected) return
    setBusy(true); setError('')
    try {
      const tuning = Object.fromEntries(algos.filter(key => grids[key]?.trim()).map(key =>
        [key, grids[key].split(',').map(value => value.trim() ? Number(value) : NaN)]))
      const result = await api<Job>('/api/train', json({dataset_id: selected.id, algorithms: algos, trials, auto_deploy: deploy, grids:tuning}))
      jobs.refresh(); access.notify(`Training job ${result.id} queued`)
    } catch (err) {setError((err as Error).message)} finally {setBusy(false)}
  }
  return <>
    <Page title="Training Studio" description="Configure CPU training, tune estimators, and watch jobs run."/>
    <div className="dashboard-grid two-equal">
      <Card><CardHeader title="Configure training" icon={FlaskConical}/>
        <div className="form-body">
          {datasets.error && <Failure message={datasets.error} retry={datasets.refresh}/>}
          <label>Dataset<select value={selected?.id ?? ''} onChange={e => setDataset(e.target.value)}>
            {!datasets.data?.length && <option value="">No dataset available</option>}
            {datasets.data?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
          <fieldset><legend>Algorithms</legend><div className="choice-list">{Object.entries(names).map(([key, label]) =>
            <label key={key} className="checkbox"><input type="checkbox" checked={algos.includes(key)}
              onChange={() => setAlgos(current => current.includes(key) ? current.filter(x => x !== key) : [...current,key])}/>{label}</label>)}</div></fieldset>
          <label>Hyperparameter trials per algorithm<select value={trials} onChange={e => setTrials(Number(e.target.value))}>
            <option value={1}>1 trial</option><option value={2}>2 trials</option><option value={3}>3 trials</option></select></label>
          <details className="tuning"><summary>Advanced tuning ranges</summary><div className="input-grid">
            {algos.map(key => <label key={key}>{key === 'logistic' ? 'Logistic Regression · C' : `${names[key]} · max depth`}
              <input value={grids[key] ?? ''} placeholder={key === 'logistic' ? '0.1, 1, 10' : key === 'forest' ? '4, 8, 14' : '2, 4, 6'}
                onChange={e => setGrids(current => ({...current,[key]:e.target.value}))}/></label>)}</div>
            <p>Enter up to three comma-separated values. Training uses the first values allowed by the trial limit.</p></details>
          <label className="checkbox"><input type="checkbox" checked={deploy} onChange={e => setDeploy(e.target.checked)}/> Automatically deploy if approved</label>
          {error && <Failure message={error}/>}
          <Action busy={busy} disabled={!selected || !algos.length} onClick={access.write ? launch : access.unlock}>
            <Play size={15}/> {access.write ? 'Launch training' : 'Unlock training'}</Action>
        </div>
      </Card>
      <Card><CardHeader title="Training jobs" detail="Refreshes while the worker processes the queue." icon={Workflow}
        right={<LinkButton to="/pipeline">Pipeline</LinkButton>}/>
        {jobs.error && <Failure message={jobs.error} retry={jobs.refresh}/>}
        {!jobs.data && !jobs.error && <Loading/>}
        <div className="compact-list">{jobs.data?.map(job => <a className="list-item" key={job.id} href={`/pipeline?job=${job.id}`}>
          <FlaskConical size={17}/><span><strong>{job.dataset_name}</strong><small>{job.message}</small>
            <small>{date(job.created_at)} · {job.id}</small></span><Status value={job.state}/></a>)}</div>
        {jobs.data?.length === 0 && <Empty>No training jobs yet.</Empty>}
      </Card>
    </div>
  </>
}

export function Experiments() {
  const runs = useResource<Run[]>('/api/experiments', 7000)
  const [selected, setSelected] = useState<string[]>([])
  const [algorithm, setAlgorithm] = useState('')
  const subset = runs.data?.filter(run => !algorithm || run.name === algorithm) ?? []
  const compare = (runs.data ?? []).filter(run => selected.includes(run.id))
  return <>
    <Page title="Experiment Tracker" description="Compare model metrics, parameters, and dataset lineage across MLflow runs."/>
    {runs.error && <Failure message={runs.error} retry={runs.refresh}/>}
    <Performance runs={subset}/>
    <Card><CardHeader title="Experiment history" detail="Select up to three runs to compare."
      right={<select className="small-select" aria-label="Filter by algorithm" value={algorithm} onChange={e => setAlgorithm(e.target.value)}>
        <option value="">All algorithms</option>{Object.entries(names).map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select>}/>
      {runs.data ? <RunTable runs={subset} selected={compare} onSelect={run => setSelected(ids =>
        ids.includes(run.id) ? ids.filter(id => id !== run.id) : [...ids.slice(-2),run.id])}/> : !runs.error && <Loading/>}
    </Card>
    {compare.length > 0 && <Card><CardHeader title="Run comparison"/><div className="compare-grid form-body">
      {compare.map(run => <article className="compare-column" key={run.id}><h3>{names[run.name] ?? run.name}</h3><code>{run.id}</code>
        <Fact label="Accuracy" value={pct(run.metrics.accuracy)}/><Fact label="Precision" value={pct(run.metrics.precision)}/>
        <Fact label="Recall" value={pct(run.metrics.recall)}/><Fact label="Macro F1" value={pct(run.metrics.f1)}/>
        <Fact label="ROC-AUC" value={pct(run.metrics.roc_auc)}/><Fact label="CV F1" value={pct(run.metrics.cv_f1)}/>
        <Fact label="Training time" value={run.metrics.duration_seconds == null ? '—' : `${run.metrics.duration_seconds.toFixed(2)} s`}/>
        <Fact label="Dataset SHA-256" value={run.dataset_hash}/><Fact label="Source commit" value={run.git_commit}/>
        <Fact label="Artifact URI" value={run.artifact_uri}/><pre>{details(run.params)}</pre>
      </article>)}
    </div></Card>}
  </>
}

export function Registry({access}: {access: Access}) {
  const models = useResource<Version[]>('/api/models', 7000)
  const [selected, setSelected] = useState<string[]>([])
  const [pending, setPending] = useState<{model: Version; action: string}>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const production = models.data?.find(model => model.state === 'production')
  const compare = models.data?.filter(model => selected.includes(model.id)) ?? []
  async function apply() {
    if (!pending) return
    setBusy(true); setError('')
    try {
      const result = await api<Version>(`/api/models/${pending.model.id}/${pending.action}`, {method:'POST'})
      models.refresh(); setPending(undefined); access.notify(`Production is serving v${result.version}`)
    } catch (err) {setError((err as Error).message)} finally {setBusy(false)}
  }
  return <>
    <Page title="Model Registry" description="Inspect version history, control promotion, and recover a previous release."
      action={production && <Badge tone="green">Production v{production.version}</Badge>}/>
    <Card><CardHeader title="Registered versions" icon={Layers} detail="Versions are registered in MLflow and gated before promotion."/>
      {models.error && <Failure message={models.error} retry={models.refresh}/>}
      {!models.data && !models.error && <Loading/>}
      {models.data?.length === 0 && <Empty>Train a model to create the first registered version.</Empty>}
      {!!models.data?.length && <div className="table-wrap"><table><thead><tr><th>Compare</th><th>Version</th><th>Algorithm</th><th>Status</th><th>F1 score</th><th>Dataset</th><th>Action</th></tr></thead>
        <tbody>{models.data.map(model => <tr key={model.id}>
          <td><input type="checkbox" aria-label={`Inspect version ${model.version}`} checked={selected.includes(model.id)} onChange={() => setSelected(ids =>
            ids.includes(model.id) ? ids.filter(id => id !== model.id) : [...ids.slice(-2),model.id])}/></td>
          <td><strong>v{model.version}</strong></td><td>{names[model.algorithm]}</td><td><Status value={model.state}/></td>
          <td>{pct(model.metrics.f1)}</td><td><code>{model.dvc_hash.slice(0,8)}</code></td>
          <td>{(model.state === 'candidate' || model.state === 'archived') &&
            <button className="text-button" onClick={() => access.write ? (setPending({model, action: model.state === 'archived' ? 'rollback' : 'deploy'}),setError('')) : access.unlock()}>
              {model.state === 'archived' ? 'Roll back' : 'Promote'}</button>}
            {model.state === 'rejected' && <span className="muted">Gate failed</span>}</td>
        </tr>)}</tbody></table></div>}
    </Card>
    {pending && <Card><CardHeader title={pending.action === 'rollback' ? 'Confirm rollback' : 'Confirm promotion'}
      detail={`Production predictions will use v${pending.model.version} (${names[pending.model.algorithm]}).`}/>
      <div className="form-body">{error && <Failure message={error}/>}<div className="button-row">
        <Action onClick={apply} busy={busy}>{pending.action === 'rollback' ? <RotateCcw size={15}/> : <Zap size={15}/>} Confirm</Action>
        <Action variant="secondary" onClick={() => setPending(undefined)} disabled={busy}>Cancel</Action></div></div>
    </Card>}
    {compare.length > 0 && <Card><CardHeader title="Version lineage"/><div className="compare-grid form-body">
      {compare.map(model => <article key={model.id} className="compare-column"><h3>v{model.version} · {names[model.algorithm]}</h3>
        <Fact label="Holdout F1" value={pct(model.metrics.f1)}/><Fact label="Incumbent F1" value={pct(model.incumbent_f1)}/>
        <Fact label="Gate" value={model.gate.join(' · ')}/><Fact label="Training run" value={model.run_id}/>
        <Fact label="Dataset SHA-256" value={model.dataset_hash}/><Fact label="Data commit" value={model.data_git_commit}/>
        <Fact label="Source commit" value={model.git_commit}/><Fact label="Registered" value={date(model.created_at)}/></article>)}
    </div></Card>}
  </>
}

export function PipelinePage() {
  const jobs = useResource<Job[]>('/api/jobs', 2000)
  const [selected, setSelected] = useState(new URLSearchParams(location.search).get('job') ?? '')
  const current = jobs.data?.find(job => job.id === selected) ?? jobs.data?.[0]
  const detail = useResource<Job>(current ? `/api/jobs/${current.id}` : null, 2100)
  const job = detail.data?.id === current?.id ? detail.data : current
  return <>
    <Page title="Pipeline Visualizer" description="Follow the worker from validation through model rollout."
      action={job && <Status value={job.state}/>}/>
    {jobs.error && <Failure message={jobs.error} retry={jobs.refresh}/>}
    <Card><CardHeader title="Execution stages" detail={job ? job.message : 'Choose a run to inspect its stages.'}
      right={jobs.data?.length ? <select aria-label="Select pipeline execution" className="small-select" value={job?.id ?? ''} onChange={e => setSelected(e.target.value)}>
        {jobs.data.map(item => <option key={item.id} value={item.id}>{title(item.reason)} · {item.id.slice(0,8)}</option>)}</select> : undefined}/>
      {jobs.data ? <Pipeline job={job} full/> : !jobs.error && <Loading/>}</Card>
    {job && <Card><CardHeader title="Execution log" detail={`${job.dataset_name} · ${date(job.created_at)}`}/>
      <div className="compact-list">{job.stages.filter(step => step.started).map(step => <div className="list-item" key={step.key}>
        <GitCommitHorizontal size={16}/><span><strong>{step.label}</strong><small>{step.message}</small></span>
        <span className="log-time">{step.finished && step.started ? `${(step.finished - step.started).toFixed(2)} s` : '—'}</span><Status value={step.status}/></div>)}
      </div></Card>}
    {job?.results && <Card><CardHeader title="Evaluation results"/><div className="table-wrap"><table><thead><tr><th>Algorithm</th><th>CV F1</th><th>Holdout F1</th><th>Accuracy</th><th>ROC-AUC</th></tr></thead>
      <tbody>{job.results.map(run => <tr key={run.run_id}><td>{names[run.algorithm]}</td><td>{pct(run.metrics.cv_f1)}</td><td>{pct(run.metrics.f1)}</td>
        <td>{pct(run.metrics.accuracy)}</td><td>{pct(run.metrics.roc_auc)}</td></tr>)}</tbody></table></div></Card>}
  </>
}

export function Monitoring({access, overview}: {access: Access; overview?: Overview}) {
  const reports = useResource<Drift>('/api/monitoring/drift', 12000)
  const policy = useResource<Policy>('/api/monitoring/settings')
  const datasets = useResource<Dataset[]>('/api/datasets')
  const jobs = useResource<Job[]>('/api/jobs', 6000)
  const [field, setField] = useState('')
  const [form, setForm] = useState<Policy>()
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const report = reports.data
  const featureKey = (item: Drift['features'][number]) => `${item.prediction ? 'prediction' : 'feature'}/${item.name}`
  const selected = report?.features.find(item => field === featureKey(item)) ?? report?.features[0]
  const requests = overview?.request_metrics
  const history = jobs.data?.filter(job => ['retrain','drift'].includes(job.reason)) ?? []
  useEffect(() => {if (policy.data) setForm(policy.data)}, [policy.data])
  function edit<K extends keyof Policy>(key: K, value: Policy[K]) {
    setForm(current => current && {...current,[key]:value})
  }
  async function save() {
    if (!form) return
    setBusy('saving'); setError('')
    try {
      await api('/api/monitoring/settings', {method:'PUT', body:JSON.stringify(form)})
      policy.refresh(); reports.refresh(); access.notify('Monitoring policy updated')
    } catch (err) {setError((err as Error).message)} finally {setBusy('')}
  }
  async function retrain() {
    const dataset = form?.retrain_dataset ?? overview?.production?.dataset_id ?? datasets.data?.[0]?.id
    if (!dataset) return
    setBusy('retrain'); setError('')
    try {
      await api('/api/retrain', json({dataset_id:dataset,auto_deploy:true}))
      jobs.refresh(); access.notify('Retraining queued')
    } catch (err) {setError((err as Error).message)} finally {setBusy('')}
  }
  return <>
    <Page title="Monitoring" description="Monitor inference traffic and compare production inputs with a held-out reference."
      action={<Action variant="secondary" onClick={reports.refresh}><RefreshCw size={15}/> Refresh report</Action>}/>
    <div className="stats-grid">
      <Stat icon={Activity} color="purple" label="Drifted features" value={pct(report?.drift_share)} note={`Threshold ${pct(report?.threshold)}`} tag={report && <Status value={report.state}/>}/>
      <Stat icon={Radio} color="blue" label="Prediction drift" value={report?.prediction_drift == null ? '—' : report.prediction_drift ? 'Shifted' : 'Stable'} note={`${report?.rows ?? 0} observed rows`}/>
      <Stat icon={CircleGauge} color="green" label="Observed F1" value={pct(report?.performance?.f1)} note={report?.performance ? `${report.performance.labeled_rows} labeled predictions · reference ${pct(report.performance.reference_f1)}` : 'Waiting for labeled predictions'}
        tag={report?.performance_degraded && <Badge tone="amber">Degraded</Badge>}/>
      <Stat icon={Zap} color="gold" label="API error rate" value={pct(requests?.error_rate)} note={`${ms(requests?.p95_ms)} p95 · ${requests?.requests ?? 0} requests in 24h`}/>
    </div>
    {reports.error && <Failure message={reports.error} retry={reports.refresh}/>}
    <div className="dashboard-grid monitoring-grid">
      <Card><CardHeader title="Feature distributions" detail="Evidently compares production telemetry against holdout features."
        right={report?.features.length ? <select className="small-select" value={selected && featureKey(selected)} aria-label="Select feature distribution" onChange={e => setField(e.target.value)}>
          {report.features.map(item => <option key={featureKey(item)} value={featureKey(item)}>{item.name}</option>)}</select> : undefined}/>
        {!report && !reports.error ? <Loading/> : report?.features.length ? <><Distribution field={selected}/>
          <div className="legend"><span><i style={{background:'#9683fc'}}/>Reference</span><span><i style={{background:'#42d6ed'}}/>Current window</span></div>
          <div className="form-body"><Fact label="Reference rows" value={report.reference_rows}/><Fact label="Missing values in current window"
            value={report.quality?.current?.number_of_missing_values}/><Fact label="Duplicated rows in current window"
            value={report.quality?.current?.number_of_duplicated_rows}/>
            {!!report.missing_warnings?.length && <div className="quality-warning"><Badge tone="amber">Missing values increased</Badge><span>{report.missing_warnings.join(', ')}</span></div>}
          </div></> :
          <Empty icon={Activity}>Collected {report?.rows ?? 0} of {report?.minimum ?? '—'} required production rows. Use the Prediction Playground to send traffic.</Empty>}
      </Card>
      <Card><CardHeader title="Monitoring policy" icon={ShieldCheck} detail="Configure drift detection and candidate gates."/>
        {policy.error && <Failure message={policy.error} retry={policy.refresh}/>}
        {form ? <div className="form-body">
          <div className="input-grid">
            <label>Minimum F1<input type="number" min="0" max="1" step=".01" value={form.min_f1} onChange={e => edit('min_f1',Number(e.target.value))}/></label>
            <label>Drift threshold<input type="number" min=".01" max="1" step=".01" value={form.drift_threshold} onChange={e => edit('drift_threshold',Number(e.target.value))}/></label>
            <label>F1 drop warning<input type="number" min=".01" max="1" step=".01" value={form.performance_drop} onChange={e => edit('performance_drop',Number(e.target.value))}/></label>
            <label>Missing increase warning<input type="number" min=".01" max="1" step=".01" value={form.missing_increase} onChange={e => edit('missing_increase',Number(e.target.value))}/></label>
            <label>Window size<input type="number" min="30" max="500" value={form.window_size} onChange={e => edit('window_size',Number(e.target.value))}/></label>
            <label>Minimum samples<input type="number" min="20" max="500" value={form.min_samples} onChange={e => edit('min_samples',Number(e.target.value))}/></label>
          </div>
          <label>Cooldown (minutes)<input type="number" min="1" max="1440" value={form.cooldown_minutes} onChange={e => edit('cooldown_minutes',Number(e.target.value))}/></label>
          <label>Labeled dataset for retraining<select value={form.retrain_dataset ?? ''} onChange={e => edit('retrain_dataset',e.target.value || null)}>
            <option value="">Choose dataset</option>{datasets.data?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
          <label className="checkbox"><input type="checkbox" checked={form.auto_retrain} onChange={e => edit('auto_retrain',e.target.checked)}/> Retrain when drift crosses threshold</label>
          {error && <Failure message={error}/>}
          <div className="button-row"><Action busy={busy === 'saving'} disabled={!!busy} onClick={access.write ? save : access.unlock}>
            {access.write ? 'Save policy' : 'Unlock policy'}</Action>
            <Action variant="secondary" busy={busy === 'retrain'} disabled={!!busy || !datasets.data?.length} onClick={access.write ? retrain : access.unlock}>Retrain now</Action></div>
        </div> : !policy.error && <Loading/>}
      </Card>
    </div>
    {!!report?.features.length && <Card><CardHeader title="Feature drift and quality"/><div className="table-wrap"><table>
      <thead><tr><th>Feature</th><th>Test</th><th>Score</th><th>Current missing</th><th>Reference missing</th><th>Status</th></tr></thead>
      <tbody>{report.features.map(item => <tr key={featureKey(item)}><td><button className="text-button" onClick={() => setField(featureKey(item))}>{item.name}</button></td>
        <td>{item.method ?? '—'}</td><td>{item.score?.toPrecision(3) ?? '—'}</td><td>{pct(item.missing_current)}</td>
        <td>{pct(item.missing_reference)}</td><td><Badge tone={item.drifted == null ? 'neutral' : item.drifted ? 'amber' : 'green'}>
          {item.drifted == null ? 'Insufficient values' : item.drifted ? 'Drifted' : 'Stable'}</Badge></td></tr>)}</tbody></table></div></Card>}
    <Card><CardHeader title="Retraining history" detail="Manual and drift-triggered jobs"/>
      {jobs.error && <Failure message={jobs.error} retry={jobs.refresh}/>}
      {history.length ? <div className="compact-list">{history.map(item => <a className="list-item" key={item.id} href={`/pipeline?job=${item.id}`}>
        <RotateCcw size={16}/><span><strong>{item.reason === 'drift' ? 'Drift-triggered' : 'Manual retraining'}</strong>
          <small>{item.dataset_name} · {date(item.created_at)} · {item.message}</small></span><Status value={item.state}/></a>)}</div>
        : <Empty>No retraining executions yet.</Empty>}</Card>
  </>
}

export function Playground({overview}: {overview?: Overview}) {
  const datasets = useResource<Dataset[]>('/api/datasets')
  const production = overview?.production
  const dataset = datasets.data?.find(item => item.id === production?.dataset_id)
  const [batch, setBatch] = useState(false)
  const [text, setText] = useState('')
  const [truth, setTruth] = useState('')
  const [wanted, setWanted] = useState(false)
  const [result, setResult] = useState<Prediction>()
  const [error, setError] = useState('')
  const loadExample = (multi = batch) => {
    if (!dataset || !production) return
    const rows = dataset.preview.slice(0, multi ? 5 : 1).map(row =>
      Object.fromEntries(Object.keys(production.schema).map(key => [key,row[key] ?? null])))
    setText(details(multi ? rows : rows[0])); setError('')
  }
  useEffect(() => {
    if (!dataset || !production) return
    const row = dataset.preview[0]
    if (row) setText(details(Object.fromEntries(Object.keys(production.schema).map(key => [key,row[key] ?? null]))))
  }, [dataset?.id, production?.id])
  async function run() {
    setWanted(true); setError(''); setResult(undefined)
    try {
      const parsed = JSON.parse(text)
      const body = batch ? {rows:parsed, ...(truth.trim() ? {truth:JSON.parse(truth)} : {})} :
        {features:parsed, ...(truth.trim() ? {truth:truth.trim()} : {})}
      setResult(await api<Prediction>(batch ? '/api/predict/batch' : '/api/predict', json(body)))
    } catch (err) {setError((err as Error).message)} finally {setWanted(false)}
  }
  return <>
    <Page title="Prediction Playground" description="Send live requests to the current production model."
      action={production && <Badge tone="green">Serving v{production.version}</Badge>}/>
    <div className="dashboard-grid two-equal">
      <Card><CardHeader title="Inference request" detail={production ? names[production.algorithm] : 'Deploy a model to start.'} icon={Code2}/>
        <div className="form-body"><div className="segmented">
          <button className={!batch ? 'active' : ''} onClick={() => {setBatch(false); setTruth(''); loadExample(false)}}>Single prediction</button>
          <button className={batch ? 'active' : ''} onClick={() => {setBatch(true); setTruth(''); loadExample(true)}}>Batch prediction</button>
        </div>
        <label>{batch ? 'Feature rows (JSON array)' : 'Features (JSON object)'}<textarea className="code-input" value={text} onChange={e => setText(e.target.value)} spellCheck={false} rows={12}/></label>
        <label>{batch ? 'Ground truth (optional JSON array)' : 'Ground truth (optional label)'}<input value={truth} onChange={e => setTruth(e.target.value)} placeholder={batch ? '["benign", "malignant"]' : production?.labels.join(' or ')}/></label>
        {error && <Failure message={error}/>}
        <div className="button-row"><Action onClick={run} disabled={!production || !text} busy={wanted}><Play size={15}/> Run prediction</Action>
          <Action variant="secondary" disabled={!dataset} onClick={() => loadExample()}>Load example</Action></div></div>
      </Card>
      <Card><CardHeader title="Inference response" icon={Sparkles}/>
        {result ? <div className="form-body"><div className="result-summary">
          <Badge tone="green">HTTP 200</Badge><span>{result.predictions.length} prediction{result.predictions.length === 1 ? '' : 's'}</span><span>v{result.version} · {ms(result.latency_ms)}</span>
        </div>{result.predictions.length === 1 && <><h3 className="result-label">{result.predictions[0].label}</h3>
          <div className="probabilities">{Object.entries(result.predictions[0].probabilities).map(([label,value]) => <div key={label}>
            <span>{label}</span><div><i style={{width:pct(value)}}/></div><strong>{pct(value)}</strong></div>)}</div></>}
          <pre className="result-json">{details(result)}</pre></div> : <Empty icon={Zap}>Send a request to see predictions and class probabilities.</Empty>}
      </Card>
    </div>
  </>
}

export function DeploymentsPage() {
  const history = useResource<Deployments>('/api/deployments', 12000)
  return <>
    <Page title="Deployment Center" description="Review the audit trail for model releases and CI runs."
      action={<a className="btn secondary" href="/registry"><Layers size={15}/> Open registry</a>}/>
    {history.error && <Failure message={history.error} retry={history.refresh}/>}
    <Card><CardHeader title="Model release history" detail="Production alias changes recorded by the API and training worker." icon={Blocks}/>
      {!history.data && !history.error && <Loading/>}
      {history.data?.releases.length === 0 && <Empty>No model releases yet.</Empty>}
      <div className="compact-list">{history.data?.releases.map(release => <div className="list-item release-item" key={release.id}>
        <GitBranch size={18}/><span><strong>{title(release.action)} v{release.version}{release.previous_version ? ` · from v${release.previous_version}` : ''}</strong>
          <small>{release.message}</small><small>{date(release.created_at)} · {release.source} · F1 {pct(release.f1)}</small></span>
        <a className="text-button" href={`/pipeline?job=${release.job_id}`}>Execution log <ArrowRight size={14}/></a><Status value={release.state}/>
      </div>)}</div>
    </Card>
    <Card><CardHeader title="GitHub Actions" detail="Workflow status and build logs." icon={GitCommitHorizontal}/>
      {history.data?.actions_message && <Empty>{history.data.actions_message}</Empty>}
      {history.data && !history.data.actions.length && !history.data.actions_message && <Empty>No runs published yet.</Empty>}
      <div className="compact-list">{history.data?.actions.map(run => <a className="list-item" key={run.id} href={run.html_url} target="_blank" rel="noreferrer">
        <GitBranch size={17}/><span><strong>{run.name}</strong><small>{date(run.created_at)} · {run.head_sha.slice(0,8)}</small></span>
        <Status value={run.conclusion ?? run.status}/></a>)}</div>
    </Card>
  </>
}

export function Documentation() {
  return <>
    <Page title="Documentation" description="Understand the pipeline, deployment controls, and API."
      action={<a className="btn primary" href="/docs" target="_blank" rel="noreferrer"><Code2 size={16}/> Swagger API</a>}/>
    <div className="dashboard-grid two-equal">
      <Card><CardHeader title="Architecture" icon={Layers}/><div className="prose-body">
        <p>The React workspace uses FastAPI for datasets, jobs, releases, and inference. PostgreSQL stores workspace metadata. A separate CPU worker trains scikit-learn and XGBoost models.</p>
        <p>DVC stores exact dataset bytes and Git records their lineage. MLflow stores runs, tuned parameters, artifacts, and registered model versions. Evidently compares prediction telemetry with a holdout reference.</p>
        <div className="architecture"><code>CSV → DVC → Worker → MLflow → FastAPI → Evidently</code></div>
      </div></Card>
      <Card><CardHeader title="Typical workflow" icon={Workflow}/><div className="prose-body">
        <ol><li>Upload a classification CSV and choose the target column.</li><li>Choose estimators and start training.</li><li>Compare held-out metrics, then promote a version that passed the quality gate.</li><li>Send single or batch predictions and inspect drift. Add ground-truth labels to measure live performance.</li></ol>
        <LinkButton to="/datasets">Open Dataset Manager</LinkButton>
      </div></Card>
    </div>
    <Card><CardHeader title="API quick reference" detail="Send the operator key as X-API-Key on protected requests." icon={Code2}/>
      <div className="table-wrap"><table><thead><tr><th>Method</th><th>Endpoint</th><th>Purpose</th></tr></thead>
      <tbody>{[
        ['GET','/health','Database and tracking readiness'],['POST','/api/datasets/upload','Validate and version a multipart CSV'],
        ['GET','/api/datasets','List validated snapshots'],['POST','/api/train','Enqueue a training job'],
        ['GET','/api/jobs/{id}','Training stage and status'],['GET','/api/experiments','Fetch tracked MLflow runs'],
        ['GET','/api/models','List available model versions'],['POST','/api/models/{id}/deploy','Promote an approved version'],
        ['POST','/api/models/{id}/rollback','Restore a previous stable release'],['POST','/api/predict','Single prediction'],
        ['POST','/api/predict/batch','Batch predictions'],['GET','/api/monitoring/drift','Current feature and prediction drift report'],
        ['GET','/api/monitoring/metrics','Inference latency and error-rate statistics'],['POST','/api/retrain','Enqueue a gated retraining job'],
      ].map(([method,path,desc]) => <tr key={path}><td><Badge tone={method === 'POST' ? 'violet' : 'green'} dot={false}>{method}</Badge></td>
        <td><code>{path}</code></td><td>{desc}</td></tr>)}</tbody></table></div>
    </Card>
  </>
}
