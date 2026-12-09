import {useEffect, useState, type ComponentType, type ReactNode} from 'react'
import {ArrowRight, Check, CircleAlert, CircleDot, Clock3, Database, GitBranch, LoaderCircle, Radio, Server, Workflow} from 'lucide-react'
import {Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts'
import {api, date, names, pct, type DriftField, type Job, type Run} from './types'

export type Icon = ComponentType<{size?: number; className?: string; strokeWidth?: number}>

export function useResource<T>(path: string | null, interval = 0) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')
  const [rev, setRev] = useState(0)
  useEffect(() => {
    if (!path) return
    let active = true
    let busy = false
    const controller = new AbortController()
    async function load() {
      if (busy) return
      busy = true
      try {
        const result = await api<T>(path!, {signal: controller.signal})
        if (active) {setData(result); setError('')}
      } catch (err) {
        if (active) setError((err as Error).message)
      } finally {
        busy = false
      }
    }
    void load()
    const id = interval ? window.setInterval(load, interval) : undefined
    return () => {active = false; controller.abort(); window.clearInterval(id)}
  }, [path, interval, rev])
  return {data, error, refresh: () => setRev(value => value + 1)}
}

export function Badge({children, tone = 'neutral', dot = true}: {children: ReactNode; tone?: string; dot?: boolean}) {
  return <span className={`badge ${tone}`}>{dot && <i/>}{children}</span>
}

export function statusTone(status: string) {
  if (['online','finished','production','completed','validated','healthy','succeeded','success'].includes(status)) return 'green'
  if (['running','queued','candidate','in_progress'].includes(status)) return 'violet'
  if (['warning','collecting','skipped','rejected'].includes(status)) return 'amber'
  if (['failed','offline','failure'].includes(status)) return 'red'
  return 'neutral'
}

export function Status({value}: {value: string}) {
  return <Badge tone={statusTone(value)}>{value.replaceAll('_',' ')}</Badge>
}

export function Page({title, description, action}: {title: string; description: string; action?: ReactNode}) {
  return <div className="page-title"><div><h1>{title}</h1><p>{description}</p></div>{action && <div className="page-action">{action}</div>}</div>
}

export function Card({children, className = ''}: {children: ReactNode; className?: string}) {
  return <section className={`card ${className}`}>{children}</section>
}

export function CardHeader({title, detail, right, icon: IconComponent}: {title: string; detail?: string; right?: ReactNode; icon?: Icon}) {
  return <header className="card-heading"><div>
    <h2>{IconComponent && <IconComponent size={17} className="heading-icon"/>}{title}</h2>{detail && <p>{detail}</p>}
  </div>{right}</header>
}

export function Empty({children, icon: IconComponent = CircleDot}: {children: ReactNode; icon?: Icon}) {
  return <div className="empty"><IconComponent size={22}/><p>{children}</p></div>
}

export function Failure({message, retry}: {message: string; retry?: () => void}) {
  return <div className="failure" role="alert"><CircleAlert size={17}/><span>{message}</span>{retry && <button className="text-button" onClick={retry}>Retry</button>}</div>
}

export function Loading() {
  return <div className="skeleton-wrap" aria-label="Loading"><div className="skeleton"/><div className="skeleton"/><div className="skeleton"/></div>
}

export function Action({children, onClick, busy, disabled, variant = 'primary'}: {
  children: ReactNode; onClick?: () => void; busy?: boolean; disabled?: boolean; variant?: 'primary' | 'secondary' | 'danger'
}) {
  return <button className={`btn ${variant}`} onClick={onClick} disabled={busy || disabled}>{busy && <LoaderCircle className="spin" size={16}/>} {children}</button>
}

export function Stat({label, value, note, icon: IconComponent, color, tag}: {
  label: string; value: ReactNode; note: ReactNode; icon: Icon; color: string; tag?: ReactNode
}) {
  return <Card className="stat"><div className="stat-head"><span className={`stat-icon ${color}`}><IconComponent size={18}/></span>{tag}</div>
    <div className="stat-label">{label}</div><div className="stat-value">{value}</div><div className="stat-note">{note}</div></Card>
}

export function Services({services}: {services?: Record<string, string>}) {
  const items = [{key: 'api', name: 'Inference API', sub: 'FastAPI', icon: Server},
    {key: 'database', name: 'Workspace database', sub: 'Metadata store', icon: Database},
    {key: 'tracking', name: 'Experiment tracking', sub: 'MLflow', icon: GitBranch}]
  return <div className="service-list">{items.map(({key, name, sub, icon: IconComponent}) => <div className="service-row" key={key}>
    <span className="service-icon"><IconComponent size={16}/></span><div><strong>{name}</strong><small>{sub}</small></div>
    {services?.[key] ? <Status value={services[key]}/> : <span className="muted">—</span>}
  </div>)}</div>
}

export function Pipeline({job, full = false}: {job?: Job; full?: boolean}) {
  if (!job) return <Empty icon={Workflow}>Start a training run to see each stage here.</Empty>
  return <><div className={`pipeline-grid ${full ? 'pipeline-full' : ''}`}>
    {job.stages.map((step, index) => <div className="pipeline-step" key={step.key}>
      <span className={`pipeline-node ${statusTone(step.status)}`} aria-label={step.status}>
        {step.status === 'completed' ? <Check size={16}/> : step.status === 'running' ? <LoaderCircle size={16} className="spin"/> :
          step.status === 'failed' ? <CircleAlert size={16}/> : <span>{index + 1}</span>}
      </span>
      <strong>{step.label}</strong>{full && <><Status value={step.status}/><small>{step.message || 'Waiting for previous stages'}</small></>}
    </div>)}
  </div>{!full && <div className="pipeline-note"><Radio size={14}/><span>{job.message.replace(/Model (v\d+) is serving predictions/, 'Promoted model $1 to production')}</span></div>}</>
}

const CHARTS = {accuracy: {label: 'Accuracy', color: '#9c87ff'}, f1: {label: 'F1 score', color: '#42d6ed'},
  roc_auc: {label: 'ROC-AUC', color: '#52d995'}}

export function Performance({runs}: {runs: Run[]}) {
  const [metric, setMetric] = useState<'both' | keyof typeof CHARTS>('both')
  const points = [...runs].filter(run => run.metrics.accuracy != null).reverse().slice(-9)
    .map((run, i) => ({...run.metrics, name: `Run ${String(i + 1).padStart(2,'0')}`, model: names[run.name] ?? run.name, run: run.id}))
  const series: (keyof typeof CHARTS)[] = metric === 'both' ? ['accuracy', 'f1'] : [metric]
  const low = Math.max(0, Math.floor((Math.min(...points.flatMap(point => series.map(key => point[key] ?? 1))) - .01) * 20) / 20)
  return <Card className="performance">
    <CardHeader title="Model performance" detail="Holdout metrics from the latest experiment runs" right={<select className="small-select"
      aria-label="Performance metrics" value={metric} onChange={event => setMetric(event.target.value as typeof metric)}>
      <option value="both">Accuracy & F1</option><option value="accuracy">Accuracy</option><option value="f1">F1 score</option><option value="roc_auc">ROC-AUC</option>
    </select>}/>
    {points.length ? <>
      <div className="chart" aria-label="Line chart of holdout performance">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={points} margin={{top: 10, left: 0, right: 10, bottom: 0}}>
            <defs>{series.map(key => <linearGradient key={key} id={`area-${key}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={CHARTS[key].color} stopOpacity={.24}/><stop offset="100%" stopColor={CHARTS[key].color} stopOpacity={0}/>
            </linearGradient>)}</defs>
            <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="4 4" vertical={false}/>
            <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill:'var(--muted)',fontSize:11}} tickMargin={11}/>
            <YAxis width={48} axisLine={false} tickLine={false} tick={{fill:'var(--muted)',fontSize:11}} tickMargin={8}
              domain={[low, 1]} tickFormatter={value => pct(value, 0)}/>
            <Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--border)',borderRadius:8,fontSize:12}}
              labelFormatter={(_, values) => values?.[0]?.payload?.model || 'Run'}
              formatter={(value, key) => [pct(Number(value), 2), CHARTS[key as keyof typeof CHARTS].label]}/>
            {series.map(key => <Area key={key} type="monotone" dataKey={key} stroke={CHARTS[key].color} strokeWidth={2}
              fill={`url(#area-${key})`} activeDot={{r:5}} isAnimationActive={false}/>)}
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="legend">{series.map(key => <span key={key}><i style={{background:CHARTS[key].color}}/>{CHARTS[key].label}</span>)}</div>
    </> : <Empty>Metrics appear here when the first training run completes.</Empty>}
  </Card>
}

export function Distribution({field}: {field?: DriftField}) {
  if (!field?.distribution.length) return <Empty>Select a feature with observed values.</Empty>
  const ref = field.distribution.reduce((sum, item) => sum + item.reference, 0)
  const curr = field.distribution.reduce((sum, item) => sum + item.current, 0)
  const normalized = field.distribution.map(item => ({label:item.label, Reference:item.reference / Math.max(1,ref), Current:item.current / Math.max(1,curr)}))
  return <div className="chart distribution"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={normalized}><CartesianGrid vertical={false} stroke="var(--chart-grid)" strokeDasharray="4 4"/>
      <XAxis dataKey="label" tick={{fill:'var(--muted)',fontSize:11}} axisLine={false} tickLine={false}/>
      <YAxis tickFormatter={v => pct(v,0)} tick={{fill:'var(--muted)',fontSize:11}} axisLine={false} tickLine={false}/>
      <Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--border)',borderRadius:8}} formatter={v => pct(Number(v))}/>
      <Bar dataKey="Reference" fill="#9683fc" radius={[4,4,0,0]}/><Bar dataKey="Current" fill="#42d6ed" radius={[4,4,0,0]}/>
    </BarChart>
  </ResponsiveContainer></div>
}

export function RunTable({runs, onSelect, selected = []}: {runs: Run[]; onSelect?: (run: Run) => void; selected?: Run[]}) {
  if (!runs.length) return <Empty icon={Clock3}>Training runs will appear here.</Empty>
  return <div className="table-wrap"><table><thead><tr>{onSelect && <th>Compare</th>}<th>Algorithm</th><th>Run</th><th>Accuracy</th><th>F1 score</th><th>ROC-AUC</th><th>Status</th><th>Started</th></tr></thead>
    <tbody>{runs.map(run => <tr key={run.id}>{onSelect && <td><input aria-label={`Compare ${names[run.name] ?? run.name} ${run.id.slice(0,8)}`}
      type="checkbox" checked={selected.some(item => item.id === run.id)} onChange={() => onSelect(run)}/></td>}
      <td><strong>{names[run.name] ?? run.name}</strong></td><td><code>{run.id.slice(0,8)}</code></td>
      <td>{pct(run.metrics.accuracy)}</td><td className="accent-text">{pct(run.metrics.f1)}</td><td>{pct(run.metrics.roc_auc)}</td>
      <td><Status value={run.state}/></td><td className="muted">{date(run.created)}</td></tr>)}</tbody></table></div>
}

export function LinkButton({to, children}: {to: string; children: ReactNode}) {
  return <a className="text-button" href={to}>{children}<ArrowRight size={14}/></a>
}
