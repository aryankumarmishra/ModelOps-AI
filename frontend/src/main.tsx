import {StrictMode, useEffect, useRef, useState, type FormEvent, type MouseEvent, type ReactNode} from 'react'
import {createRoot} from 'react-dom/client'
import {AnimatePresence, MotionConfig, motion} from 'framer-motion'
import {Activity, BookOpen, Box, Boxes, ChevronRight, CircleCheck, CloudUpload, Database,
  FlaskConical, KeyRound, LayoutDashboard, Menu, Moon, PanelLeftClose, Sun, Workflow, X, Zap} from 'lucide-react'
import {Action, Badge, Failure, type Icon, useResource} from './components'
import {Dashboard, Datasets, DeploymentsPage, Documentation, Experiments, Monitoring, PipelinePage, Playground, Registry, Training, type Access} from './pages'
import {api, type Overview} from './types'
import '@fontsource-variable/inter'
import './style.css'

const nav: {label: string; path: string; icon: Icon}[][] = [
  [{label:'Overview',path:'/',icon:LayoutDashboard},{label:'Datasets',path:'/datasets',icon:Database},
    {label:'Training Studio',path:'/training',icon:FlaskConical},{label:'Experiments',path:'/experiments',icon:Activity},
    {label:'Model Registry',path:'/registry',icon:Boxes},{label:'Pipelines',path:'/pipeline',icon:Workflow}],
  [{label:'Monitoring',path:'/monitoring',icon:Activity},{label:'Prediction Playground',path:'/playground',icon:Zap},
    {label:'Deployments',path:'/deployments',icon:CloudUpload},{label:'Documentation',path:'/documentation',icon:BookOpen}],
]

type Session = {role: 'operator' | 'viewer'; uploads_enabled: boolean}

function App() {
  const [route, setRoute] = useState(location.pathname)
  const [collapsed, setCollapsed] = useState(localStorage.getItem('modelops-sidebar') === 'collapsed')
  const [mobile, setMobile] = useState(false)
  const [dark, setDark] = useState(localStorage.getItem('modelops-mode') !== 'light')
  const [session, setSession] = useState<Session>()
  const [checking, setChecking] = useState(true)
  const [authOpen, setAuthOpen] = useState(false)
  const [key, setKey] = useState('')
  const [authError, setAuthError] = useState('')
  const [toast, setToast] = useState<{text: string; error: boolean}>()
  const timer = useRef<number | undefined>(undefined)
  const overview = useResource<Overview>(session ? '/api/overview' : null, 5000)
  const active = nav.flat().find(page => page.path === route) ?? nav[0][0]
  const up = overview.data && Object.values(overview.data.services).every(value => value === 'online')
  function notify(text: string, error = false) {
    setToast({text,error}); window.clearTimeout(timer.current); timer.current = window.setTimeout(() => setToast(undefined),4500)
  }
  async function authorize(event?: FormEvent) {
    event?.preventDefault()
    const previousKey = sessionStorage.getItem('modelops-key')
    if (event) {
      setAuthError('')
      if (key.trim()) sessionStorage.setItem('modelops-key', key.trim())
      else sessionStorage.removeItem('modelops-key')
    }
    try {
      setSession(await api<Session>('/api/session'))
      setAuthOpen(false); setKey(''); overview.refresh()
    } catch (err) {
      if (event) {
        if (previousKey) sessionStorage.setItem('modelops-key',previousKey)
        else sessionStorage.removeItem('modelops-key')
        setAuthError((err as Error).message)
      } else setAuthOpen(true)
    } finally {setChecking(false)}
  }
  useEffect(() => {void authorize()}, [])
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    localStorage.setItem('modelops-mode',dark ? 'dark' : 'light')
  }, [dark])
  useEffect(() => {
    localStorage.setItem('modelops-sidebar',collapsed ? 'collapsed' : 'open')
  }, [collapsed])
  useEffect(() => {
    function pop() {setRoute(location.pathname); setMobile(false)}
    window.addEventListener('popstate',pop)
    return () => window.removeEventListener('popstate',pop)
  }, [])
  useEffect(() => {document.title = `${active.label} | ModelOps AI`}, [active.label])
  function navigate(event: MouseEvent) {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
    const link = (event.target as Element).closest('a')
    if (!link || link.target || link.hasAttribute('download')) return
    const url = new URL(link.href)
    if (url.origin !== location.origin || !nav.flat().some(page => page.path === url.pathname)) return
    event.preventDefault()
    if (location.href !== url.href) window.history.pushState({},'',url)
    setRoute(url.pathname); setMobile(false); window.scrollTo(0,0)
  }
  const access: Access = {write:session?.role === 'operator',uploads:session?.uploads_enabled ?? false,notify,
    unlock:() => {setAuthError(''); setAuthOpen(true)}}
  let page: ReactNode
  switch (route) {
    case '/datasets': page = <Datasets access={access}/>; break
    case '/training': page = <Training access={access}/>; break
    case '/experiments': page = <Experiments/>; break
    case '/registry': page = <Registry access={access}/>; break
    case '/pipeline': page = <PipelinePage/>; break
    case '/monitoring': page = <Monitoring access={access} overview={overview.data}/>; break
    case '/playground': page = <Playground overview={overview.data}/>; break
    case '/deployments': page = <DeploymentsPage/>; break
    case '/documentation': page = <Documentation/>; break
    default: page = <Dashboard overview={overview.data}/>
  }
  return <MotionConfig reducedMotion="user"><div className={`app ${collapsed ? 'collapsed' : ''}`} onClick={navigate}>
    {mobile && <button className="sidebar-overlay" aria-label="Close navigation" onClick={() => setMobile(false)}/>}
    <aside className={`sidebar ${mobile ? 'mobile-open' : ''}`}>
      <a className="brand" href="/" aria-label="ModelOps AI overview"><span className="brand-mark"><Box size={20} strokeWidth={2.2}/></span>
        <span className="brand-label">ModelOps <em>AI</em></span></a>
      <div className="workspace"><span className="workspace-icon"><Workflow size={15}/></span><div><strong>ML Workspace</strong><small>Model operations</small></div></div>
      <nav aria-label="Workspace pages">
        {nav.map((group,index) => <div className="nav-group" key={index}><p>{index === 0 ? 'WORKSPACE' : 'OPERATIONS'}</p>
          {group.map(({label,path,icon:NavIcon}) => <a className={`nav-item ${active.path === path ? 'current' : ''}`} key={path}
            href={path} title={label} aria-current={active.path === path ? 'page' : undefined}><NavIcon size={17}/><span>{label}</span></a>)}
        </div>)}
      </nav>
      <div className="sidebar-bottom"><div className="environment"><span className={`environment-dot ${up ? 'up' : ''}`}/>
        <div><strong>{up ? 'Systems operational' : overview.data ? 'Degraded health' : 'Connecting…'}</strong><small>Production environment</small></div></div>
        <button className="nav-item collapse-btn" onClick={() => setCollapsed(!collapsed)} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          {collapsed ? <ChevronRight size={16}/> : <PanelLeftClose size={16}/>}<span>Collapse sidebar</span></button>
      </div>
    </aside>
    <div className="workspace-main">
      <header className="topbar"><div className="breadcrumb">
        <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobile(true)}><Menu size={19}/></button>
        <span>Workspace</span><ChevronRight size={13}/><strong>{active.label}</strong></div>
        <div className="utilities">
          <Badge tone={up ? 'green' : 'neutral'}>{up ? 'Live' : 'Workspace'}</Badge><span className="utility-rule"/>
          <button className="icon-button" aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'} title={dark ? 'Light mode' : 'Dark mode'}
            onClick={() => setDark(!dark)}>{dark ? <Sun size={18}/> : <Moon size={17}/>}</button>
          <a className="icon-button" href="/documentation" aria-label="Documentation" title="Documentation"><BookOpen size={17}/></a>
          <button className="avatar" aria-label="Workspace access" title="Workspace access" onClick={access.unlock}><KeyRound size={15}/></button>
        </div>
      </header>
      <main id="main" className="content">
        <AnimatePresence mode="wait" initial={false}><motion.div className="page-content" key={route}
          initial={{opacity:0,y:5}} animate={{opacity:1,y:0}} exit={{opacity:0,y:-3}} transition={{duration:.16}}>
          {overview.error && <Failure message={overview.error} retry={overview.refresh}/>}
          {session ? page : <div className="workspace-loading"><Box size={32}/><h1>{checking ? 'Connecting to ModelOps AI' : 'Workspace access'}</h1>
            {!checking && <Action onClick={access.unlock}><KeyRound size={16}/> Enter API key</Action>}</div>}
        </motion.div></AnimatePresence>
        <footer><span>ModelOps AI</span><a href="/docs" target="_blank" rel="noreferrer">API reference</a><a href="/documentation">Documentation</a></footer>
      </main>
    </div>
    <AnimatePresence>{toast && <motion.div role="status" className="toast" initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} exit={{opacity:0,y:8}}>
      <CircleCheck size={19} className={toast.error ? 'red-text' : 'green-text'}/>{toast.text}
      <button className="icon-button" aria-label="Dismiss notification" onClick={() => setToast(undefined)}><X size={16}/></button>
    </motion.div>}</AnimatePresence>
    {authOpen && <div className="modal-backdrop"><form className="modal card" onSubmit={authorize} role="dialog" aria-modal="true" aria-labelledby="access-title">
      <div className="modal-top"><span className="stat-icon purple"><KeyRound size={20}/></span>
        {session && <button type="button" className="icon-button" aria-label="Close access dialog" onClick={() => setAuthOpen(false)}><X size={19}/></button>}</div>
      <h2 id="access-title">Workspace access</h2><p>Enter an operator or viewer key. This key is retained for the current browser session.</p>
      <label>API key<input type="password" value={key} onChange={e => setKey(e.target.value)} autoComplete="off" autoFocus/></label>
      {authError && <Failure message={authError}/>}
      <div className="button-row"><button className="btn primary" type="submit">Apply access key</button></div>
    </form></div>}
  </div></MotionConfig>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App/></StrictMode>)
