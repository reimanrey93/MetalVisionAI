import { useEffect, useRef, useState } from 'react'

import {
  ScanLine, Activity, BarChart3, UploadCloud,
  Cpu, Factory, Play, Pause, SkipForward,
  CheckCircle2, XCircle, Clock, Layers,
  Wifi, WifiOff, RefreshCw, ShieldCheck,
} from 'lucide-react'

import {
  ResponsiveContainer, PieChart, Pie, Cell,
  Tooltip, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, LineChart, Line,
} from 'recharts'

import { api } from './services/api'

import type {
  Inspection, Statistics, ModelInfo, StreamMessage,
} from './services/api'

import './App.css'

type Page = 'live' | 'analytics' | 'inspector' | 'models'

const COLORS = ['#ef5350', '#42d392', '#448aff', '#f6c453']

const EMPTY_STATS: Statistics = {
  total: 0,
  passed: 0,
  rejected: 0,
  reject_rate: 0,
  mean_latency_ms: 0,
}

const format = (n: number) => n.toLocaleString()

const pct = (n: number | string | undefined) =>
  typeof n === 'number' ? `${(n * 100).toFixed(2)}%` : '—'

function MetricCard({
  label, value, detail, color = '', icon,
}: {
  label: string
  value: string | number
  detail?: string
  color?: string
  icon?: React.ReactNode
}) {
  return (
    <div className="metric-card">
      <div className="metric-label">
        {label}
        {icon}
      </div>
      <div className={`metric-value ${color}`}>{value}</div>
      {detail && <div className="muted small">{detail}</div>}
    </div>
  )
}

function Decision({ decision }: {
  decision: Inspection['decision']
}) {
  return (
    <span className={`decision ${decision.toLowerCase()}`}>
      {decision === 'PASS'
        ? <CheckCircle2 size={17} />
        : <XCircle size={17} />}
      {decision}
    </span>
  )
}

function ImagePanel({ title, image }: {
  title: string
  image?: string
}) {
  return (
    <section className="panel image-panel">
      <div className="panel-heading">
        <span>{title}</span>
        <span className="muted small">1600 × 256</span>
      </div>

      {image ? (
        <img
          className="steel-image"
          src={`data:image/jpeg;base64,${image}`}
          alt={title}
        />
      ) : (
        <div className="image-placeholder">
          <ScanLine size={36} />
          <span>Waiting for inspection</span>
        </div>
      )}
    </section>
  )
}

function DefectTable({ event }: { event: Inspection | null }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        Detected defects
        <span className="muted">
          {event?.defects.length ?? 0} classes
        </span>
      </div>

      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Class</th>
              <th>Area (px)</th>
              <th>Coverage</th>
              <th>Confidence</th>
            </tr>
          </thead>
          <tbody>
            {event?.defects.map(defect => (
              <tr key={defect.class_id}>
                <td>
                  <span className="class-dot"
                    style={{
                      background: COLORS[defect.class_id - 1],
                    }}
                  />
                  Class {defect.class_id}
                </td>
                <td>{format(defect.area_pixels)}</td>
                <td>{defect.area_percentage.toFixed(3)}%</td>
                <td>{pct(defect.mean_confidence)}</td>
              </tr>
            ))}

            {!event?.defects.length && (
              <tr>
                <td colSpan={4} className="empty-row">
                  No detected defects
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function HistoryTable({ history }: {
  history: Inspection[]
}) {
  return (
    <section className="panel">
      <div className="panel-heading">
        Inspection history
        <span className="muted">{history.length} recent events</span>
      </div>

      <div className="table-wrapper history-wrapper">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Timestamp</th>
              <th>Image</th>
              <th>Decision</th>
              <th>Latency</th>
              <th>Ground truth</th>
            </tr>
          </thead>

          <tbody>
            {history.map(event => (
              <tr key={event.id}>
                <td>#{event.id}</td>
                <td>
                  {new Date(event.timestamp).toLocaleTimeString()}
                </td>
                <td>{event.image_id}</td>
                <td><Decision decision={event.decision} /></td>
                <td>{event.timing.total_ms.toFixed(1)} ms</td>
                <td>
                  {event.actual_defective === null
                    ? 'Unknown'
                    : event.actual_defective
                    ? 'Defective' : 'Normal'}
                </td>
              </tr>
            ))}

            {!history.length && (
              <tr>
                <td colSpan={6} className="empty-row">
                  No inspections recorded
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function App() {
  const [page, setPage] = useState<Page>('live')
  const [online, setOnline] = useState(false)
  const [running, setRunning] = useState(false)
  const [fps, setFps] = useState(2)
  const [stats, setStats] = useState(EMPTY_STATS)
  const [event, setEvent] = useState<Inspection | null>(null)
  const [uploadEvent, setUploadEvent] =
    useState<Inspection | null>(null)
  const [history, setHistory] = useState<Inspection[]>([])
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const socket = useRef<WebSocket | null>(null)
  const nextIndex = useRef(0)

  function addEvent(value: Inspection) {
    const { original_image, processed_image, ...metadata } = value

    void original_image
    void processed_image

    setHistory(previous =>
      [metadata, ...previous.filter(e => e.id !== value.id)]
        .slice(0, 100)
    )
  }

  async function refresh() {
    try {
      const [health, statistics, info, events] =
        await Promise.all([
          api.health(),
          api.statistics(),
          api.model(),
          api.history(),
        ])

      setOnline(health.status === 'online')
      setStats(statistics)
      setModel(info)
      setHistory(events)
      setError('')
    } catch (err) {
      setOnline(false)
      setError(String(err))
    }
  }

  useEffect(() => {
    void refresh()

    return () => {
      const ws = socket.current
      socket.current = null
      ws?.close()
    }
  }, [])

  function stopStream() {
    const ws = socket.current
    socket.current = null
    ws?.close()
    setRunning(false)
  }

  function startStream() {
    if (socket.current || busy) return

    setError('')

    const ws = api.websocket(fps, nextIndex.current)

    socket.current = ws

    ws.onopen = () => {
      if (socket.current !== ws) return

      setRunning(true)
      setOnline(true)
    }

    ws.onmessage = message => {
      if (socket.current !== ws) return

      try {
        const data: StreamMessage = JSON.parse(message.data)

        if (data.type !== 'inspection') return

        setEvent(data.event)
        setStats(data.statistics)
        addEvent(data.event)

        nextIndex.current += 1
      } catch (err) {
        setError(`Invalid stream message: ${String(err)}`)
        stopStream()
      }
    }

    ws.onerror = () => {
      if (socket.current !== ws) return
      setError('WebSocket connection failed')
      stopStream()
    }

    ws.onclose = () => {
      if (socket.current !== ws) return

      socket.current = null
      setRunning(false)
    }
  }

  async function inspectNext() {
    if (running || busy || socket.current) return

    setBusy(true)
    setError('')

    try {
      const result = await api.next(nextIndex.current)
      nextIndex.current += 1

      setEvent(result)
      addEvent(result)
      setStats(await api.statistics())
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  async function inspectFile() {
    if (!file || busy) return

    setBusy(true)
    setError('')

    try {
      const result = await api.inspect(file)

      setUploadEvent(result)
      addEvent(result)
      setStats(await api.statistics())
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  function navigate(destination: Page) {
    stopStream()
    setPage(destination)
  }

  const navigation = [
    { id: 'live', name: 'Live Inspection', icon: Activity },
    { id: 'analytics', name: 'Quality Analytics', icon: BarChart3 },
    { id: 'inspector', name: 'Image Inspector', icon: ScanLine },
    { id: 'models', name: 'Model Performance', icon: Cpu },
  ] as const

  const distribution = [
    { name: 'Accepted', value: stats.passed },
    { name: 'Rejected', value: stats.rejected },
  ]

  const classDistribution = [1, 2, 3, 4].map(c => ({
    name: `Class ${c}`,
    count: history.filter(
      item => item.defects.some(d => d.class_id === c)
    ).length,
  }))

  const latencyHistory = [...history].reverse().map(item => ({
    id: item.id,
    latency: Number(item.timing.total_ms.toFixed(2)),
  }))

  const currentEvent = page === 'inspector' ? uploadEvent : event

  return (
    <div className="app-shell">
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon"><ScanLine size={28} /></div>
          <div>
            <strong>METALVISION<span>AI</span></strong>
            <small>Industrial Intelligence</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map(item => (
            <button
              key={item.id}
              className={`nav-item ${page === item.id ? 'active' : ''}`}
              onClick={() => navigate(item.id)}
            >
              <item.icon size={19} />
              {item.name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="device-card">
            <Cpu size={20} />
            <div>
              <strong>{model?.device ?? 'Unknown device'}</strong>
              <small>{model?.encoder ?? 'Loading model'}</small>
            </div>
          </div>

          <div className="muted small">
            MetalVisionAI · v0.1
            <br />
            Research & engineering prototype
          </div>
        </div>
      </aside>

      <main className="main-content">

        <header className="topbar">
          <div>
            <h1>{navigation.find(n => n.id === page)?.name}</h1>
            <p>Industrial surface defect inspection</p>
          </div>

          <div className="header-actions">
            <button className="icon-button"
              title="Refresh data"
              onClick={() => void refresh()}>
              <RefreshCw size={18} />
            </button>

            <span className={`connection ${online ? 'green' : 'red'}`}>
              {online ? <Wifi size={16} /> : <WifiOff size={16} />}
              {online ? 'System online' : 'Offline'}
            </span>
          </div>
        </header>

        {error && (
          <div className="error-banner">
            {error}
            <button onClick={() => setError('')}>Dismiss</button>
          </div>
        )}

        {page === 'live' && (
          <>
            <div className="metrics-grid">
              <MetricCard label="Total inspections"
                value={format(stats.total)}
                icon={<Layers size={18} />} />

              <MetricCard label="Accepted"
                value={format(stats.passed)}
                color="green"
                icon={<CheckCircle2 size={18} />} />

              <MetricCard label="Rejected"
                value={format(stats.rejected)}
                color="red"
                icon={<XCircle size={18} />} />

              <MetricCard label="Reject rate"
                value={`${stats.reject_rate.toFixed(1)}%`} />

              <MetricCard label="Mean latency"
                value={`${stats.mean_latency_ms.toFixed(1)} ms`}
                icon={<Clock size={18} />} />
            </div>

            <section className="panel">
              <div className="stream-header">
                <div className="line-title">
                  <Factory size={24} />
                  <div>
                    <strong>Production Line 01</strong>
                    <div className="muted small">
                      CAM-01 · Static-image replay
                    </div>
                  </div>
                </div>

                <div className="stream-controls">
                  <select
                    value={fps}
                    disabled={running}
                    onChange={e => setFps(Number(e.target.value))}
                  >
                    {[1, 2, 5, 10].map(rate =>
                      <option key={rate} value={rate}>
                        {rate} FPS requested
                      </option>
                    )}
                  </select>

                  <button disabled={busy}
                    className={running ? 'secondary-button' : 'primary-button'}
                    onClick={running ? stopStream : startStream}>
                    {running ? <Pause size={17} /> : <Play size={17} />}
                    {running ? 'Pause' : 'Start inspection'}
                  </button>

                  <button
                    className="secondary-button"
                    disabled={running || busy}
                    onClick={() => void inspectNext()}>
                    <SkipForward size={17} /> Next
                  </button>
                </div>
              </div>
            </section>

            <div className="image-grid">
              <ImagePanel title="Original surface"
                image={event?.original_image} />

              <ImagePanel title="AI segmentation"
                image={event?.processed_image} />
            </div>

            <section className="panel current-inspection">
              <div>
                <div className="muted small">Current inspection</div>
                <strong>{event?.image_id ?? 'Waiting for input'}</strong>
              </div>

              {event && <Decision decision={event.decision} />}

              <div>
                <div className="muted small">Engine latency</div>
                <strong>
                  {event ? `${event.timing.total_ms.toFixed(1)} ms` : '—'}
                </strong>
              </div>

              <div>
                <div className="muted small">Components</div>
                <strong>{event?.components.length ?? 0}</strong>
              </div>

              <div>
                <div className="muted small">Ground truth</div>
                <strong>
                  {!event || event.actual_defective === null
                    ? '—'
                    : event.actual_defective
                    ? 'Defective' : 'Normal'}
                </strong>
              </div>
            </section>

            <DefectTable event={event} />
            <HistoryTable history={history} />
          </>
        )}

        {page === 'analytics' && (
          <>
            <div className="metrics-grid">
              <MetricCard label="Total inspections" value={stats.total} />
              <MetricCard label="Accepted" value={stats.passed} color="green" />
              <MetricCard label="Rejected" value={stats.rejected} color="red" />
              <MetricCard label="Reject rate"
                value={`${stats.reject_rate.toFixed(2)}%`} />
            </div>

            <div className="charts-grid">

              <section className="panel">
                <div className="panel-heading">Inspection decisions</div>

                {stats.total > 0 ? (
                  <ResponsiveContainer width="100%" height={280}>
                    <PieChart>
                      <Pie data={distribution}
                        dataKey="value" nameKey="name"
                        innerRadius={65} outerRadius={100}>
                        <Cell fill="#42d392" />
                        <Cell fill="#ef5350" />
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                ) : <div className="empty-chart">No data available</div>}

                <div className="chart-legend">
                  <span className="green">● Accepted</span>
                  <span className="red">● Rejected</span>
                </div>
              </section>

              <section className="panel">
                <div className="panel-heading">
                  Defect class frequency
                </div>
                <div className="muted small">
                  Last {history.length} inspections
                </div>

                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={classDistribution}>
                    <CartesianGrid stroke="#263344" strokeDasharray="3 3" />
                    <XAxis dataKey="name" stroke="#8291a7" />
                    <YAxis allowDecimals={false} stroke="#8291a7" />
                    <Tooltip />
                    <Bar dataKey="count" radius={[5, 5, 0, 0]}>
                      {classDistribution.map((_, i) =>
                        <Cell key={i} fill={COLORS[i]} />
                      )}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </section>
            </div>

            <section className="panel">
              <div className="panel-heading">
                Inference pipeline latency — recent inspections
              </div>

              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={latencyHistory}>
                  <CartesianGrid stroke="#263344" strokeDasharray="3 3" />
                  <XAxis dataKey="id" stroke="#8291a7" />
                  <YAxis stroke="#8291a7" unit=" ms" />
                  <Tooltip />
                  <Line type="monotone" dataKey="latency"
                    stroke="#38bdf8" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </section>

            <HistoryTable history={history} />
          </>
        )}

        {page === 'inspector' && (
          <>
            <section className="panel upload-panel">
              <UploadCloud size={44} />

              <h2>Inspect a steel surface</h2>

              <p className="muted">
                Upload a JPG or PNG image with resolution 1600 × 256.
              </p>

              <input
                type="file"
                accept="image/jpeg,image/png"
                onChange={e => {
                  setFile(e.target.files?.[0] ?? null)
                  setUploadEvent(null)
                }}
              />

              <button className="primary-button"
                disabled={!file || busy}
                onClick={() => void inspectFile()}>
                <ScanLine size={18} />
                {busy ? 'Processing...' : 'Analyze image'}
              </button>
            </section>

            {uploadEvent && (
              <>
                <div className="current-inspection panel">
                  <strong>{uploadEvent.image_id}</strong>

                  <Decision decision={uploadEvent.decision} />

                  <span>
                    {uploadEvent.timing.total_ms.toFixed(1)} ms
                  </span>
                </div>

                <div className="image-grid">
                  <ImagePanel title="Original image"
                    image={uploadEvent.original_image} />

                  <ImagePanel title="Predicted segmentation"
                    image={uploadEvent.processed_image} />
                </div>

                <DefectTable event={uploadEvent} />
              </>
            )}
          </>
        )}

        {page === 'models' && (
          <>
            <section className="panel model-card">
              <div className="model-icon"><Cpu size={36} /></div>
              <div>
                <h2>{model?.architecture ?? 'Loading model'}</h2>
                <p className="muted">
                  Encoder: {model?.encoder ?? '—'}
                </p>
              </div>
              <span className="connection green">
                <ShieldCheck size={18} /> Active model
              </span>
            </section>

            <div className="metrics-grid">
              <MetricCard label="Test accuracy"
                value={pct(model?.test_metrics?.accuracy)} />
              <MetricCard label="Test recall"
                value={pct(model?.test_metrics?.recall)}
                color="green" />
              <MetricCard label="Test precision"
                value={pct(model?.test_metrics?.precision)} />
              <MetricCard label="Test F1"
                value={typeof model?.test_metrics?.f1 === 'number'
                  ? model.test_metrics.f1.toFixed(4) : '—'} />
            </div>

            <div className="charts-grid">
              <section className="panel">
                <div className="panel-heading">Model configuration</div>
                <dl className="model-details">
                  <dt>Architecture</dt>
                  <dd>{model?.architecture ?? '—'}</dd>

                  <dt>Encoder</dt>
                  <dd>{model?.encoder ?? '—'}</dd>

                  <dt>Parameters</dt>
                  <dd>{format(model?.parameters ?? 0)}</dd>

                  <dt>Input resolution</dt>
                  <dd>{model?.input_width} × {model?.input_height}</dd>

                  <dt>Output classes</dt>
                  <dd>{model?.classes ?? '—'}</dd>

                  <dt>Device</dt>
                  <dd>{model?.device ?? '—'}</dd>

                  <dt>Mixed precision</dt>
                  <dd>{model?.mixed_precision ? 'Enabled' : 'Disabled'}</dd>
                </dl>
              </section>

              <section className="panel">
                <div className="panel-heading">
                  Industrial calibration
                </div>

                <table>
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Threshold</th>
                      <th>Min. area</th>
                    </tr>
                  </thead>

                  <tbody>
                    {model?.thresholds.map((threshold, i) => (
                      <tr key={i}>
                        <td>
                          <span className="class-dot"
                            style={{ background: COLORS[i] }} />
                          Class {i + 1}
                        </td>
                        <td>{threshold.toFixed(2)}</td>
                        <td>{model.min_areas[i]} px</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            </div>

            <section className="panel">
              <div className="panel-heading">Model roadmap</div>

              <div className="roadmap-item">
                <strong>U-Net ResNet34</strong>
                <span className="green">Available</span>
              </div>

              <div className="roadmap-item">
                <strong>SegFormer</strong>
                <span className="muted">Planned</span>
              </div>

              <div className="roadmap-item">
                <strong>PatchCore</strong>
                <span className="muted">Planned</span>
              </div>
            </section>
          </>
        )}

        {currentEvent && (page === 'live' || page === 'inspector') && (
          <section className="panel">
            <div className="panel-heading">Processing pipeline</div>

            <div className="timing-grid">
              {[
                ['Preprocessing', currentEvent.timing.preprocess_ms],
                ['Inference', currentEvent.timing.inference_ms],
                ['Postprocessing', currentEvent.timing.postprocess_ms],
              ].map(([label, value]) => (
                <div key={label}>
                  <div className="muted small">{label}</div>
                  <strong>{Number(value).toFixed(2)} ms</strong>
                </div>
              ))}
            </div>
          </section>
        )}

        <footer>
          MetalVisionAI · Industrial computer vision prototype
          · Severstal static-image replay
        </footer>
      </main>
    </div>
  )
}

export default App
