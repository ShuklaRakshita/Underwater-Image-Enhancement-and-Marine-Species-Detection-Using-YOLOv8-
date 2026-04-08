import { useLocation, Link } from 'react-router-dom'
import ImagePreview from '../components/ImagePreview'

export default function Result() {
  const { state } = useLocation()
  const original = state?.original
  const result = state?.result
  const enhanced = state?.enhanced
  const detected = state?.detected
  const mode = state?.mode || 'Result'
  const detections = state?.detections || []

  const onDownload = () => {
    const target = detected || result || enhanced
    if (!target) return
    const a = document.createElement('a')
    a.href = target
    a.download = `${mode.toLowerCase().replace(/\s+/g,'_')}_result.png`
    a.click()
  }

  return (
    <div className="max-w-6xl mx-auto p-4 space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-semibold">{mode} Output</h2>
        <Link to="/" className="text-blue-600">← Back</Link>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <ImagePreview title="Original" src={original} />
        <ImagePreview title={enhanced ? 'Enhanced' : 'Processed'} src={enhanced || result} />
        <ImagePreview title="Detected" src={detected || (result && mode.includes('Detect') ? result : '')} actions={
          <button onClick={onDownload} className="px-3 py-1.5 rounded bg-blue-600 text-white">Download</button>
        } />
      </div>
      {detections.length > 0 && (
        <div className="bg-white border rounded p-4">
          <h3 className="font-medium mb-2">Detections</h3>
          <div className="text-sm space-y-1">
            {detections.map((d, i) => (
              <div key={i} className="flex items-center gap-3">
                <span className="inline-block min-w-24">{d.label}</span>
                <span className="text-slate-500">{(d.confidence * 100).toFixed(1)}%</span>
                <span className="text-slate-400">[{d.box.x1}, {d.box.y1}, {d.box.x2}, {d.box.y2}]</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
