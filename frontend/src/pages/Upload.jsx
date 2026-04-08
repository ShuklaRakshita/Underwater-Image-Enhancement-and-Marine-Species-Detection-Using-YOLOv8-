import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { enhanceImage, detectObjects, enhanceDetect, uploadDatasetZip, trainYolo, trainYoloStart, trainYoloStatus, trainYoloStop } from '../api'
import ImagePreview from '../components/ImagePreview'

export default function Upload() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [loading, setLoading] = useState(false)
  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.45)

  const [zip, setZip] = useState(null)
  const [trainMsg, setTrainMsg] = useState('')
  const [trainStatus, setTrainStatus] = useState({ running: false, message: 'idle' })

  const navigate = useNavigate()

  const onFileChange = (e) => {
    const f = e.target.files?.[0]
    setFile(f || null)
    if (f) setPreview(URL.createObjectURL(f))
  }

  const onEnhance = async () => {
    if (!file) return
    setLoading(true)
    try {
      const res = await enhanceImage(file)
      navigate('/result', { state: { original: preview, result: `data:image/png;base64,${res.result_base64_png}`, mode: 'Enhancement' } })
    } catch (e) {
      alert('Enhancement failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onDetect = async () => {
    if (!file) return
    setLoading(true)
    try {
      const res = await detectObjects(file, { conf, iou })
      navigate('/result', { state: { original: preview, result: `data:image/png;base64,${res.result_base64_png}`, mode: 'Detection', detections: res.detections } })
    } catch (e) {
      alert('Detection failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onEnhanceDetect = async () => {
    if (!file) return
    setLoading(true)
    try {
      const res = await enhanceDetect(file, { conf, iou })
      navigate('/result', { state: { original: preview, enhanced: `data:image/png;base64,${res.enhanced_base64_png}`, detected: `data:image/png;base64,${res.detected_base64_png}`, mode: 'Enhance + Detect', detections: res.detections } })
    } catch (e) {
      alert('Pipeline failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onUploadZip = async () => {
    if (!zip) return
    setLoading(true)
    try {
      const res = await uploadDatasetZip(zip)
      setTrainMsg('Dataset uploaded to: ' + res.dataset_dir)
    } catch (e) {
      alert('Upload failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onTrain = async () => {
    setLoading(true)
    try {
      const res = await trainYolo({})
      setTrainMsg('Training finished. Weights: ' + res.best_weights)
    } catch (e) {
      alert('Training failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onTrainStart = async () => {
    setLoading(true)
    try {
      const res = await trainYoloStart({})
      setTrainMsg('Training started')
      await refreshStatus()
    } catch (e) {
      alert('Start failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const onTrainStop = async () => {
    setLoading(true)
    try {
      const res = await trainYoloStop()
      setTrainMsg('Stop requested')
      await refreshStatus()
    } catch (e) {
      alert('Stop failed: ' + (e?.response?.data?.error || e.message))
    } finally {
      setLoading(false)
    }
  }

  const refreshStatus = async () => {
    try {
      const st = await trainYoloStatus()
      setTrainStatus(st)
    } catch (e) {
      // ignore transient errors
    }
  }

  useEffect(() => {
    refreshStatus()
    const id = setInterval(refreshStatus, 2000)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="max-w-6xl mx-auto p-4 space-y-6">
      <div className="bg-white border rounded-lg p-4">
        <h2 className="text-lg font-semibold mb-3">Upload Image</h2>
        <div className="flex flex-col sm:flex-row gap-4 items-start">
          <input type="file" accept="image/*" onChange={onFileChange} />
          <div className="flex items-center gap-3">
            <button onClick={onEnhance} disabled={!file || loading} className="px-4 py-2 rounded bg-blue-600 text-white disabled:opacity-50">{loading ? 'Processing...' : 'Enhance Underwater Image'}</button>
            <button onClick={onDetect} disabled={!file || loading} className="px-4 py-2 rounded bg-emerald-600 text-white disabled:opacity-50">{loading ? 'Processing...' : 'Detect Objects'}</button>
            <button onClick={onEnhanceDetect} disabled={!file || loading} className="px-4 py-2 rounded bg-indigo-700 text-white disabled:opacity-50">{loading ? 'Processing...' : 'Enhance + Detect'}</button>
          </div>
        </div>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
          <ImagePreview title="Original" src={preview} />
        </div>
      </div>

      <div className="bg-white border rounded-lg p-4">
        <h2 className="text-lg font-semibold mb-3">YOLO Training</h2>
        <div className="flex flex-col sm:flex-row gap-3 items-start">
          <input type="file" accept=".zip" onChange={(e) => setZip(e.target.files?.[0] || null)} />
          <button onClick={onUploadZip} disabled={!zip || loading} className="px-4 py-2 rounded bg-slate-700 text-white disabled:opacity-50">Upload Dataset ZIP</button>
          <button onClick={onTrain} disabled={loading} className="px-4 py-2 rounded bg-indigo-600 text-white disabled:opacity-50">Train (blocking)</button>
          <button onClick={onTrainStart} disabled={loading || trainStatus.running} className="px-4 py-2 rounded bg-emerald-600 text-white disabled:opacity-50">Start</button>
          <button onClick={onTrainStop} disabled={loading || !trainStatus.running} className="px-4 py-2 rounded bg-rose-600 text-white disabled:opacity-50">Stop</button>
        </div>
        <div className="text-sm text-slate-700 mt-3 space-y-1">
          {trainMsg && <p>{trainMsg}</p>}
          <p><span className="font-medium">Running:</span> {String(trainStatus.running)}</p>
          <p><span className="font-medium">Message:</span> {trainStatus.message}</p>
        </div>
      </div>
    </div>
  )
}
