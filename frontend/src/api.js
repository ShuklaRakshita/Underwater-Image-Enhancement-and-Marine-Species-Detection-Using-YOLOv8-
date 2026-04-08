import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000',
  timeout: 120000,
})

export const enhanceImage = async (file) => {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post('/enhance', form, { headers: { 'Content-Type': 'multipart/form-data' }})
  return data
}

export const detectObjects = async (file, params = {}) => {
  const form = new FormData()
  form.append('file', file)
  if (params.conf !== undefined) form.append('conf', String(params.conf))
  if (params.iou !== undefined) form.append('iou', String(params.iou))
  const { data } = await api.post('/detect', form)
  return data
}

export const enhanceDetect = async (file, params = {}) => {
  const form = new FormData()
  form.append('file', file)
  if (params.conf !== undefined) form.append('conf', String(params.conf))
  if (params.iou !== undefined) form.append('iou', String(params.iou))
  const { data } = await api.post('/enhance_detect', form)
  return data
}

export const uploadDatasetZip = async (zipFile) => {
  const form = new FormData()
  form.append('file', zipFile)
  const { data } = await api.post('/upload_dataset', form, { headers: { 'Content-Type': 'multipart/form-data' }})
  return data
}

export const trainYolo = async (options = {}) => {
  const form = new FormData()
  form.append('epochs', String(options.epochs ?? 50))
  form.append('imgsz', String(options.imgsz ?? 640))
  form.append('batch', String(options.batch ?? 8))
  form.append('device', options.device ?? 'cpu')
  form.append('model_name', options.model_name ?? 'yolov8n.pt')
  form.append('data_yaml_path', options.data_yaml_path ?? '')
  const { data } = await api.post('/train_yolo', form)
  return data
}

export const trainYoloStart = async (options = {}) => {
  const form = new FormData()
  form.append('epochs', String(options.epochs ?? 50))
  form.append('imgsz', String(options.imgsz ?? 640))
  form.append('batch', String(options.batch ?? 8))
  form.append('device', options.device ?? 'cpu')
  form.append('model_name', options.model_name ?? 'yolov8n.pt')
  form.append('data_yaml_path', options.data_yaml_path ?? '')
  const { data } = await api.post('/train_yolo_start', form)
  return data
}

export const trainYoloStatus = async () => {
  const { data } = await api.get('/train_yolo_status')
  return data
}

export const trainYoloStop = async () => {
  const { data } = await api.post('/train_yolo_stop')
  return data
}

export default api
