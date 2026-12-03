export interface Timing {
  preprocess_ms: number
  inference_ms: number
  postprocess_ms: number
  total_ms: number
}

export interface Defect {
  class_id: number
  area_pixels: number
  area_percentage: number
  mean_confidence: number
  max_confidence: number
}

export interface Component {
  class_id: number
  bbox: number[]
  area_pixels: number
}

export interface Inspection {
  id: number
  timestamp: string
  image_id: string
  source: string
  decision: 'PASS' | 'REJECT'
  actual_defective: boolean | null
  detected_classes: number
  defects: Defect[]
  components: Component[]
  timing: Timing
  original_image?: string
  processed_image?: string
}

export interface Statistics {
  total: number
  passed: number
  rejected: number
  reject_rate: number
  mean_latency_ms: number
}

export interface ModelInfo {
  architecture: string
  encoder: string
  parameters: number
  device: string
  input_height: number
  input_width: number
  classes: number
  thresholds: number[]
  min_areas: number[]
  mixed_precision: boolean
  test_metrics?: Record<string, number | string>
}

export interface StreamMessage {
  type: string
  source: string
  event: Inspection
  statistics: Statistics
}

async function request<T>(
  url: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(url, options)

  if (!response.ok) {
    const body = await response.json().catch(() => null)

    throw new Error(
      typeof body?.detail === 'string'
        ? body.detail
        : `HTTP error ${response.status}`
    )
  }

  return response.json()
}

export const api = {
  health: () =>
    request<{status: string; device: string}>('/api/health'),

  model: () =>
    request<ModelInfo>('/api/model'),

  statistics: () =>
    request<Statistics>('/api/statistics'),

  history: (limit = 100) =>
    request<Inspection[]>(`/api/history?limit=${limit}`),

  next: (index: number) =>
    request<Inspection>(
      `/api/demo/next?index=${index}`,
      { method: 'POST' }
    ),

  inspect: (file: File) => {
    const data = new FormData()
    data.append('file', file)

    return request<Inspection>('/api/inspect', {
      method: 'POST',
      body: data,
    })
  },

  websocket: (fps: number, start: number) => {
    const protocol =
      window.location.protocol === 'https:' ? 'wss:' : 'ws:'

    return new WebSocket(
      `${protocol}//${window.location.host}/ws/inspection?fps=${fps}&start=${start}`
    )
  },
}
