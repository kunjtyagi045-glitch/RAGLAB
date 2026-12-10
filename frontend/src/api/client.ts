import { useAuthStore } from '../store/authStore'

const BASE = `${import.meta.env.VITE_API_URL ?? 'http://localhost:8000'}/api/v1`

export class ApiError extends Error {
  constructor(
    public status: number,
    public body: { error?: string; detail?: string },
  ) {
    super(body.error ?? `HTTP ${status}`)
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const token = useAuthStore.getState().accessToken
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.headers as Record<string, string> ?? {}),
  }

  const res = await fetch(`${BASE}${path}`, { ...options, headers })

  if (res.status === 401) {
    useAuthStore.getState().clearAuth()
    window.location.href = '/login'
    throw new ApiError(401, { error: 'Session expired' })
  }

  if (!res.ok) {
    let body: { error?: string; detail?: string } = {}
    try { body = await res.json() } catch { /* empty */ }
    throw new ApiError(res.status, body)
  }

  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

export const api = {
  get:    <T>(path: string) => request<T>(path),
  post:   <T>(path: string, body?: unknown) =>
    request<T>(path, { method: 'POST', body: body ? JSON.stringify(body) : undefined }),
  put:    <T>(path: string, body: unknown) =>
    request<T>(path, { method: 'PUT', body: JSON.stringify(body) }),
  patch:  <T>(path: string, body: unknown) =>
    request<T>(path, { method: 'PATCH', body: JSON.stringify(body) }),
  delete: <T>(path: string) => request<T>(path, { method: 'DELETE' }),

  upload: <T>(path: string, formData: FormData) => {
    const token = useAuthStore.getState().accessToken
    return fetch(`${BASE}${path}`, {
      method: 'POST',
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      body: formData,
    }).then(async (res) => {
      if (!res.ok) {
        let body: { error?: string; detail?: string } = {}
        try { body = await res.json() } catch { /* empty */ }
        throw new ApiError(res.status, body)
      }
      return res.json() as Promise<T>
    })
  },

  stream: (path: string, body: unknown): ReadableStreamDefaultReader<Uint8Array> => {
    const token = useAuthStore.getState().accessToken
    const ctrl = new AbortController()
    const reader = { aborted: false } as unknown as ReadableStreamDefaultReader<Uint8Array>

    fetch(`${BASE}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    }).then((res) => {
      if (!res.body) throw new Error('No response body')
      const r = res.body.getReader()
      Object.assign(reader, r)
    })

    return reader
  },
}
