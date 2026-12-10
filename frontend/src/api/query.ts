import { useAuthStore } from '../store/authStore'

const API_BASE = `${import.meta.env.VITE_API_URL ?? 'http://localhost:8000'}/api/v1`

export interface Citation {
  source_id: string
  chunk_id: string
  document_id: string
  document_version: number
  filename: string
  page_number: number | null
  excerpt: string
  retrieval_score: number | null
  rerank_score: number | null
}

export interface QueryResponse {
  query: string
  answer: string
  citations: Citation[]
}

export async function queryWorkspace(
  workspace_id: string,
  query: string,
  conversation_history: { role: string; content: string }[] = [],
): Promise<QueryResponse> {
  const token = useAuthStore.getState().accessToken
  const res = await fetch(`${API_BASE}/workspaces/${workspace_id}/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ query, conversation_history }),
  })
  if (!res.ok) throw new Error(`Query failed: ${res.status}`)
  return res.json()
}

export async function* streamQuery(
  workspace_id: string,
  query: string,
  conversation_history: { role: string; content: string }[] = [],
): AsyncGenerator<{ type: 'delta'; text: string } | { type: 'done'; citations: Citation[] }> {
  const token = useAuthStore.getState().accessToken

  const res = await fetch(`${API_BASE}/workspaces/${workspace_id}/query/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ query, conversation_history }),
  })

  if (!res.ok || !res.body) throw new Error(`Stream failed: ${res.status}`)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const data = line.slice(6)
        if (!data) continue

        try {
          const parsed = JSON.parse(data)
          if (parsed.event === 'done') {
            yield { type: 'done', citations: parsed.citations ?? [] }
          }
        } catch {
          // Plain text delta — not JSON
          yield { type: 'delta', text: data }
        }
      }
    }
  } finally {
    reader.cancel()
  }
}
