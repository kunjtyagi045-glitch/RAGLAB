import { api } from './client'

export interface Document {
  id: string
  filename: string
  source_type: string
  content_hash: string
  file_size_bytes: number | null
  is_indexed: boolean
  current_version: number
  created_at: string
}

export interface IngestionJob {
  job_id: string
  document_id: string
  status: string
  filename: string
  source_type: string
  char_count: number
  is_duplicate: boolean
}

export interface JobStatus {
  id: string
  document_id: string
  status: string
  chunks_created: number
  error_message: string | null
  created_at: string
}

export const documentsApi = {
  list: (workspace_id: string, limit = 50, offset = 0) =>
    api.get<Document[]>(`/workspaces/${workspace_id}/documents?limit=${limit}&offset=${offset}`),

  get: (workspace_id: string, document_id: string) =>
    api.get<Document>(`/workspaces/${workspace_id}/documents/${document_id}`),

  upload: (workspace_id: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return api.upload<IngestionJob>(`/workspaces/${workspace_id}/documents`, fd)
  },

  ingestUrl: (workspace_id: string, url: string) =>
    api.post<IngestionJob>(`/workspaces/${workspace_id}/documents/url`, { url }),

  delete: (workspace_id: string, document_id: string) =>
    api.delete<void>(`/workspaces/${workspace_id}/documents/${document_id}`),

  getJob: (workspace_id: string, job_id: string) =>
    api.get<JobStatus>(`/workspaces/${workspace_id}/jobs/${job_id}`),
}
