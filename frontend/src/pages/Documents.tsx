import { useRef, useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Upload, Trash2, FileText, FileSpreadsheet, Globe, Loader2,
  CheckCircle2, AlertCircle, Clock,
} from 'lucide-react'
import { documentsApi, type Document } from '../api/documents'
import { useAuthStore } from '../store/authStore'
import { clsx } from 'clsx'

function fileIcon(source_type: string) {
  if (source_type === 'web') return <Globe size={15} className="text-blue-400" />
  if (source_type === 'csv') return <FileSpreadsheet size={15} className="text-green-400" />
  return <FileText size={15} className="text-gray-400" />
}

function statusBadge(is_indexed: boolean) {
  if (is_indexed)
    return (
      <span className="badge flex items-center gap-1 bg-green-500/10 text-green-400">
        <CheckCircle2 size={11} /> indexed
      </span>
    )
  return (
    <span className="badge flex items-center gap-1 bg-yellow-500/10 text-yellow-400">
      <Clock size={11} /> pending
    </span>
  )
}

function formatBytes(bytes: number | null) {
  if (!bytes) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

export default function DocumentsPage() {
  const { workspaceId } = useAuthStore()
  const qc = useQueryClient()
  const fileRef = useRef<HTMLInputElement>(null)
  const [urlInput, setUrlInput] = useState('')
  const [urlError, setUrlError] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const { data: docs = [], isLoading } = useQuery({
    queryKey: ['documents', workspaceId],
    queryFn: () => documentsApi.list(workspaceId!),
    enabled: !!workspaceId,
    refetchInterval: 5000,
  })

  const uploadMut = useMutation({
    mutationFn: (file: File) => documentsApi.upload(workspaceId!, file),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['documents', workspaceId] }); setUploadError('') },
    onError: (e: Error) => setUploadError(e.message),
  })

  const urlMut = useMutation({
    mutationFn: (url: string) => documentsApi.ingestUrl(workspaceId!, url),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['documents', workspaceId] }); setUrlInput(''); setUrlError('') },
    onError: (e: Error) => setUrlError(e.message),
  })

  async function handleDelete(id: string) {
    setDeletingId(id)
    try {
      await documentsApi.delete(workspaceId!, id)
      qc.invalidateQueries({ queryKey: ['documents', workspaceId] })
    } finally {
      setDeletingId(null)
    }
  }

  if (!workspaceId) {
    return (
      <div className="flex flex-1 items-center justify-center text-sm text-gray-500">
        Select a workspace first.
      </div>
    )
  }

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-gray-800 px-6 py-4">
        <h1 className="text-base font-semibold text-gray-100">Documents</h1>
        <div className="flex items-center gap-2">
          <input ref={fileRef} type="file" className="hidden"
            accept=".pdf,.docx,.csv,.txt,.md"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) uploadMut.mutate(f) }}
          />
          <button
            className="btn-primary"
            onClick={() => fileRef.current?.click()}
            disabled={uploadMut.isPending}
          >
            {uploadMut.isPending ? <Loader2 size={14} className="animate-spin" /> : <Upload size={14} />}
            Upload file
          </button>
        </div>
      </div>

      <div className="flex flex-1 flex-col gap-4 overflow-y-auto p-6">
        {/* Upload errors */}
        {uploadError && (
          <div className="flex items-center gap-2 rounded-lg border border-red-800 bg-red-950/40 px-3 py-2 text-xs text-red-400">
            <AlertCircle size={13} /> {uploadError}
          </div>
        )}

        {/* URL ingest */}
        <div className="card">
          <p className="mb-2 text-xs font-medium text-gray-400">Ingest from URL</p>
          <div className="flex gap-2">
            <input
              className="input"
              type="url"
              placeholder="https://example.com/page"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
            />
            <button
              className="btn-primary flex-shrink-0"
              onClick={() => urlMut.mutate(urlInput)}
              disabled={urlMut.isPending || !urlInput}
            >
              {urlMut.isPending ? <Loader2 size={14} className="animate-spin" /> : 'Ingest'}
            </button>
          </div>
          {urlError && <p className="mt-1.5 text-xs text-red-400">{urlError}</p>}
        </div>

        {/* Document list */}
        {isLoading ? (
          <div className="flex items-center gap-2 text-sm text-gray-500">
            <Loader2 size={14} className="animate-spin" /> Loading…
          </div>
        ) : docs.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-gray-800 py-16">
            <FileText size={32} className="mb-3 text-gray-700" />
            <p className="text-sm text-gray-500">No documents yet</p>
          </div>
        ) : (
          <div className="overflow-hidden rounded-xl border border-gray-800">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800 bg-surface-900/50 text-left text-xs font-medium text-gray-500">
                  <th className="px-4 py-2.5">File</th>
                  <th className="px-4 py-2.5">Size</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Added</th>
                  <th className="px-4 py-2.5" />
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800">
                {docs.map((doc: Document) => (
                  <tr key={doc.id} className="bg-surface-900 transition-colors hover:bg-surface-800">
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        {fileIcon(doc.source_type)}
                        <span className="max-w-[200px] truncate font-medium text-gray-100">
                          {doc.filename}
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{formatBytes(doc.file_size_bytes)}</td>
                    <td className="px-4 py-3">{statusBadge(doc.is_indexed)}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">
                      {new Date(doc.created_at).toLocaleDateString()}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        className={clsx(
                          'rounded p-1 text-gray-600 transition-colors hover:bg-red-900/30 hover:text-red-400',
                          deletingId === doc.id && 'opacity-50',
                        )}
                        onClick={() => handleDelete(doc.id)}
                        disabled={deletingId === doc.id}
                      >
                        {deletingId === doc.id
                          ? <Loader2 size={14} className="animate-spin" />
                          : <Trash2 size={14} />}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
