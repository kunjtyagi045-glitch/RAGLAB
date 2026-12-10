import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Plus, Database, ChevronRight, Loader2 } from 'lucide-react'
import { workspacesApi, type Workspace } from '../api/workspaces'
import { authApi } from '../api/auth'
import { useAuthStore } from '../store/authStore'

export default function WorkspacePage() {
  const qc = useQueryClient()
  const navigate = useNavigate()
  const { workspaceId, setAuth, accessToken, user, permissions } = useAuthStore()
  const [showCreate, setShowCreate] = useState(false)
  const [form, setForm] = useState({ name: '', slug: '', description: '' })
  const [createErr, setCreateErr] = useState('')

  const { data: workspaces = [], isLoading } = useQuery({
    queryKey: ['workspaces'],
    queryFn: workspacesApi.list,
  })

  const createMut = useMutation({
    mutationFn: () =>
      workspacesApi.create(form.name, form.slug, form.description || undefined),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspaces'] })
      setShowCreate(false)
      setForm({ name: '', slug: '', description: '' })
    },
    onError: (e: Error) => setCreateErr(e.message),
  })

  async function selectWorkspace(ws: Workspace) {
    if (!user) return
    try {
      // Get a new workspace-scoped token with correct roles/permissions
      const scoped = await authApi.selectWorkspace(ws.id)
      useAuthStore.setState({ accessToken: scoped.access_token })
      const me = await authApi.me()
      setAuth(scoped.access_token, me.workspace_id, me.user, me.permissions)
      navigate('/chat')
    } catch {
      // fallback: use existing token
      setAuth(accessToken!, ws.id, user, permissions)
      navigate('/chat')
    }
  }

  return (
    <div className="flex flex-1 flex-col overflow-y-auto p-6">
      {/* Header */}
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold text-gray-100">Workspaces</h1>
          <p className="text-sm text-gray-500">Select a workspace to start querying</p>
        </div>
        <button
          className="btn-primary"
          onClick={() => { setShowCreate(true); setCreateErr('') }}
        >
          <Plus size={15} />
          New workspace
        </button>
      </div>

      {/* Create form */}
      {showCreate && (
        <div className="card mb-6 space-y-3">
          <h2 className="text-sm font-medium text-gray-100">Create workspace</h2>
          {createErr && (
            <p className="text-xs text-red-400">{createErr}</p>
          )}
          <input
            className="input"
            placeholder="Name"
            value={form.name}
            onChange={(e) => setForm({ ...form, name: e.target.value })}
          />
          <input
            className="input"
            placeholder="Slug (lowercase, hyphens)"
            value={form.slug}
            onChange={(e) =>
              setForm({ ...form, slug: e.target.value.toLowerCase().replace(/[^a-z0-9-]/g, '-') })
            }
          />
          <input
            className="input"
            placeholder="Description (optional)"
            value={form.description}
            onChange={(e) => setForm({ ...form, description: e.target.value })}
          />
          <div className="flex gap-2">
            <button
              className="btn-primary"
              onClick={() => createMut.mutate()}
              disabled={createMut.isPending || !form.name || !form.slug}
            >
              {createMut.isPending ? <Loader2 size={14} className="animate-spin" /> : null}
              Create
            </button>
            <button className="btn-ghost" onClick={() => setShowCreate(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* List */}
      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-gray-500">
          <Loader2 size={14} className="animate-spin" /> Loading…
        </div>
      ) : workspaces.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-gray-800 py-16 text-center">
          <Database size={32} className="mb-3 text-gray-700" />
          <p className="text-sm text-gray-500">No workspaces yet</p>
          <p className="mt-1 text-xs text-gray-600">Create one to get started</p>
        </div>
      ) : (
        <div className="space-y-2">
          {workspaces.map((ws) => (
            <button
              key={ws.id}
              onClick={() => selectWorkspace(ws)}
              className="flex w-full items-center gap-3 rounded-xl border border-gray-800 bg-surface-900 p-4 text-left transition-colors hover:border-brand-500/40 hover:bg-surface-800"
            >
              <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-lg bg-brand-500/15 text-sm font-semibold text-brand-400">
                {ws.name[0].toUpperCase()}
              </div>
              <div className="min-w-0 flex-1">
                <p className="font-medium text-gray-100">{ws.name}</p>
                <p className="truncate text-xs text-gray-500">
                  {ws.description ?? ws.slug}
                </p>
              </div>
              <div className="flex items-center gap-2">
                {workspaceId === ws.id && (
                  <span className="badge bg-brand-500/15 text-brand-400">active</span>
                )}
                <ChevronRight size={16} className="text-gray-600" />
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
