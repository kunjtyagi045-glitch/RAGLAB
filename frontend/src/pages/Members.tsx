import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Users, Loader2, ShieldCheck, Search } from 'lucide-react'
import { workspacesApi } from '../api/workspaces'
import { useAuthStore } from '../store/authStore'

const ROLES = ['admin', 'manager', 'employee', 'guest'] as const
type Role = typeof ROLES[number]

const ROLE_COLORS: Record<Role, string> = {
  admin:    'bg-red-500/15 text-red-400',
  manager:  'bg-brand-500/15 text-brand-400',
  employee: 'bg-green-500/15 text-green-400',
  guest:    'bg-gray-500/15 text-gray-400',
}

export default function MembersPage() {
  const qc = useQueryClient()
  const { workspaceId, permissions } = useAuthStore()
  const [searchEmail, setSearchEmail] = useState('')
  const [foundUser, setFoundUser] = useState<{ id: string; email: string; full_name: string } | null>(null)
  const [searchErr, setSearchErr] = useState('')
  const [addErr, setAddErr] = useState('')

  const canManage = permissions.includes('roles:manage')
  const canAdd    = permissions.includes('users:manage')

  const { data: members = [], isLoading } = useQuery({
    queryKey: ['members', workspaceId],
    queryFn: () => workspacesApi.listMembers(workspaceId!),
    enabled: !!workspaceId,
  })

  const roleMut = useMutation({
    mutationFn: ({ user_id, role_name }: { user_id: string; role_name: string }) =>
      workspacesApi.assignRole(workspaceId!, user_id, role_name),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['members', workspaceId] }),
  })

  async function handleSearch() {
    setSearchErr('')
    setFoundUser(null)
    try {
      const user = await workspacesApi.searchUser(searchEmail)
      if (!user) { setSearchErr('No user found with that email.'); return }
      setFoundUser(user)
    } catch {
      setSearchErr('Search failed.')
    }
  }

  const addMut = useMutation({
    mutationFn: () => workspacesApi.addMember(workspaceId!, foundUser!.id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['members', workspaceId] })
      setFoundUser(null)
      setSearchEmail('')
      setAddErr('')
    },
    onError: (e: Error) => setAddErr(e.message),
  })

  return (
    <div className="flex flex-1 flex-col overflow-y-auto p-6">
      <div className="mb-6">
        <h1 className="text-lg font-semibold text-gray-100">Members</h1>
        <p className="text-sm text-gray-500">Manage workspace members and their roles</p>
      </div>

      {/* Add member by email (admin only) */}
      {canAdd && (
        <div className="card mb-6 space-y-3">
          <h2 className="text-sm font-medium text-gray-100">Add member by email</h2>
          {searchErr && <p className="text-xs text-red-400">{searchErr}</p>}
          {addErr && <p className="text-xs text-red-400">{addErr}</p>}
          <div className="flex gap-2">
            <input
              className="input flex-1"
              type="email"
              placeholder="jane@example.com"
              value={searchEmail}
              onChange={(e) => { setSearchEmail(e.target.value); setFoundUser(null) }}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            />
            <button className="btn-ghost" onClick={handleSearch} disabled={!searchEmail}>
              <Search size={14} /> Search
            </button>
          </div>
          {foundUser && (
            <div className="flex items-center justify-between rounded-lg border border-gray-700 bg-surface-800 px-3 py-2">
              <div>
                <p className="text-sm font-medium text-gray-100">{foundUser.full_name}</p>
                <p className="text-xs text-gray-500">{foundUser.email}</p>
              </div>
              <button
                className="btn-primary text-xs"
                onClick={() => addMut.mutate()}
                disabled={addMut.isPending}
              >
                {addMut.isPending ? <Loader2 size={12} className="animate-spin" /> : 'Add to workspace'}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Members list */}
      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-gray-500">
          <Loader2 size={14} className="animate-spin" /> Loading…
        </div>
      ) : members.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-gray-800 py-16 text-center">
          <Users size={32} className="mb-3 text-gray-700" />
          <p className="text-sm text-gray-500">No members yet</p>
        </div>
      ) : (
        <div className="space-y-2">
          {members.map((m) => (
            <div
              key={m.user_id}
              className="flex items-center gap-4 rounded-xl border border-gray-800 bg-surface-900 px-4 py-3"
            >
              <div className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-surface-800 text-sm font-semibold text-gray-300">
                {m.full_name[0]?.toUpperCase() ?? '?'}
              </div>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium text-gray-100">{m.full_name}</p>
                <p className="text-xs text-gray-500">{m.email}</p>
              </div>
              <div className="flex items-center gap-2">
                {/* Current role badge */}
                {m.roles.length === 0 ? (
                  <span className="badge bg-yellow-500/15 text-yellow-400">no role</span>
                ) : (
                  m.roles.map((r) => (
                    <span
                      key={r}
                      className={`badge ${ROLE_COLORS[r as Role] ?? 'bg-gray-500/15 text-gray-400'}`}
                    >
                      <ShieldCheck size={11} className="mr-1" />
                      {r}
                    </span>
                  ))
                )}

                {/* Role selector (admin/manager with roles:manage only) */}
                {canManage && (
                  <select
                    className="rounded-lg border border-gray-700 bg-surface-800 px-2 py-1 text-xs text-gray-300 focus:border-brand-500 focus:outline-none"
                    value={m.roles[0] ?? ''}
                    onChange={(e) =>
                      roleMut.mutate({ user_id: m.user_id, role_name: e.target.value })
                    }
                  >
                    <option value="" disabled>Change role…</option>
                    {ROLES.map((r) => (
                      <option key={r} value={r}>{r}</option>
                    ))}
                  </select>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
