import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { authApi } from '../api/auth'
import { workspacesApi } from '../api/workspaces'
import { useAuthStore } from '../store/authStore'

export default function LoginPage() {
  const navigate = useNavigate()
  const { setAuth } = useAuthStore()
  const [form, setForm] = useState({ email: '', password: '' })
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      // Step 1: login with email + password only
      const res = await authApi.login(form.email, form.password)
      useAuthStore.setState({ accessToken: res.access_token })

      // Step 2: fetch workspaces
      const workspaces = await workspacesApi.list()

      if (workspaces.length === 0) {
        setError('No workspaces found. Please contact your administrator.')
        return
      }

      // Step 3: auto-select if only one, else go to workspace picker
      const target = workspaces.length === 1 ? workspaces[0] : null

      if (target) {
        const scoped = await authApi.selectWorkspace(target.id)
        useAuthStore.setState({ accessToken: scoped.access_token })
        const me = await authApi.me()
        setAuth(scoped.access_token, me.workspace_id, me.user, me.permissions)
        navigate('/chat')
      } else {
        // Multiple workspaces — go to workspace selection screen
        const me = await authApi.me()
        setAuth(res.access_token, '', me.user, me.permissions)
        navigate('/')
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Login failed'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-surface-950 px-4">
      <div className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-brand-500 text-lg font-bold text-white">
            R
          </div>
          <h1 className="text-xl font-semibold text-gray-100">Sign in to RAGLab</h1>
          <p className="mt-1 text-sm text-gray-500">
            Don't have an account?{' '}
            <Link to="/register" className="text-brand-400 hover:underline">
              Register
            </Link>
          </p>
        </div>

        <form onSubmit={handleSubmit} className="card space-y-4">
          {error && (
            <div className="rounded-lg border border-red-800 bg-red-950/50 px-3 py-2 text-xs text-red-400">
              {error}
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Email</label>
            <input
              className="input"
              type="email"
              autoComplete="email"
              placeholder="you@example.com"
              value={form.email}
              onChange={(e) => setForm({ ...form, email: e.target.value })}
              required
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Password</label>
            <input
              className="input"
              type="password"
              autoComplete="current-password"
              placeholder="••••••••"
              value={form.password}
              onChange={(e) => setForm({ ...form, password: e.target.value })}
              required
            />
          </div>

          <button className="btn-primary w-full" disabled={loading}>
            {loading ? 'Signing in…' : 'Sign in'}
          </button>
        </form>
      </div>
    </div>
  )
}
