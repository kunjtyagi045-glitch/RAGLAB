import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { FileText, MessageSquare, LogOut, Database, ChevronDown, Users } from 'lucide-react'
import { useAuthStore } from '../store/authStore'
import { authApi } from '../api/auth'
import { clsx } from 'clsx'

export default function Layout() {
  const { user, clearAuth, permissions } = useAuthStore()
  const canSeeMembers = permissions.includes('users:read')

  const NAV = [
    { to: '/', label: 'Workspaces', icon: Database, end: true },
    { to: '/documents', label: 'Documents', icon: FileText, end: false },
    ...(canSeeMembers ? [{ to: '/members', label: 'Members', icon: Users, end: false }] : []),
    { to: '/chat', label: 'Chat', icon: MessageSquare, end: false },
  ]
  const navigate = useNavigate()

  async function handleLogout() {
    try { await authApi.logout() } catch { /* ignore */ }
    clearAuth()
    navigate('/login')
  }

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <aside className="flex w-56 flex-shrink-0 flex-col border-r border-gray-800 bg-surface-900">
        {/* Logo */}
        <div className="flex items-center gap-2 px-4 py-5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-brand-500 text-xs font-bold text-white">
            R
          </div>
          <span className="text-sm font-semibold tracking-wide text-gray-100">RAGLab</span>
        </div>

        {/* Nav */}
        <nav className="flex-1 space-y-0.5 px-2 py-2">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                clsx(
                  'flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-brand-500/15 text-brand-400'
                    : 'text-gray-400 hover:bg-surface-800 hover:text-gray-100',
                )
              }
            >
              <Icon size={16} />
              {label}
            </NavLink>
          ))}
        </nav>

        {/* User */}
        <div className="border-t border-gray-800 p-3">
          <div className="mb-1 flex items-center justify-between rounded-lg px-2 py-1.5">
            <div className="min-w-0">
              <p className="truncate text-xs font-medium text-gray-100">{user?.full_name}</p>
              <p className="truncate text-xs text-gray-500">{user?.email}</p>
            </div>
            <ChevronDown size={14} className="text-gray-500" />
          </div>
          <button
            onClick={handleLogout}
            className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-gray-500 transition-colors hover:bg-surface-800 hover:text-red-400"
          >
            <LogOut size={13} />
            Sign out
          </button>
        </div>
      </aside>

      {/* Main */}
      <main className="flex flex-1 flex-col overflow-hidden">
        <Outlet />
      </main>
    </div>
  )
}
