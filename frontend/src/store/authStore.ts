import { create } from 'zustand'
import { persist } from 'zustand/middleware'

interface AuthState {
  accessToken: string | null
  workspaceId: string | null
  user: { id: string; email: string; full_name: string } | null
  permissions: string[]
  setAuth: (token: string, workspaceId: string, user: AuthState['user'], permissions: string[]) => void
  clearAuth: () => void
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      accessToken: null,
      workspaceId: null,
      user: null,
      permissions: [],
      setAuth: (accessToken, workspaceId, user, permissions) =>
        set({ accessToken, workspaceId, user, permissions }),
      clearAuth: () =>
        set({ accessToken: null, workspaceId: null, user: null, permissions: [] }),
    }),
    {
      name: 'raglab-auth',
      // Don't persist the actual token in localStorage in production —
      // keep it in-memory only. For this dev build, persist for convenience.
    }
  )
)
