import { api } from './client'
import type { UserResponse } from './auth'

export { type UserResponse }

export interface Workspace {
  id: string
  name: string
  slug: string
  description: string | null
  is_active: boolean
  permission_version: number
}

export interface Member {
  user_id: string
  email: string
  full_name: string
  roles: string[]
}

export const workspacesApi = {
  list: () => api.get<Workspace[]>('/workspaces'),

  create: (name: string, slug: string, description?: string) =>
    api.post<Workspace>('/workspaces', { name, slug, description }),

  addMember: (workspace_id: string, user_id: string) =>
    api.post<{ message: string }>(`/workspaces/${workspace_id}/members`, { user_id }),

  listMembers: (workspace_id: string) =>
    api.get<Member[]>(`/workspaces/${workspace_id}/members`),

  assignRole: (workspace_id: string, user_id: string, role_name: string) =>
    api.put<{ message: string }>(`/workspaces/${workspace_id}/members/${user_id}/role`, { role_name }),

  searchUser: (email: string) =>
    api.get<UserResponse | null>(`/users/search?email=${encodeURIComponent(email)}`),
}
