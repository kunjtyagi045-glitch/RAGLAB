import { api } from './client'

export interface LoginResponse {
  access_token: string
  token_type: string
  expires_in: number
}

export interface MeResponse {
  user: { id: string; email: string; full_name: string; is_active: boolean; is_verified: boolean }
  workspace_id: string
  roles: string[]
  permissions: string[]
}

export interface UserResponse {
  id: string
  email: string
  full_name: string
  is_active: boolean
  is_verified: boolean
  workspace_id?: string
}

export const authApi = {
  register: (email: string, password: string, full_name: string) =>
    api.post<UserResponse>('/auth/register', { email, password, full_name }),

  login: (email: string, password: string) =>
    api.post<LoginResponse>('/auth/login', { email, password }),

  selectWorkspace: (workspace_id: string) =>
    api.post<LoginResponse>('/auth/select-workspace', { workspace_id }),

  logout: () => api.post<{ message: string }>('/auth/logout'),

  me: () => api.get<MeResponse>('/auth/me'),

  changePassword: (current_password: string, new_password: string) =>
    api.post<{ message: string }>('/auth/change-password', { current_password, new_password }),
}
