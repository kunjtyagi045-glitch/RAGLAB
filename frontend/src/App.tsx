import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { useAuthStore } from './store/authStore'
import LoginPage from './pages/Login'
import RegisterPage from './pages/Register'
import WorkspacePage from './pages/Workspace'
import ChatPage from './pages/Chat'
import DocumentsPage from './pages/Documents'
import MembersPage from './pages/Members'
import Layout from './components/Layout'

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { accessToken, workspaceId } = useAuthStore()
  const location = useLocation()
  if (!accessToken) return <Navigate to="/login" replace />
  if (!workspaceId && location.pathname !== '/') return <Navigate to="/" replace />
  return <>{children}</>
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <Layout />
            </ProtectedRoute>
          }
        >
          <Route index element={<WorkspacePage />} />
          <Route path="documents" element={<DocumentsPage />} />
          <Route path="members" element={<MembersPage />} />
          <Route path="chat" element={<ChatPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
