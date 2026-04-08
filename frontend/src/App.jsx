import { Routes, Route, Link } from 'react-router-dom'
import Upload from './pages/Upload'
import Result from './pages/Result'

export default function App() {
  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-white border-b">
        <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
          <Link to="/" className="text-xl font-semibold">Underwater Vision</Link>
          <nav className="text-sm text-slate-600">FastAPI + React + YOLOv8</nav>
        </div>
      </header>
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<Upload />} />
          <Route path="/result" element={<Result />} />
        </Routes>
      </main>
      <footer className="border-t bg-white text-sm text-slate-500">
        <div className="max-w-6xl mx-auto px-4 py-3">© {new Date().getFullYear()} Underwater Vision</div>
      </footer>
    </div>
  )
}
