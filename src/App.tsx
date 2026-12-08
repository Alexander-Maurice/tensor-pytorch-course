import { lazy, Suspense, type ReactNode } from 'react'
import { Route, Routes } from 'react-router'
import { Layout } from '@/components/Layout'
import Home from '@/pages/Home'

const Course = lazy(() => import('@/pages/Course'))
const LessonPage = lazy(() => import('@/pages/LessonPage'))
const Projects = lazy(() => import('@/pages/Projects'))
const ProjectPage = lazy(() => import('@/pages/ProjectPage'))
const Cheatsheet = lazy(() => import('@/pages/Cheatsheet'))
const NotFound = lazy(() => import('@/pages/NotFound'))

function deferred(page: ReactNode) {
  return (
    <Suspense fallback={<div className="page-shell min-h-[65dvh] py-20" role="status"><span className="text-sm text-muted-foreground">Загружаем страницу…</span></div>}>
      {page}
    </Suspense>
  )
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Home />} />
        <Route path="/course" element={deferred(<Course />)} />
        <Route path="/lesson/:slug" element={deferred(<LessonPage />)} />
        <Route path="/projects" element={deferred(<Projects />)} />
        <Route path="/project/:slug" element={deferred(<ProjectPage />)} />
        <Route path="/cheatsheet" element={deferred(<Cheatsheet />)} />
        <Route path="*" element={deferred(<NotFound />)} />
      </Route>
    </Routes>
  )
}
