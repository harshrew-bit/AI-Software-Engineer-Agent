import React, { Suspense, lazy } from 'react';
import {
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
  useParams,
} from 'react-router-dom';
import { MotionConfig } from 'framer-motion';
import { IS_DEMO_ONLY } from './api/client';
import { LiquidTitaniumBackground } from './components/background/LiquidTitaniumBackground';
import { Navbar } from './components/layout/Navbar';
import { GlassPanel, Skeleton, ToastProvider } from './components/ui';
import { LandingPage } from './pages/LandingPage';
import { DashboardPage } from './pages/DashboardPage';
import { TaskDetailPage } from './pages/TaskDetailPage';
import { DemoOnlyNotice } from './pages/DemoOnlyNotice';

const DemoPage = lazy(() => import('./pages/DemoPage'));

const TaskDetailRoute: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  if (IS_DEMO_ONLY) {
    return <DemoOnlyNotice />;
  }

  if (!id) {
    return <Navigate to="/app" replace />;
  }

  return <TaskDetailPage taskId={id} onBack={() => navigate('/app')} />;
};

const LegacyTaskQueryRedirect: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const location = useLocation();
  const params = new URLSearchParams(location.search);
  const legacyTaskId = params.get('taskId')?.trim();

  if (legacyTaskId) {
    return <Navigate to={`/app/tasks/${encodeURIComponent(legacyTaskId)}`} replace />;
  }

  return <>{children}</>;
};

const DemoRouteFallback: React.FC = () => (
  <div className="space-y-6 pb-16">
    <GlassPanel className="p-6 space-y-3">
      <Skeleton className="h-6 w-48" />
      <Skeleton className="h-4 w-80 max-w-full" />
      <Skeleton className="h-2 w-full rounded-full" />
    </GlassPanel>
    <GlassPanel className="p-6 space-y-4">
      <Skeleton className="h-8 w-64 max-w-full" />
      <Skeleton className="h-24 w-full rounded-xl" />
    </GlassPanel>
  </div>
);

export function App() {
  const location = useLocation();
  const navigate = useNavigate();

  const showBack = !IS_DEMO_ONLY && location.pathname.startsWith('/app/tasks/');

  return (
    <MotionConfig reducedMotion="user">
      <ToastProvider>
        <div className="min-h-screen bg-bg text-ink flex flex-col font-sans relative overflow-x-clip">
          <LiquidTitaniumBackground />

          <div className="relative z-10 flex flex-col min-h-screen">
            <Navbar
              showBack={showBack}
              onBackToDashboard={() => navigate('/app')}
            />

            <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-6 md:pt-8">
              <LegacyTaskQueryRedirect>
                <Routes>
                  <Route path="/" element={<LandingPage />} />
                  <Route
                    path="/app"
                    element={
                      IS_DEMO_ONLY ? (
                        <DemoOnlyNotice />
                      ) : (
                        <DashboardPage
                          onSelectTask={(taskId) =>
                            navigate(`/app/tasks/${encodeURIComponent(taskId)}`)
                          }
                        />
                      )
                    }
                  />
                  <Route path="/app/tasks/:id" element={<TaskDetailRoute />} />
                  <Route
                    path="/demo"
                    element={
                      <Suspense fallback={<DemoRouteFallback />}>
                        <DemoPage />
                      </Suspense>
                    }
                  />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </LegacyTaskQueryRedirect>
            </main>
          </div>
        </div>
      </ToastProvider>
    </MotionConfig>
  );
}

export default App;
