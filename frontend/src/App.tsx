import { useEffect, useState } from 'react';
import { Activity, Eye, FileCheck2, LayoutGrid, LogOut, ScanEye } from 'lucide-react';
import { fetchMe, fetchStatus, getStoredToken, setStoredToken } from './api';
import FinalResultsTab from './components/FinalResultsTab';
import LoginPage from './components/LoginPage';
import OverviewTab from './components/OverviewTab';
import RetinalDiseaseTab from './components/RetinalDiseaseTab';
import VisualAcuityTab from './components/VisualAcuityTab';
import type { AuthResponse, DiseaseResult, DoctorUser, EyePowerResult, SystemStatus, TabId } from './types';

const NAV_ITEMS: { id: TabId; label: string; icon: typeof LayoutGrid }[] = [
  { id: 'overview', label: 'Overview', icon: LayoutGrid },
  { id: 'acuity', label: 'Visual Acuity', icon: Activity },
  { id: 'disease', label: 'Retinal Disease', icon: ScanEye },
  { id: 'results', label: 'Final Results', icon: FileCheck2 },
];

export default function App() {
  const [doctor, setDoctor] = useState<DoctorUser | null>(null);
  const [authChecking, setAuthChecking] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [eyePowerResult, setEyePowerResult] = useState<EyePowerResult | null>(null);
  const [diseaseResult, setDiseaseResult] = useState<DiseaseResult | null>(null);

  useEffect(() => {
    fetchStatus()
      .then((data) => {
        setStatus(data);
        setStatusError(null);
      })
      .catch((err) => {
        setStatusError(err instanceof Error ? err.message : 'Unable to connect to API');
      });

    const token = getStoredToken();
    if (!token) {
      setAuthChecking(false);
      return;
    }
    fetchMe()
      .then((doc) => setDoctor(doc))
      .catch(() => setStoredToken(null))
      .finally(() => setAuthChecking(false));
  }, []);

  const handleAuthenticated = (auth: AuthResponse) => {
    setStoredToken(auth.token);
    setDoctor(auth.doctor);
    setActiveTab('overview');
  };

  const handleLogout = () => {
    setStoredToken(null);
    setDoctor(null);
    setEyePowerResult(null);
    setDiseaseResult(null);
    setActiveTab('overview');
  };

  if (authChecking) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#F4F7FC] text-sm font-medium text-[#526484]">
        Loading OptiCare AI...
      </div>
    );
  }

  if (!doctor) {
    return <LoginPage onAuthenticated={handleAuthenticated} />;
  }

  return (
    <div className="flex min-h-screen bg-[#F4F7FC] text-[#0B1F4D]">
      {/* Deep Royal Navy Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col bg-[#062872] p-4 text-white shadow-lg">
        <div className="mb-6 flex items-center gap-2.5 px-2">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#1162F5] text-white shadow-sm">
            <Eye className="h-5 w-5" />
          </div>
          <div>
            <p className="text-base font-bold leading-tight text-white">OptiCare AI</p>
            <p className="text-[11px] text-blue-200/80">Eye Power & Disease</p>
          </div>
        </div>

        <div className="mb-6 rounded-xl border border-white/15 bg-white/10 px-3 py-2.5 backdrop-blur-sm">
          <p className="truncate text-sm font-semibold text-white">
            {doctor.name.toLowerCase().startsWith('dr.') ? doctor.name : `Dr. ${doctor.name}`}
          </p>
          <p className="truncate text-xs text-blue-200/80">{doctor.email}</p>
        </div>

        <p className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-wider text-blue-200/60">
          Screening Menu
        </p>
        <nav className="space-y-1">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  active
                    ? 'bg-[#1162F5] text-white shadow-sm'
                    : 'text-blue-100/80 hover:bg-white/10 hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4" />
                {label}
              </button>
            );
          })}
        </nav>

        <div className="mt-auto space-y-3 border-t border-white/15 pt-4">
          <button
            type="button"
            onClick={handleLogout}
            className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium text-blue-100/80 transition hover:bg-white/10 hover:text-white"
          >
            <LogOut className="h-4 w-4" />
            Sign Out
          </button>
          <p className="px-2 text-[11px] text-blue-200/60">
            DenseNet121 · KNN · MobileNetV2
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto px-6 py-8 lg:px-10">
        <div className="mx-auto max-w-5xl">
          {activeTab === 'overview' && (
            <OverviewTab
              status={status}
              statusError={statusError}
              eyePowerResult={eyePowerResult}
              diseaseResult={diseaseResult}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'acuity' && (
            <VisualAcuityTab
              result={eyePowerResult}
              onResult={setEyePowerResult}
              densenetLoaded={Boolean(status?.eye_power_densenet.loaded)}
              onNext={() => setActiveTab('disease')}
            />
          )}
          {activeTab === 'disease' && (
            <RetinalDiseaseTab
              symptomsList={status?.supported_symptoms ?? []}
              result={diseaseResult}
              onResult={setDiseaseResult}
              onNext={() => setActiveTab('results')}
            />
          )}
          {activeTab === 'results' && (
            <FinalResultsTab
              eyePowerResult={eyePowerResult}
              diseaseResult={diseaseResult}
              onNavigate={setActiveTab}
            />
          )}
        </div>
      </main>
    </div>
  );
}
