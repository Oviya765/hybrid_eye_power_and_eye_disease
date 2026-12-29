import { Activity, AlertCircle, CheckCircle2, Clock, Eye, ScanEye } from 'lucide-react';
import type { DiseaseResult, EyePowerResult, SystemStatus, TabId } from '../types';

interface Props {
  status: SystemStatus | null;
  statusError: string | null;
  eyePowerResult: EyePowerResult | null;
  diseaseResult: DiseaseResult | null;
  onNavigate: (tab: TabId) => void;
}

export default function OverviewTab({
  status,
  statusError,
  eyePowerResult,
  diseaseResult,
  onNavigate,
}: Props) {
  return (
    <div className="space-y-6">
      {/* Deep Royal Navy Hero Banner */}
      <div className="rounded-2xl bg-[#062872] px-7 py-6 text-white shadow-md shadow-[#062872]/15">
        <h1 className="text-2xl font-bold tracking-tight">OptiCare AI — Screening Overview</h1>
        <p className="mt-1.5 max-w-2xl text-sm text-blue-100/85">
          Hybrid Eye Power (DenseNet121 Red Reflex 60% + KNN Perception Quiz 40%) and Retinal
          Disease Analysis (MobileNetV2 RFMiD + Symptoms).
        </p>
      </div>

      {statusError && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">Backend API unreachable</p>
            <p className="mt-0.5">
              {statusError}. Make sure FastAPI is running on <code>http://127.0.0.1:8000</code>.
            </p>
          </div>
        </div>
      )}

      {/* Model Readiness Cards */}
      <div className="grid gap-4 md:grid-cols-3">
        <div className="rounded-2xl border border-[#DCE5F2] bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526484]">
              Disease CNN
            </span>
            {status?.disease_cnn.loaded ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" /> Ready
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
                <Clock className="h-3.5 w-3.5" /> Offline
              </span>
            )}
          </div>
          <p className="mt-3 text-base font-bold text-[#0B1F4D]">MobileNetV2 (RFMiD)</p>
          <p className="mt-1 text-xs text-[#526484]">
            {status?.disease_cnn.model_file ?? 'Waiting for backend'} · 46 aligned classes
          </p>
        </div>

        <div className="rounded-2xl border border-[#DCE5F2] bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526484]">
              Eye Power (60%)
            </span>
            {status?.eye_power_densenet.loaded ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" /> Ready
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
                <Clock className="h-3.5 w-3.5" /> Not Trained
              </span>
            )}
          </div>
          <p className="mt-3 text-base font-bold text-[#0B1F4D]">DenseNet121 (Red Reflex)</p>
          <p className="mt-1 text-xs text-[#526484]">
            {status?.eye_power_densenet.loaded
              ? `Mode: ${status.eye_power_densenet.mode ?? 'regression'}`
              : 'Run training/train_eye_power_cnn.py with your dataset'}
          </p>
        </div>

        <div className="rounded-2xl border border-[#DCE5F2] bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526484]">
              Eye Power (40%)
            </span>
            {status?.eye_power_knn.loaded ? (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  status.eye_power_knn.is_synthetic_demo
                    ? 'bg-[#E8F1FF] text-[#1162F5]'
                    : 'bg-emerald-50 text-emerald-700'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {status.eye_power_knn.is_synthetic_demo ? 'Demo Model' : 'Ready'}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
                <Clock className="h-3.5 w-3.5" /> Fallback
              </span>
            )}
          </div>
          <p className="mt-3 text-base font-bold text-[#0B1F4D]">KNN (Visual Acuity Quiz)</p>
          <p className="mt-1 text-xs text-[#526484]">
            {status?.eye_power_knn.loaded
              ? `${status.eye_power_knn.num_samples} samples · CV MAE ${status.eye_power_knn.cv_mae_diopters} D${
                  status.eye_power_knn.is_synthetic_demo ? ' (synthetic demo)' : ''
                }`
              : 'Using heuristic fallback until trained'}
          </p>
        </div>
      </div>

      {/* Diagnostic Workflow Cards */}
      <div className="grid gap-4 md:grid-cols-2">
        <button
          type="button"
          onClick={() => onNavigate('acuity')}
          className="group rounded-2xl border border-[#DCE5F2] bg-white p-6 text-left shadow-sm transition hover:border-[#1162F5] hover:shadow-md hover:shadow-[#1162F5]/10"
        >
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-[#E8F1FF] text-[#1162F5]">
            <Activity className="h-5 w-5" />
          </div>
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-lg font-bold text-[#0B1F4D]">
              Phase 1: Visual Acuity & Eye Power
            </h2>
            {eyePowerResult && (
              <span className="rounded-full bg-[#E8F1FF] px-2.5 py-0.5 text-xs font-semibold text-[#1162F5]">
                {eyePowerResult.formatted_diopter}
              </span>
            )}
          </div>
          <p className="mt-1.5 text-sm text-[#526484]">
            Voice-assisted 10-question clarity test (KNN) plus optional red reflex image upload
            (DenseNet121).
          </p>
          <span className="mt-4 inline-block text-sm font-semibold text-[#1162F5] group-hover:underline">
            {eyePowerResult ? 'Retake Assessment →' : 'Start Visual Acuity Test →'}
          </span>
        </button>

        <button
          type="button"
          onClick={() => onNavigate('disease')}
          className="group rounded-2xl border border-[#DCE5F2] bg-white p-6 text-left shadow-sm transition hover:border-[#1162F5] hover:shadow-md hover:shadow-[#1162F5]/10"
        >
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-[#E8F1FF] text-[#062872]">
            <ScanEye className="h-5 w-5" />
          </div>
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-lg font-bold text-[#0B1F4D]">
              Phase 2: Retinal Disease Analysis
            </h2>
            {diseaseResult && (
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  diseaseResult.is_normal
                    ? 'bg-emerald-50 text-emerald-700'
                    : 'bg-amber-50 text-amber-700'
                }`}
              >
                {diseaseResult.is_normal ? 'Normal' : diseaseResult.severity}
              </span>
            )}
          </div>
          <p className="mt-1.5 text-sm text-[#526484]">
            Upload a retinal fundus photo and select reported symptoms to screen across 45 aligned
            RFMiD findings + overall Disease Risk.
          </p>
          <span className="mt-4 inline-block text-sm font-semibold text-[#1162F5] group-hover:underline">
            {diseaseResult ? 'Run Another Scan →' : 'Open Disease Analyzer →'}
          </span>
        </button>
      </div>

      <div className="flex items-center gap-2 rounded-xl border border-[#DCE5F2] bg-white px-4 py-3 text-xs text-[#526484]">
        <Eye className="h-4 w-4 shrink-0 text-[#1162F5]" />
        Educational and screening prototype only. Always confirm findings with a licensed eye
        care professional.
      </div>
    </div>
  );
}
