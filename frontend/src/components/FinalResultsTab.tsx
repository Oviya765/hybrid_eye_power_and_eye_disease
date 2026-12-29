import { Activity, CheckCircle2, Printer, ScanEye } from 'lucide-react';
import type { DiseaseResult, EyePowerResult, TabId } from '../types';

interface Props {
  eyePowerResult: EyePowerResult | null;
  diseaseResult: DiseaseResult | null;
  onNavigate: (tab: TabId) => void;
}

export default function FinalResultsTab({
  eyePowerResult,
  diseaseResult,
  onNavigate,
}: Props) {
  const ready = Boolean(eyePowerResult || diseaseResult);

  return (
    <div className="space-y-6">
      <div className="text-center">
        <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-[#E8F1FF] text-[#1162F5]">
          <CheckCircle2 className="h-6 w-6" />
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-[#062872]">
          Comprehensive AI Diagnosis
        </h1>
        <p className="mt-1 text-sm text-[#526484]">
          Combined analysis of visual acuity and retinal health
        </p>
      </div>

      {!ready ? (
        <div className="mx-auto max-w-lg rounded-2xl border border-[#DCE5F2] bg-white p-8 text-center shadow-sm">
          <p className="text-sm text-[#526484]">
            Run at least one assessment to generate the combined screening report.
          </p>
          <div className="mt-5 flex justify-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('acuity')}
              className="rounded-lg bg-[#1162F5] px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-[#0D4ED0]"
            >
              Start Visual Acuity
            </button>
            <button
              type="button"
              onClick={() => onNavigate('disease')}
              className="rounded-lg border border-[#DCE5F2] bg-[#F4F7FC] px-4 py-2 text-sm font-semibold text-[#0B1F4D] hover:bg-[#E8F1FF]"
            >
              Retinal Disease
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="grid gap-5 md:grid-cols-2">
            {/* Visual Assessment Card */}
            <div className="overflow-hidden rounded-2xl border border-[#DCE5F2] bg-white shadow-sm">
              <div className="flex items-center gap-2 bg-[#062872] px-6 py-3 text-sm font-semibold text-white">
                <Activity className="h-4 w-4 text-blue-200" />
                Visual Assessment
              </div>
              <div className="p-6">
                {eyePowerResult ? (
                  <div>
                    <p className="text-4xl font-bold text-[#062872]">
                      {eyePowerResult.formatted_diopter}
                    </p>
                    <p className="mt-1 text-sm font-medium text-[#0B1F4D]">
                      {eyePowerResult.condition}
                    </p>
                    <p className="mt-2 inline-block rounded-full bg-[#E8F1FF] px-2.5 py-0.5 text-xs font-semibold text-[#1162F5]">
                      Status: {eyePowerResult.severity}
                    </p>
                    <p className="mt-3 text-xs text-[#526484]">
                      Fusion:{' '}
                      {eyePowerResult.fusion_mode === 'hybrid_60_densenet_40_knn'
                        ? '60% DenseNet121 + 40% KNN'
                        : 'KNN Quiz Only (awaiting DenseNet121)'}
                    </p>
                  </div>
                ) : (
                  <div>
                    <p className="text-sm text-[#526484]">
                      Visual acuity test not completed yet.
                    </p>
                    <button
                      type="button"
                      onClick={() => onNavigate('acuity')}
                      className="mt-3 text-sm font-semibold text-[#1162F5] hover:underline no-print"
                    >
                      Complete Visual Acuity →
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Retinal Health Card */}
            <div className="overflow-hidden rounded-2xl border border-[#DCE5F2] bg-white shadow-sm">
              <div className="flex items-center gap-2 bg-[#062872] px-6 py-3 text-sm font-semibold text-white">
                <ScanEye className="h-4 w-4 text-blue-200" />
                Retinal Health
              </div>
              <div className="p-6">
                {diseaseResult ? (
                  <div>
                    <p className="text-2xl font-bold text-[#062872]">
                      {diseaseResult.primary_finding}
                    </p>
                    <p className="mt-1 text-sm text-[#526484]">
                      Disease Risk Score: {diseaseResult.disease_risk_percent}%
                    </p>
                    <p
                      className={`mt-2 inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        diseaseResult.is_normal
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-amber-50 text-amber-700'
                      }`}
                    >
                      Severity: {diseaseResult.severity}
                    </p>
                  </div>
                ) : (
                  <div>
                    <p className="text-sm text-[#526484]">
                      Retinal fundus scan not completed yet.
                    </p>
                    <button
                      type="button"
                      onClick={() => onNavigate('disease')}
                      className="mt-3 text-sm font-semibold text-[#1162F5] hover:underline no-print"
                    >
                      Complete Retinal Scan →
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-[#DCE5F2] bg-white p-6 shadow-sm">
            <h2 className="text-base font-bold text-[#062872]">Final AI Suggestion</h2>
            <ul className="mt-3 space-y-2 text-sm text-[#526484]">
              {eyePowerResult && (
                <li>
                  • <strong className="text-[#0B1F4D]">Refractive Power:</strong> Estimated{' '}
                  {eyePowerResult.formatted_diopter} ({eyePowerResult.condition}). Confirm exact
                  prescription via optometry exam.
                </li>
              )}
              {diseaseResult && (
                <li>
                  • <strong className="text-[#0B1F4D]">Retinal Screening:</strong>{' '}
                  {diseaseResult.recommendation}
                </li>
              )}
              {diseaseResult?.surface_symptom_note && (
                <li>• {diseaseResult.surface_symptom_note}</li>
              )}
            </ul>
            <p className="mt-4 border-t border-[#DCE5F2] pt-3 text-xs text-[#526484]">
              This AI system is for educational and screening purposes only and does not replace
              professional medical diagnosis.
            </p>
          </div>

          <div className="flex justify-end no-print">
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-2 rounded-lg bg-[#062872] px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-[#0D4ED0]"
            >
              <Printer className="h-4 w-4" />
              Print Report
            </button>
          </div>
        </>
      )}
    </div>
  );
}
