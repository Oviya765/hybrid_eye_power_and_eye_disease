import { useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, CloudUpload, Loader2 } from 'lucide-react';
import { fileToDataUrl, predictDisease } from '../api';
import type { DiseaseResult } from '../types';

const DEFAULT_SYMPTOMS = [
  'Blurred Vision',
  'Eye Redness',
  'Eye Pain',
  'Night Vision Difficulty',
  'Floaters',
  'Dry Eyes',
];

interface Props {
  symptomsList: string[];
  result: DiseaseResult | null;
  onResult: (res: DiseaseResult) => void;
  onNext: () => void;
}

export default function RetinalDiseaseTab({ symptomsList, result, onResult, onNext }: Props) {
  const options = symptomsList.length ? symptomsList : DEFAULT_SYMPTOMS;
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [selectedSymptoms, setSelectedSymptoms] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const toggleSymptom = (sym: string) => {
    setSelectedSymptoms((prev) =>
      prev.includes(sym) ? prev.filter((item) => item !== sym) : [...prev, sym]
    );
  };

  const handleFile = async (file: File | null) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please select a JPG or PNG fundus image.');
      return;
    }
    setError(null);
    const dataUrl = await fileToDataUrl(file);
    setImageDataUrl(dataUrl);
    setFileName(file.name);
  };

  const runAnalysis = async () => {
    if (!imageDataUrl) {
      setError('Please upload a retinal fundus image first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await predictDisease({
        imageBase64: imageDataUrl,
        symptoms: selectedSymptoms,
        threshold: 0.5,
      });
      onResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Disease analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="text-center">
        <h1 className="text-2xl font-bold tracking-tight text-[#062872]">
          Retinal Disease Analysis
        </h1>
        <p className="mt-1 text-sm text-[#526484]">
          Phase 2 Diagnostic Module · MobileNetV2 (46 Aligned RFMiD Labels)
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Upload Card */}
        <div className="rounded-2xl border border-[#DCE5F2] bg-white p-6 shadow-sm">
          <h2 className="mb-4 text-base font-bold text-[#0B1F4D]">1. Upload Fundus Image</h2>
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
          />
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleFile(e.dataTransfer.files?.[0] ?? null);
            }}
            className="flex min-h-[220px] w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-[#B7CAE8] bg-[#F4F7FC] p-4 transition hover:border-[#1162F5] hover:bg-[#E8F1FF]"
          >
            {imageDataUrl ? (
              <div className="space-y-2 text-center">
                <img
                  src={imageDataUrl}
                  alt="Uploaded fundus"
                  className="mx-auto max-h-48 rounded-lg object-contain"
                />
                <p className="text-xs font-medium text-[#526484]">
                  {fileName} · Click to change
                </p>
              </div>
            ) : (
              <>
                <div className="mb-2 flex h-12 w-12 items-center justify-center rounded-full bg-[#E8F1FF] text-[#1162F5]">
                  <CloudUpload className="h-6 w-6" />
                </div>
                <p className="text-sm font-semibold text-[#0B1F4D]">
                  Click to browse or drag and drop
                </p>
                <p className="mt-1 text-xs text-[#526484]">JPG, PNG retinal fundus image</p>
              </>
            )}
          </button>
        </div>

        {/* Symptoms Card */}
        <div className="flex flex-col justify-between rounded-2xl border border-[#DCE5F2] bg-white p-6 shadow-sm">
          <div>
            <h2 className="mb-4 text-base font-bold text-[#0B1F4D]">
              2. Select Symptoms (Optional)
            </h2>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {options.map((sym) => {
                const checked = selectedSymptoms.includes(sym);
                return (
                  <label
                    key={sym}
                    className={`flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2.5 text-sm font-medium transition ${
                      checked
                        ? 'border-[#1162F5] bg-[#E8F1FF] text-[#062872]'
                        : 'border-[#DCE5F2] bg-[#F8FAFD] text-[#526484] hover:border-[#9EB7E0]'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSymptom(sym)}
                      className="h-4 w-4 rounded accent-[#1162F5]"
                    />
                    {sym}
                  </label>
                );
              })}
            </div>
          </div>

          <div className="mt-6 space-y-3">
            {error && (
              <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-700">
                {error}
              </p>
            )}
            <button
              type="button"
              disabled={loading || !imageDataUrl}
              onClick={runAnalysis}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#1162F5] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0D4ED0] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading && <Loader2 className="h-4 w-4 animate-spin" />}
              Run AI Analysis
            </button>
          </div>
        </div>
      </div>

      {/* Results Panel */}
      {result && (
        <div className="space-y-4 rounded-2xl border border-[#DCE5F2] bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-start gap-3">
              {result.is_normal ? (
                <CheckCircle2 className="mt-0.5 h-6 w-6 shrink-0 text-emerald-600" />
              ) : (
                <AlertTriangle className="mt-0.5 h-6 w-6 shrink-0 text-amber-500" />
              )}
              <div>
                <h3 className="text-lg font-bold text-[#0B1F4D]">{result.primary_finding}</h3>
                <p className="mt-0.5 text-sm text-[#526484]">{result.recommendation}</p>
              </div>
            </div>
            <div className="text-right">
              <p className="text-xs font-medium text-[#526484]">Overall Disease Risk</p>
              <p className="text-2xl font-bold text-[#062872]">{result.disease_risk_percent}%</p>
              <span
                className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  result.is_normal
                    ? 'bg-emerald-50 text-emerald-700'
                    : result.severity === 'High'
                    ? 'bg-rose-50 text-rose-700'
                    : 'bg-amber-50 text-amber-700'
                }`}
              >
                Severity: {result.severity}
              </span>
            </div>
          </div>

          {result.surface_symptom_note && (
            <div className="rounded-lg border border-[#B7CAE8] bg-[#E8F1FF] px-4 py-2.5 text-xs text-[#062872]">
              {result.surface_symptom_note}
            </div>
          )}

          <div>
            <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-[#526484]">
              Top Multi-Label RFMiD Findings
            </h4>
            <div className="space-y-3">
              {result.top_predictions.map((item) => (
                <div key={item.code} className="space-y-1">
                  <div className="flex items-center justify-between text-sm">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-[#0B1F4D]">{item.name}</span>
                      <span className="rounded bg-[#E8F1FF] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#062872]">
                        {item.code}
                      </span>
                      <span className="hidden text-xs text-[#526484] sm:inline">
                        {item.category}
                      </span>
                    </div>
                    <div className="flex items-center gap-3">
                      {item.symptom_match > 0 && (
                        <span className="text-xs font-medium text-[#1162F5]">
                          Symptom match: {Math.round(item.symptom_match * 100)}%
                        </span>
                      )}
                      <span
                        className={`font-mono text-xs font-semibold ${
                          item.above_threshold ? 'text-amber-600' : 'text-[#0B1F4D]'
                        }`}
                      >
                        {item.percent.toFixed(1)}%
                      </span>
                    </div>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-[#E8F1FF]">
                    <div
                      className={`h-full rounded-full transition-all ${
                        item.above_threshold ? 'bg-amber-500' : 'bg-[#1162F5]'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(2, item.percent))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#DCE5F2] pt-4">
            <p className="text-xs text-[#526484]">{result.note}</p>
            <button
              type="button"
              onClick={onNext}
              className="rounded-lg bg-[#1162F5] px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-[#0D4ED0]"
            >
              View Final Results →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
