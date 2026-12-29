import { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Loader2, Mic, MicOff, RotateCcw, Upload } from 'lucide-react';
import { fetchQuizQuestions, fileToDataUrl, predictEyePower } from '../api';
import type { EyePowerResult, QuizQuestion } from '../types';

interface AnswerRecord {
  question: QuizQuestion;
  selectedKey: 'A' | 'B' | 'C' | 'D';
  correct: boolean;
  responseSec: number;
}

interface Props {
  result: EyePowerResult | null;
  onResult: (res: EyePowerResult) => void;
  densenetLoaded: boolean;
  onNext: () => void;
}

type Stage = 'intro' | 'quiz' | 'upload' | 'done';

export default function VisualAcuityTab({ result, onResult, densenetLoaded, onNext }: Props) {
  const [stage, setStage] = useState<Stage>(result ? 'done' : 'intro');
  const [questions, setQuestions] = useState<QuizQuestion[]>([]);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<AnswerRecord[]>([]);
  const [questionStart, setQuestionStart] = useState<number>(Date.now());
  const [voiceActive, setVoiceActive] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<string>('');
  const [reflexPreview, setReflexPreview] = useState<string | null>(null);
  const [reflexDataUrl, setReflexDataUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const recognitionRef = useRef<any>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore cleanup errors
      }
    };
  }, []);

  const stopVoice = () => {
    try {
      recognitionRef.current?.stop();
    } catch {
      // ignore
    }
    setVoiceActive(false);
  };

  const startQuiz = async () => {
    setError(null);
    setLoading(true);
    try {
      const qs = await fetchQuizQuestions(10);
      setQuestions(qs);
      setIndex(0);
      setAnswers([]);
      setQuestionStart(Date.now());
      setStage('quiz');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load quiz questions.');
    } finally {
      setLoading(false);
    }
  };

  const submitAnswer = (key: 'A' | 'B' | 'C' | 'D') => {
    const q = questions[index];
    if (!q) return;
    const elapsed = Math.max(0.3, (Date.now() - questionStart) / 1000);
    const nextAnswers = [
      ...answers,
      { question: q, selectedKey: key, correct: key === q.correct_key, responseSec: elapsed },
    ];
    setAnswers(nextAnswers);
    if (index + 1 >= questions.length) {
      stopVoice();
      setStage('upload');
    } else {
      setIndex(index + 1);
      setQuestionStart(Date.now());
    }
  };

  const toggleVoice = () => {
    const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SpeechRec) {
      setVoiceStatus('Voice input is not supported in this browser; please click A, B, C, or D.');
      return;
    }
    if (voiceActive) {
      stopVoice();
      setVoiceStatus('');
      return;
    }
    const rec = new SpeechRec();
    rec.lang = 'en-US';
    rec.continuous = true;
    rec.interimResults = false;
    rec.onresult = (event: any) => {
      const last = event.results[event.results.length - 1][0].transcript.trim().toUpperCase();
      const match = last.match(/\b([ABCD])\b/);
      if (match) {
        setVoiceStatus(`Heard "${match[1]}"`);
        submitAnswer(match[1] as 'A' | 'B' | 'C' | 'D');
      } else {
        setVoiceStatus(`Heard "${last}" — say A, B, C, or D`);
      }
    };
    rec.onerror = () => {
      setVoiceStatus('Microphone unavailable. You can click the options instead.');
      setVoiceActive(false);
    };
    rec.onend = () => setVoiceActive(false);
    recognitionRef.current = rec;
    try {
      rec.start();
      setVoiceActive(true);
      setVoiceStatus('Listening... say A, B, C, or D');
    } catch {
      setVoiceStatus('Could not start microphone.');
    }
  };

  const handleReflexFile = async (file: File | null) => {
    if (!file) return;
    const dataUrl = await fileToDataUrl(file);
    setReflexPreview(dataUrl);
    setReflexDataUrl(dataUrl);
  };

  const generateReport = async () => {
    setLoading(true);
    setError(null);
    try {
      const byTier = (tier: QuizQuestion['size_tier']) => {
        const subset = answers.filter((a) => a.question.size_tier === tier);
        if (!subset.length) return 0;
        return subset.filter((a) => a.correct).length / subset.length;
      };
      const totalAcc = answers.length
        ? answers.filter((a) => a.correct).length / answers.length
        : 0;
      const avgSec = answers.length
        ? answers.reduce((sum, a) => sum + a.responseSec, 0) / answers.length
        : 2.5;

      const res = await predictEyePower({
        accuracy_large: byTier('large'),
        accuracy_medium: byTier('medium'),
        accuracy_small: byTier('small'),
        total_accuracy: totalAcc,
        avg_response_sec: avgSec,
        red_reflex_base64: reflexDataUrl,
      });
      onResult(res);
      setStage('done');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to generate eye power estimate.');
    } finally {
      setLoading(false);
    }
  };

  const currentQ = questions[index];

  return (
    <div className="space-y-6">
      <div className="text-center">
        <h1 className="text-2xl font-bold tracking-tight text-[#062872]">
          Visual Acuity & Power Assessment
        </h1>
        <p className="mt-1 text-sm text-[#526484]">Phase 1 Diagnostic Module</p>
      </div>

      {error && (
        <div className="mx-auto max-w-xl rounded-xl border border-rose-200 bg-rose-50 p-3 text-center text-sm font-medium text-rose-700">
          {error}
        </div>
      )}

      {stage === 'intro' && (
        <div className="mx-auto max-w-md rounded-2xl border border-[#DCE5F2] bg-white p-8 text-center shadow-sm">
          <div className="mx-auto mb-5 flex h-16 w-16 items-center justify-center rounded-full bg-[#E8F1FF] text-[#1162F5]">
            <Mic className="h-7 w-7" />
          </div>
          <h2 className="text-xl font-bold text-[#0B1F4D]">Voice-Assisted Test</h2>
          <p className="mt-2 text-sm text-[#526484]">
            Identify 10 numbers across progressively smaller sizes by clicking A, B, C, or D — or
            turn on voice input and speak your choice. Then optionally upload a red reflex image for
            DenseNet121 cross-verification.
          </p>
          <button
            type="button"
            disabled={loading}
            onClick={startQuiz}
            className="mt-6 inline-flex items-center gap-2 rounded-lg bg-[#1162F5] px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0D4ED0] disabled:opacity-60"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            Begin Test
          </button>
        </div>
      )}

      {stage === 'quiz' && currentQ && (
        <div className="mx-auto max-w-lg rounded-2xl border border-[#DCE5F2] bg-white p-6 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <span className="rounded-full bg-[#062872] px-3 py-1 text-xs font-semibold text-white">
              Question {index + 1} of {questions.length}
            </span>
            <span className="text-xs font-medium text-[#526484]">{currentQ.tier_label}</span>
          </div>

          <div className="mb-5 flex h-56 items-center justify-center rounded-xl border border-[#DCE5F2] bg-[#F8FAFD]">
            <span
              className="select-none font-extrabold tracking-wide text-[#0B1F4D]"
              style={{ fontSize: `${currentQ.font_px}px`, lineHeight: 1 }}
            >
              {currentQ.prompt}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {currentQ.options.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => submitAnswer(opt.key)}
                className="rounded-lg border border-[#DCE5F2] bg-[#F4F7FC] px-3 py-2.5 text-sm font-semibold text-[#0B1F4D] transition hover:border-[#1162F5] hover:bg-[#1162F5] hover:text-white"
              >
                {opt.key}: {opt.value}
              </button>
            ))}
          </div>

          <div className="mt-5 flex items-center justify-center gap-3">
            <button
              type="button"
              onClick={toggleVoice}
              className={`inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-xs font-semibold transition ${
                voiceActive
                  ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-300'
                  : 'bg-[#E8F1FF] text-[#1162F5] hover:bg-[#d8e8ff]'
              }`}
            >
              {voiceActive ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
              {voiceActive ? 'Voice Listening' : 'Enable Voice Input'}
            </button>
            {voiceStatus && <span className="text-xs font-medium text-[#1162F5]">{voiceStatus}</span>}
          </div>
        </div>
      )}

      {stage === 'upload' && (
        <div className="mx-auto max-w-lg rounded-2xl border border-[#DCE5F2] bg-white p-8 text-center shadow-sm">
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-emerald-50 text-emerald-600">
            <CheckCircle2 className="h-7 w-7" />
          </div>
          <h2 className="text-xl font-bold text-[#0B1F4D]">Vision Test Complete</h2>
          <p className="mt-1 text-sm text-[#526484]">
            Score: {answers.filter((a) => a.correct).length}/{answers.length} correct. Optionally
            upload a Red Reflex eye image for AI CNN cross-verification (60% weight).
          </p>

          {!densenetLoaded && (
            <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
              DenseNet121 red reflex model is not yet trained — the report will use the KNN quiz
              branch only until you place <code>models/eye_power_densenet.keras</code>.
            </p>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleReflexFile(e.target.files?.[0] ?? null)}
          />

          {reflexPreview && (
            <img
              src={reflexPreview}
              alt="Red reflex preview"
              className="mx-auto mt-4 h-36 w-36 rounded-xl border border-[#DCE5F2] object-cover"
            />
          )}

          <div className="mt-5 flex flex-col items-center gap-3">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-lg border border-[#1162F5] bg-[#E8F1FF] px-5 py-2 text-sm font-semibold text-[#1162F5] transition hover:bg-[#d8e8ff]"
            >
              <Upload className="h-4 w-4" />
              {reflexPreview ? 'Change Red Reflex Image' : 'Choose Image (Optional)'}
            </button>

            <button
              type="button"
              disabled={loading}
              onClick={generateReport}
              className="inline-flex items-center gap-2 rounded-lg bg-[#1162F5] px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0D4ED0] disabled:opacity-60"
            >
              {loading && <Loader2 className="h-4 w-4 animate-spin" />}
              Generate Eye Power Estimate
            </button>
          </div>
        </div>
      )}

      {stage === 'done' && result && (
        <div className="mx-auto max-w-2xl space-y-4">
          <div className="overflow-hidden rounded-2xl border border-[#DCE5F2] bg-white shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-4 bg-[#062872] px-6 py-5 text-white">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-blue-200">
                  Estimated Refractive Power
                </p>
                <p className="mt-1 text-4xl font-bold">{result.formatted_diopter}</p>
                <p className="mt-1 text-sm text-blue-100">{result.condition}</p>
              </div>
              <span
                className={`rounded-full px-3 py-1 text-xs font-semibold ${
                  result.severity === 'Normal'
                    ? 'bg-emerald-400/20 text-emerald-100'
                    : result.severity === 'Low'
                    ? 'bg-[#1162F5] text-white'
                    : 'bg-amber-400/25 text-amber-100'
                }`}
              >
                Status: {result.severity}
              </span>
            </div>

            <div className="p-6">
              <div className="grid gap-3 md:grid-cols-2">
                <div className="rounded-xl border border-[#DCE5F2] bg-[#F4F7FC] p-4">
                  <p className="text-xs font-medium text-[#526484]">KNN Quiz Branch (40% weight)</p>
                  <p className="mt-1 text-lg font-bold text-[#0B1F4D]">
                    {result.knn_branch.diopter >= 0 ? '+' : ''}
                    {result.knn_branch.diopter.toFixed(2)} D
                  </p>
                  <p className="mt-1 text-xs text-[#526484]">
                    Source:{' '}
                    {result.knn_branch.is_synthetic_demo
                      ? 'Synthetic Demo KNN (replace with real CSV)'
                      : result.knn_branch.source}
                  </p>
                </div>

                <div className="rounded-xl border border-[#DCE5F2] bg-[#F4F7FC] p-4">
                  <p className="text-xs font-medium text-[#526484]">
                    DenseNet121 Red Reflex (60% weight)
                  </p>
                  <p className="mt-1 text-lg font-bold text-[#0B1F4D]">
                    {result.densenet_branch.available
                      ? result.densenet_branch.diopter !== null
                        ? `${result.densenet_branch.diopter >= 0 ? '+' : ''}${result.densenet_branch.diopter.toFixed(2)} D`
                        : result.densenet_branch.predicted_class
                      : 'Pending Training'}
                  </p>
                  <p className="mt-1 text-xs text-[#526484]">{result.densenet_branch.message}</p>
                </div>
              </div>

              <p className="mt-4 text-xs text-[#526484]">{result.disclaimer}</p>
            </div>
          </div>

          <div className="flex flex-wrap justify-between gap-3">
            <button
              type="button"
              onClick={startQuiz}
              className="inline-flex items-center gap-2 rounded-lg border border-[#DCE5F2] bg-white px-4 py-2 text-sm font-medium text-[#0B1F4D] hover:bg-[#E8F1FF]"
            >
              <RotateCcw className="h-4 w-4" /> Retake Test
            </button>
            <button
              type="button"
              onClick={onNext}
              className="rounded-lg bg-[#1162F5] px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-[#0D4ED0]"
            >
              Continue to Retinal Disease →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
