import type {
  AuthResponse,
  DiseaseResult,
  DoctorUser,
  EyePowerResult,
  QuizQuestion,
  SystemStatus,
} from './types';

const TOKEN_STORAGE_KEY = 'opticare_auth_token';

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = getStoredToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(file);
  });
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchStatus(): Promise<SystemStatus> {
  const res = await fetch('/api/status');
  return handleJson<SystemStatus>(res);
}

export async function loginDoctor(email: string, password: string): Promise<AuthResponse> {
  const res = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  return handleJson<AuthResponse>(res);
}

export async function registerDoctor(params: {
  name: string;
  email: string;
  password: string;
}): Promise<AuthResponse> {
  const res = await fetch('/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return handleJson<AuthResponse>(res);
}

export async function fetchMe(): Promise<DoctorUser> {
  const res = await fetch('/api/auth/me', { headers: authHeaders() });
  const data = await handleJson<{ doctor: DoctorUser }>(res);
  return data.doctor;
}

export async function fetchQuizQuestions(count = 10): Promise<QuizQuestion[]> {
  const res = await fetch(`/api/quiz-questions?count=${count}`, {
    headers: authHeaders(),
  });
  const data = await handleJson<{ questions: QuizQuestion[] }>(res);
  return data.questions;
}

export async function predictDisease(params: {
  imageBase64: string;
  symptoms: string[];
  threshold: number;
}): Promise<DiseaseResult> {
  const res = await fetch('/api/predict/disease', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      image_base64: params.imageBase64,
      symptoms: params.symptoms,
      threshold: params.threshold,
    }),
  });
  return handleJson<DiseaseResult>(res);
}

export async function predictEyePower(params: {
  accuracy_large: number;
  accuracy_medium: number;
  accuracy_small: number;
  total_accuracy: number;
  avg_response_sec: number;
  red_reflex_base64?: string | null;
}): Promise<EyePowerResult> {
  const res = await fetch('/api/predict/eye-power', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(params),
  });
  return handleJson<EyePowerResult>(res);
}
