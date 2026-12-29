import { useState } from 'react';
import { Eye, Loader2 } from 'lucide-react';
import { loginDoctor, registerDoctor } from '../api';
import type { AuthResponse } from '../types';

interface Props {
  onAuthenticated: (auth: AuthResponse) => void;
}

export default function LoginPage({ onAuthenticated }: Props) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await loginDoctor(email, password);
      onAuthenticated(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign in failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleRegister = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await registerDoctor({ name, email, password });
      onAuthenticated(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign up failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#F4F7FC] px-4 py-10">
      <div className="w-full max-w-md overflow-hidden rounded-2xl border border-[#DCE5F2] bg-white shadow-xl shadow-[#062872]/10">
        {/* Deep Royal Navy Brand Header */}
        <div className="bg-[#062872] px-8 py-7 text-center text-white">
          <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-[#1162F5] text-white shadow-md">
            <Eye className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-bold tracking-tight">OptiCare AI</h1>
          <p className="mt-1 text-sm text-blue-100/80">
            {mode === 'login'
              ? 'Sign in to access ocular assessments'
              : 'Create your account to get started'}
          </p>
        </div>

        <div className="p-8">
          <div className="mb-6 grid grid-cols-2 rounded-lg border border-[#DCE5F2] bg-[#F4F7FC] p-1">
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setError(null);
              }}
              className={`rounded-md py-2 text-sm font-semibold transition ${
                mode === 'login'
                  ? 'bg-[#1162F5] text-white shadow-sm'
                  : 'text-[#526484] hover:text-[#0B1F4D]'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setError(null);
              }}
              className={`rounded-md py-2 text-sm font-semibold transition ${
                mode === 'register'
                  ? 'bg-[#1162F5] text-white shadow-sm'
                  : 'text-[#526484] hover:text-[#0B1F4D]'
              }`}
            >
              Sign Up
            </button>
          </div>

          {error && (
            <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs font-medium text-rose-700">
              {error}
            </div>
          )}

          {mode === 'login' ? (
            <form onSubmit={handleLogin} className="space-y-4">
              <label className="block">
                <span className="mb-1.5 block text-xs font-semibold text-[#0B1F4D]">Email</span>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="doctor@clinic.com"
                  className="w-full rounded-lg border border-[#DCE5F2] bg-[#F8FAFD] px-3 py-2.5 text-sm text-[#0B1F4D] placeholder-slate-400 focus:border-[#1162F5] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#1162F5]/15"
                />
              </label>
              <label className="block">
                <span className="mb-1.5 block text-xs font-semibold text-[#0B1F4D]">
                  Password
                </span>
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full rounded-lg border border-[#DCE5F2] bg-[#F8FAFD] px-3 py-2.5 text-sm text-[#0B1F4D] placeholder-slate-400 focus:border-[#1162F5] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#1162F5]/15"
                />
              </label>
              <button
                type="submit"
                disabled={loading}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#1162F5] py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0D4ED0] disabled:opacity-60"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                Sign In →
              </button>
            </form>
          ) : (
            <form onSubmit={handleRegister} className="space-y-4">
              <label className="block">
                <span className="mb-1.5 block text-xs font-semibold text-[#0B1F4D]">
                  Full Name
                </span>
                <input
                  type="text"
                  required
                  minLength={2}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Dr. Arun Kumar"
                  className="w-full rounded-lg border border-[#DCE5F2] bg-[#F8FAFD] px-3 py-2.5 text-sm text-[#0B1F4D] placeholder-slate-400 focus:border-[#1162F5] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#1162F5]/15"
                />
              </label>
              <label className="block">
                <span className="mb-1.5 block text-xs font-semibold text-[#0B1F4D]">Email</span>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="doctor@clinic.com"
                  className="w-full rounded-lg border border-[#DCE5F2] bg-[#F8FAFD] px-3 py-2.5 text-sm text-[#0B1F4D] placeholder-slate-400 focus:border-[#1162F5] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#1162F5]/15"
                />
              </label>
              <label className="block">
                <span className="mb-1.5 block text-xs font-semibold text-[#0B1F4D]">
                  Password
                </span>
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="At least 6 characters"
                  className="w-full rounded-lg border border-[#DCE5F2] bg-[#F8FAFD] px-3 py-2.5 text-sm text-[#0B1F4D] placeholder-slate-400 focus:border-[#1162F5] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#1162F5]/15"
                />
              </label>
              <button
                type="submit"
                disabled={loading}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#1162F5] py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0D4ED0] disabled:opacity-60"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                Create Account →
              </button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
