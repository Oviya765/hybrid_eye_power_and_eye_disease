export type TabId = 'overview' | 'acuity' | 'disease' | 'results';

export interface DoctorUser {
  id: number;
  name: string;
  email: string;
}

export interface AuthResponse {
  token: string;
  doctor: DoctorUser;
}

export interface RegisterResponse {
  status: 'pending';
  message: string;
  email_delivery: {
    sent: boolean;
    mode: string;
    message: string;
    preview_file?: string;
  };
}

export interface SystemStatus {
  disease_cnn: {
    loaded: boolean;
    model_file: string | null;
    architecture: string;
    preprocessing: string;
    error: string | null;
  };
  eye_power_densenet: {
    loaded: boolean;
    architecture: string;
    mode: string | null;
    metrics: Record<string, number> | null;
    error: string | null;
  };
  eye_power_knn: {
    loaded: boolean;
    architecture: string;
    is_synthetic_demo: boolean;
    cv_mae_diopters: number | null;
    num_samples: number | null;
    error: string | null;
  };
  random_forest: {
    loaded: boolean;
    architecture: string;
    error: string | null;
  };
  auth?: {
    admin_email: string;
    smtp_configured: boolean;
  };
  supported_symptoms: string[];
}

export interface QuizOption {
  key: 'A' | 'B' | 'C' | 'D';
  value: string;
}

export interface QuizQuestion {
  id: number;
  size_tier: 'large' | 'medium' | 'small';
  tier_label: string;
  font_px: number;
  prompt: string;
  options: QuizOption[];
  correct_key: 'A' | 'B' | 'C' | 'D';
}

export interface EyePowerResult {
  final_diopter: number;
  formatted_diopter: string;
  condition: string;
  severity: 'Normal' | 'Low' | 'Moderate' | 'High';
  fusion_mode: 'hybrid_60_densenet_40_knn' | 'quiz_only_awaiting_densenet';
  knn_branch: {
    source: 'trained_knn' | 'synthetic_demo_knn' | 'heuristic_fallback';
    is_synthetic_demo: boolean;
    weight_in_full_fusion: number;
    diopter: number;
    features: {
      accuracy_large: number;
      accuracy_medium: number;
      accuracy_small: number;
      total_accuracy: number;
      avg_response_sec: number;
    };
  };
  densenet_branch: {
    weight_in_full_fusion: number;
    available: boolean;
    mode?: 'regression' | 'classification';
    diopter: number | null;
    predicted_class: string | null;
    probabilities: Record<string, number> | null;
    message: string;
  };
  disclaimer: string;
}

export interface DiseaseFinding {
  code: string;
  name: string;
  category: string;
  probability: number;
  percent: number;
  symptom_match: number;
  associated_symptoms: string[];
  above_threshold: boolean;
}

export interface DiseaseResult {
  model_file: string;
  threshold: number;
  disease_risk: number;
  disease_risk_percent: number;
  is_normal: boolean;
  severity: 'Normal' | 'Low' | 'Moderate' | 'High';
  primary_finding: string;
  flagged_count: number;
  top_predictions: DiseaseFinding[];
  reported_symptoms: string[];
  surface_symptom_note: string | null;
  recommendation: string;
  note: string;
  disclaimer: string;
}
