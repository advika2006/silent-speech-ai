export interface RecognitionResult {
  type: string;
  text: string;
  suggestions: string[];
  confidence: number;
  is_speaking: boolean;
  emotion: string;
  motion_level: number;
  buffer_fill: number;
  fps: number;
  lip_detected: boolean;
  lip_bbox: number[] | null;
}

export interface EmergencyPhrase {
  id: number;
  text: string;
  category: string;
  icon: string;
}

export interface IntentResult {
  intent: string;
  category: string;
  urgency: string;
}

export interface AcceptedResult {
  type: string;
  accepted_text: string;
  corrected_text: string;
  intent: IntentResult;
}

export type ThemeMode = 'dark' | 'light';

export interface AppSettings {
  theme: ThemeMode;
  fontSize: 'normal' | 'large' | 'xlarge';
  showConfidence: boolean;
  showFPS: boolean;
  enableSound: boolean;
  enableEmergencyMode: boolean;
  language: string;
}
