export interface PredictionLog {
  id: number;
  timestamp: string;
  filename: string;
  predicted_class: string;
  confidence: number;
  inference_time_ms: number;
}

export interface TopCandidate {
  classKey: string;
  name: string;
  confidence: number;
  percentage: number;
}

export interface PredictionResult {
  predictedClass: string;
  displayName: string;
  rawTop1Class: string;
  isNonWeapon: boolean;
  confidence: number;
  confidenceThreshold: number;
  description: string | null;
  top5: TopCandidate[];
  speed: {
    preprocess: number;
    inference: number;
    postprocess: number;
  };
  engineMode: 'stub';
  engineNote: string;
  log: PredictionLog;
}
