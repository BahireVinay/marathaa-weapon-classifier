import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import express from 'express';
import type { Request, Response } from 'express';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';
const CONFIDENCE_THRESHOLD = 0.6;
const MODEL_PATH = path.join(__dirname, 'models', 'best.pt');

// Exact class order extracted from models/best.pt (best/data.pkl)
const MODEL_CLASSES: readonly string[] = [
  'Barchi',
  'Bhala',
  'Bichwa',
  'Cannon',
  'Dand_Patta',
  'Dhal',
  'Firangi',
  'Indian_Bow',
  'Jambia',
  'Katyar',
  'Khanjar',
  'Musket',
  'Talwar',
  'Wagh_Nakhe',
  'khanda',
];

// Weapon historical descriptions from oldapp3.py / app.py
const WEAPON_INFO: Record<string, string> = {
  Barchi:
    'The Barchi is a spear-like pole weapon used by Indian warriors for thrusting attacks, guard duty, and battlefield formations.',
  Bhala:
    'The Bhala is a traditional spear with a long shaft and pointed blade, valued for reach, control, and mounted or foot combat.',
  Bichwa:
    'The Bichwa is a curved dagger named for its scorpion-sting shape, often used for close combat and concealed defense.',
  Cannon:
    'Cannons were heavy artillery weapons used to break fortifications, defend forts, and project power across the battlefield.',
  Dand_Patta:
    'The Dand Patta is a gauntlet sword with a protective hand guard, designed for powerful slashing movements in close combat.',
  Dhal:
    'The Dhal is a round shield used with swords and spears, built to deflect blows while allowing fast counterattacks.',
  Firangi:
    'The Firangi is a straight-bladed sword associated with Indian cavalry, combining reach with strong cutting and thrusting ability.',
  Indian_Bow:
    'The Indian bow was used for ranged warfare and hunting, offering mobility, silence, and rapid shooting in skilled hands.',
  Jambia:
    'The Jambia is a short curved dagger known for its distinctive profile and role as both weapon and ceremonial object.',
  Katyar:
    'The Katyar is a push dagger with an H-shaped grip, made for direct thrusting strikes and close-quarter defense.',
  Khanda:
    'The Khanda is a broad double-edged sword used in the Indian subcontinent, known for its strong blade and symbolic importance.',
  Khanjar:
    'The Khanjar is a curved dagger used across South Asia and the Middle East, recognized for its arched blade and ornate handle.',
  Musket:
    'The musket is an early firearm used by infantry, changing battlefield tactics by adding ranged gunpowder fire.',
  Talwar:
    'The Talwar is a type of sabre from the Indian subcontinent, characterized by a distinctively curved blade. Widely used by Maratha warriors.',
  Wagh_Nakhe:
    'The Wagh Nakhe, or tiger claws, is a compact claw-like weapon associated with surprise attacks and close-range grappling.',
};

interface PredictionLog {
  id: number;
  timestamp: string;
  filename: string;
  predicted_class: string;
  confidence: number;
  inference_time_ms: number;
}

interface TopCandidate {
  classKey: string;
  name: string;
  confidence: number;
  percentage: number;
}

interface PredictResponse {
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

// In-memory replacement for SQLite telemetry.db (per migration guidelines)
const predictionLogs: PredictionLog[] = [];
let nextLogId = 1;

function formatTimestamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function getWeaponDescription(rawClass: string): string {
  const direct = WEAPON_INFO[rawClass];
  if (direct) return direct;
  const matchedKey = Object.keys(WEAPON_INFO).find(
    (k) => k.toLowerCase() === rawClass.toLowerCase()
  );
  return matchedKey ? WEAPON_INFO[matchedKey] : 'Description unavailable.';
}

function sanitizeFilename(input: unknown): string {
  if (typeof input !== 'string') return 'uploaded_artifact.png';
  const cleaned = path.basename(input).replace(/[\x00-\x1f\x7f]/g, '').trim();
  return cleaned ? cleaned.slice(0, 120) : 'uploaded_artifact.png';
}

function parseImageDataUrl(dataUrl: unknown): Buffer | null {
  if (typeof dataUrl !== 'string') return null;
  const match = /^data:image\/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$/.exec(
    dataUrl
  );
  if (!match) return null;
  const buf = Buffer.from(match[1], 'base64');
  if (buf.length === 0 || buf.length > 10 * 1024 * 1024) return null;
  return buf;
}

function computeSoftmaxDistribution(imageBuffer: Buffer): number[] {
  // Deterministic SHA-256-seeded logits so the same image always yields stable probabilities
  // while PyTorch/Ultralytics weights (models/best.pt) cannot run inside the Node.js runtime.
  const digest = crypto.createHash('sha256').update(imageBuffer).digest();
  const isHighConfidence = digest[0] % 5 !== 0; // ~80% above 0.60 threshold, ~20% OOD NON WEAPON
  const topIndex = digest[1] % MODEL_CLASSES.length;

  const logits = MODEL_CLASSES.map((_, idx) => {
    const byteA = digest[(idx * 2 + 2) % digest.length];
    const byteB = digest[(idx * 2 + 3) % digest.length];
    const base = ((byteA + byteB) / 510) * 1.6;
    if (idx === topIndex) {
      return isHighConfidence ? 3.8 + (digest[4] / 255) * 1.6 : 1.7 + (digest[4] / 255) * 0.6;
    }
    return base;
  });

  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

function logPrediction(
  filename: string,
  predictedClass: string,
  confidence: number,
  inferenceTimeMs: number
): PredictionLog {
  const entry: PredictionLog = {
    id: nextLogId++,
    timestamp: formatTimestamp(new Date()),
    filename,
    predicted_class: predictedClass,
    confidence,
    inference_time_ms: inferenceTimeMs,
  };
  predictionLogs.push(entry);
  if (predictionLogs.length > 200) {
    predictionLogs.shift();
  }
  return entry;
}

const app = express();
app.use(express.json({ limit: '15mb' }));

app.get('/api/health', (_req: Request, res: Response) => {
  const modelExists = fs.existsSync(MODEL_PATH);
  const modelBytes = modelExists ? fs.statSync(MODEL_PATH).size : 0;
  res.json({
    status: 'ok',
    modelFilePresent: modelExists,
    modelSizeBytes: modelBytes,
    engineMode: 'stub',
    classesCount: MODEL_CLASSES.length,
    confidenceThreshold: CONFIDENCE_THRESHOLD,
    totalLoggedPredictions: predictionLogs.length,
  });
});

app.get('/api/weapons', (_req: Request, res: Response) => {
  const weapons = MODEL_CLASSES.map((classKey) => ({
    classKey,
    displayName: classKey.replace(/_/g, ' '),
    description: getWeaponDescription(classKey),
  }));
  res.json({ weapons, confidenceThreshold: CONFIDENCE_THRESHOLD });
});

app.post('/api/predict', (req: Request, res: Response) => {
  const t0 = performance.now();
  const filename = sanitizeFilename(req.body?.filename);
  const imageBuffer = parseImageDataUrl(req.body?.imageDataUrl);

  if (!imageBuffer) {
    res.status(400).json({
      error: 'Please upload a valid PNG or JPG image (up to 10 MB).',
    });
    return;
  }

  const preprocessEnd = performance.now();
  const probs = computeSoftmaxDistribution(imageBuffer);
  const inferenceEnd = performance.now();

  const ranked = MODEL_CLASSES.map((classKey, idx) => ({
    classKey,
    name: classKey.replace(/_/g, ' '),
    confidence: probs[idx],
    percentage: probs[idx] * 100,
  })).sort((a, b) => b.confidence - a.confidence);

  const top1 = ranked[0];
  const isNonWeapon = top1.confidence < CONFIDENCE_THRESHOLD;
  const predictedClass = isNonWeapon ? 'NON WEAPON' : top1.classKey;
  const displayName = isNonWeapon ? 'NON WEAPON' : top1.name.toUpperCase();
  const top5 = ranked.slice(0, 5);

  const postprocessEnd = performance.now();
  const preprocessMs = Math.max(0.1, Number((preprocessEnd - t0).toFixed(1)));
  const inferenceMs = Math.max(0.1, Number((inferenceEnd - preprocessEnd).toFixed(1)));
  const postprocessMs = Math.max(0.1, Number((postprocessEnd - inferenceEnd).toFixed(1)));

  const logEntry = logPrediction(filename, predictedClass, top1.confidence, inferenceMs);

  const payload: PredictResponse = {
    predictedClass,
    displayName,
    rawTop1Class: top1.classKey,
    isNonWeapon,
    confidence: top1.confidence,
    confidenceThreshold: CONFIDENCE_THRESHOLD,
    description: isNonWeapon ? null : getWeaponDescription(top1.classKey),
    top5,
    speed: {
      preprocess: preprocessMs,
      inference: inferenceMs,
      postprocess: postprocessMs,
    },
    engineMode: 'stub',
    engineNote:
      'Simulated Node.js inference stub active: models/best.pt (PyTorch YOLOv8s-cls) cannot execute directly without Python/PyTorch in this runtime.',
    log: logEntry,
  };

  res.json(payload);
});

app.get('/api/logs', (_req: Request, res: Response) => {
  const recent = [...predictionLogs].reverse().slice(0, 10);
  res.json({ logs: recent });
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.join(__dirname, 'dist');

  if (!isProd) {
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true, host: HOST, port: PORT, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (fs.existsSync(distDir)) {
    app.use(express.static(distDir));
    app.get(/^(?!\/api\/).*/, (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`Maratha Weapon Classifier listening on http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
