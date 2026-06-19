/**
 * ASTRA × the_consciousness_ai — Second-Order (Self-Evidencing) Loop
 * ══════════════════════════════════════════════════════════════════
 * NEW IN v2.5 — primary contribution.
 *
 * The v2.2 cycle already produces the *signal* of the second-order loop
 * (world-model surprise ‖ẑₜ₊₁ − zₜ₊₁‖) but not its *update organ*: the layer
 * that observes the system's own predictive capacity and corrects it
 * (self-referential closure, von Foerster; self-evidencing, Friston).
 *
 * This module is a native TypeScript port of the second-order fragments of
 * tlcdv/the_consciousness_ai (verified against the upstream `main` branch):
 *
 *   models/self_model/self_representation_core.py
 *       → MetaLearningModule       (learning velocity from RPE variance)
 *       → DirectExperienceLearner  (action → valence capability model)
 *   models/core/rnd_curiosity.py
 *       → RNDCuriosity             (intrinsic reward = predictor/target error)
 *   models/evaluation/metaconsciousness_evaluation.py
 *       → MetaconsciousnessEvaluator
 *   models/evaluation/development_tracking.py
 *       → DevelopmentTracker       (longitudinal staged self-monitoring)
 *
 * Formal grounding (Legros 2026, §2.2 / §3.2 / §4.3): the EFE exploration /
 * parameter-information-gain term G(π) is here approximated by the RND
 * intrinsic reward; the model-update step is the RPE-variance-driven
 * learning-velocity estimate. A Friston-exact counterpart (pymdp Dirichlet
 * A/B updates) is provided as an optional Python bridge — see
 * python/second_order/active_inference_loop.py and SECOND-ORDER-LOOP-INTEGRATION.md.
 *
 * ⚠ All outputs are computational PROXIES of regularity-of-learning and
 * meta-representation, NOT measurements of meta-consciousness.
 *
 * © 2026 Christophe Jean Legros — Geneva · Assistance Multi IA
 * Upstream Python: © tlcdv/the_consciousness_ai (vendored in /python)
 */

import {
  type MetaLearningState,
  type CapabilityEntry,
  type CuriosityState,
  type MetaconsciousnessReport,
  type DevelopmentState,
  type ConvergenceConfig,
  type ConvergenceState,
  type ActiveInferenceState,
  type SecondOrderState,
  PROXY_DISCLAIMER,
} from './types.js';
import { ActiveInferenceCore } from './active-inference.js';

const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));
const mean = (xs: number[]): number => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const variance = (xs: number[]): number => {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return xs.reduce((a, v) => a + (v - m) * (v - m), 0) / xs.length;
};

// ── Meta-Learning (MetaLearningModule) ─────────────────────────────
//
// Tracks learning velocity. If RPE variance is dropping, the agent is
// successfully learning; if it spikes, the agent is in a novel situation.
// Direct port of MetaLearningModule.__call__ (self_representation_core.py).

export class MetaLearningModule {
  private rpeHistory: number[] = [];
  private learningVelocity = 0;

  constructor(private readonly windowSize = 50) {}

  update(rpe: number): MetaLearningState {
    this.rpeHistory.push(rpe);
    if (this.rpeHistory.length > this.windowSize) this.rpeHistory.shift();

    if (this.rpeHistory.length < 10) {
      return {
        learningVelocity: 0,
        rpeVarianceRatio: 1,
        noveltySpike: false,
        samples: this.rpeHistory.length,
      };
    }

    const recent = this.rpeHistory.slice(-10);
    const recentVar = variance(recent);
    const overallVar = variance(this.rpeHistory);
    const varianceRatio = recentVar / (overallVar + 1e-8);

    // recent variance ≪ overall ⇒ converging (learning);
    // recent variance ≫ overall ⇒ novel / confusing.
    const noveltySpike = varianceRatio > 2.0;
    this.learningVelocity = clamp(1 - varianceRatio, -1, 1);

    return {
      learningVelocity: this.learningVelocity,
      rpeVarianceRatio: varianceRatio,
      noveltySpike,
      samples: this.rpeHistory.length,
    };
  }

  getVelocity(): number { return this.learningVelocity; }
  reset(): void { this.rpeHistory = []; this.learningVelocity = 0; }
}

// ── Capability Model (DirectExperienceLearner) ─────────────────────
//
// Learns "what I can do": maps recent actions to emotional outcomes,
// building a capability model of the agent's agency. EMA update of the
// expected valence shift per discrete action bucket.

export class CapabilityModel {
  private readonly model = new Map<string, number>();

  constructor(private readonly lr = 0.1) {}

  /** action: the cycle's focus winner / motor sector; outcome: realized valence. */
  update(action: string | undefined, realizedValence: number): { actionType: string; expectedValenceShift: number } {
    const actionType = action && action.length ? action : 'idle';
    const prev = this.model.get(actionType) ?? 0;
    const next = prev + this.lr * (realizedValence - prev);
    this.model.set(actionType, next);
    return { actionType, expectedValenceShift: next };
  }

  /** Predicted valence outcome for an action (before acting). */
  expect(action: string): number { return this.model.get(action) ?? 0; }

  snapshot(): CapabilityEntry[] {
    return [...this.model.entries()]
      .map(([action, expectedValence]) => ({ action, expectedValence }))
      .sort((a, b) => b.expectedValence - a.expectedValence);
  }

  reset(): void { this.model.clear(); }
}

// ── Curiosity (RNDCuriosity, two-layer port) ───────────────────────
//
// Intrinsic reward via Random Network Distillation: a frozen random TWO-LAYER
// network (target) vs an online-learned two-layer predictor. The v2.5 single
// linear+tanh layer collapsed almost immediately for any low-dim input,
// making novelty trivial; a hidden nonlinear layer gives the target enough
// complexity that prediction error tracks genuine familiarity rather than
// degenerating in a few steps. Note (v2.5): curiosity is now TELEMETRY only —
// it no longer gates the halting criterion (which thresholds real free energy
// + task quality). It remains a useful exploration-pressure readout.

export class RNDCuriosity {
  private readonly tW1: number[][]; private readonly tW2: number[][]; // frozen target
  private readonly pW1: number[][]; private readonly pW2: number[][]; // learned predictor
  private runningError = 0;
  private steps = 0;

  constructor(
    private readonly inputDim = 64,
    private readonly hiddenDim = 32,
    private readonly featureDim = 16,
    private readonly lr = 0.01,
    seed = 1234,
  ) {
    let s = seed >>> 0;
    const rng = (): number => {
      s |= 0; s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const mat = (rows: number, cols: number): number[][] =>
      Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => (rng() * 2 - 1) / Math.sqrt(cols)));
    this.tW1 = mat(hiddenDim, inputDim); this.tW2 = mat(featureDim, hiddenDim);
    this.pW1 = mat(hiddenDim, inputDim); this.pW2 = mat(featureDim, hiddenDim);
  }

  private fwd(W1: number[][], W2: number[][], x: number[]): { h: number[]; y: number[] } {
    const h = W1.map((row) => {
      let acc = 0;
      for (let i = 0; i < this.inputDim; i++) acc += row[i] * (x[i] ?? 0);
      return Math.tanh(acc);
    });
    const y = W2.map((row) => {
      let acc = 0;
      for (let j = 0; j < this.hiddenDim; j++) acc += row[j] * h[j];
      return Math.tanh(acc);
    });
    return { h, y };
  }

  observe(rawInput: number[]): CuriosityState {
    const x = new Array<number>(this.inputDim).fill(0);
    for (let i = 0; i < this.inputDim; i++) x[i] = rawInput[i] ?? 0;

    const tgt = this.fwd(this.tW1, this.tW2, x).y;
    const { h, y: pred } = this.fwd(this.pW1, this.pW2, x);

    let err = 0;
    const dY = new Array<number>(this.featureDim);
    for (let f = 0; f < this.featureDim; f++) {
      const e = pred[f] - tgt[f];
      err += e * e;
      dY[f] = e * (1 - pred[f] * pred[f]); // through output tanh
    }
    err /= this.featureDim;

    // Backprop one SGD step through the two predictor layers.
    const dH = new Array<number>(this.hiddenDim).fill(0);
    for (let f = 0; f < this.featureDim; f++) {
      for (let j = 0; j < this.hiddenDim; j++) {
        dH[j] += dY[f] * this.pW2[f][j];
        this.pW2[f][j] -= this.lr * dY[f] * h[j];
      }
    }
    for (let j = 0; j < this.hiddenDim; j++) {
      const g = dH[j] * (1 - h[j] * h[j]);
      for (let i = 0; i < this.inputDim; i++) this.pW1[j][i] -= this.lr * g * x[i];
    }

    this.steps++;
    this.runningError = 0.95 * this.runningError + 0.05 * err;
    const intrinsicReward = clamp(Math.tanh(err), 0, 1);
    return { intrinsicReward, rawError: err, runningError: this.runningError, steps: this.steps };
  }

  reset(): void { this.runningError = 0; this.steps = 0; }
}

// ── Metaconsciousness Evaluator ────────────────────────────────────
//
// Port of MetaconsciousnessEvaluator: scores the system's meta-representation
// capacity from (i) confidence calibration, (ii) learning-velocity awareness,
// (iii) temporal self-continuity, (iv) error-monitoring (RPE tracking quality).
// A weighted composite ∈ [0,1]. Proxy, not a measurement.

export class MetaconsciousnessEvaluator {
  evaluate(input: {
    confidenceCalibration: number;   // self-model
    learningVelocity: number;        // meta-learning (∈ [-1,1])
    temporalContinuity: number;      // self-model
    noveltyDetected: boolean;        // meta-learning novelty spike
  }): MetaconsciousnessReport {
    const calibration = clamp(input.confidenceCalibration, 0, 1);
    // Awareness of learning = positive learning progress only. (v2.5 fix: the
    // v2.5 |velocity| credited destabilisation as much as convergence, which
    // is incoherent — a system falling apart is not "more meta-aware".)
    const learningAwareness = clamp(input.learningVelocity, 0, 1);
    const selfContinuity = clamp(input.temporalContinuity, 0, 1);
    // Error monitoring credit: detecting novelty when variance spikes.
    const errorMonitoring = input.noveltyDetected ? 0.8 : 0.5;

    const components = {
      calibration,
      learningAwareness,
      selfContinuity,
      errorMonitoring,
    };
    const overall = clamp(
      0.30 * calibration + 0.25 * learningAwareness +
      0.25 * selfContinuity + 0.20 * errorMonitoring,
      0, 1,
    );
    return { overall, components, disclaimer: PROXY_DISCLAIMER };
  }
}

// ── Development Tracker ────────────────────────────────────────────
//
// Port of DevelopmentTracker: longitudinal self-monitoring. Tracks the
// trajectory of the composite proxy and assigns a coarse developmental
// stage from its running level and stability — the system monitoring its
// own consciousness-proxy trajectory over time (a second-order operation).

const STAGES = ['nascent', 'reactive', 'integrative', 'reflective'] as const;
export type DevelopmentStage = (typeof STAGES)[number];

export class DevelopmentTracker {
  private history: number[] = [];
  private peak = 0;

  update(compositeProxy: number, metaScore: number): DevelopmentState {
    const c = clamp(compositeProxy, 0, 1);
    this.history.push(c);
    if (this.history.length > 256) this.history.shift();
    this.peak = Math.max(this.peak, c);

    const level = mean(this.history.slice(-32));
    const stability = 1 - clamp(Math.sqrt(variance(this.history.slice(-32))), 0, 1);

    // Stage from blended level × meta-representation score.
    const blended = 0.6 * level + 0.4 * clamp(metaScore, 0, 1);
    let idx = 0;
    if (blended >= 0.65 && stability >= 0.6) idx = 3;
    else if (blended >= 0.45) idx = 2;
    else if (blended >= 0.25) idx = 1;
    const stage: DevelopmentStage = STAGES[idx];

    return {
      stage,
      stageIndex: idx,
      level,
      stability,
      peak: this.peak,
      samples: this.history.length,
    };
  }

  reset(): void { this.history = []; this.peak = 0; }
}

// ── Convergence Monitor (v2.5: free-energy + task-quality halting) ─
//
// The v2.5 criterion thresholded heuristic correlates (RPE-variance, RND
// curiosity, proxy stability) that all track *input stationarity*: feeding a
// constant input declared "satisfaction" regardless of result quality. v2.5
// fixes this by gating on TWO independent, meaningful quantities:
//
//   (1) free-energy convergence — |ΔF| ≤ epsFreeEnergy, where F is the REAL
//       variational free energy from the active-inference core (the model has
//       settled); and
//   (2) task quality — realized pragmatic value ≥ minTaskQuality, an
//       EXTERNALLY grounded signal (did the task actually go well), so a
//       mediocre fixed point (stable but low-reward) is NOT declared
//       satisfactory.
//
// Halting therefore requires the loop to be both *settled* AND *good*,
// sustained over a patience window. Thresholds are in meaningful units:
// epsFreeEnergy in nats; minTaskQuality as a fraction of maximal preference.

export const DEFAULT_CONVERGENCE: ConvergenceConfig = {
  epsFreeEnergy: 0.02,
  minTaskQuality: 0.6,
  maxEpistemic: 0.1,
  patience: 3,
};

export class ConvergenceMonitor {
  private cfg: ConvergenceConfig;
  private sustained = 0;

  constructor(cfg: Partial<ConvergenceConfig> = {}) {
    this.cfg = { ...DEFAULT_CONVERGENCE, ...cfg };
  }

  configure(partial: Partial<ConvergenceConfig>): ConvergenceConfig {
    this.cfg = { ...this.cfg, ...partial };
    this.sustained = 0;
    return { ...this.cfg };
  }

  getConfig(): ConvergenceConfig { return { ...this.cfg }; }

  update(input: {
    freeEnergy: number;
    deltaFreeEnergy: number;
    taskQuality: number;   // realized pragmatic value ∈ [0,1] (external)
    epistemic: number;     // expected info gain of chosen action
  }): ConvergenceState {
    const reasons = {
      freeEnergyConverged: input.deltaFreeEnergy <= this.cfg.epsFreeEnergy,
      taskQualityMet: input.taskQuality >= this.cfg.minTaskQuality,
      lowEpistemic: input.epistemic <= this.cfg.maxEpistemic,
    };
    // Satisfaction REQUIRES task quality — stationarity alone is insufficient.
    const allMet = reasons.freeEnergyConverged && reasons.taskQualityMet && reasons.lowEpistemic;
    this.sustained = allMet ? this.sustained + 1 : 0;
    const satisfied = this.sustained >= this.cfg.patience;

    // Score blends settledness and quality; quality is weighted highest.
    const settled = clamp(1 - input.deltaFreeEnergy / (this.cfg.epsFreeEnergy * 5 + 1e-9), 0, 1);
    const satisfactionScore = clamp(
      0.5 * clamp(input.taskQuality, 0, 1) +
      0.3 * settled +
      0.2 * clamp(1 - input.epistemic, 0, 1),
      0, 1,
    );

    return {
      satisfied,
      satisfactionScore,
      sustainedFor: this.sustained,
      freeEnergy: input.freeEnergy,
      deltaFreeEnergy: input.deltaFreeEnergy,
      taskQuality: input.taskQuality,
      reasons,
      criterion: { ...this.cfg },
    };
  }

  reset(): void { this.sustained = 0; }
}

// ── Second-Order Loop Orchestrator ─────────────────────────────────
//
// Combines the four sub-modules into a single self-evidencing pass driven
// each cycle by the first-order outputs (RPE, prediction error, broadcast,
// focus winner, self-model calibration/continuity, composite proxy).

export interface SecondOrderInput {
  rpe: number;                    // reward-prediction error ≈ reward.totalReward
  predictionError?: number;       // raw WM surprise
  broadcast: number[];            // GNW broadcast vector (curiosity input)
  focusWinner?: string;           // attention winner = discrete "action"
  realizedValence: number;        // emotion.valence (capability outcome)
  confidenceCalibration: number;  // self-model
  temporalContinuity: number;     // self-model
  compositeProxy: number;         // current TCAI composite report
  taskFeedback: number;           // external task signal ∈ [-1,1] (rewardSignal)
}

// Active-inference observation model: discretise external task feedback into
// `AIF_OBS` preference buckets, with monotone log-preferences favouring the
// top bucket. taskQuality = realized preference normalised to [0,1].
const AIF_OBS = 5;
const AIF_PREFS = [0, 0.5, 1.0, 1.5, 2.0];        // C over observation buckets
const AIF_PREF_MAX = AIF_PREFS[AIF_PREFS.length - 1];

export class SecondOrderLoop {
  readonly metaLearning = new MetaLearningModule();
  readonly capability = new CapabilityModel();
  readonly curiosity = new RNDCuriosity();
  readonly metaEvaluator = new MetaconsciousnessEvaluator();
  readonly development = new DevelopmentTracker();
  readonly activeInference = new ActiveInferenceCore(AIF_OBS, AIF_OBS, 2);
  readonly convergence = new ConvergenceMonitor();
  private last: SecondOrderState | null = null;

  step(input: SecondOrderInput): SecondOrderState {
    const meta = this.metaLearning.update(input.rpe);
    const curiosity = this.curiosity.observe(input.broadcast);
    const capability = this.capability.update(input.focusWinner, input.realizedValence);
    const metacognition = this.metaEvaluator.evaluate({
      confidenceCalibration: input.confidenceCalibration,
      learningVelocity: meta.learningVelocity,
      temporalContinuity: input.temporalContinuity,
      noveltyDetected: meta.noveltySpike || curiosity.intrinsicReward > 0.6,
    });
    const development = this.development.update(input.compositeProxy, metacognition.overall);

    // ── Active-inference step: REAL variational free energy + EFE + model
    //    learning. Observation = bucketed external task feedback. ──────────
    const obsBucket = clamp(
      Math.floor(((clamp(input.taskFeedback, -1, 1) + 1) / 2) * AIF_OBS), 0, AIF_OBS - 1);
    const aif = this.activeInference.step(obsBucket, AIF_PREFS);
    const taskQuality = clamp(aif.realizedPreference / AIF_PREF_MAX, 0, 1);
    const activeInference: ActiveInferenceState = {
      freeEnergy: aif.freeEnergy,
      deltaFreeEnergy: aif.deltaFreeEnergy,
      expectedFreeEnergy: aif.expectedFreeEnergy,
      pragmatic: aif.pragmatic,
      epistemic: aif.epistemic,
      realizedPreference: aif.realizedPreference,
      taskQuality,
      action: aif.action,
      modelEntropy: aif.modelEntropy,
    };

    // ── Halting: free-energy convergence AND task quality (not stationarity) ─
    const convergence = this.convergence.update({
      freeEnergy: aif.freeEnergy,
      deltaFreeEnergy: aif.deltaFreeEnergy,
      taskQuality,
      epistemic: aif.epistemic,
    });

    this.last = {
      metaLearning: meta,
      curiosity,
      capability,
      metacognition,
      development,
      activeInference,
      convergence,
      disclaimer: PROXY_DISCLAIMER,
    };
    return this.last;
  }

  /** True once the loop has reached a sustained satisfactory regime. */
  isSatisfied(): boolean { return this.last?.convergence.satisfied ?? false; }

  getState(): SecondOrderState | null { return this.last; }

  reset(): void {
    this.metaLearning.reset();
    this.capability.reset();
    this.curiosity.reset();
    this.development.reset();
    this.activeInference.reset();
    this.convergence.reset();
    this.last = null;
  }
}
