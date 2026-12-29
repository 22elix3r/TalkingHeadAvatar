/**
 * V3 48 kHz audio-master AudioWorklet playout processor with epoch-safe immediate flush.
 *
 * Exports PlayoutAudioEngine for direct Node.js unit testing and registers
 * "v3-playout-processor" when loaded inside AudioWorkletGlobalScope.
 */

export const SOURCE_SAMPLE_RATE_HZ = 48000;
export const SAMPLES_PER_TICK = 1600;
export const DEFAULT_PRIME_TICKS = 2;
export const DEFAULT_MAX_QUEUED_TICKS = 12;
export const DEFAULT_MAX_PRIME_WAIT_QUANTA = 45; // ~120 ms at 48 kHz / 128-sample quantum
export const REPORT_INTERVAL_QUANTA = 4; // ~10.67 ms at 48 kHz

export class PlayoutAudioEngine {
  constructor(options = {}) {
    this.primeTicks = options.primeTicks ?? DEFAULT_PRIME_TICKS;
    this.maxQueuedTicks = options.maxQueuedTicks ?? DEFAULT_MAX_QUEUED_TICKS;
    this.maxPrimeWaitQuanta = options.maxPrimeWaitQuanta ?? DEFAULT_MAX_PRIME_WAIT_QUANTA;
    this.reportIntervalQuanta = options.reportIntervalQuanta ?? REPORT_INTERVAL_QUANTA;

    this.activeEpoch = -1;
    this.fencedUpToEpoch = -1;
    this.awaitingEpoch = true;

    this.queue = [];
    this.currentChunk = null;
    this.currentOffset = 0;

    this.primed = false;
    this.primeWaitQuanta = 0;
    this.playedSample = 0;
    this.hasPlayedAnySample = false;
    this.lastPlayedTickPts = null;
    this.firstSpeechReported = false;

    this.underruns = 0;
    this.underrunSamples = 0;
    this.inUnderrun = false;
    this.staleChunksRejected = 0;
    this.overflowDrops = 0;
    this.discontinuities = 0;

    this.quantaSinceReport = 0;
    this.lastReportedTickPts = null;

    // Fallback rational resampler state when AudioContext.sampleRate !== 48000.
    this._resampPhase = 0;
    this._resampPrev = 0;
    this._resampCurr = 0;
    this._resampInitialized = false;
  }

  queuedSamples() {
    let total = 0;
    if (this.currentChunk !== null) {
      total += this.currentChunk.pcm.length - this.currentOffset;
    }
    for (let i = 0; i < this.queue.length; i += 1) {
      total += this.queue[i].pcm.length;
    }
    return total;
  }

  handleMessage(msg, contextTime = 0) {
    if (!msg || typeof msg !== "object") {
      return [];
    }

    if (msg.type === "flush") {
      const targetFence =
        Number.isInteger(msg.fencedUpToEpoch) && msg.fencedUpToEpoch >= 0
          ? msg.fencedUpToEpoch
          : this.activeEpoch;
      if (targetFence > this.fencedUpToEpoch) {
        this.fencedUpToEpoch = targetFence;
      }
      const playedAtFlush = this.playedSample;
      this.awaitingEpoch = true;
      this.queue.length = 0;
      this.currentChunk = null;
      this.currentOffset = 0;
      this.primed = false;
      this.primeWaitQuanta = 0;
      this.hasPlayedAnySample = false;
      this.lastPlayedTickPts = null;
      this.lastReportedTickPts = null;
      this.firstSpeechReported = false;
      this.inUnderrun = false;
      this._resetResampler();
      return [
        {
          type: "flushed",
          seq: msg.seq ?? 0,
          fencedUpToEpoch: this.fencedUpToEpoch,
          playedSampleAtFlush: playedAtFlush,
          contextTime,
        },
      ];
    }

    if (msg.type === "set_epoch") {
      const epoch = msg.epoch;
      if (!Number.isInteger(epoch) || epoch < 0 || epoch <= this.fencedUpToEpoch) {
        this.staleChunksRejected += 1;
        return [];
      }
      this.activeEpoch = epoch;
      this.awaitingEpoch = false;
      this.queue.length = 0;
      this.currentChunk = null;
      this.currentOffset = 0;
      this.primed = false;
      this.primeWaitQuanta = 0;
      this.playedSample = 0;
      this.hasPlayedAnySample = false;
      this.lastPlayedTickPts = null;
      this.lastReportedTickPts = null;
      this.firstSpeechReported = false;
      this.inUnderrun = false;
      this.quantaSinceReport = 0;
      this._resetResampler();
      return [];
    }

    if (msg.type === "configure") {
      if (Number.isInteger(msg.primeTicks) && msg.primeTicks >= 1 && msg.primeTicks <= 6) {
        this.primeTicks = msg.primeTicks;
      }
      if (Number.isInteger(msg.maxPrimeWaitQuanta) && msg.maxPrimeWaitQuanta >= 1) {
        this.maxPrimeWaitQuanta = msg.maxPrimeWaitQuanta;
      }
      return [];
    }

    if (msg.type === "chunk") {
      const { epoch, pts, validSamples, listening, pcmBuffer } = msg;
      if (
        this.awaitingEpoch ||
        this.activeEpoch < 0 ||
        epoch !== this.activeEpoch ||
        epoch <= this.fencedUpToEpoch
      ) {
        this.staleChunksRejected += 1;
        return [];
      }
      const pcm =
        pcmBuffer instanceof Int16Array
          ? pcmBuffer
          : new Int16Array(pcmBuffer);
      if (pcm.length !== SAMPLES_PER_TICK) {
        this.staleChunksRejected += 1;
        return [];
      }
      const clampedValid = Math.max(0, Math.min(SAMPLES_PER_TICK, validSamples | 0));
      if (this.queue.length >= this.maxQueuedTicks) {
        this.queue.shift();
        this.overflowDrops += 1;
      }
      this.queue.push({
        epoch,
        pts,
        validSamples: clampedValid,
        listening: Boolean(listening),
        pcm,
      });
      return [];
    }

    return [];
  }

  _resetResampler() {
    this._resampPhase = 0;
    this._resampPrev = 0;
    this._resampCurr = 0;
    this._resampInitialized = false;
  }

  _nextSourceSample(events, contextTime) {
    if (this.currentChunk === null) {
      if (this.queue.length === 0) {
        return null;
      }
      this.currentChunk = this.queue.shift();
      this.currentOffset = 0;
      if (this.currentChunk.pts > this.playedSample) {
        this.discontinuities += 1;
        this.playedSample = this.currentChunk.pts;
      }
      this.lastPlayedTickPts = this.currentChunk.pts;
      this.inUnderrun = false;
    }

    const chunk = this.currentChunk;
    const offset = this.currentOffset;
    let sample = 0.0;

    if (!chunk.listening && offset >= chunk.validSamples) {
      // Strictly silence right-padding beyond valid speech samples.
      sample = 0.0;
    } else {
      sample = chunk.pcm[offset] / 32768.0;
      if (!chunk.listening && !this.firstSpeechReported && offset < chunk.validSamples) {
        this.firstSpeechReported = true;
        events.push({
          type: "first_speech",
          epoch: this.activeEpoch,
          pts: chunk.pts,
          playedSample: this.playedSample,
          contextTime,
        });
      }
    }

    this.currentOffset += 1;
    this.playedSample += 1;
    this.hasPlayedAnySample = true;

    if (this.currentOffset >= chunk.pcm.length) {
      this.currentChunk = null;
      this.currentOffset = 0;
    }

    return sample;
  }

  processQuantum(outputChannel, outputSampleRate = SOURCE_SAMPLE_RATE_HZ, contextTime = 0) {
    const frameCount = outputChannel.length;
    const events = [];

    if (this.awaitingEpoch || this.activeEpoch < 0) {
      outputChannel.fill(0);
      return events;
    }

    if (!this.primed) {
      const queued = this.queuedSamples();
      if (
        queued >= this.primeTicks * SAMPLES_PER_TICK ||
        (queued > 0 && this.primeWaitQuanta >= this.maxPrimeWaitQuanta)
      ) {
        this.primed = true;
      } else {
        if (queued > 0) {
          this.primeWaitQuanta += 1;
        }
        outputChannel.fill(0);
        return events;
      }
    }

    if (outputSampleRate === SOURCE_SAMPLE_RATE_HZ) {
      for (let i = 0; i < frameCount; i += 1) {
        const s = this._nextSourceSample(events, contextTime);
        if (s === null) {
          if (!this.inUnderrun) {
            this.underruns += 1;
            this.inUnderrun = true;
          }
          const remaining = frameCount - i;
          this.underrunSamples += remaining;
          outputChannel.fill(0, i);
          break;
        }
        outputChannel[i] = s;
      }
    } else {
      const step = SOURCE_SAMPLE_RATE_HZ / outputSampleRate;
      if (!this._resampInitialized) {
        const first = this._nextSourceSample(events, contextTime);
        if (first === null) {
          if (!this.inUnderrun) {
            this.underruns += 1;
            this.inUnderrun = true;
          }
          this.underrunSamples += frameCount;
          outputChannel.fill(0);
        } else {
          this._resampPrev = first;
          const second = this._nextSourceSample(events, contextTime);
          this._resampCurr = second === null ? first : second;
          this._resampPhase = 0;
          this._resampInitialized = true;
        }
      }
      if (this._resampInitialized) {
        for (let i = 0; i < frameCount; i += 1) {
          while (this._resampPhase >= 1.0) {
            const nxt = this._nextSourceSample(events, contextTime);
            if (nxt === null) {
              if (!this.inUnderrun) {
                this.underruns += 1;
                this.inUnderrun = true;
              }
              this.underrunSamples += frameCount - i;
              outputChannel.fill(0, i);
              i = frameCount;
              break;
            }
            this._resampPrev = this._resampCurr;
            this._resampCurr = nxt;
            this._resampPhase -= 1.0;
          }
          if (i < frameCount) {
            outputChannel[i] =
              this._resampPrev + (this._resampCurr - this._resampPrev) * this._resampPhase;
            this._resampPhase += step;
          }
        }
      }
    }

    this.quantaSinceReport += 1;
    const tickChanged =
      this.lastPlayedTickPts !== null && this.lastPlayedTickPts !== this.lastReportedTickPts;

    if (tickChanged || this.quantaSinceReport >= this.reportIntervalQuanta) {
      this.quantaSinceReport = 0;
      this.lastReportedTickPts = this.lastPlayedTickPts;
      events.push({
        type: "status",
        epoch: this.activeEpoch,
        playedSample: this.playedSample,
        hasPlayedAnySample: this.hasPlayedAnySample,
        lastPlayedTickPts: this.lastPlayedTickPts,
        queuedSamples: this.queuedSamples(),
        underruns: this.underruns,
        underrunSamples: this.underrunSamples,
        staleChunksRejected: this.staleChunksRejected,
        overflowDrops: this.overflowDrops,
        discontinuities: this.discontinuities,
        outputSampleRate,
        contextTime,
      });
    }

    return events;
  }
}

if (typeof AudioWorkletProcessor !== "undefined" && typeof registerProcessor === "function") {
  class V3PlayoutProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._engine = new PlayoutAudioEngine();
      this.port.onmessage = (event) => {
        const out = this._engine.handleMessage(event.data, currentTime);
        for (let i = 0; i < out.length; i += 1) {
          this.port.postMessage(out[i]);
        }
      };
    }

    process(_inputs, outputs) {
      const output = outputs[0];
      if (!output || output.length === 0) {
        return true;
      }
      const ch0 = output[0];
      const events = this._engine.processQuantum(ch0, sampleRate, currentTime);
      for (let c = 1; c < output.length; c += 1) {
        output[c].set(ch0);
      }
      for (let i = 0; i < events.length; i += 1) {
        this.port.postMessage(events[i]);
      }
      return true;
    }
  }

  registerProcessor("v3-playout-processor", V3PlayoutProcessor);
}
