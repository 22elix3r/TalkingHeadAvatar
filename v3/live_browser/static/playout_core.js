/**
 * Pure, DOM-free binary tick decoder, epoch fence state machine, audio-master
 * video frame synchronizer, presentation ack tracker, and honest telemetry.
 *
 * Shared directly by the browser client (app.js) and Node.js unit tests.
 */

export const SAMPLE_RATE_HZ = 48000;
export const VIDEO_FPS = 30;
export const SAMPLES_PER_TICK = 1600;
export const PCM_BYTES_PER_TICK = 3200;
export const TICK_HEADER_LEN = 40;
export const TICK_VERSION = 1;
export const TICK_FLAG_LISTENING = 0x01;
export const MAX_JPEG_BYTES = 4 * 1024 * 1024;
export const DEFAULT_MAX_VIDEO_QUEUE_FRAMES = 12;
export const DEFAULT_STALE_VIDEO_MS = 350;

const MAGIC_V = 0x56; // 'V'
const MAGIC_3 = 0x33; // '3'
const MAGIC_T = 0x54; // 'T'
const MAGIC_K = 0x4b; // 'K'

/**
 * Decode a binary V3TK WebSocket frame matching v3/live_browser/protocol.py.
 */
export function decodeTickPacket(buffer) {
  const bytes =
    buffer instanceof Uint8Array
      ? buffer
      : new Uint8Array(buffer instanceof ArrayBuffer ? buffer : buffer.buffer);

  if (bytes.byteLength < TICK_HEADER_LEN) {
    throw new Error(`Binary tick too short: ${bytes.byteLength} < ${TICK_HEADER_LEN}`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    view.getUint8(0) !== MAGIC_V ||
    view.getUint8(1) !== MAGIC_3 ||
    view.getUint8(2) !== MAGIC_T ||
    view.getUint8(3) !== MAGIC_K
  ) {
    throw new Error("Invalid V3TK binary frame magic");
  }

  const version = view.getUint8(4);
  if (version !== TICK_VERSION) {
    throw new Error(`Unsupported tick version: ${version}`);
  }

  const flags = view.getUint8(5);
  const reserved = view.getUint16(6, true);
  if (reserved !== 0) {
    throw new Error(`Non-zero reserved header bits: ${reserved}`);
  }
  if ((flags & ~TICK_FLAG_LISTENING) !== 0) {
    throw new Error(`Unknown tick flags: 0x${flags.toString(16)}`);
  }

  const epoch = view.getUint32(8, true);
  const validSamples = view.getUint16(12, true);
  const headerLen = view.getUint16(14, true);
  if (headerLen !== TICK_HEADER_LEN) {
    throw new Error(`Unsupported header_len: ${headerLen}`);
  }
  if (validSamples > SAMPLES_PER_TICK) {
    throw new Error(`validSamples out of range: ${validSamples}`);
  }

  const ptsBig = view.getBigUint64(16, true);
  const seqBig = view.getBigUint64(24, true);
  if (ptsBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("pts exceeds JS safe integer range");
  }
  if (seqBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("serverSeq exceeds JS safe integer range");
  }
  const pts = Number(ptsBig);
  const serverSeq = Number(seqBig);

  const pcmLen = view.getUint32(32, true);
  const jpegLen = view.getUint32(36, true);
  if (pcmLen !== PCM_BYTES_PER_TICK) {
    throw new Error(`Unexpected pcmLen: ${pcmLen} != ${PCM_BYTES_PER_TICK}`);
  }
  if (jpegLen <= 0 || jpegLen > MAX_JPEG_BYTES) {
    throw new Error(`Invalid jpegLen: ${jpegLen}`);
  }

  const expectedTotal = headerLen + pcmLen + jpegLen;
  if (bytes.byteLength !== expectedTotal) {
    throw new Error(`Frame length mismatch: ${bytes.byteLength} != ${expectedTotal}`);
  }

  const pcmStart = bytes.byteOffset + headerLen;
  const pcmBuffer = bytes.buffer.slice(pcmStart, pcmStart + pcmLen);
  const jpegBytes = bytes.slice(headerLen + pcmLen, expectedTotal);

  return {
    epoch,
    pts,
    validSamples,
    listening: Boolean(flags & TICK_FLAG_LISTENING),
    serverSeq,
    pcmBuffer,
    jpegBytes,
  };
}

export function fnv1a32(bytes) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i += 1) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

export class RollingStats {
  constructor(maxSize = 300) {
    this.maxSize = maxSize;
    this.values = [];
    this.last = null;
    this.maxObserved = null;
    this.totalCount = 0;
  }

  push(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return;
    }
    this.last = value;
    this.totalCount += 1;
    if (this.maxObserved === null || value > this.maxObserved) {
      this.maxObserved = value;
    }
    if (this.values.length >= this.maxSize) {
      this.values.shift();
    }
    this.values.push(value);
  }

  percentile(pct) {
    if (this.values.length === 0) {
      return null;
    }
    const sorted = [...this.values].sort((a, b) => a - b);
    const idx = (sorted.length - 1) * (pct / 100);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) {
      return sorted[lo];
    }
    const frac = idx - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
  }

  reset() {
    this.values.length = 0;
    this.last = null;
    this.maxObserved = null;
    this.totalCount = 0;
  }
}

export class PlayoutController {
  constructor(options = {}) {
    this.maxVideoQueueFrames = options.maxVideoQueueFrames ?? DEFAULT_MAX_VIDEO_QUEUE_FRAMES;
    this.staleVideoMs = options.staleVideoMs ?? DEFAULT_STALE_VIDEO_MS;
    this.maxDecodeFailures =
      typeof options.maxDecodeFailures === "number" &&
      Number.isInteger(options.maxDecodeFailures) &&
      options.maxDecodeFailures >= 1
        ? options.maxDecodeFailures
        : null;
    this.disposeBitmap =
      typeof options.disposeBitmap === "function"
        ? options.disposeBitmap
        : (bmp) => {
            if (bmp && typeof bmp.close === "function") {
              try {
                bmp.close();
              } catch {
                // ignore already closed bitmaps
              }
            }
          };

    this.resetAll();
  }

  resetAll() {
    this._clearVideoQueue();
    this.sessionId = null;
    this.maxUnackedTicks = 6;
    this.activeEpoch = null;
    this.fencedUpToEpoch = -1;
    this.awaitingServerEpoch = false;
    this.clientSeq = 0;
    this.decodeGeneration = (this.decodeGeneration ?? 0) + 1;

    this.frameQueue = [];
    this.audio = this._blankAudioState();
    this.lastPresented = null; // { epoch, pts, drawMonoMs, listening, validSamples }
    this.lastAcked = { epoch: -1, pts: -1 };

    this.pendingTransition = null; // { reason, clientSeq, startedMonoMs, flushedMonoMs, serverEpochMonoMs, resumedMonoMs, targetEpoch }
    this.pendingSpeak = null; // { clientSeq, sentMonoMs, targetEpoch, firstSpeechAudioMs, firstPairedReported }

    this.driftAnchor = null; // { epoch, sample, monoMs, underruns }
    this.clockDriftPpm = null;

    this.receivedTicks = 0;
    this.decodedFrames = 0;
    this.presentedFrames = 0;
    this.videoFramesDroppedLate = 0;
    this.videoFramesDroppedDuplicate = 0;
    this.videoQueueOverflowDrops = 0;
    this.stalePacketsDropped = 0;
    this.abortedInFlightDecodes = 0;
    this.decodeErrors = 0;
    this.terminalDecodeFailures = 0;
    this.terminalDecodeFailure = null;
    this._maxDecodedPtsInEpoch = -1;
    this._failedUnackedPts = new Set();
    this.distinctFrameCount = 0;
    this.identicalAdjacentFrames = 0;
    this._lastFrameHash = null;
    this._seenFrameHashes = new Set();

    this.decodeStats = new RollingStats(300);
    this.skewAbsStats = new RollingStats(300);
    this.presentIntervalStats = new RollingStats(300);
    this.lastSignedSkewMs = null;

    this.lastFirstPairedMs = null;
    this.lastLocalCutoffMs = null;
    this.lastServerEpochRttMs = null;
    this.lastHandoverGapMs = null;
  }

  _blankAudioState() {
    return {
      epoch: -1,
      playedSample: 0,
      hasPlayedAnySample: false,
      lastPlayedTickPts: null,
      queuedSamples: 0,
      underruns: 0,
      underrunSamples: 0,
      staleChunksRejected: 0,
      discontinuities: 0,
      outputSampleRate: null,
      outputLatencyMs: null,
      reportMonoMs: null,
    };
  }

  _clearVideoQueue() {
    if (!Array.isArray(this.frameQueue)) {
      this.frameQueue = [];
      return;
    }
    for (let i = 0; i < this.frameQueue.length; i += 1) {
      this.disposeBitmap(this.frameQueue[i].bitmap);
    }
    this.frameQueue.length = 0;
  }

  onSessionStarted({ sessionId, epoch = 0, maxUnackedTicks = 6 }) {
    this.resetAll();
    this.sessionId = sessionId;
    this.maxUnackedTicks =
      typeof maxUnackedTicks === "number" && Number.isInteger(maxUnackedTicks) && maxUnackedTicks >= 1
        ? maxUnackedTicks
        : 6;
    this.activeEpoch = epoch;
    this.fencedUpToEpoch = -1;
    this.awaitingServerEpoch = false;
    return {
      setEpochMessage: { type: "set_epoch", epoch },
    };
  }

  _decodeFailureThreshold() {
    const windowLimit = Math.max(1, this.maxUnackedTicks);
    if (this.maxDecodeFailures !== null) {
      return Math.min(this.maxDecodeFailures, windowLimit);
    }
    return windowLimit;
  }

  _clearSupersededDecodeFailures(upToPts) {
    for (const key of this._failedUnackedPts) {
      if (typeof key !== "number" || key <= upToPts) {
        this._failedUnackedPts.delete(key);
      }
    }
  }

  /**
   * Synchronously fence the current epoch, cancel in-flight decodes, purge queued
   * frames, and generate the immediate AudioWorklet flush message.
   */
  beginLocalTransition({ reason, nowMonoMs }) {
    this.clientSeq += 1;
    const seq = this.clientSeq;
    const current = this.activeEpoch === null ? -1 : this.activeEpoch;
    if (current > this.fencedUpToEpoch) {
      this.fencedUpToEpoch = current;
    }
    this.awaitingServerEpoch = true;
    this.decodeGeneration += 1;
    this._clearVideoQueue();
    this._maxDecodedPtsInEpoch = -1;
    this._failedUnackedPts.clear();
    this.terminalDecodeFailure = null;

    this.audio.hasPlayedAnySample = false;
    this.audio.lastPlayedTickPts = null;
    this.audio.queuedSamples = 0;
    this.driftAnchor = null;

    this.pendingTransition = {
      reason,
      clientSeq: seq,
      startedMonoMs: nowMonoMs,
      flushedMonoMs: null,
      serverEpochMonoMs: null,
      resumedMonoMs: null,
      targetEpoch: null,
    };

    if (reason === "speak") {
      this.pendingSpeak = {
        clientSeq: seq,
        sentMonoMs: nowMonoMs,
        targetEpoch: null,
        firstSpeechAudioMs: null,
        firstPairedReported: false,
      };
    } else {
      this.pendingSpeak = null;
    }

    return {
      clientSeq: seq,
      fencedUpToEpoch: this.fencedUpToEpoch,
      flushMessage: {
        type: "flush",
        seq,
        fencedUpToEpoch: this.fencedUpToEpoch,
      },
    };
  }

  onWorkletFlushed(msg, nowMonoMs) {
    if (!this.pendingTransition || msg.seq !== this.pendingTransition.clientSeq) {
      return null;
    }
    const cutoffMs = Math.max(0, nowMonoMs - this.pendingTransition.startedMonoMs);
    this.pendingTransition.flushedMonoMs = nowMonoMs;
    this.lastLocalCutoffMs = cutoffMs;
    return {
      type: "client_event",
      event: "local_flush",
      client_seq: msg.seq,
      cutoff_ms: cutoffMs,
      played_sample: msg.playedSampleAtFlush ?? 0,
    };
  }

  onServerEpoch({ epoch, reason, clientSeq, nowMonoMs }) {
    if (!Number.isInteger(epoch) || epoch <= this.fencedUpToEpoch) {
      this.stalePacketsDropped += 1;
      return { accepted: false, setEpochMessage: null };
    }
    // If another local transition started after this server response's clientSeq, stay fenced!
    if (
      this.pendingTransition &&
      typeof clientSeq === "number" &&
      clientSeq > 0 &&
      clientSeq < this.pendingTransition.clientSeq
    ) {
      if (epoch > this.fencedUpToEpoch) {
        this.fencedUpToEpoch = epoch;
      }
      this.stalePacketsDropped += 1;
      return { accepted: false, setEpochMessage: null };
    }

    this._clearVideoQueue();
    this.decodeGeneration += 1;
    this.activeEpoch = epoch;
    this.awaitingServerEpoch = false;
    this.lastAcked = { epoch: -1, pts: -1 };
    this.driftAnchor = null;
    this._maxDecodedPtsInEpoch = -1;
    this._failedUnackedPts.clear();
    this.terminalDecodeFailure = null;

    this.audio.epoch = epoch;
    this.audio.playedSample = 0;
    this.audio.hasPlayedAnySample = false;
    this.audio.lastPlayedTickPts = null;
    this.audio.queuedSamples = 0;
    this.audio.reportMonoMs = nowMonoMs;

    if (this.pendingTransition && (clientSeq === 0 || clientSeq === this.pendingTransition.clientSeq)) {
      this.pendingTransition.serverEpochMonoMs = nowMonoMs;
      this.pendingTransition.targetEpoch = epoch;
      this.lastServerEpochRttMs = Math.max(0, nowMonoMs - this.pendingTransition.startedMonoMs);
    }
    if (
      reason === "speak" &&
      this.pendingSpeak &&
      (clientSeq === 0 || clientSeq === this.pendingSpeak.clientSeq)
    ) {
      this.pendingSpeak.targetEpoch = epoch;
    }

    return {
      accepted: true,
      setEpochMessage: { type: "set_epoch", epoch },
    };
  }

  onBinaryPacket(arrayBuffer) {
    const packet = decodeTickPacket(arrayBuffer);
    if (
      this.awaitingServerEpoch ||
      this.activeEpoch === null ||
      this.terminalDecodeFailure !== null ||
      packet.epoch !== this.activeEpoch ||
      packet.epoch <= this.fencedUpToEpoch
    ) {
      this.stalePacketsDropped += 1;
      return { action: "drop_stale", epoch: packet.epoch, pts: packet.pts };
    }

    this.receivedTicks += 1;
    const frameHash = fnv1a32(packet.jpegBytes);
    if (this._lastFrameHash === frameHash) {
      this.identicalAdjacentFrames += 1;
    }
    this._lastFrameHash = frameHash;
    if (this._seenFrameHashes.size < 20000 && !this._seenFrameHashes.has(frameHash)) {
      this._seenFrameHashes.add(frameHash);
      this.distinctFrameCount += 1;
    }

    return {
      action: "accept",
      packet,
      decodeGeneration: this.decodeGeneration,
      workletChunkMessage: {
        type: "chunk",
        epoch: packet.epoch,
        pts: packet.pts,
        validSamples: packet.validSamples,
        listening: packet.listening,
        pcmBuffer: packet.pcmBuffer,
      },
    };
  }

  onFrameDecoded({ generation, epoch, pts, listening, validSamples, bitmap, decodeMs }) {
    if (
      generation !== this.decodeGeneration ||
      this.awaitingServerEpoch ||
      this.activeEpoch === null ||
      this.terminalDecodeFailure !== null ||
      epoch !== this.activeEpoch ||
      epoch <= this.fencedUpToEpoch
    ) {
      this.abortedInFlightDecodes += 1;
      this.disposeBitmap(bitmap);
      return { accepted: false, reason: "stale_epoch_or_generation" };
    }

    this.decodedFrames += 1;
    this.decodeStats.push(decodeMs);

    if (
      this.lastPresented !== null &&
      this.lastPresented.epoch === this.activeEpoch &&
      pts <= this.lastPresented.pts
    ) {
      this.disposeBitmap(bitmap);
      if (pts === this.lastPresented.pts) {
        this.videoFramesDroppedDuplicate += 1;
        return { accepted: false, reason: "duplicate_presented_pts" };
      }
      this.videoFramesDroppedLate += 1;
      return { accepted: false, reason: "late_pts" };
    }

    const entry = {
      epoch,
      pts,
      listening: Boolean(listening),
      validSamples: Number.isInteger(validSamples) ? validSamples : 0,
      bitmap,
      decodeMs,
    };
    let inserted = false;
    for (let i = 0; i < this.frameQueue.length; i += 1) {
      if (this.frameQueue[i].pts === pts) {
        this.disposeBitmap(bitmap);
        this.videoFramesDroppedDuplicate += 1;
        return { accepted: false, reason: "duplicate_queued_pts" };
      }
      if (this.frameQueue[i].pts > pts) {
        this.frameQueue.splice(i, 0, entry);
        inserted = true;
        break;
      }
    }
    if (!inserted) {
      this.frameQueue.push(entry);
    }

    while (this.frameQueue.length > this.maxVideoQueueFrames) {
      const dropped = this.frameQueue.shift();
      this.disposeBitmap(dropped.bitmap);
      this.videoQueueOverflowDrops += 1;
    }

    if (pts > this._maxDecodedPtsInEpoch) {
      this._maxDecodedPtsInEpoch = pts;
    }
    this._clearSupersededDecodeFailures(pts);

    return { accepted: true };
  }

  onDecodeError(info = null) {
    const hasFenceContext =
      info !== null &&
      typeof info === "object" &&
      (info.generation !== undefined || info.epoch !== undefined);

    if (hasFenceContext) {
      const { generation, epoch } = info;
      if (
        generation !== this.decodeGeneration ||
        this.awaitingServerEpoch ||
        this.activeEpoch === null ||
        this.terminalDecodeFailure !== null ||
        epoch !== this.activeEpoch ||
        epoch <= this.fencedUpToEpoch
      ) {
        this.abortedInFlightDecodes += 1;
        return {
          accepted: false,
          stale: true,
          terminal: false,
          newlyTerminal: false,
          failedUnackedCount: this._failedUnackedPts.size,
          threshold: this._decodeFailureThreshold(),
          error: null,
          clientEvent: null,
        };
      }
    }

    this.decodeErrors += 1;

    if (this.activeEpoch === null || this.awaitingServerEpoch) {
      return {
        accepted: true,
        stale: false,
        terminal: false,
        newlyTerminal: false,
        failedUnackedCount: this._failedUnackedPts.size,
        threshold: this._decodeFailureThreshold(),
        error: null,
        clientEvent: null,
      };
    }

    if (this.terminalDecodeFailure !== null) {
      return {
        accepted: true,
        stale: false,
        terminal: true,
        newlyTerminal: false,
        failedUnackedCount: this._failedUnackedPts.size,
        threshold: this._decodeFailureThreshold(),
        error: this.terminalDecodeFailure,
        clientEvent: null,
      };
    }

    const rawPts = info && typeof info === "object" ? info.pts : undefined;
    const hasValidPts = typeof rawPts === "number" && Number.isInteger(rawPts) && rawPts >= 0;
    const rawMsg =
      info && typeof info === "object" && typeof info.message === "string" && info.message.trim()
        ? info.message.trim()
        : "JPEG decode failed";

    if (hasValidPts) {
      const presentedFrontier =
        this.lastPresented && this.lastPresented.epoch === this.activeEpoch
          ? this.lastPresented.pts
          : -1;
      const decodedFrontier = Math.max(this._maxDecodedPtsInEpoch, presentedFrontier);
      if (rawPts > decodedFrontier) {
        this._failedUnackedPts.add(rawPts);
      }
    } else {
      this._failedUnackedPts.add(Symbol("decode_error"));
    }

    const failedCount = this._failedUnackedPts.size;
    const threshold = this._decodeFailureThreshold();

    if (failedCount >= threshold) {
      const failedEpoch = this.activeEpoch;
      const error = {
        code: "video_decode_stalled",
        epoch: failedEpoch,
        pts: hasValidPts ? rawPts : null,
        failedCount,
        maxUnackedTicks: this.maxUnackedTicks,
        threshold,
        cause: rawMsg,
        message:
          `Video decode failed for ${failedCount} unacknowledged frames in epoch ${failedEpoch} ` +
          `(${rawMsg}). Call stopped to avoid stalling; press Retry to reconnect.`,
      };
      this.terminalDecodeFailure = error;
      this.terminalDecodeFailures += 1;
      if (failedEpoch > this.fencedUpToEpoch) {
        this.fencedUpToEpoch = failedEpoch;
      }
      this.decodeGeneration += 1;
      this._clearVideoQueue();

      const queuedAudioMs = Number(((this.audio.queuedSamples / SAMPLE_RATE_HZ) * 1000).toFixed(3));
      const clientEvent = {
        type: "client_event",
        event: "playout_error",
        epoch: failedEpoch,
        queued_audio_ms: Number.isFinite(queuedAudioMs) ? queuedAudioMs : 0,
        played_sample: Number.isFinite(this.audio.playedSample) ? this.audio.playedSample : 0,
      };
      if (hasValidPts) {
        clientEvent.pts = rawPts;
      }

      return {
        accepted: true,
        stale: false,
        terminal: true,
        newlyTerminal: true,
        failedUnackedCount: failedCount,
        threshold,
        error,
        clientEvent,
      };
    }

    return {
      accepted: true,
      stale: false,
      terminal: false,
      newlyTerminal: false,
      failedUnackedCount: failedCount,
      threshold,
      error: null,
      clientEvent: null,
    };
  }

  onWorkletStatus(msg, nowMonoMs, outputLatencySec = null) {
    if (
      this.awaitingServerEpoch ||
      this.activeEpoch === null ||
      this.terminalDecodeFailure !== null ||
      msg.epoch !== this.activeEpoch ||
      msg.epoch <= this.fencedUpToEpoch
    ) {
      return;
    }

    const validLatencyMs =
      typeof outputLatencySec === "number" &&
      Number.isFinite(outputLatencySec) &&
      outputLatencySec >= 0 &&
      outputLatencySec <= 0.5
        ? outputLatencySec * 1000
        : null;

    const playedSample =
      typeof msg.playedSample === "number" && Number.isFinite(msg.playedSample)
        ? msg.playedSample
        : 0;
    const queuedSamples =
      typeof msg.queuedSamples === "number" && Number.isFinite(msg.queuedSamples)
        ? msg.queuedSamples
        : 0;
    const underruns =
      typeof msg.underruns === "number" && Number.isFinite(msg.underruns) ? msg.underruns : 0;

    this.audio.epoch = msg.epoch;
    this.audio.playedSample = playedSample;
    this.audio.hasPlayedAnySample = Boolean(msg.hasPlayedAnySample);
    this.audio.lastPlayedTickPts = msg.lastPlayedTickPts ?? null;
    this.audio.queuedSamples = queuedSamples;
    this.audio.underruns = underruns;
    this.audio.underrunSamples = msg.underrunSamples ?? 0;
    this.audio.staleChunksRejected = msg.staleChunksRejected ?? 0;
    this.audio.discontinuities = msg.discontinuities ?? 0;
    this.audio.outputSampleRate = msg.outputSampleRate ?? null;
    this.audio.outputLatencyMs = validLatencyMs;
    this.audio.reportMonoMs = nowMonoMs;

    // Estimate clock drift strictly over continuous underrun-free audio segments >= 1 s.
    if (!this.audio.hasPlayedAnySample) {
      return;
    }
    if (
      this.driftAnchor === null ||
      this.driftAnchor.epoch !== msg.epoch ||
      this.driftAnchor.underruns !== underruns
    ) {
      this.driftAnchor = {
        epoch: msg.epoch,
        sample: playedSample,
        monoMs: nowMonoMs,
        underruns,
      };
      return;
    }
    const deltaSamples = playedSample - this.driftAnchor.sample;
    const deltaWallSec = (nowMonoMs - this.driftAnchor.monoMs) / 1000;
    if (deltaSamples >= SAMPLE_RATE_HZ && deltaWallSec >= 1.0) {
      const audioElapsedSec = deltaSamples / SAMPLE_RATE_HZ;
      this.clockDriftPpm = ((audioElapsedSec - deltaWallSec) / deltaWallSec) * 1e6;
    }
  }

  onWorkletFirstSpeech(msg, nowMonoMs) {
    if (
      this.terminalDecodeFailure === null &&
      msg.epoch > this.fencedUpToEpoch &&
      this.pendingSpeak &&
      this.pendingSpeak.targetEpoch === msg.epoch &&
      this.pendingSpeak.firstSpeechAudioMs === null
    ) {
      this.pendingSpeak.firstSpeechAudioMs = Math.max(0, nowMonoMs - this.pendingSpeak.sentMonoMs);
    }
  }

  _estimateTargetAudioSample(nowMonoMs) {
    const reportMs = this.audio.reportMonoMs ?? nowMonoMs;
    const elapsedSec = Math.max(0, (nowMonoMs - reportMs) / 1000);
    // Lightly interpolate between worklet status reports only while audio is queued,
    // capped to one tick so stalled audio never fabricates forward clock motion.
    const interpSamples =
      this.audio.queuedSamples > 0
        ? Math.min(SAMPLES_PER_TICK, Math.round(elapsedSec * SAMPLE_RATE_HZ))
        : 0;
    const estPlayed = this.audio.playedSample + interpSamples;
    const lastRenderedIndex = Math.max(0, estPlayed - 1);
    const latencySamples =
      this.audio.outputLatencyMs !== null
        ? Math.round((this.audio.outputLatencyMs / 1000) * SAMPLE_RATE_HZ)
        : 0;
    // Cap sync latency compensation inside the bounded server unacked window so
    // high-latency audio sinks (e.g., Bluetooth) cannot stall presentation acks.
    const maxCompensableSamples = Math.max(0, (this.maxUnackedTicks - 3) * SAMPLES_PER_TICK);
    const effectiveLatencySamples = Math.min(latencySamples, maxCompensableSamples);
    return Math.max(0, lastRenderedIndex - effectiveLatencySamples);
  }

  /**
   * Select at most one decoded video frame aligned to the current audio-master sample.
   * Caller must paint result.frame.bitmap to canvas, then call disposeBitmap(result.frame.bitmap).
   */
  selectFrameForRender(nowMonoMs) {
    if (
      this.awaitingServerEpoch ||
      this.activeEpoch === null ||
      this.terminalDecodeFailure !== null ||
      !this.audio.hasPlayedAnySample ||
      this.audio.epoch !== this.activeEpoch ||
      this.frameQueue.length === 0
    ) {
      return null;
    }

    if (this.lastPresented && this.lastPresented.epoch === this.activeEpoch) {
      while (this.frameQueue.length > 0 && this.frameQueue[0].pts <= this.lastPresented.pts) {
        const stale = this.frameQueue.shift();
        this.disposeBitmap(stale.bitmap);
        if (stale.pts === this.lastPresented.pts) {
          this.videoFramesDroppedDuplicate += 1;
        } else {
          this.videoFramesDroppedLate += 1;
        }
      }
      if (this.frameQueue.length === 0) {
        return null;
      }
    }

    const targetSample = this._estimateTargetAudioSample(nowMonoMs);

    let bestIdx = -1;
    for (let i = 0; i < this.frameQueue.length; i += 1) {
      if (this.frameQueue[i].pts <= targetSample) {
        bestIdx = i;
      } else {
        break;
      }
    }

    if (bestIdx < 0) {
      return null;
    }

    for (let i = 0; i < bestIdx; i += 1) {
      const skipped = this.frameQueue[i];
      this.disposeBitmap(skipped.bitmap);
      this.videoFramesDroppedLate += 1;
    }

    const chosen = this.frameQueue[bestIdx];
    this.frameQueue.splice(0, bestIdx + 1);

    if (this.lastPresented && this.lastPresented.epoch === this.activeEpoch) {
      const dt = Math.max(0, nowMonoMs - this.lastPresented.drawMonoMs);
      this.presentIntervalStats.push(dt);
    }

    const skewMs = (targetSample - chosen.pts) / (SAMPLE_RATE_HZ / 1000);
    this.lastSignedSkewMs = skewMs;
    this.skewAbsStats.push(Math.abs(skewMs));
    this.presentedFrames += 1;

    this.lastPresented = {
      epoch: this.activeEpoch,
      pts: chosen.pts,
      drawMonoMs: nowMonoMs,
      listening: chosen.listening,
      validSamples: chosen.validSamples,
    };

    const clientEvents = [];
    if (
      this.pendingTransition &&
      this.pendingTransition.targetEpoch === this.activeEpoch &&
      this.pendingTransition.resumedMonoMs === null
    ) {
      const handoverMs = Math.max(0, nowMonoMs - this.pendingTransition.startedMonoMs);
      this.pendingTransition.resumedMonoMs = nowMonoMs;
      this.lastHandoverGapMs = handoverMs;
      clientEvents.push({
        type: "client_event",
        event: "handover_resumed",
        epoch: this.activeEpoch,
        pts: chosen.pts,
        client_seq: this.pendingTransition.clientSeq,
        handover_ms: handoverMs,
      });
    }

    if (
      this.pendingSpeak &&
      this.pendingSpeak.targetEpoch === this.activeEpoch &&
      !this.pendingSpeak.firstPairedReported &&
      !chosen.listening &&
      chosen.validSamples > 0
    ) {
      const latencyMs = Math.max(0, nowMonoMs - this.pendingSpeak.sentMonoMs);
      this.pendingSpeak.firstPairedReported = true;
      this.lastFirstPairedMs = latencyMs;
      clientEvents.push({
        type: "client_event",
        event: "first_paired_speech",
        epoch: this.activeEpoch,
        pts: chosen.pts,
        client_seq: this.pendingSpeak.clientSeq,
        latency_ms: latencyMs,
      });
    }

    let ackMessage = null;
    if (this.audio.lastPlayedTickPts !== null) {
      const ackPts = Math.min(this.audio.lastPlayedTickPts, chosen.pts);
      if (this.lastAcked.epoch !== this.activeEpoch || ackPts > this.lastAcked.pts) {
        this.lastAcked = { epoch: this.activeEpoch, pts: ackPts };
        ackMessage = {
          type: "ack",
          epoch: this.activeEpoch,
          pts: ackPts,
          queued_audio_samples: this.audio.queuedSamples,
          queued_video_frames: this.frameQueue.length,
          played_sample: this.audio.playedSample,
          underruns: this.audio.underruns,
          av_skew_ms: Number(skewMs.toFixed(3)),
        };
        if (typeof chosen.decodeMs === "number" && Number.isFinite(chosen.decodeMs)) {
          ackMessage.decode_ms = Number(chosen.decodeMs.toFixed(3));
        }
        if (this.clockDriftPpm !== null) {
          ackMessage.clock_drift_ppm = Number(this.clockDriftPpm.toFixed(2));
        }
      }
    }

    return {
      frame: chosen,
      skewMs,
      ackMessage,
      clientEvents,
    };
  }

  isVideoStale(nowMonoMs) {
    if (
      this.activeEpoch === null ||
      this.awaitingServerEpoch ||
      this.terminalDecodeFailure !== null
    ) {
      return false;
    }
    if (!this.lastPresented || this.lastPresented.epoch !== this.activeEpoch) {
      return false;
    }
    return nowMonoMs - this.lastPresented.drawMonoMs > this.staleVideoMs;
  }

  getDiagnostics(nowMonoMs = 0) {
    const meanInterval =
      this.presentIntervalStats.values.length > 0
        ? this.presentIntervalStats.values.reduce((a, b) => a + b, 0) /
          this.presentIntervalStats.values.length
        : null;
    const renderFps = meanInterval && meanInterval > 0 ? 1000 / meanInterval : null;

    return {
      sessionId: this.sessionId,
      activeEpoch: this.activeEpoch,
      awaitingServerEpoch: this.awaitingServerEpoch,
      lastPresentedPts: this.lastPresented ? this.lastPresented.pts : null,
      lastPresentedListening: this.lastPresented ? this.lastPresented.listening : null,
      lastAckedPts: this.lastAcked.epoch === this.activeEpoch ? this.lastAcked.pts : null,
      audioPlayedSample: this.audio.hasPlayedAnySample ? this.audio.playedSample : null,
      audioQueuedSamples: this.audio.queuedSamples,
      audioQueuedMs: (this.audio.queuedSamples / SAMPLE_RATE_HZ) * 1000,
      audioSampleRateHz: this.audio.outputSampleRate,
      audioOutputLatencyMs: this.audio.outputLatencyMs,
      audioUnderruns: this.audio.underruns,
      audioStaleRejected: this.audio.staleChunksRejected,
      videoQueuedFrames: this.frameQueue.length,
      receivedTicks: this.receivedTicks,
      decodedFrames: this.decodedFrames,
      presentedFrames: this.presentedFrames,
      distinctFrameCount: this.distinctFrameCount,
      identicalAdjacentFrames: this.identicalAdjacentFrames,
      videoFramesDroppedLate: this.videoFramesDroppedLate,
      videoFramesDroppedDuplicate: this.videoFramesDroppedDuplicate,
      videoQueueOverflowDrops: this.videoQueueOverflowDrops,
      stalePacketsDropped: this.stalePacketsDropped,
      abortedInFlightDecodes: this.abortedInFlightDecodes,
      decodeErrors: this.decodeErrors,
      failedUnackedDecodes: this._failedUnackedPts.size,
      terminalDecodeFailure: this.terminalDecodeFailure,
      terminalDecodeFailures: this.terminalDecodeFailures,
      decodeLastMs: this.decodeStats.last,
      decodeP95Ms: this.decodeStats.percentile(95),
      avSkewLastMs: this.lastSignedSkewMs,
      avSkewAbsP95Ms: this.skewAbsStats.percentile(95),
      renderFps,
      clockDriftPpm: this.clockDriftPpm,
      lastFirstPairedMs: this.lastFirstPairedMs,
      lastLocalCutoffMs: this.lastLocalCutoffMs,
      lastServerEpochRttMs: this.lastServerEpochRttMs,
      lastHandoverGapMs: this.lastHandoverGapMs,
      videoStale: this.isVideoStale(nowMonoMs),
    };
  }
}
