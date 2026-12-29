import assert from "node:assert/strict";
import test from "node:test";

import {
  PCM_BYTES_PER_TICK,
  PlayoutController,
  SAMPLES_PER_TICK,
  TICK_FLAG_LISTENING,
  TICK_HEADER_LEN,
  decodeTickPacket,
} from "../../live_browser/static/playout_core.js";
import { PlayoutAudioEngine } from "../../live_browser/static/worklet_processor.js";

function encodeTestFrame({
  epoch = 0,
  pts = 0,
  validSamples = 0,
  listening = true,
  serverSeq = 1,
  amplitude = 0,
  jpegTag = "frame",
}) {
  const jpegBytes = Buffer.concat([
    Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
    Buffer.from(jpegTag, "utf8"),
    Buffer.from([0xff, 0xd9]),
  ]);
  const total = TICK_HEADER_LEN + PCM_BYTES_PER_TICK + jpegBytes.length;
  const buf = new ArrayBuffer(total);
  const u8 = new Uint8Array(buf);
  const view = new DataView(buf);

  u8[0] = 0x56; // V
  u8[1] = 0x33; // 3
  u8[2] = 0x54; // T
  u8[3] = 0x4b; // K
  view.setUint8(4, 1);
  view.setUint8(5, listening ? TICK_FLAG_LISTENING : 0);
  view.setUint16(6, 0, true);
  view.setUint32(8, epoch, true);
  view.setUint16(12, validSamples, true);
  view.setUint16(14, TICK_HEADER_LEN, true);
  view.setBigUint64(16, BigInt(pts), true);
  view.setBigUint64(24, BigInt(serverSeq), true);
  view.setUint32(32, PCM_BYTES_PER_TICK, true);
  view.setUint32(36, jpegBytes.length, true);

  const pcmView = new Int16Array(buf, TICK_HEADER_LEN, SAMPLES_PER_TICK);
  pcmView.fill(amplitude);
  u8.set(jpegBytes, TICK_HEADER_LEN + PCM_BYTES_PER_TICK);
  return buf;
}

function makeFakeBitmap(id, closedList) {
  return {
    id,
    closed: false,
    close() {
      if (!this.closed) {
        this.closed = true;
        closedList.push(id);
      }
    },
  };
}

test("decodeTickPacket round-trips valid V3TK binary frame and rejects bad frames", () => {
  const frame = encodeTestFrame({
    epoch: 7,
    pts: 4294967296 + 1600,
    validSamples: 900,
    listening: false,
    serverSeq: 123,
    amplitude: 4096,
    jpegTag: "hello",
  });
  const pkt = decodeTickPacket(frame);
  assert.equal(pkt.epoch, 7);
  assert.equal(pkt.pts, 4294967296 + 1600);
  assert.equal(pkt.validSamples, 900);
  assert.equal(pkt.listening, false);
  assert.equal(pkt.serverSeq, 123);
  assert.equal(pkt.pcmBuffer.byteLength, PCM_BYTES_PER_TICK);
  const pcm = new Int16Array(pkt.pcmBuffer);
  assert.equal(pcm[0], 4096);
  assert.equal(pcm[1599], 4096);
  assert.equal(pkt.jpegBytes[0], 0xff);
  assert.equal(pkt.jpegBytes[1], 0xd8);

  // Bad magic rejected
  const corrupt = new Uint8Array(frame.slice(0));
  corrupt[0] = 0x00;
  assert.throws(() => decodeTickPacket(corrupt.buffer), /magic/i);
});

test("PlayoutAudioEngine primes on 2 ticks, zeroes tail padding, and flushes synchronously on interrupt", () => {
  const engine = new PlayoutAudioEngine({ primeTicks: 2 });
  engine.handleMessage({ type: "set_epoch", epoch: 1 });

  const out = new Float32Array(128);
  // Push 1 tick only -> still priming, must output silence and playedSample=0
  const pcm0 = new Int16Array(SAMPLES_PER_TICK).fill(16384); // 0.5 float
  engine.handleMessage({
    type: "chunk",
    epoch: 1,
    pts: 0,
    validSamples: 100, // only first 100 samples are valid speech; samples 100..1599 must be zeroed!
    listening: false,
    pcmBuffer: pcm0.buffer.slice(0),
  });
  engine.processQuantum(out, 48000, 0.01);
  assert.equal(engine.playedSample, 0);
  assert.equal(out.every((v) => v === 0), true);

  // Push 2nd tick -> priming satisfied!
  const pcm1 = new Int16Array(SAMPLES_PER_TICK).fill(8192);
  engine.handleMessage({
    type: "chunk",
    epoch: 1,
    pts: 1600,
    validSamples: 1600,
    listening: false,
    pcmBuffer: pcm1.buffer.slice(0),
  });

  const events = engine.processQuantum(out, 48000, 0.02);
  assert.equal(engine.playedSample, 128);
  assert.equal(engine.lastPlayedTickPts, 0);
  assert.ok(events.some((e) => e.type === "first_speech" && e.epoch === 1 && e.pts === 0));
  // First 100 samples == 0.5, remaining 28 samples in this quantum are right-padding == 0.0!
  assert.ok(Math.abs(out[0] - 0.5) < 1e-5);
  assert.ok(Math.abs(out[99] - 0.5) < 1e-5);
  assert.equal(out[100], 0);
  assert.equal(out[127], 0);

  // Immediate interrupt flush!
  const flushEvents = engine.handleMessage({ type: "flush", seq: 5, fencedUpToEpoch: 1 }, 0.025);
  assert.equal(flushEvents.length, 1);
  assert.equal(flushEvents[0].type, "flushed");
  assert.equal(flushEvents[0].seq, 5);
  assert.equal(flushEvents[0].playedSampleAtFlush, 128);
  assert.equal(engine.queuedSamples(), 0);

  // Very next quantum MUST be pure silence!
  out.fill(1.0);
  engine.processQuantum(out, 48000, 0.03);
  assert.equal(out.every((v) => v === 0), true);

  // Stale chunk & stale set_epoch for retired epoch 1 MUST be rejected!
  engine.handleMessage({ type: "set_epoch", epoch: 1 });
  engine.handleMessage({
    type: "chunk",
    epoch: 1,
    pts: 3200,
    validSamples: 1600,
    listening: false,
    pcmBuffer: pcm1.buffer.slice(0),
  });
  assert.equal(engine.queuedSamples(), 0);
  assert.ok(engine.staleChunksRejected >= 2);
});

test("PlayoutAudioEngine holds playedSample stationary during underrun and resamples non-48k devices", () => {
  const engine = new PlayoutAudioEngine({ primeTicks: 1 });
  engine.handleMessage({ type: "set_epoch", epoch: 0 });
  const pcm = new Int16Array(SAMPLES_PER_TICK).fill(3276);
  engine.handleMessage({
    type: "chunk",
    epoch: 0,
    pts: 0,
    validSamples: 0,
    listening: true,
    pcmBuffer: pcm.buffer.slice(0),
  });

  const out = new Float32Array(128);
  // Drain 1600 samples (12.5 quanta -> 13 quanta hits underrun on last 64 samples)
  for (let q = 0; q < 13; q += 1) {
    engine.processQuantum(out, 48000, q * 0.00267);
  }
  assert.equal(engine.playedSample, 1600);
  assert.equal(engine.underruns, 1);
  assert.equal(engine.underrunSamples, 64);

  // Another empty quantum must NOT advance playedSample
  engine.processQuantum(out, 48000, 0.04);
  assert.equal(engine.playedSample, 1600);
  assert.equal(engine.underrunSamples, 192);

  // Non-48 kHz output device (e.g. 44100 Hz) advances 48 kHz source samples proportionally
  const resampEngine = new PlayoutAudioEngine({ primeTicks: 1 });
  resampEngine.handleMessage({ type: "set_epoch", epoch: 0 });
  resampEngine.handleMessage({
    type: "chunk",
    epoch: 0,
    pts: 0,
    validSamples: 0,
    listening: true,
    pcmBuffer: pcm.buffer.slice(0),
  });
  resampEngine.processQuantum(out, 44100, 0.01);
  // 128 output frames at 44.1 kHz ~= 139.3 source samples at 48 kHz
  assert.ok(resampEngine.playedSample >= 138 && resampEngine.playedSample <= 142);
});

test("PlayoutController enforces audio-master sync, actual presentation acks, and zero stale frames on interrupt/replacement", () => {
  const closedBitmaps = [];
  const ctrl = new PlayoutController({
    disposeBitmap: (b) => b && b.close(),
  });

  // Unmeasured metrics start strictly null (no fake latency!)
  const initDiag = ctrl.getDiagnostics(100);
  assert.equal(initDiag.lastFirstPairedMs, null);
  assert.equal(initDiag.lastLocalCutoffMs, null);
  assert.equal(initDiag.clockDriftPpm, null);

  ctrl.onSessionStarted({ sessionId: "s1", epoch: 0, maxUnackedTicks: 6 });

  // Receive tick 0 and tick 1 of epoch 0
  const rx0 = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts: 0, listening: true, jpegTag: "e0-0" }));
  const rx1 = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts: 1600, listening: true, jpegTag: "e0-1" }));
  assert.equal(rx0.action, "accept");
  assert.equal(rx1.action, "accept");

  const bmp0 = makeFakeBitmap("e0-0", closedBitmaps);
  const bmp1 = makeFakeBitmap("e0-1", closedBitmaps);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: rx0.decodeGeneration,
      epoch: 0,
      pts: 0,
      listening: true,
      validSamples: 0,
      bitmap: bmp0,
      decodeMs: 2.0,
    }).accepted,
    true,
  );
  assert.equal(
    ctrl.onFrameDecoded({
      generation: rx1.decodeGeneration,
      epoch: 0,
      pts: 1600,
      listening: true,
      validSamples: 0,
      bitmap: bmp1,
      decodeMs: 2.5,
    }).accepted,
    true,
  );

  // Before audio actually plays any sample, NOTHING should render or ack!
  assert.equal(ctrl.selectFrameForRender(100), null);

  // Audio plays first 1600 samples (half-open [0, 1600) -> last rendered sample index is 1599, STILL tick 0!)
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 1600,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 0,
      queuedSamples: 1600,
      underruns: 0,
      outputSampleRate: 48000,
    },
    100,
    0,
  );

  const r0 = ctrl.selectFrameForRender(100);
  assert.ok(r0 !== null);
  assert.equal(r0.frame.pts, 0);
  assert.equal(r0.ackMessage.epoch, 0);
  assert.equal(r0.ackMessage.pts, 0);
  ctrl.disposeBitmap(r0.frame.bitmap);

  // Frame 1 (pts=1600) must NOT render yet at playedSample=1600 (elapsed 0 ms)!
  assert.equal(ctrl.selectFrameForRender(100), null);

  // Advance audio into tick 1 (playedSample=1728 -> index 1727 >= 1600)
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 1728,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 1600,
      queuedSamples: 1472,
      underruns: 0,
      outputSampleRate: 48000,
    },
    136,
    0,
  );
  const r1 = ctrl.selectFrameForRender(136);
  assert.ok(r1 !== null);
  assert.equal(r1.frame.pts, 1600);
  assert.equal(r1.ackMessage.pts, 1600);
  ctrl.disposeBitmap(r1.frame.bitmap);

  // Start speak -> synchronous local fence + flush
  const oldGen = ctrl.decodeGeneration;
  const trSpeak = ctrl.beginLocalTransition({ reason: "speak", nowMonoMs: 200 });
  assert.equal(trSpeak.fencedUpToEpoch, 0);
  assert.equal(ctrl.awaitingServerEpoch, true);

  // In-flight decode from old generation MUST be aborted and disposed!
  const staleBmp = makeFakeBitmap("stale-inflight", closedBitmaps);
  const decRes = ctrl.onFrameDecoded({
    generation: oldGen,
    epoch: 0,
    pts: 3200,
    listening: true,
    validSamples: 0,
    bitmap: staleBmp,
    decodeMs: 5.0,
  });
  assert.equal(decRes.accepted, false);
  assert.equal(staleBmp.closed, true);
  assert.equal(ctrl.abortedInFlightDecodes, 1);

  // Stale epoch 0 binary packet arriving before server epoch MUST be dropped!
  const staleRx = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts: 4800, listening: true }));
  assert.equal(staleRx.action, "drop_stale");

  // Worklet flush ack records honest local cutoff latency
  const flushEvt = ctrl.onWorkletFlushed({ seq: trSpeak.clientSeq, playedSampleAtFlush: 1728 }, 203.2);
  assert.equal(flushEvt.event, "local_flush");
  assert.ok(Math.abs(flushEvt.cutoff_ms - 3.2) < 1e-6);

  // Server confirms epoch 1 for speak
  const ep1Res = ctrl.onServerEpoch({
    epoch: 1,
    reason: "speak",
    clientSeq: trSpeak.clientSeq,
    nowMonoMs: 215,
  });
  assert.equal(ep1Res.accepted, true);
  assert.equal(ep1Res.setEpochMessage.epoch, 1);

  // Receive and present first speaking tick of epoch 1 -> records first_paired_speech & handover_resumed!
  const spRx = ctrl.onBinaryPacket(
    encodeTestFrame({ epoch: 1, pts: 0, listening: false, validSamples: 1600, jpegTag: "e1-0" }),
  );
  assert.equal(spRx.action, "accept");
  const spBmp = makeFakeBitmap("e1-0", closedBitmaps);
  ctrl.onFrameDecoded({
    generation: spRx.decodeGeneration,
    epoch: 1,
    pts: 0,
    listening: false,
    validSamples: 1600,
    bitmap: spBmp,
    decodeMs: 3.1,
  });
  ctrl.onWorkletStatus(
    {
      epoch: 1,
      playedSample: 256,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 0,
      queuedSamples: 2944,
      underruns: 0,
      outputSampleRate: 48000,
    },
    260,
    0.01,
  );
  const spRender = ctrl.selectFrameForRender(260);
  assert.ok(spRender !== null);
  assert.equal(spRender.frame.epoch, 1);
  assert.equal(spRender.frame.listening, false);
  assert.ok(spRender.clientEvents.some((e) => e.event === "first_paired_speech"));
  assert.ok(spRender.clientEvents.some((e) => e.event === "handover_resumed"));
  assert.equal(ctrl.lastFirstPairedMs, 60);
  ctrl.disposeBitmap(spRender.frame.bitmap);

  // Rapid double-transition: speak #2 immediately followed by interrupt #3 before server responds to #2
  const tr2 = ctrl.beginLocalTransition({ reason: "speak", nowMonoMs: 300 });
  const tr3 = ctrl.beginLocalTransition({ reason: "interrupt", nowMonoMs: 310 });
  // Late server epoch=2 matching older clientSeq tr2 MUST stay fenced!
  const staleEp2 = ctrl.onServerEpoch({
    epoch: 2,
    reason: "speak",
    clientSeq: tr2.clientSeq,
    nowMonoMs: 320,
  });
  assert.equal(staleEp2.accepted, false);
  assert.equal(ctrl.awaitingServerEpoch, true);
  // Server epoch=3 matching tr3 unblocks cleanly!
  const ep3 = ctrl.onServerEpoch({
    epoch: 3,
    reason: "interrupt",
    clientSeq: tr3.clientSeq,
    nowMonoMs: 325,
  });
  assert.equal(ep3.accepted, true);
  assert.equal(ctrl.activeEpoch, 3);
  assert.equal(ctrl.awaitingServerEpoch, false);

  // Stale video detection turns true after > staleVideoMs without a fresh draw in active epoch
  assert.equal(ctrl.isVideoStale(1000), false); // nothing drawn yet in epoch 3
  const e3Rx = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 3, pts: 0, listening: true, jpegTag: "e3-0" }));
  ctrl.onFrameDecoded({
    generation: e3Rx.decodeGeneration,
    epoch: 3,
    pts: 0,
    listening: true,
    validSamples: 0,
    bitmap: makeFakeBitmap("e3-0", closedBitmaps),
    decodeMs: 1.5,
  });
  ctrl.onWorkletStatus(
    {
      epoch: 3,
      playedSample: 128,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 0,
      queuedSamples: 1472,
      underruns: 0,
      outputSampleRate: 48000,
    },
    400,
    0,
  );
  const e3Draw = ctrl.selectFrameForRender(400);
  ctrl.disposeBitmap(e3Draw.frame.bitmap);
  assert.equal(ctrl.isVideoStale(600), false);
  assert.equal(ctrl.isVideoStale(900), true);
});

test("PlayoutController caps outputLatency compensation so high-latency sinks cannot stall 6-tick acks", () => {
  const ctrl = new PlayoutController({ disposeBitmap: () => {} });
  ctrl.onSessionStarted({ sessionId: "s2", epoch: 0, maxUnackedTicks: 6 });

  const rx0 = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts: 0, listening: true, jpegTag: "f0" }));
  const rx1 = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts: 1600, listening: true, jpegTag: "f1" }));
  ctrl.onFrameDecoded({
    generation: rx0.decodeGeneration,
    epoch: 0,
    pts: 0,
    listening: true,
    validSamples: 0,
    bitmap: { close() {} },
    decodeMs: 1,
  });
  ctrl.onFrameDecoded({
    generation: rx1.decodeGeneration,
    epoch: 0,
    pts: 1600,
    listening: true,
    validSamples: 0,
    bitmap: { close() {} },
    decodeMs: 1,
  });

  // Huge 250 ms audio sink latency (12,000 samples > 6-tick window = 9,600 samples)
  // Compensation caps at (6 - 3) * 1600 = 4,800 samples, so at playedSample=6500 frame 1600 MUST present & ack!
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 6500,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 6400,
      queuedSamples: 1600,
      underruns: 0,
      outputSampleRate: 48000,
    },
    500,
    0.25,
  );
  const res = ctrl.selectFrameForRender(500);
  assert.ok(res !== null);
  assert.equal(res.frame.pts, 1600);
  assert.equal(res.ackMessage.pts, 1600);
  // True unclipped output latency is still reported honestly in diagnostics!
  assert.equal(ctrl.getDiagnostics(500).audioOutputLatencyMs, 250);
});

test("PlayoutController drops late video frames with bitmap disposal and computes underrun-clean drift ppm", () => {
  const closed = [];
  const ctrl = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl.onSessionStarted({ sessionId: "s3", epoch: 0, maxUnackedTicks: 6 });

  for (let i = 0; i < 3; i += 1) {
    const pts = i * SAMPLES_PER_TICK;
    const rx = ctrl.onBinaryPacket(encodeTestFrame({ epoch: 0, pts, listening: true, jpegTag: `f-${i}` }));
    ctrl.onFrameDecoded({
      generation: rx.decodeGeneration,
      epoch: 0,
      pts,
      listening: true,
      validSamples: 0,
      bitmap: makeFakeBitmap(`f-${i}`, closed),
      decodeMs: 2.0,
    });
  }

  // Audio already progressed to tick 2 (pts=3200) -> frames 0 and 1 must be dropped late & closed!
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 3328,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 3200,
      queuedSamples: 1472,
      underruns: 0,
      outputSampleRate: 48000,
    },
    1000,
    0,
  );
  const res = ctrl.selectFrameForRender(1000);
  assert.equal(res.frame.pts, 3200);
  assert.equal(ctrl.videoFramesDroppedLate, 2);
  assert.deepEqual(closed, ["f-0", "f-1"]);
  ctrl.disposeBitmap(res.frame.bitmap);
  assert.deepEqual(closed, ["f-0", "f-1", "f-2"]);

  // Advance 1.0 s of wall time with 48,048 audio samples (+1000 ppm drift), zero underruns
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 3328 + 48048,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 51200,
      queuedSamples: 1600,
      underruns: 0,
      outputSampleRate: 48000,
    },
    2000,
    0,
  );
  assert.ok(ctrl.clockDriftPpm !== null);
  assert.ok(Math.abs(ctrl.clockDriftPpm - 1000) < 1.0);

  // If an underrun occurs, anchor resets instead of corrupting clockDriftPpm with stall time
  const prevDrift = ctrl.clockDriftPpm;
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 3328 + 48048,
      hasPlayedAnySample: true,
      lastPlayedTickPts: 51200,
      queuedSamples: 0,
      underruns: 1,
      outputSampleRate: 48000,
    },
    3500,
    0,
  );
  assert.equal(ctrl.clockDriftPpm, prevDrift);
});

test("PlayoutController enforces strict monotonic presentation within an epoch and disposes late/duplicate bitmaps", () => {
  const closed = [];
  const ctrl = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl.onSessionStarted({ sessionId: "mono-repro", epoch: 0, maxUnackedTicks: 6 });

  // Exact parent reproduction: playedSample=3300, lastPlayedTickPts=1600, now=500, outputLatency=0
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 3300,
      lastPlayedTickPts: 1600,
      hasPlayedAnySample: true,
      outputSampleRate: 48000,
    },
    500,
    0,
  );

  const gen = ctrl.decodeGeneration;
  const bmp1600 = makeFakeBitmap("pts-1600", closed);
  const d1600 = ctrl.onFrameDecoded({
    generation: gen,
    epoch: 0,
    pts: 1600,
    listening: true,
    validSamples: 0,
    bitmap: bmp1600,
    decodeMs: 2.0,
  });
  assert.equal(d1600.accepted, true);

  const r1 = ctrl.selectFrameForRender(500);
  assert.ok(r1 !== null);
  assert.equal(r1.frame.pts, 1600);
  assert.equal(r1.ackMessage.epoch, 0);
  assert.equal(r1.ackMessage.pts, 1600);
  ctrl.disposeBitmap(r1.frame.bitmap);

  // Late same-generation decoded PTS 0 MUST NOT reverse presentation; bitmap disposed and drop counted
  const bmp0 = makeFakeBitmap("pts-0-late", closed);
  const d0 = ctrl.onFrameDecoded({
    generation: gen,
    epoch: 0,
    pts: 0,
    listening: true,
    validSamples: 0,
    bitmap: bmp0,
    decodeMs: 7.5,
  });
  assert.equal(d0.accepted, false);
  assert.equal(d0.reason, "late_pts");
  assert.equal(bmp0.closed, true);
  assert.equal(ctrl.selectFrameForRender(500), null);
  assert.equal(ctrl.presentedFrames, 1);
  assert.equal(ctrl.lastPresented.pts, 1600);
  assert.equal(ctrl.videoFramesDroppedLate, 1);
  assert.equal(ctrl.videoFramesDroppedDuplicate, 0);

  // Duplicate of already-presented PTS 1600 MUST be rejected, disposed, and counted as duplicate drop
  const bmp1600Dup = makeFakeBitmap("pts-1600-dup", closed);
  const d1600Dup = ctrl.onFrameDecoded({
    generation: gen,
    epoch: 0,
    pts: 1600,
    listening: true,
    validSamples: 0,
    bitmap: bmp1600Dup,
    decodeMs: 1.5,
  });
  assert.equal(d1600Dup.accepted, false);
  assert.equal(d1600Dup.reason, "duplicate_presented_pts");
  assert.equal(bmp1600Dup.closed, true);
  assert.equal(ctrl.selectFrameForRender(500), null);
  assert.equal(ctrl.videoFramesDroppedDuplicate, 1);

  // Duplicate of a queued (not-yet-painted) PTS 4800 MUST dispose duplicate and keep original once
  const bmp4800a = makeFakeBitmap("pts-4800-a", closed);
  const bmp4800b = makeFakeBitmap("pts-4800-b", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen,
      epoch: 0,
      pts: 4800,
      listening: true,
      validSamples: 0,
      bitmap: bmp4800a,
      decodeMs: 2.0,
    }).accepted,
    true,
  );
  const dupQueued = ctrl.onFrameDecoded({
    generation: gen,
    epoch: 0,
    pts: 4800,
    listening: true,
    validSamples: 0,
    bitmap: bmp4800b,
    decodeMs: 2.0,
  });
  assert.equal(dupQueued.accepted, false);
  assert.equal(dupQueued.reason, "duplicate_queued_pts");
  assert.equal(bmp4800b.closed, true);
  assert.equal(bmp4800a.closed, false);
  assert.equal(ctrl.videoFramesDroppedDuplicate, 2);

  // Advance audio so 4800 paints once and only once
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 4900,
      lastPlayedTickPts: 4800,
      hasPlayedAnySample: true,
      outputSampleRate: 48000,
    },
    600,
    0,
  );
  const r2 = ctrl.selectFrameForRender(600);
  assert.ok(r2 !== null);
  assert.equal(r2.frame.pts, 4800);
  assert.equal(r2.frame.bitmap.id, "pts-4800-a");
  ctrl.disposeBitmap(r2.frame.bitmap);
  assert.equal(ctrl.selectFrameForRender(600), null);

  const diag = ctrl.getDiagnostics(600);
  assert.equal(diag.videoFramesDroppedLate, 1);
  assert.equal(diag.videoFramesDroppedDuplicate, 2);
  assert.deepEqual(closed, ["pts-1600", "pts-0-late", "pts-1600-dup", "pts-4800-b", "pts-4800-a"]);
});

test("PlayoutController preserves valid queued reordering before paint and PTS resets across epochs", () => {
  const closed = [];
  const ctrl = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl.onSessionStarted({ sessionId: "reorder-epoch", epoch: 0, maxUnackedTicks: 6 });

  const gen0 = ctrl.decodeGeneration;
  // Audio has only played into tick 0 (targetSample = 199), so PTS 1600 cannot paint yet.
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 200,
      lastPlayedTickPts: 0,
      hasPlayedAnySample: true,
      queuedSamples: 3000,
      underruns: 0,
      outputSampleRate: 48000,
    },
    100,
    0,
  );

  // Deliver PTS 1600 before PTS 0 while neither has been painted yet -> valid queued reordering!
  const bmp1600 = makeFakeBitmap("e0-1600", closed);
  const bmp0 = makeFakeBitmap("e0-0", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen0,
      epoch: 0,
      pts: 1600,
      listening: true,
      validSamples: 0,
      bitmap: bmp1600,
      decodeMs: 1.5,
    }).accepted,
    true,
  );
  // PTS 1600 is in the future -> does not paint yet
  assert.equal(ctrl.selectFrameForRender(100), null);

  // Now PTS 0 finishes decoding -> inserts ahead of queued PTS 1600
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen0,
      epoch: 0,
      pts: 0,
      listening: true,
      validSamples: 0,
      bitmap: bmp0,
      decodeMs: 3.0,
    }).accepted,
    true,
  );

  const p0 = ctrl.selectFrameForRender(100);
  assert.ok(p0 !== null);
  assert.equal(p0.frame.pts, 0);
  ctrl.disposeBitmap(p0.frame.bitmap);

  // Advance audio into tick 1 -> queued PTS 1600 paints next with zero drops!
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 1800,
      lastPlayedTickPts: 1600,
      hasPlayedAnySample: true,
      queuedSamples: 1400,
      underruns: 0,
      outputSampleRate: 48000,
    },
    134,
    0,
  );
  const p1 = ctrl.selectFrameForRender(134);
  assert.ok(p1 !== null);
  assert.equal(p1.frame.pts, 1600);
  ctrl.disposeBitmap(p1.frame.bitmap);
  assert.equal(ctrl.videoFramesDroppedLate, 0);
  assert.equal(ctrl.videoFramesDroppedDuplicate, 0);

  // Transition to epoch 1: PTS resets to 0 and MUST be accepted and painted despite epoch 0 painting 1600
  const tr = ctrl.beginLocalTransition({ reason: "speak", nowMonoMs: 200 });
  const ep1 = ctrl.onServerEpoch({
    epoch: 1,
    reason: "speak",
    clientSeq: tr.clientSeq,
    nowMonoMs: 210,
  });
  assert.equal(ep1.accepted, true);

  const gen1 = ctrl.decodeGeneration;
  const bmpE1_0 = makeFakeBitmap("e1-0", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen1,
      epoch: 1,
      pts: 0,
      listening: false,
      validSamples: 1600,
      bitmap: bmpE1_0,
      decodeMs: 2.0,
    }).accepted,
    true,
  );
  ctrl.onWorkletStatus(
    {
      epoch: 1,
      playedSample: 256,
      lastPlayedTickPts: 0,
      hasPlayedAnySample: true,
      queuedSamples: 2944,
      underruns: 0,
      outputSampleRate: 48000,
    },
    240,
    0,
  );
  const pE1_0 = ctrl.selectFrameForRender(240);
  assert.ok(pE1_0 !== null);
  assert.equal(pE1_0.frame.epoch, 1);
  assert.equal(pE1_0.frame.pts, 0);
  assert.equal(pE1_0.ackMessage.epoch, 1);
  assert.equal(pE1_0.ackMessage.pts, 0);
  ctrl.disposeBitmap(pE1_0.frame.bitmap);
});

test("PlayoutController surfaces bounded terminal JPEG decode failure without fake acks and allows recovery", () => {
  const closed = [];
  const ctrl = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl.onSessionStarted({ sessionId: "decode-fail", epoch: 0, maxUnackedTicks: 6 });

  const gen0 = ctrl.decodeGeneration;
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 9600,
      lastPlayedTickPts: 8000,
      hasPlayedAnySample: true,
      queuedSamples: 0,
      underruns: 0,
      outputSampleRate: 48000,
    },
    500,
    0,
  );

  // First 5 unacked JPEG decode failures stay non-terminal and NEVER emit fake presentation acks
  for (let i = 0; i < 5; i += 1) {
    const res = ctrl.onDecodeError({
      generation: gen0,
      epoch: 0,
      pts: i * SAMPLES_PER_TICK,
      message: "corrupt JPEG",
    });
    assert.equal(res.accepted, true);
    assert.equal(res.stale, false);
    assert.equal(res.terminal, false);
    assert.equal(res.newlyTerminal, false);
    assert.equal(res.failedUnackedCount, i + 1);
    assert.equal(res.clientEvent, null);
    assert.equal(ctrl.selectFrameForRender(500), null);
    assert.equal(ctrl.getDiagnostics(500).lastAckedPts, null);
  }

  // 6th unacked failure hits the maxUnackedTicks=6 bound -> terminal failure surfaced once!
  const term = ctrl.onDecodeError({
    generation: gen0,
    epoch: 0,
    pts: 5 * SAMPLES_PER_TICK,
    message: "corrupt JPEG",
  });
  assert.equal(term.accepted, true);
  assert.equal(term.stale, false);
  assert.equal(term.terminal, true);
  assert.equal(term.newlyTerminal, true);
  assert.equal(term.failedUnackedCount, 6);
  assert.equal(term.threshold, 6);
  assert.equal(term.error.code, "video_decode_stalled");
  assert.equal(term.error.epoch, 0);
  assert.equal(term.error.pts, 8000);
  assert.equal(term.clientEvent.type, "client_event");
  assert.equal(term.clientEvent.event, "playout_error");
  assert.equal(term.clientEvent.epoch, 0);
  assert.equal(term.clientEvent.pts, 8000);
  assert.equal(term.clientEvent.played_sample, 9600);

  // Still ZERO fake presentation acks!
  assert.equal(ctrl.selectFrameForRender(500), null);
  assert.equal(ctrl.getDiagnostics(500).lastAckedPts, null);
  assert.ok(ctrl.getDiagnostics(500).terminalDecodeFailure !== null);
  assert.equal(ctrl.getDiagnostics(500).decodeErrors, 6);

  // Subsequent stale decode error or delayed bitmap from the failed epoch/generation MUST be fenced!
  const postErr = ctrl.onDecodeError({
    generation: gen0,
    epoch: 0,
    pts: 6 * SAMPLES_PER_TICK,
    message: "late rejection",
  });
  assert.equal(postErr.accepted, false);
  assert.equal(postErr.stale, true);
  assert.equal(postErr.terminal, false);
  assert.equal(postErr.clientEvent, null);
  assert.equal(ctrl.decodeErrors, 6);

  const lateBmp = makeFakeBitmap("late-after-terminal", closed);
  const lateDec = ctrl.onFrameDecoded({
    generation: gen0,
    epoch: 0,
    pts: 8000,
    listening: true,
    validSamples: 0,
    bitmap: lateBmp,
    decodeMs: 2.0,
  });
  assert.equal(lateDec.accepted, false);
  assert.equal(lateBmp.closed, true);

  // Recovery path 1: transition to a fresh epoch clears terminal failure and resumes normal playout
  const tr = ctrl.beginLocalTransition({ reason: "interrupt", nowMonoMs: 600 });
  const ep1 = ctrl.onServerEpoch({
    epoch: 1,
    reason: "interrupt",
    clientSeq: tr.clientSeq,
    nowMonoMs: 610,
  });
  assert.equal(ep1.accepted, true);
  assert.equal(ctrl.terminalDecodeFailure, null);

  const gen1 = ctrl.decodeGeneration;
  const okBmp = makeFakeBitmap("e1-recovered", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen1,
      epoch: 1,
      pts: 0,
      listening: true,
      validSamples: 0,
      bitmap: okBmp,
      decodeMs: 2.0,
    }).accepted,
    true,
  );
  ctrl.onWorkletStatus(
    {
      epoch: 1,
      playedSample: 160,
      lastPlayedTickPts: 0,
      hasPlayedAnySample: true,
      queuedSamples: 1440,
      underruns: 0,
      outputSampleRate: 48000,
    },
    640,
    0,
  );
  const rec = ctrl.selectFrameForRender(640);
  assert.ok(rec !== null);
  assert.equal(rec.frame.epoch, 1);
  assert.equal(rec.frame.pts, 0);
  assert.equal(rec.ackMessage.epoch, 1);
  assert.equal(rec.ackMessage.pts, 0);
  ctrl.disposeBitmap(rec.frame.bitmap);

  // Recovery path 2: full session restart (Retry) also clears state and fences previous session's generation
  ctrl.onSessionStarted({ sessionId: "decode-fail-retry", epoch: 0, maxUnackedTicks: 4 });
  assert.equal(ctrl.terminalDecodeFailure, null);
  const staleFromPrevSession = ctrl.onDecodeError({
    generation: gen1,
    epoch: 0,
    pts: 0,
    message: "prev session stale",
  });
  assert.equal(staleFromPrevSession.accepted, false);
  assert.equal(staleFromPrevSession.stale, true);
  assert.equal(ctrl.decodeErrors, 0);

  // Custom maxUnackedTicks=4 bounds failure detection at 4 failures
  const genRetry = ctrl.decodeGeneration;
  for (let i = 0; i < 3; i += 1) {
    assert.equal(
      ctrl.onDecodeError({ generation: genRetry, epoch: 0, pts: i * SAMPLES_PER_TICK }).terminal,
      false,
    );
  }
  const term4 = ctrl.onDecodeError({ generation: genRetry, epoch: 0, pts: 3 * SAMPLES_PER_TICK });
  assert.equal(term4.terminal, true);
  assert.equal(term4.threshold, 4);
});

test("PlayoutController distinguishes recoverable partial decode errors from post-ack unacked deadlock and fences stale exceptions", () => {
  const closed = [];
  const ctrl = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl.onSessionStarted({ sessionId: "decode-edge", epoch: 0, maxUnackedTicks: 6 });

  const gen0 = ctrl.decodeGeneration;

  // Case A: 5 ticks fail, 6th tick decodes -> clears superseded failures and recovers cleanly
  for (let i = 0; i < 5; i += 1) {
    const r = ctrl.onDecodeError({ generation: gen0, epoch: 0, pts: i * SAMPLES_PER_TICK });
    assert.equal(r.terminal, false);
  }
  assert.equal(ctrl.getDiagnostics(100).failedUnackedDecodes, 5);

  const bmp5 = makeFakeBitmap("e0-5", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen0,
      epoch: 0,
      pts: 5 * SAMPLES_PER_TICK,
      listening: true,
      validSamples: 0,
      bitmap: bmp5,
      decodeMs: 2.0,
    }).accepted,
    true,
  );
  assert.equal(ctrl.getDiagnostics(100).failedUnackedDecodes, 0);

  // Late failure for superseded PTS 0 (<= maxDecodedPts 8000) counts in decodeErrors but does NOT count as unacked stall
  const supErr = ctrl.onDecodeError({ generation: gen0, epoch: 0, pts: 0 });
  assert.equal(supErr.terminal, false);
  assert.equal(supErr.failedUnackedCount, 0);
  assert.equal(ctrl.decodeErrors, 6);

  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 8200,
      lastPlayedTickPts: 8000,
      hasPlayedAnySample: true,
      queuedSamples: 1400,
      underruns: 0,
      outputSampleRate: 48000,
    },
    200,
    0,
  );
  const p5 = ctrl.selectFrameForRender(200);
  assert.ok(p5 !== null);
  assert.equal(p5.frame.pts, 8000);
  assert.equal(p5.ackMessage.pts, 8000);
  ctrl.disposeBitmap(p5.frame.bitmap);

  // Case B: Tick 6 (pts=9600) decodes and queues; ticks 7..11 (5 ticks) fail BEFORE tick 6 paints;
  // then tick 6 paints & acks, and tick 12 (pts=19200) fails -> all 6 unacked ticks (7..12) failed -> MUST go terminal!
  const bmp6 = makeFakeBitmap("e0-6", closed);
  assert.equal(
    ctrl.onFrameDecoded({
      generation: gen0,
      epoch: 0,
      pts: 6 * SAMPLES_PER_TICK,
      listening: true,
      validSamples: 0,
      bitmap: bmp6,
      decodeMs: 1.5,
    }).accepted,
    true,
  );
  for (let i = 7; i <= 11; i += 1) {
    const r = ctrl.onDecodeError({ generation: gen0, epoch: 0, pts: i * SAMPLES_PER_TICK });
    assert.equal(r.terminal, false);
    assert.equal(r.failedUnackedCount, i - 6);
  }
  ctrl.onWorkletStatus(
    {
      epoch: 0,
      playedSample: 9800,
      lastPlayedTickPts: 9600,
      hasPlayedAnySample: true,
      queuedSamples: 1400,
      underruns: 0,
      outputSampleRate: 48000,
    },
    240,
    0,
  );
  const p6 = ctrl.selectFrameForRender(240);
  assert.ok(p6 !== null);
  assert.equal(p6.frame.pts, 9600);
  assert.equal(p6.ackMessage.pts, 9600);
  ctrl.disposeBitmap(p6.frame.bitmap);
  // Failures for ticks 7..11 (> 9600) MUST remain tracked!
  assert.equal(ctrl.getDiagnostics(240).failedUnackedDecodes, 5);

  // Tick 12 fails -> 6 unacked failures -> terminal!
  const term12 = ctrl.onDecodeError({ generation: gen0, epoch: 0, pts: 12 * SAMPLES_PER_TICK });
  assert.equal(term12.terminal, true);
  assert.equal(term12.newlyTerminal, true);
  assert.equal(term12.failedUnackedCount, 6);

  // Case C: Fencing stale decode exceptions across beginLocalTransition and new epoch
  const ctrl2 = new PlayoutController({ disposeBitmap: (b) => b && b.close() });
  ctrl2.onSessionStarted({ sessionId: "fence-exc", epoch: 0, maxUnackedTicks: 6 });
  const oldGen = ctrl2.decodeGeneration;
  const tr = ctrl2.beginLocalTransition({ reason: "speak", nowMonoMs: 100 });

  // Rejection arriving while awaitingServerEpoch MUST be fenced
  const whileAwaiting = ctrl2.onDecodeError({
    generation: oldGen,
    epoch: 0,
    pts: 0,
    message: "aborted in-flight",
  });
  assert.equal(whileAwaiting.accepted, false);
  assert.equal(whileAwaiting.stale, true);
  assert.equal(whileAwaiting.terminal, false);
  assert.equal(ctrl2.decodeErrors, 0);
  assert.equal(ctrl2.abortedInFlightDecodes, 1);

  // Server confirms epoch 1; late rejection from retired epoch 0 MUST STILL be fenced
  ctrl2.onServerEpoch({ epoch: 1, reason: "speak", clientSeq: tr.clientSeq, nowMonoMs: 120 });
  const retiredEpochErr = ctrl2.onDecodeError({
    generation: oldGen,
    epoch: 0,
    pts: 1600,
    message: "stale epoch 0 rejection",
  });
  assert.equal(retiredEpochErr.accepted, false);
  assert.equal(retiredEpochErr.stale, true);
  assert.equal(ctrl2.decodeErrors, 0);
  assert.equal(ctrl2.abortedInFlightDecodes, 2);

  // Even a mismatched epoch with current generation MUST be fenced
  const wrongEpochErr = ctrl2.onDecodeError({
    generation: ctrl2.decodeGeneration,
    epoch: 0,
    pts: 0,
    message: "wrong epoch",
  });
  assert.equal(wrongEpochErr.accepted, false);
  assert.equal(wrongEpochErr.stale, true);
  assert.equal(ctrl2.decodeErrors, 0);
  assert.equal(ctrl2.abortedInFlightDecodes, 3);
});
