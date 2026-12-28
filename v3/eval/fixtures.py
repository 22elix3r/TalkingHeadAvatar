"""Deterministic R0 sample-clock, EOF, drift, epoch, and interruption fixtures.

All fixtures below emit `trace_kind="synthetic"` traces grounded in the contracts
from V3_ONE_AVATAR_PLAN.md (§3.1–3.3), docs/v3/TRIALS.md, and docs/v3/scenes.json.
They prove timing/accounting/fencing invariants offline on CPU and never claim
visual, speech, or end-to-end hardware acceptance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from v3.eval.replay import (
    AdvanceToSample,
    ApplyDiscontinuity,
    AttemptReopenBinding,
    OverlapDecision,
    PlaybackAck,
    PrimeAndResume,
    PushEof,
    PushMotionReady,
    PushSourceAudio,
    RecordCallerCapture,
    ReplayAction,
    ReplayConfig,
    ReplaySummary,
    SampleClockReplayEngine,
    StartTurn,
)
from v3.eval.schema import ClockMapping, TraceEvent

CHAR_REV = "char-fixture-v1"
BASIS_REV = "basis-fixture-v1"


@dataclass(frozen=True)
class FixtureSpec:
    name: str
    description: str
    scene_refs: tuple[str, ...]
    builder: Callable[[int], tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]]
    expect_fatal: bool = False


def _build_cadence_480_1600(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Continuous 48 kHz timeline across idle -> speech -> EOF -> idle (480 / 1600 cadences)."""
    cfg = ReplayConfig(
        run_id=f"r0-cadence-480-1600-s{seed}",
        session_id="sess-cadence-01",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions: list[ReplayAction] = [
        # 200 ms initial attentive silence on continuous 48 kHz clock (20 audio, 6 video)
        AdvanceToSample(9_600),
        StartTurn(
            turn="turn-01",
            epoch=1,
            source_rate_hz=48_000,
            lead_in_silence_samples=4_800,  # 100 ms explicit lead-in silence
            binding_id="bind-cad-e1",
            audio_sid="aud-cad-e1",
            video_sid="vid-cad-e1",
        ),
        # 320 ms speech at 48 kHz starting at sample 14,400 -> [14_400, 29_760)
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=7_680,
            clause_id="c1",
            text_span="The ridge outside town",
        ),
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=7_680,
            clause_id="c2",
            text_span="stays dark after nine.",
        ),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            start_sample=14_400,
            end_sample=29_760,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        PushEof(turn="turn-01", epoch=1),
        # Advance through lead-in, speech, EOF, and 200 ms trailing silence -> 39,360 samples
        # (82 audio ticks of 480; 24 video frames of 1600 = 38,400)
        AdvanceToSample(48_000),  # Exact 1.000 s = 100 audio ticks & 30 video frames!
        PlaybackAck(turn="turn-01", epoch=1, presented_sample=29_760, sent_sample=29_760),
    ]
    return cfg, actions, ()


def _build_source_mapping(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Multi-rate exact integer-ratio mapping (44.1 kHz, 24 kHz, 16 kHz) with 0/1-sample chunks."""
    cfg = ReplayConfig(
        run_id=f"r0-source-mapping-s{seed}",
        session_id="sess-mapping-01",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    # Turn 1: 44,100 Hz -> 48,000 Hz (160:147 exact ratio).
    # Push 147 samples using irregular chunk sizes including 0-sample and 1-sample chunks,
    # then another 14,553 samples (total 14,700 source samples -> EXACTLY 16,000 samples at 48 kHz!),
    # with 4,800 samples of lead-in silence tracked separately.
    irregular_147 = [0, 1, 1, 1, 0, 5, 19, 23, 97]  # sum == 147
    actions: list[ReplayAction] = [
        StartTurn(
            turn="turn-44k1",
            epoch=1,
            source_rate_hz=44_100,
            lead_in_silence_samples=4_800,
            resampler_delay_samples=12,
            binding_id="bind-map-e1",
        ),
    ]
    for n in irregular_147:
        actions.append(
            PushSourceAudio(
                turn="turn-44k1",
                epoch=1,
                source_samples=n,
                clause_id="c44",
                text_span="Exact 44.1 kHz speech",
            )
        )
    actions.extend(
        [
            PushSourceAudio(
                turn="turn-44k1",
                epoch=1,
                source_samples=14_553,  # total 14,700 src -> 16,000 out at 48 kHz
                clause_id="c44",
                text_span="Exact 44.1 kHz speech",
            ),
            PushEof(turn="turn-44k1", epoch=1),
            PushMotionReady(
                turn="turn-44k1",
                epoch=1,
                start_sample=4_800,
                end_sample=20_800,
                character_revision=CHAR_REV,
                basis_revision=BASIS_REV,
            ),
            # 4,800 lead-in + 16,000 speech = 20,800 (43.333 audio ticks -> 21,120 with 320 pad)
            AdvanceToSample(24_000),
            PlaybackAck(turn="turn-44k1", epoch=1, presented_sample=20_800, sent_sample=20_800),
            # Turn 2: 24,000 Hz -> 48,000 Hz (2:1 exact), 4,800 src -> 9,600 out
            StartTurn(
                turn="turn-24k",
                epoch=2,
                source_rate_hz=24_000,
                lead_in_silence_samples=0,
                binding_id="bind-map-e2",
            ),
            PushSourceAudio(
                turn="turn-24k",
                epoch=2,
                source_samples=4_800,
                clause_id="c24",
                text_span="Exact 24 kHz speech",
            ),
            PushEof(turn="turn-24k", epoch=2),
            PushMotionReady(
                turn="turn-24k",
                epoch=2,
                start_sample=24_000,
                end_sample=33_600,
                character_revision=CHAR_REV,
                basis_revision=BASIS_REV,
            ),
            AdvanceToSample(36_000),
            # Turn 3: 16,000 Hz -> 48,000 Hz (3:1 exact), 3,200 src -> 9,600 out
            StartTurn(
                turn="turn-16k",
                epoch=3,
                source_rate_hz=16_000,
                lead_in_silence_samples=0,
                binding_id="bind-map-e3",
            ),
            PushSourceAudio(
                turn="turn-16k",
                epoch=3,
                source_samples=3_200,
                clause_id="c16",
                text_span="Exact 16 kHz speech",
            ),
            PushEof(turn="turn-16k", epoch=3),
            PushMotionReady(
                turn="turn-16k",
                epoch=3,
                start_sample=36_000,
                end_sample=45_600,
                character_revision=CHAR_REV,
                basis_revision=BASIS_REV,
            ),
            AdvanceToSample(48_000),
        ]
    )
    return cfg, actions, ()


def _build_eof_and_short_tails(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Short tail (<480 samples), right-padding, duplicate EOF, empty utterance, and starvation != EOF."""
    cfg = ReplayConfig(
        run_id=f"r0-eof-short-tails-s{seed}",
        session_id="sess-eof-01",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions: list[ReplayAction] = [
        # Case A: Utterance shorter than one 480-sample cadence (200 valid samples + 280 tagged right-pad)
        StartTurn(turn="turn-short", epoch=1, source_rate_hz=48_000, binding_id="bind-eof-e1"),
        PushSourceAudio(turn="turn-short", epoch=1, source_samples=200, clause_id="short", text_span="Yes."),
        PushMotionReady(
            turn="turn-short",
            epoch=1,
            start_sample=0,
            end_sample=200,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        PushEof(turn="turn-short", epoch=1),
        # Duplicate EOF must be ignored cleanly
        PushEof(turn="turn-short", epoch=1),
        AdvanceToSample(4_800),
        # Case B: Non-divisible 44.1 kHz tail (100 src samples -> ceil(100*160/147) = 109 valid samples)
        # Flushed once on EOF with 371 tagged right-padding samples to reach 480-sample boundary.
        StartTurn(turn="turn-44k1-tail", epoch=2, source_rate_hz=44_100, binding_id="bind-eof-e2"),
        PushSourceAudio(turn="turn-44k1-tail", epoch=2, source_samples=100, clause_id="tail44", text_span="Hi."),
        PushEof(turn="turn-44k1-tail", epoch=2),
        PushMotionReady(
            turn="turn-44k1-tail",
            epoch=2,
            start_sample=4_800,
            end_sample=4_909,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        AdvanceToSample(9_600),
        # Case C: Empty utterance (0 valid samples) with explicit EOF
        StartTurn(turn="turn-empty", epoch=3, source_rate_hz=48_000, binding_id="bind-eof-e3"),
        PushEof(turn="turn-empty", epoch=3),
        AdvanceToSample(14_400),
        # Case D: Queue empties WITHOUT EOF -> must emit explicit starvation, NOT EOF!
        StartTurn(turn="turn-starve", epoch=4, source_rate_hz=48_000, binding_id="bind-eof-e4"),
        PushSourceAudio(turn="turn-starve", epoch=4, source_samples=7_680, clause_id="st1", text_span="Wait"),
        PushMotionReady(
            turn="turn-starve",
            epoch=4,
            start_sample=14_400,
            end_sample=24_000,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        # Advance 22,080 + 960 = 23,040 -> 2 starved ticks beyond 22,080 before explicit EOF arrives
        AdvanceToSample(23_040),
        PushEof(turn="turn-starve", epoch=4),
        AdvanceToSample(28_800),
    ]
    return cfg, actions, ()


def _build_stale_epoch_rejection(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Cancel mid-utterance and inject late TTS, pose, ack, and retired-binding reopen callbacks."""
    cfg = ReplayConfig(
        run_id=f"r0-stale-epoch-s{seed}",
        session_id="sess-epoch-01",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions: list[ReplayAction] = [
        StartTurn(turn="turn-01", epoch=1, source_rate_hz=48_000, binding_id="bind-ep-e1"),
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=19_200,
            clause_id="e1-c1",
            text_span="Initial answer clause.",
        ),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            start_sample=0,
            end_sample=19_200,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        AdvanceToSample(9_600),
        PlaybackAck(turn="turn-01", epoch=1, presented_sample=8_640, sent_sample=9_600),
        OverlapDecision(
            turn="turn-01",
            epoch=1,
            caller_text="Stop.",
            decision="yield",
            presented_sample=8_640,
            sent_sample=9_600,
            prepared_sample=19_200,
            scene_ref="S10",
        ),
        # Inject stale epoch-1 callbacks after epoch advanced to 2: ALL MUST BE REJECTED.
        PushSourceAudio(turn="turn-01", epoch=1, source_samples=4_800, clause_id="e1-late", text_span="Ghost words"),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            end_sample=24_000,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        PushEof(turn="turn-01", epoch=1),
        PlaybackAck(turn="turn-01", epoch=1, presented_sample=19_200, sent_sample=19_200),
        AttemptReopenBinding(binding_id="bind-ep-e1", epoch=1, turn="turn-01"),
        # Also test reopening retired binding even with current epoch 2!
        AttemptReopenBinding(binding_id="bind-ep-e1", epoch=2, turn="turn-02"),
        # Clean resume on fresh binding
        PrimeAndResume(
            turn="turn-02",
            epoch=2,
            binding_id="bind-ep-e2",
            audio_sid="aud-ep-e2",
            video_sid="vid-ep-e2",
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        AdvanceToSample(14_400),
    ]
    return cfg, actions, ()


def _build_discontinuity_and_drift(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Caller capture ±100 ppm clock drift mapping + reconnect discontinuity without cross-boundary interpolation."""
    cfg = ReplayConfig(
        run_id=f"r0-discontinuity-drift-s{seed}",
        session_id="sess-disc-01",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    mapping = ClockMapping(
        source_clock_id="caller-capture-16k",
        target_clock_id=cfg.clock_id,
        offset_ns=5_000_000,  # +5 ms offset
        drift_ppm=100.0,  # +100 ppm drift
        uncertainty_ns=1_500_000,  # 1.5 ms uncertainty
        anchor_source_ns=1_000_000_000,
    )
    actions: list[ReplayAction] = [
        RecordCallerCapture(
            turn="turn-01",
            capture_sample=0,
            capture_monotonic_ns=1_000_000_000,
            note="caller capture start",
        ),
        AdvanceToSample(9_600),
        RecordCallerCapture(
            turn="turn-01",
            capture_sample=3_200,  # 200 ms at 16 kHz
            capture_monotonic_ns=1_200_000_000,
            note="200 ms elapsed under +100 ppm drift",
        ),
        StartTurn(turn="turn-01", epoch=1, source_rate_hz=48_000, binding_id="bind-disc-e1"),
        PushSourceAudio(turn="turn-01", epoch=1, source_samples=9_600, clause_id="d1", text_span="Before drop"),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            start_sample=9_600,
            end_sample=19_200,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        AdvanceToSample(14_400),
        # Network disconnect / 120 ms gap -> explicit discontinuity + fresh binding on epoch 2
        ApplyDiscontinuity(
            gap_samples=5_760,
            reason="sfu_reconnect",
            new_binding_id="bind-disc-e2",
            audio_sid="aud-disc-e2",
            video_sid="vid-disc-e2",
            clock_step_ns=120_000_000,
            reprime_neutral=True,
        ),
        # Late callback from pre-reconnect epoch 1 rejected
        PushSourceAudio(turn="turn-01", epoch=1, source_samples=480, clause_id="d1-stale", text_span="Stale"),
        # Re-primed silence + new speech on continuous post-discontinuity timeline
        AdvanceToSample(28_800),
    ]
    return cfg, actions, (mapping,)


def _worked_interruption_prefix_actions() -> list[ReplayAction]:
    """Exact state from V3_ONE_AVATAR_PLAN.md §3.2:
    - 96,000 samples presented ("We could go on ...")
    - 97,920 samples sent (1,920 samples = 40 ms inside receiver)
    - 111,360 samples prepared (13,440 samples = 280 ms upstream)
    """
    return [
        StartTurn(
            turn="turn-01",
            epoch=1,
            source_rate_hz=48_000,
            lead_in_silence_samples=0,
            binding_id="bind-worked-e1",
            audio_sid="aud-worked-e1",
            video_sid="vid-worked-e1",
        ),
        # Clause 1: [0, 96_000) -> 2,000 ms
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=96_000,
            clause_id="clause-01",
            text_span="We could go on ...",
        ),
        # Clause 2: [96_000, 111_360) -> 15,360 samples (320 ms)
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=15_360,
            clause_id="clause-02",
            text_span="Tuesday afternoon",
        ),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            start_sample=0,
            end_sample=111_360,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        # Advance publisher to 97,920 sent samples (204 * 480 audio ticks; 61 * 1600 video frames)
        AdvanceToSample(97_920),
        # Client confirms presentation through 96,000 samples ("We could go on ..."), while 97,920 are sent.
        PlaybackAck(
            turn="turn-01",
            epoch=1,
            presented_sample=96_000,
            sent_sample=97_920,
        ),
    ]


def _build_worked_interruption_yield(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Worked interruption trace from Plan §3.2: caller says 'Wait, Thursday.' -> hard cancel & clean resume."""
    cfg = ReplayConfig(
        run_id=f"r0-worked-interruption-yield-s{seed}",
        session_id="sess-worked-yield",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions = _worked_interruption_prefix_actions() + [
        OverlapDecision(
            turn="turn-01",
            epoch=1,
            caller_text="Wait, Thursday.",
            caller_partial="Wait, Thur...",
            decision="yield",
            presented_sample=96_000,
            sent_sample=97_920,
            prepared_sample=111_360,
            scene_ref="S09",
        ),
        # Late epoch-1 callbacks & retired-binding reopen attempts must all be rejected.
        PushSourceAudio(
            turn="turn-01",
            epoch=1,
            source_samples=7_680,
            clause_id="clause-02-late",
            text_span="if that works for you.",
        ),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            end_sample=119_040,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        AttemptReopenBinding(binding_id="bind-worked-e1", epoch=1, turn="turn-01"),
        # Authorize replacement pair on epoch 2 (fresh neutral keyframe + audio priming)
        PrimeAndResume(
            turn="turn-02",
            epoch=2,
            binding_id="bind-worked-e2",
            audio_sid="aud-worked-e2",
            video_sid="vid-worked-e2",
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        # Short reply using Thursday on the continuous 48 kHz timeline starting at 97,920
        StartTurn(
            turn="turn-02",
            epoch=2,
            source_rate_hz=48_000,
            lead_in_silence_samples=480,  # 10 ms clean handoff silence
            binding_id="bind-worked-e2",
            audio_sid="aud-worked-e2",
            video_sid="vid-worked-e2",
        ),
        PushSourceAudio(
            turn="turn-02",
            epoch=2,
            source_samples=9_600,  # 200 ms -> [98_400, 108_000)
            clause_id="clause-03",
            text_span="Thursday works better.",
        ),
        PushMotionReady(
            turn="turn-02",
            epoch=2,
            start_sample=98_400,
            end_sample=108_000,
            character_revision=CHAR_REV,
            basis_revision=BASIS_REV,
        ),
        PushEof(turn="turn-02", epoch=2),
        AdvanceToSample(115_200),
        PlaybackAck(turn="turn-02", epoch=2, presented_sample=108_000, sent_sample=108_000),
    ]
    return cfg, actions, ()


def _build_worked_interruption_keep_control(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Matched-seed benign overlap control from Plan §3.2: caller says 'Right.' -> answer continues."""
    cfg = ReplayConfig(
        run_id=f"r0-worked-interruption-keep-s{seed}",
        session_id="sess-worked-keep",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions = _worked_interruption_prefix_actions() + [
        OverlapDecision(
            turn="turn-01",
            epoch=1,
            caller_text="Right.",
            decision="keep",
            presented_sample=96_000,
            sent_sample=97_920,
            prepared_sample=111_360,
            scene_ref="S05",
        ),
        # Finish Clause 2 ("Tuesday afternoon") cleanly without interruption or epoch advance.
        PushEof(turn="turn-01", epoch=1),
        AdvanceToSample(115_200),
        PlaybackAck(turn="turn-01", epoch=1, presented_sample=111_360, sent_sample=111_360),
    ]
    return cfg, actions, ()


def _build_revision_mismatch_fatal(
    seed: int,
) -> tuple[ReplayConfig, list[ReplayAction], tuple[ClockMapping, ...]]:
    """Negative fixture proving mismatched basis_revision on pose events is fatal."""
    cfg = ReplayConfig(
        run_id=f"r0-revision-mismatch-fatal-s{seed}",
        session_id="sess-rev-fatal",
        expected_character_revision=CHAR_REV,
        expected_basis_revision=BASIS_REV,
        seed=seed,
    )
    actions: list[ReplayAction] = [
        StartTurn(turn="turn-01", epoch=1, source_rate_hz=48_000, binding_id="bind-rev-e1"),
        PushSourceAudio(turn="turn-01", epoch=1, source_samples=7_680, clause_id="r1", text_span="Check"),
        PushMotionReady(
            turn="turn-01",
            epoch=1,
            start_sample=0,
            end_sample=7_680,
            character_revision=CHAR_REV,
            basis_revision="basis-WRONG-v999",
        ),
    ]
    return cfg, actions, ()


FIXTURE_REGISTRY: dict[str, FixtureSpec] = {
    "cadence_480_1600": FixtureSpec(
        name="cadence_480_1600",
        description="Continuous 48 kHz presentation timeline with exact 480-sample audio and 1600-sample video cadences.",
        scene_refs=("S01", "S02"),
        builder=_build_cadence_480_1600,
    ),
    "source_mapping": FixtureSpec(
        name="source_mapping",
        description="Stateful exact integer-ratio resampling (44.1/24/16 kHz -> 48 kHz) with 0/1-sample chunks and lead-in silence.",
        scene_refs=("S14",),
        builder=_build_source_mapping,
    ),
    "eof_and_short_tails": FixtureSpec(
        name="eof_and_short_tails",
        description="Short tail (<480 samples) with right-padding, duplicate EOF rejection, empty utterance, and starvation != EOF.",
        scene_refs=("S16",),
        builder=_build_eof_and_short_tails,
    ),
    "stale_epoch_rejection": FixtureSpec(
        name="stale_epoch_rejection",
        description="Hard cancel epoch increment rejecting late TTS, pose, EOF, playback ack, and retired-binding reopen attempts.",
        scene_refs=("S10", "S19"),
        builder=_build_stale_epoch_rejection,
    ),
    "discontinuity_and_drift": FixtureSpec(
        name="discontinuity_and_drift",
        description="Caller capture +100 ppm clock mapping with uncertainty and reconnect discontinuity preventing cross-boundary interpolation.",
        scene_refs=("S20",),
        builder=_build_discontinuity_and_drift,
    ),
    "worked_interruption_yield": FixtureSpec(
        name="worked_interruption_yield",
        description="Worked Plan §3.2 interruption (96,000 presented / 97,920 sent / 111,360 prepared; 13,440 purged, 1,920 suppressed; Thursday resume).",
        scene_refs=("S09", "S12", "S13"),
        builder=_build_worked_interruption_yield,
    ),
    "worked_interruption_keep_control": FixtureSpec(
        name="worked_interruption_keep_control",
        description="Matched-seed Plan §3.2 control: soft acknowledgment keeps floor and delivers 'Tuesday afternoon' into history.",
        scene_refs=("S05", "S07"),
        builder=_build_worked_interruption_keep_control,
    ),
    "revision_mismatch_fatal": FixtureSpec(
        name="revision_mismatch_fatal",
        description="Negative fixture: mismatched basis_revision on pose event halts replay fatally.",
        scene_refs=(),
        builder=_build_revision_mismatch_fatal,
        expect_fatal=True,
    ),
}


def run_named_fixture(
    name: str,
    *,
    seed: int = 42,
) -> tuple[list[TraceEvent], ReplaySummary, tuple[ClockMapping, ...]]:
    """Build and execute a named deterministic R0 fixture."""
    if name not in FIXTURE_REGISTRY:
        raise KeyError(f"Unknown R0 fixture: {name!r}")
    spec = FIXTURE_REGISTRY[name]
    cfg, actions, mappings = spec.builder(seed)
    engine = SampleClockReplayEngine(cfg, clock_mappings=mappings)
    summary = engine.run(actions)
    return engine.events, summary, mappings


def evaluate_worked_interruption_pair(
    yield_summary: ReplaySummary,
    keep_summary: ReplaySummary,
) -> dict[str, Any]:
    """Verify matched-pair behavior required by V3_ONE_AVATAR_PLAN.md §3.2."""
    checks: dict[str, bool] = {}

    checks["same_seed"] = yield_summary.seed == keep_summary.seed
    checks["yield_advanced_epoch"] = yield_summary.final_epoch == 2
    checks["keep_preserved_epoch"] = keep_summary.final_epoch == 1

    # Verify exact Plan §3.2 exposure numbers on yield branch
    exposure_ok = False
    if len(yield_summary.interruption_exposures) == 1:
        exp = yield_summary.interruption_exposures[0]
        exposure_ok = (
            exp["presented_sample"] == 96_000
            and exp["sent_sample"] == 97_920
            and exp["prepared_sample"] == 111_360
            and exp["unsent_purged_samples"] == 13_440
            and exp["receiver_suppressed_samples"] == 1_920
            and exp["retired_binding_id"] == "bind-worked-e1"
            and exp["retained_clauses"] == ["clause-01"]
            and exp["withheld_clauses"] == ["clause-02"]
        )
    checks["yield_exact_exposure_numbers"] = exposure_ok

    # Verify delivered history separation
    yield_texts = [h["text"] for h in yield_summary.delivered_history]
    keep_texts = [h["text"] for h in keep_summary.delivered_history]
    checks["yield_excludes_tuesday"] = all("Tuesday" not in t for t in yield_texts)
    checks["yield_includes_thursday"] = any("Thursday" in t for t in yield_texts)
    checks["keep_delivers_tuesday"] = any("Tuesday" in t for t in keep_texts)
    checks["keep_zero_cancellations"] = len(keep_summary.interruption_exposures) == 0
    checks["yield_rejected_stale_and_retired"] = (
        yield_summary.rejected_stale_events >= 2
        and yield_summary.rejected_retired_binding_events >= 1
    )

    return {
        "matched_pair_passed": all(checks.values()),
        "checks": checks,
    }
