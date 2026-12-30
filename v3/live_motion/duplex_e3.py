"""Reproducible DUPLEX E3 mid-smile & mid-blink interruption verification harness (Pure CPU).

Runs on real 48 kHz int16 PCM (`v3/artifacts/live_bench/paired02/live/audio.pcm`) with a broad
smile (`cheek=0.65`, `spread_affect=0.50`) interrupted mid-vowel AND mid-blink (`blink_phase=0.35`),
comparing the split-coupled SPIS-Duplex v2 motion driver against the legacy merged-`spread`
(`tau=44 ms`) snap baseline.

Hard Go (`DUPLEX E3`):
  - 0 leaked phonemes past `pts_ack` (exact rewind independence + zero ghost rebound)
  - blink completes `0.35 -> 1.0` (peak >= 0.90, clean reopen)
  - `max |Δjaw| <= 0.12/frame` across interruption coast
  - `spread_eff` decays smoothly over `280–450 ms` (vs legacy `~44 ms` snap)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from v3.portrait.contracts import PoseBounds, VIDEO_FPS
from .articulation import step_critically_damped
from .contracts import (
    AffectState,
    MotionConfig,
    SUBFRAME_DT_S,
    SUBFRAMES_PER_TICK,
    TICK_BYTES,
    TICK_DT_S,
    TICK_SAMPLES,
)
from .driver import Motion

DEFAULT_PAIRED02_PCM = Path("v3/artifacts/live_bench/paired02/live/audio.pcm")
DEFAULT_ARTIFACT_OUT = Path("v3/artifacts/stage1b/duplex_e3.json")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_pcm_ticks(pcm_path: Path) -> list[bytes]:
    raw = pcm_path.read_bytes()
    n_ticks = len(raw) // TICK_BYTES
    if n_ticks < 20:
        raise ValueError(f"PCM file too short ({n_ticks} ticks): {pcm_path}")
    return [raw[i * TICK_BYTES : (i + 1) * TICK_BYTES] for i in range(n_ticks)]


def _simulate_legacy_merged_spread_snap(
    *,
    initial_spread: float,
    rest_spread: float = 0.02,
    tau_s: float = 0.044,
    num_frames: int = 24,
) -> dict[str, Any]:
    """Simulate the pre-fix `articulation.py:147-156` merged-spread interrupt snap (`tau = 44 ms`)."""
    pos = float(initial_spread)
    vel = 0.0
    traj: list[float] = [pos]
    for _ in range(num_frames):
        for _ in range(SUBFRAMES_PER_TICK):
            pos, vel = step_critically_damped(pos, vel, rest_spread, tau_s, SUBFRAME_DT_S)
        traj.append(float(pos))

    excess0 = max(1e-6, initial_spread - rest_spread)
    decay_90_ms: float | None = None
    for idx, val in enumerate(traj[1:], start=1):
        if (val - rest_spread) <= 0.10 * excess0:
            prev_v = traj[idx - 1]
            target_v = rest_spread + 0.10 * excess0
            frac = (prev_v - target_v) / max(1e-9, prev_v - val)
            decay_90_ms = ((idx - 1) + max(0.0, min(1.0, frac))) * (TICK_DT_S * 1000.0)
            break

    return {
        "tau_s": tau_s,
        "initial_spread": initial_spread,
        "spread_at_100ms": traj[3],
        "decay_90_ms": decay_90_ms,
        "trajectory": [round(x, 5) for x in traj],
    }


def _find_mid_vowel_cut_tick(ticks: list[bytes], *, seed: int = 20261229) -> int:
    """Locate a strong mid-vowel tick on real speech PCM with wide open jaw."""
    probe = Motion(seed=seed)
    best_idx = 0
    best_jaw = -1.0
    for idx, pcm in enumerate(ticks):
        # paired02/live/audio.pcm starts with ~38 quiet ticks before Turn 1 speech
        st = probe.step(pts=idx * TICK_SAMPLES, pcm=pcm, listening=(idx < 35))
        if idx >= 50 and st.controls["jaw"] > best_jaw:
            best_jaw = st.controls["jaw"]
            best_idx = idx
    if best_jaw < 0.25:
        raise RuntimeError(f"Could not find an open mid-vowel tick in audio (max jaw={best_jaw:.3f})")
    return best_idx


def _interpolated_decay_time_ms(
    values: list[float],
    *,
    start_val: float,
    rest_val: float,
    remaining_fraction: float = 0.10,
) -> float | None:
    """Compute exact interpolated time (ms) until excess `(val - rest_val)` drops to `remaining_fraction`."""
    excess0 = start_val - rest_val
    if excess0 <= 1e-6:
        return 0.0
    threshold = rest_val + remaining_fraction * excess0
    prev = start_val
    for idx, val in enumerate(values, start=1):
        if val <= threshold:
            denom = max(1e-9, prev - val)
            frac = max(0.0, min(1.0, (prev - threshold) / denom))
            return ((idx - 1) + frac) * (TICK_DT_S * 1000.0)
        prev = val
    return None


def run_duplex_e3(
    *,
    pcm_path: Path = DEFAULT_PAIRED02_PCM,
    out_path: Path | None = DEFAULT_ARTIFACT_OUT,
    cheek_target: float = 0.65,
    spread_affect_target: float = 0.50,
    blink_cut_phase: float = 0.35,
    post_frames: int = 24,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Execute reproducible DUPLEX E3 mid-smile + mid-blink interruption verification."""
    ticks = _load_pcm_ticks(pcm_path)
    audio_sha256 = _sha256_bytes(pcm_path.read_bytes())
    cut_idx = _find_mid_vowel_cut_tick(ticks, seed=seed)

    # Ensure at least 4 future ticks exist after cut_idx so we can explicitly prove
    # zero phoneme leakage from speculative Zone-2 audio past pts_ack.
    if cut_idx + 4 >= len(ticks):
        cut_idx = len(ticks) - 5

    smile_affect = AffectState(cheek=cheek_target, spread_affect=spread_affect_target)
    motion = Motion(config=MotionConfig(seed=seed, pose_bounds=PoseBounds()))

    pre_states = []
    for idx in range(cut_idx + 1):
        listening = idx < 35
        # Engage broad smile ~18 ticks before interruption so Channel B reaches steady smile.
        active_affect = smile_affect if idx >= max(35, cut_idx - 18) else None
        if idx == cut_idx:
            # Place an active blink so that at the end of cut_idx it sits right at blink_phase=0.35 (closing).
            # One 33.33 ms tick advances closing phase by 0.45 * (dt / blink_close_s) ≈ 0.208.
            pre_phase = max(0.05, blink_cut_phase - 0.45 * (TICK_DT_S / motion.config.blink_close_s))
            motion.force_blink_phase(pre_phase)
        st = motion.step(
            pts=idx * TICK_SAMPLES,
            pcm=ticks[idx],
            listening=listening,
            affect=active_affect,
        )
        pre_states.append(st)

    cutoff_state = pre_states[-1]
    cutoff_ocular = motion.last_ocular_state
    assert cutoff_ocular is not None
    pts_ack = cut_idx * TICK_SAMPLES

    # Capture exact rewind snapshot at pts_ack, then run 4 speculative future speech ticks
    # (simulating Zone-2 lookahead frames) to prove rewind + interrupt leaks 0 future phonemes.
    snap_ack = motion.snapshot()
    for ahead in range(1, 5):
        motion.step(
            pts=(cut_idx + ahead) * TICK_SAMPLES,
            pcm=ticks[cut_idx + ahead],
            listening=False,
        )

    # Branch A: rewind to pts_ack after speculative lookahead, then interrupt().
    motion.restore(snap_ack)
    motion.interrupt()
    silence = bytes(TICK_BYTES)
    post_after_rewind = []
    post_ocular = []
    for j in range(post_frames):
        st = motion.step(pts=j * TICK_SAMPLES, pcm=silence, listening=True)
        post_after_rewind.append(st)
        oc = motion.last_ocular_state
        assert oc is not None
        post_ocular.append(oc)

    # Branch B: clean oracle run that NEVER observed ticks > cut_idx (proves exact 0.0 counterfactual leak).
    oracle = Motion(config=MotionConfig(seed=seed, pose_bounds=PoseBounds()))
    for idx in range(cut_idx + 1):
        listening = idx < 35
        active_affect = smile_affect if idx >= max(35, cut_idx - 18) else None
        if idx == cut_idx:
            pre_phase = max(0.05, blink_cut_phase - 0.45 * (TICK_DT_S / oracle.config.blink_close_s))
            oracle.force_blink_phase(pre_phase)
        oracle.step(
            pts=idx * TICK_SAMPLES,
            pcm=ticks[idx],
            listening=listening,
            affect=active_affect,
        )
    oracle.interrupt()
    post_oracle = [
        oracle.step(pts=j * TICK_SAMPLES, pcm=silence, listening=True)
        for j in range(post_frames)
    ]

    # Metric 1: Zero leaked phonemes past pts_ack
    rewind_exact_match = post_after_rewind == post_oracle
    jaw_seq = [cutoff_state.controls["jaw"]] + [s.controls["jaw"] for s in post_after_rewind]
    jaw_rebounds = sum(1 for a, b in zip(jaw_seq[:-1], jaw_seq[1:], strict=True) if b > a + 1e-4)
    leaked_phonemes = (0 if rewind_exact_match else 1) + jaw_rebounds

    # Metric 2: Jaw smooth coast (max |Δjaw| <= 0.12/frame)
    jaw_deltas = [abs(b - a) for a, b in zip(jaw_seq[:-1], jaw_seq[1:], strict=True)]
    max_abs_delta_jaw = float(max(jaw_deltas))

    # Metric 3: Blink completes 0.35 -> 1.0
    blink_l_seq = [cutoff_state.controls["blink_l"]] + [s.controls["blink_l"] for s in post_after_rewind]
    blink_phase_seq = [cutoff_ocular["blink_phase"]] + [o["blink_phase"] for o in post_ocular]
    blink_peak = float(max(blink_l_seq[:10]))
    blink_completed = (
        blink_peak >= 0.90
        and any(o["lid_phase"] == "open" and o["blink_phase"] >= 0.99 for o in post_ocular[3:14])
        and post_after_rewind[12].controls["blink_l"] < 0.08
    )

    # Metric 4: Split-coupled spread_eff & cheek smooth smile decay (280–450 ms vs legacy 44 ms snap)
    spread_eff_cut = float(cutoff_state.controls["spread"])
    spread_eff_post = [float(s.controls["spread"]) for s in post_after_rewind]
    spread_aff_post = [float(s.spread_affect or 0.0) for s in post_after_rewind]
    spread_ph_post = [float(s.spread_phonetic or 0.0) for s in post_after_rewind]
    cheek_post = [float(s.controls["cheek"]) for s in post_after_rewind]

    rest_spread_eff = float(motion.config.rest_spread_level * (1.0 - 0.45 * motion.config.rest_seal_level))
    spread_decay_90_ms = _interpolated_decay_time_ms(
        spread_eff_post,
        start_val=spread_eff_cut,
        rest_val=rest_spread_eff,
        remaining_fraction=0.10,
    )
    spread_decay_80_ms = _interpolated_decay_time_ms(
        spread_eff_post,
        start_val=spread_eff_cut,
        rest_val=rest_spread_eff,
        remaining_fraction=0.20,
    )
    spread_at_100ms = spread_eff_post[2]  # 3rd post frame = 100 ms after cutoff
    legacy_baseline = _simulate_legacy_merged_spread_snap(
        initial_spread=spread_eff_cut,
        rest_spread=motion.config.rest_spread_level,
        tau_s=0.044,
        num_frames=post_frames,
    )

    # Metric 5: Roll limit verification
    default_pb = PoseBounds()
    roll_unlocked = (default_pb.roll_min <= -14.0) and (default_pb.roll_max >= 14.0)

    hard_go = bool(
        leaked_phonemes == 0
        and blink_completed
        and max_abs_delta_jaw <= 0.12
        and spread_decay_90_ms is not None
        and 280.0 <= spread_decay_90_ms <= 450.0
        and roll_unlocked
    )

    report: dict[str, Any] = {
        "experiment": "DUPLEX_E3_MID_SMILE_INTERRUPTION",
        "trace_kind": "measured_pcm_causal_control",
        "evidence_class": "pure_cpu_control_verification",
        "pcm_path": str(pcm_path),
        "pcm_sha256": audio_sha256,
        "seed": seed,
        "video_fps": VIDEO_FPS,
        "cut_tick_idx": cut_idx,
        "pts_ack": pts_ack,
        "cutoff_state": {
            "jaw": round(float(cutoff_state.controls["jaw"]), 5),
            "seal": round(float(cutoff_state.controls["seal"]), 5),
            "spread_eff": round(spread_eff_cut, 5),
            "spread_phonetic": round(float(cutoff_state.spread_phonetic or 0.0), 5),
            "spread_affect": round(float(cutoff_state.spread_affect or 0.0), 5),
            "cheek": round(float(cutoff_state.controls["cheek"]), 5),
            "blink_l": round(float(cutoff_state.controls["blink_l"]), 5),
            "blink_phase_requested": blink_cut_phase,
            "blink_phase_at_cut": round(float(cutoff_ocular["blink_phase"]), 5),
            "lid_phase_at_cut": cutoff_ocular["lid_phase"],
        },
        "metrics": {
            "leaked_phonemes_past_pts_ack": leaked_phonemes,
            "rewind_exact_match": rewind_exact_match,
            "jaw_rebounds": jaw_rebounds,
            "max_abs_delta_jaw_per_frame": round(max_abs_delta_jaw, 5),
            "blink_peak": round(blink_peak, 5),
            "blink_completed_035_to_10": blink_completed,
            "spread_eff_at_100ms": round(spread_at_100ms, 5),
            "spread_eff_decay_80_ms": None if spread_decay_80_ms is None else round(spread_decay_80_ms, 2),
            "spread_eff_decay_90_ms": None if spread_decay_90_ms is None else round(spread_decay_90_ms, 2),
            "cheek_at_100ms": round(cheek_post[2], 5),
            "roll_bounds_default_deg": [default_pb.roll_min, default_pb.roll_max],
        },
        "legacy_merged_spread_baseline": legacy_baseline,
        "trajectories": {
            "jaw": [round(x, 5) for x in jaw_seq],
            "spread_eff": [round(spread_eff_cut, 5)] + [round(x, 5) for x in spread_eff_post],
            "spread_phonetic": [round(float(cutoff_state.spread_phonetic or 0.0), 5)]
            + [round(x, 5) for x in spread_ph_post],
            "spread_affect": [round(float(cutoff_state.spread_affect or 0.0), 5)]
            + [round(x, 5) for x in spread_aff_post],
            "cheek": [round(float(cutoff_state.controls["cheek"]), 5)] + [round(x, 5) for x in cheek_post],
            "blink_l": [round(x, 5) for x in blink_l_seq],
            "blink_phase": [round(float(x), 5) for x in blink_phase_seq],
        },
        "hard_go_criteria": {
            "zero_leaked_phonemes": leaked_phonemes == 0,
            "blink_completes_035_to_10": blink_completed,
            "max_abs_delta_jaw_le_012": max_abs_delta_jaw <= 0.12,
            "spread_eff_decay_280_to_450ms": (
                spread_decay_90_ms is not None and 280.0 <= spread_decay_90_ms <= 450.0
            ),
            "roll_limit_relaxed_to_14deg": roll_unlocked,
        },
        "verdict": "GO" if hard_go else "NO_GO",
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DUPLEX E3 mid-smile interruption verification.")
    parser.add_argument("--pcm", type=Path, default=DEFAULT_PAIRED02_PCM)
    parser.add_argument("--out", type=Path, default=DEFAULT_ARTIFACT_OUT)
    args = parser.parse_args()
    report = run_duplex_e3(pcm_path=args.pcm, out_path=args.out)
    print(json.dumps(report["metrics"], indent=2))
    print("Legacy baseline:", {k: v for k, v in report["legacy_merged_spread_baseline"].items() if k != "trajectory"})
    print("Hard Go:", report["hard_go_criteria"])
    print("Verdict:", report["verdict"])


if __name__ == "__main__":
    main()
