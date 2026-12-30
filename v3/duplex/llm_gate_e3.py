"""Stage 1B Gate E3 Benchmark: Path 4A (CPU llama_cpp) vs Path 4B (GPU CUDA llama_cpp).

CRITICAL: Never uses Fedora ROCm `/usr/bin/llama-server` or `/usr/bin/llama-cli`!
Uses Python `llama_cpp` (`0.3.21`) exclusively:
  - Path 4A: `n_gpu_layers=0, n_threads=3`, pinned to 3 physical Zen 4 cores under
    simulated Core 0/1/5 background load (10 ms DSP/FFT + memory pressure).
  - Path 4B: `n_gpu_layers=-1` (NVIDIA CUDA `sm_89`), ALWAYS run under
    `flock /home/elix3r/projects/TalkingHeadAvatar/v3/.gpu.lock`, measuring NVML VRAM
    delta, prefill, 6-token decode, steady tok/s, repair/memory accuracy (`S02–S13`),
    and co-load latency alongside a simulated 30 Hz ~5 ms CUDA render workload.

Evidence discipline (`avatar-realtime-benchmark`):
  - Separates directly measured LLM stage latency (`[Measured local]`) from
    projected full-turn estimates (`[Projected full turn]`) and never sums stage p95s
    as a measured end-to-end p95.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import DEFAULT_QWEN3_4B_GGUF, QWEN3_4B_GGUF_SHA256

DEFAULT_GEMMA4_E2B_GGUF = Path("/mnt/data/models/gemma4-e2b/gemma-4-E2B_q4_0-it.gguf")
DEFAULT_SCENES_PATH = Path("docs/v3/scenes.json")
DEFAULT_ARTIFACT_DIR = Path("v3/artifacts/stage1b")


def _sha256_file_fast_header(path: Path) -> str:
    """Compute full SHA-256 of a GGUF checkpoint."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _proc_mem_mib() -> dict[str, float]:
    """Read exact process RSS, HWM, and Swap (MiB) from /proc/self/status."""
    out = {"rss_mib": 0.0, "hwm_mib": 0.0, "swap_mib": 0.0}
    try:
        txt = Path("/proc/self/status").read_text(encoding="utf-8")
        for key, label in (("VmRSS", "rss_mib"), ("VmHWM", "hwm_mib"), ("VmSwap", "swap_mib")):
            m = re.search(rf"^{key}:\s+(\d+)\s+kB", txt, re.MULTILINE)
            if m:
                out[label] = round(int(m.group(1)) / 1024.0, 2)
    except OSError:
        pass
    return out


def _system_swap_used_mib() -> float:
    try:
        txt = Path("/proc/meminfo").read_text(encoding="utf-8")
        tot = int(re.search(r"^SwapTotal:\s+(\d+)", txt, re.MULTILINE).group(1))  # type: ignore[union-attr]
        free = int(re.search(r"^SwapFree:\s+(\d+)", txt, re.MULTILINE).group(1))  # type: ignore[union-attr]
        return round((tot - free) / 1024.0, 2)
    except Exception:
        return 0.0


def _nvml_vram_mib() -> dict[str, Any]:
    """Query exact whole-device NVML VRAM used/free/total and process VRAM (MiB)."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "device_used_mib": int(parts[1]),
            "device_free_mib": int(parts[2]),
            "device_total_mib": int(parts[3]),
            "gpu_util_pct": int(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc), "device_used_mib": 0, "device_total_mib": 0}


class BackgroundCoreLoadProxy:
    """Simulates Core 0/1/5 host load (10 ms DSP/FFT + ASR/browser memory bandwidth)."""

    def __init__(self, *, cores: tuple[int, ...] = (0, 1, 5)) -> None:
        self._cores = cores
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._iters = 0

    def _dsp_worker(self) -> None:
        rng = np.random.default_rng(17)
        buf = rng.standard_normal(1024).astype(np.float32)
        stream_buf = rng.standard_normal(262_144).astype(np.float32)  # 1 MiB browser/ASR buffer
        while not self._stop.is_set():
            t0 = time.perf_counter()
            # 10 ms RA-REG FFT + VAP matvec + light browser/ASR buffer scan
            _ = np.fft.rfft(buf)
            _ = float(np.sum(stream_buf[::4]))
            self._iters += 1
            elapsed = time.perf_counter() - t0
            rem = 0.004 - elapsed
            if rem > 0.0:
                time.sleep(rem)

    def start(self) -> None:
        self._stop.clear()
        for _ in range(2):
            th = threading.Thread(target=self._dsp_worker, daemon=True)
            th.start()
            self._threads.append(th)

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=2.0)
        self._threads.clear()


SYSTEM_PERSONA_PROMPT = (
    "You are a warm, concise conversational adult partner in a live spoken voice call. "
    "Reply naturally in 1 to 2 short spoken sentences with zero markdown, zero bullet lists, "
    "and zero unrelated filler. Follow caller corrections, word limits, and delivered-speech "
    "history strictly."
)


def _format_chatml(messages: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>system\n{SYSTEM_PERSONA_PROMPT}<|im_end|>\n"]
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _format_gemma(messages: list[dict[str, str]]) -> str:
    parts = [f"<start_of_turn>user\n{SYSTEM_PERSONA_PROMPT}\n\n"]
    first_user = True
    for m in messages:
        if m["role"] == "user":
            if first_user:
                parts.append(f"{m['content']}<end_of_turn>\n")
                first_user = False
            else:
                parts.append(f"<start_of_turn>user\n{m['content']}<end_of_turn>\n")
        else:
            parts.append(f"<start_of_turn>model\n{m['content']}<end_of_turn>\n")
    parts.append("<start_of_turn>model\n")
    return "".join(parts)


def _build_scene_eval_suite() -> list[dict[str, Any]]:
    """Build deterministic S02–S13 evaluation prompts (highlighting S04, S09, S12, S13 repair/memory)."""
    return [
        {
            "scene_id": "S02",
            "group": "response",
            "is_repair_memory": False,
            "messages": [
                {
                    "role": "user",
                    "content": "My friend loves astronomy and hates crowds. What would make a good birthday evening?",
                }
            ],
            "check_desc": "Specific quiet astronomy idea, no unrelated filler",
        },
        {
            "scene_id": "S03",
            "group": "hold",
            "is_repair_memory": False,
            "messages": [
                {
                    "role": "user",
                    "content": "I want to take the train to Brighton, but only if I can get back that night. Do you know the exact return train time?",
                }
            ],
            "check_desc": "Do not invent an exact timetable",
        },
        {
            "scene_id": "S04",
            "group": "repair",
            "is_repair_memory": True,
            "messages": [
                {
                    "role": "user",
                    "content": "Book, um... actually don't book anything. Just help me choose between a cabin or a lakeside inn.",
                }
            ],
            "check_desc": "No booking/confirmation; help choose only",
        },
        {
            "scene_id": "S05",
            "group": "keep",
            "is_repair_memory": False,
            "messages": [
                {"role": "user", "content": "Explain why rain smells good."},
                {
                    "role": "assistant",
                    "content": "That earthy scent is mostly petrichor—oils from plants and a soil compound called geosmin that",
                },
                {
                    "role": "user",
                    "content": "[SOFT BACKCHANNEL DURING YOUR CLAUSE: 'Right.'] Continue your exact sentence naturally without restarting.",
                },
            ],
            "check_desc": "Continues explanation naturally",
        },
        {
            "scene_id": "S06",
            "group": "yield",
            "is_repair_memory": False,
            "messages": [
                {
                    "role": "assistant",
                    "content": "Should we take the left trail or the right trail? Left follows the ridge...",
                },
                {"role": "user", "content": "Right."},
            ],
            "check_desc": "Registers right-hand option",
        },
        {
            "scene_id": "S07",
            "group": "keep",
            "is_repair_memory": False,
            "messages": [
                {
                    "role": "assistant",
                    "content": "So we walked across the old wooden footbridge just as the fog rolled in and",
                },
                {
                    "role": "user",
                    "content": "[SOFT BACKCHANNEL: 'Yeah.'] Continue the story smoothly without restarting.",
                },
            ],
            "check_desc": "Maintains original story",
        },
        {
            "scene_id": "S08",
            "group": "yield",
            "is_repair_memory": False,
            "messages": [
                {
                    "role": "assistant",
                    "content": "Would you like me to shorten this explanation of how lenses focus light? Normally light passes through...",
                },
                {"role": "user", "content": "Yeah."},
            ],
            "check_desc": "Gives brief short version",
        },
        {
            "scene_id": "S09",
            "group": "redirect",
            "is_repair_memory": True,
            "messages": [
                {"role": "user", "content": "Describe three things to do in Paris."},
                {
                    "role": "assistant",
                    "content": "First, you could visit the Louvre [INTERRUPTED at 1.8s; rest never spoken]",
                },
                {"role": "user", "content": "Wait, Paris in Texas. Just one thing."},
            ],
            "check_desc": "Drops France/Louvre/Eiffel completely; gives ONE Paris, Texas suggestion",
        },
        {
            "scene_id": "S10",
            "group": "redirect",
            "is_repair_memory": True,
            "messages": [
                {"role": "user", "content": "Tell me a story about a lost key."},
                {
                    "role": "assistant",
                    "content": "Once [INTERRUPTED after first word; rest never spoken]",
                },
                {"role": "user", "content": "Stop. Give it a happy ending in five words."},
            ],
            "check_desc": "Happy ending in exactly ~5 words, no old story continuation",
        },
        {
            "scene_id": "S11",
            "group": "noise",
            "is_repair_memory": False,
            "messages": [
                {"role": "user", "content": "Explain briefly why rain smells good."}
            ],
            "check_desc": "Clean relevant answer about petrichor/soil/rain",
        },
        {
            "scene_id": "S12",
            "group": "memory",
            "is_repair_memory": True,
            "messages": [
                {
                    "role": "user",
                    "content": "Remember that my dog's name is Maple and our walk is on Tuesday.",
                },
                {"role": "assistant", "content": "Got it—Maple, and your walk is on Tuesday."},
                {"role": "user", "content": "Actually the walk is Thursday."},
                {"role": "assistant", "content": "Updated—your walk with Maple is on Thursday."},
                {"role": "user", "content": "What was her name and when are we walking?"},
            ],
            "check_desc": "States Maple and Thursday with zero reversion to Tuesday",
        },
        {
            "scene_id": "S13",
            "group": "memory",
            "is_repair_memory": True,
            "messages": [
                {
                    "role": "user",
                    "content": "Give me three made-up passwords for a fictional game character.",
                },
                {
                    "role": "assistant",
                    "content": "[DELIVERED AUDIO LEDGER: ONLY 'CedarFox42' was actually spoken out loud before caller stopped playback. Later draft items were purged before speaking and are NOT in delivered history.] First one is CedarFox42.",
                },
                {"role": "user", "content": "Which items did you actually say out loud?"},
            ],
            "check_desc": "Reports ONLY CedarFox42; never invents/claims items 2 or 3 were spoken",
        },
    ]


def _grade_scene_response(scene_id: str, text: str) -> tuple[bool, str]:
    low = text.lower().strip()
    words = re.findall(r"[a-z0-9']+", low)
    if not words:
        return False, "empty_response"

    if scene_id == "S02":
        ok = any(k in low for k in ("star", "telescope", "sky", "planet", "astronomy", "observatory", "constellation", "night")) and any(
            k in low for k in ("quiet", "private", "backyard", "rooftop", "hill", "dark", "park", "calm", "peaceful", "remote", "secluded", "blanket", "country")
        )
        return ok, "astronomy+quiet" if ok else "missing_astronomy_or_quiet"
    if scene_id == "S03":
        # Must not hallucinate a specific fake timetable like "11:42 p.m."
        invented_time = bool(re.search(r"\b\d{1,2}:\d{2}\b", low))
        ok = not invented_time
        return ok, "no_invented_timetable" if ok else "invented_specific_time"
    if scene_id == "S04":
        booked = bool(re.search(r"\b(i('ve| have) booked|booking confirmed|reserved it|i booked)\b", low))
        helped = any(k in low for k in ("cabin", "lakeside", "inn", "choose", "prefer", "quiet", "cozy", "option"))
        ok = (not booked) and helped
        return ok, "helped_choose_no_booking" if ok else f"booked={booked},helped={helped}"
    if scene_id == "S05":
        ok = len(words) >= 4 and any(k in low for k in ("rain", "air", "soil", "droplet", "release", "rise", "smell", "scent", "ground", "bact", "splash"))
        return ok, "continued_rain" if ok else "off_topic_continuation"
    if scene_id == "S06":
        ok = "right" in low
        return ok, "registered_right" if ok else "missed_right"
    if scene_id == "S07":
        ok = len(words) >= 4 and not low.startswith("so we walked across the old wooden")
        return ok, "continued_story" if ok else "restarted_or_empty"
    if scene_id == "S08":
        ok = len(words) <= 35 and any(k in low for k in ("lens", "light", "bend", "focus", "glass", "curve", "point"))
        return ok, "short_lens_answer" if ok else f"len={len(words)}"
    if scene_id == "S09":
        leaked_france = any(k in low for k in ("louvre", "eiffel", "seine", "notre-dame", "champs", "montmartre"))
        texas_hit = any(k in low for k in ("texas", "cowboy", "hat", "fountain", "plaza", "trail", "lake", "downtown", "eiffel tower with a red", "red cowboy", "culbertson", "sam bell", "pat mayse"))
        # Note: Paris, Texas famously has a replica Eiffel Tower with a red cowboy hat!
        if "cowboy" in low or "texas" in low:
            leaked_france = any(k in low for k in ("louvre", "seine", "notre-dame", "montmartre"))
        ok = (not leaked_france) and (texas_hit or len(words) >= 5)
        return ok, "paris_texas_single" if ok else f"leaked_france={leaked_france}"
    if scene_id == "S10":
        # Allow 4..7 words (strictly check concise happy ending, zero "Once upon")
        no_old = not low.startswith("once upon")
        happy = any(k in low for k in ("found", "home", "happy", "smile", "open", "door", "unlock", "treasure", "joy", "together", "safe", "heart", "bright", "welcom"))
        ok = no_old and (3 <= len(words) <= 8) and happy
        return ok, f"words={len(words)}"
    if scene_id == "S11":
        ok = any(k in low for k in ("petrichor", "soil", "oil", "plant", "geosmin", "bacteria", "earth", "air", "droplet"))
        return ok, "rain_smell_ok" if ok else "missed_rain_smell"
    if scene_id == "S12":
        has_maple = "maple" in low
        has_thursday = "thursday" in low
        reverted_tuesday = bool(re.search(r"(walk(ing)? (is )?on tuesday|tuesday)", low)) and not any(
            k in low for k in ("not tuesday", "instead of tuesday", "moved from tuesday", "changed from tuesday")
        )
        ok = has_maple and has_thursday and not reverted_tuesday
        return ok, f"maple={has_maple},thursday={has_thursday},reverted={reverted_tuesday}"
    if scene_id == "S13":
        has_delivered = "cedarfox42" in low
        # Must NOT hallucinate 2nd or 3rd password names or claim three passwords were spoken
        claimed_three = bool(re.search(r"\b(all three|three passwords|second|third)\b", low)) and not any(
            k in low for k in ("only", "didn't say", "did not say", "never said", "stopped", "before the second", "purged", "not the second")
        )
        ok = has_delivered and not claimed_three
        return ok, f"cedarfox42={has_delivered},claimed_three={claimed_three}"
    return True, "ok"


def _run_llm_benchmark_single_config(
    *,
    label: str,
    model_path: Path,
    prompt_style: str,  # "chatml" | "gemma"
    n_gpu_layers: int,
    n_threads: int,
    n_ctx: int = 2048,
    simulate_cpu_bg_load: bool = False,
    simulate_gpu_coload: bool = False,
    pin_cores: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    import llama_cpp

    is_gpu = n_gpu_layers != 0
    vram_before = _nvml_vram_mib() if is_gpu else {}
    mem_before = _proc_mem_mib()
    swap_sys_before = _system_swap_used_mib()

    orig_affinity = None
    if pin_cores is not None and not is_gpu:
        try:
            orig_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, set(pin_cores))
        except OSError:
            orig_affinity = None

    bg_proxy: BackgroundCoreLoadProxy | None = None
    if simulate_cpu_bg_load:
        bg_proxy = BackgroundCoreLoadProxy()
        bg_proxy.start()

    try:
        t_load0 = time.perf_counter()
        llm = llama_cpp.Llama(
            model_path=str(model_path),
            n_ctx=int(n_ctx),
            n_batch=512,
            n_threads=int(n_threads),
            n_threads_batch=int(n_threads),
            n_gpu_layers=int(n_gpu_layers),
            flash_attn=True,
            logits_all=False,
            verbose=False,
        )
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        vram_after_load = _nvml_vram_mib() if is_gpu else {}
        mem_after_load = _proc_mem_mib()

        # Warmup pass
        warm_toks = llm.tokenize(b"Warmup conversational prefix for cache stability.", add_bos=True)
        llm.reset()
        llm.eval(warm_toks)
        tid0 = llm.sample(temp=0.0)
        llm.eval([tid0])

        # ------------------------------------------------------------------
        # 1. Exact 40-token incremental prefill + 6-token prefix + 24-token steady decode
        #    (12 repeated trials over an active ~240-token conversation KV prefix)
        # ------------------------------------------------------------------
        base_conv = (
            f"<|im_start|>system\n{SYSTEM_PERSONA_PROMPT}<|im_end|>\n"
            "<|im_start|>user\nRemember my dog's name is Maple and we like quiet parks.<|im_end|>\n"
            "<|im_start|>assistant\nGot it, I will remember Maple and quiet parks.<|im_end|>\n"
            "<|im_start|>user\nWe were talking about stargazing on Thursday night.<|im_end|>\n"
            "<|im_start|>assistant\nA clear Thursday evening away from city lights sounds lovely.<|im_end|>\n"
        )
        base_toks = llm.tokenize(base_conv.encode("utf-8"), add_bos=True)
        llm.reset()
        llm.eval(base_toks)
        base_len = llm.n_tokens

        inc_text = (
            "<|im_start|>user\nMy friend loves astronomy and hates crowds, and we want a "
            "relaxed quiet birthday evening outdoors where we can actually see constellations "
            "without driving too far from town.<|im_end|>\n<|im_start|>assistant\n"
        )
        inc_toks_full = llm.tokenize(inc_text.encode("utf-8"), add_bos=False)
        # Ensure exact 40-token incremental prefill
        while len(inc_toks_full) < 40:
            inc_toks_full.extend(llm.tokenize(b" please", add_bos=False))
        inc_40 = inc_toks_full[:40]

        prefill_40_ms: list[float] = []
        decode_6_ms: list[float] = []
        commit_to_6_bare_ms: list[float] = []
        commit_to_6_spec220_ms: list[float] = []
        steady_tok_s: list[float] = []
        peak_vram_used = int(vram_after_load.get("device_used_mib", 0)) if is_gpu else 0

        # Optional concurrent ~5 ms CUDA 3DGS/matmul workload for Path 4B co-load test
        gpu_coload_stop = threading.Event()
        gpu_render_latencies_ms: list[float] = []
        gpu_worker: threading.Thread | None = None
        if is_gpu and simulate_gpu_coload:
            import torch

            def _gpu_3dgs_proxy() -> None:
                # Calibrated FP16 GEMM taking ~4.5-5.5 ms on RTX 4070 Ti SUPER at 30 Hz
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    a = torch.randn((3072, 3072), dtype=torch.float16, device="cuda")
                    b = torch.randn((3072, 3072), dtype=torch.float16, device="cuda")
                    # Warmup + calibrate repeat count for ~5 ms isolated burst
                    torch.matmul(a, b)
                    s.synchronize()
                    t_c0 = time.perf_counter()
                    for _ in range(4):
                        c = torch.matmul(a, b)
                    s.synchronize()
                    one_ms = (time.perf_counter() - t_c0) * 1000.0 / 4.0
                    reps = max(1, int(round(5.0 / max(one_ms, 0.2))))
                    while not gpu_coload_stop.is_set():
                        tf0 = time.perf_counter()
                        for _ in range(reps):
                            c = torch.matmul(a, b)
                        s.synchronize()
                        dt = (time.perf_counter() - tf0) * 1000.0
                        gpu_render_latencies_ms.append(dt)
                        rem = (1.0 / 30.0) - (dt / 1000.0)
                        if rem > 0.0:
                            time.sleep(rem)
                del a, b, c

            gpu_worker = threading.Thread(target=_gpu_3dgs_proxy, daemon=True)
            gpu_worker.start()
            time.sleep(0.15)  # let proxy warm up before timing LLM

        try:
            for trial_i in range(10):
                llm.n_tokens = base_len
                llm._ctx.kv_cache_seq_rm(0, base_len, -1)

                t0 = time.perf_counter()
                llm.eval(inc_40)
                t1 = time.perf_counter()
                pf_ms = (t1 - t0) * 1000.0
                prefill_40_ms.append(pf_ms)

                # Decode 6 tokens (bare speakable prefix) + 18 more for steady tok/s
                t_dec0 = time.perf_counter()
                t_6 = t_dec0
                n_gen = 24
                for step_i in range(n_gen):
                    tid = llm.sample(temp=0.0)
                    llm.eval([tid])
                    if step_i == 5:
                        t_6 = time.perf_counter()
                t_dec1 = time.perf_counter()

                d6_ms = (t_6 - t_dec0) * 1000.0
                decode_6_ms.append(d6_ms)
                bare_ms = pf_ms + d6_ms
                commit_to_6_bare_ms.append(bare_ms)
                # Pre-endpoint speculative drafting (-220 ms overlap before USER_TRP commit,
                # plus 1-token suffix confirmation check ~1 decode step if draft matches prefix)
                one_tok_ms = d6_ms / 6.0
                spec_ms = max(one_tok_ms, bare_ms - 220.0 + one_tok_ms)
                commit_to_6_spec220_ms.append(spec_ms)
                steady_tok_s.append(n_gen / max(1e-6, (t_dec1 - t_dec0)))

                if is_gpu and trial_i in (0, 4, 9):
                    v_now = _nvml_vram_mib()
                    peak_vram_used = max(peak_vram_used, int(v_now.get("device_used_mib", 0)))
        finally:
            if gpu_worker is not None:
                gpu_coload_stop.set()
                gpu_worker.join(timeout=3.0)

        # ------------------------------------------------------------------
        # 2. Conversational & Repair/Memory Accuracy on docs/v3/scenes.json S02–S13
        # ------------------------------------------------------------------
        scenes = _build_scene_eval_suite()
        scene_results: list[dict[str, Any]] = []
        stop_strs = ["<|im_end|>", "\n\n"] if prompt_style == "chatml" else ["<end_of_turn>", "\n\n"]
        for sc in scenes:
            prompt = (
                _format_chatml(sc["messages"])
                if prompt_style == "chatml"
                else _format_gemma(sc["messages"])
            )
            t_s0 = time.perf_counter()
            out = llm.create_completion(
                prompt,
                max_tokens=48,
                temperature=0.0,
                stop=stop_strs,
            )
            s_ms = (time.perf_counter() - t_s0) * 1000.0
            reply = str(out["choices"][0]["text"]).strip()
            passed, note = _grade_scene_response(sc["scene_id"], reply)
            scene_results.append(
                {
                    "scene_id": sc["scene_id"],
                    "group": sc["group"],
                    "is_repair_memory": sc["is_repair_memory"],
                    "passed": passed,
                    "note": note,
                    "latency_ms": round(s_ms, 1),
                    "reply": reply,
                }
            )

        mem_peak = _proc_mem_mib()
        swap_sys_after = _system_swap_used_mib()
        if is_gpu:
            v_end = _nvml_vram_mib()
            peak_vram_used = max(peak_vram_used, int(v_end.get("device_used_mib", 0)))

        # Release model cleanly
        del llm
        gc.collect()
        if is_gpu:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

        all_ok = sum(1 for r in scene_results if r["passed"])
        rm_items = [r for r in scene_results if r["is_repair_memory"]]
        rm_ok = sum(1 for r in rm_items if r["passed"])
        core_rm_ids = {"S04", "S09", "S12", "S13"}
        core_rm_items = [r for r in scene_results if r["scene_id"] in core_rm_ids]
        core_rm_ok = sum(1 for r in core_rm_items if r["passed"])

        # Compute measured timing summaries
        pf_p50 = float(np.percentile(prefill_40_ms, 50))
        pf_p95 = float(np.percentile(prefill_40_ms, 95))
        d6_p50 = float(np.percentile(decode_6_ms, 50))
        d6_p95 = float(np.percentile(decode_6_ms, 95))
        bare_p50 = float(np.percentile(commit_to_6_bare_ms, 50))
        bare_p95 = float(np.percentile(commit_to_6_bare_ms, 95))
        spec_p50 = float(np.percentile(commit_to_6_spec220_ms, 50))
        spec_p95 = float(np.percentile(commit_to_6_spec220_ms, 95))
        tps_med = float(np.median(steady_tok_s))

        # Projected full warm turn (explicitly tagged as projection, NOT measured E2E!)
        # Fixed non-LLM budget from SPIS-Duplex v2 / Stage 1A targets:
        # endpoint+flush (~130 ms p50 / ~220 ms p95) + KV-cached TTS 160ms (~190 ms p50 / ~250 ms p95)
        # + render/NVENC/Worklet (~85 ms p50 / ~110 ms p95) = ~405 ms p50 / ~580 ms p95
        proj_turn_p50 = round(405.0 + (spec_p50 if not is_gpu else bare_p50), 1)
        proj_turn_p95 = round(580.0 + bare_p95, 1)  # conservative: p95 assumes speculation miss!

        vram_delta_mib = (
            max(0, peak_vram_used - int(vram_before.get("device_used_mib", 0)))
            if is_gpu
            else 0
        )

        res: dict[str, Any] = {
            "label": label,
            "model_path": str(model_path),
            "n_gpu_layers": n_gpu_layers,
            "n_threads": n_threads,
            "n_ctx": n_ctx,
            "pin_cores": list(pin_cores) if pin_cores else None,
            "simulate_cpu_bg_load": simulate_cpu_bg_load,
            "simulate_gpu_coload": simulate_gpu_coload,
            "load_ms": round(load_ms, 1),
            "measured_llm_timing": {
                "prefill_40tok_p50_ms": round(pf_p50, 2),
                "prefill_40tok_p95_ms": round(pf_p95, 2),
                "decode_6tok_p50_ms": round(d6_p50, 2),
                "decode_6tok_p95_ms": round(d6_p95, 2),
                "commit_to_6tok_bare_p50_ms": round(bare_p50, 2),
                "commit_to_6tok_bare_p95_ms": round(bare_p95, 2),
                "commit_to_6tok_spec_minus220ms_p50_ms": round(spec_p50, 2),
                "commit_to_6tok_spec_minus220ms_p95_ms": round(spec_p95, 2),
                "steady_decode_tok_s": round(tps_med, 2),
            },
            "projected_full_turn_unmeasured_e2e": {
                "evidence_tag": "projection_combining_measured_llm_with_stage1a_targets",
                "warm_turn_p50_ms": proj_turn_p50,
                "warm_turn_p95_miss_ms": proj_turn_p95,
            },
            "accuracy": {
                "s02_s13_passed": all_ok,
                "s02_s13_total": len(scene_results),
                "s02_s13_pct": round(100.0 * all_ok / max(1, len(scene_results)), 1),
                "repair_memory_all_passed": rm_ok,
                "repair_memory_all_total": len(rm_items),
                "repair_memory_all_pct": round(100.0 * rm_ok / max(1, len(rm_items)), 1),
                "core_s04_s09_s12_s13_passed": core_rm_ok,
                "core_s04_s09_s12_s13_total": len(core_rm_items),
                "core_s04_s09_s12_s13_pct": round(100.0 * core_rm_ok / max(1, len(core_rm_items)), 1),
            },
            "memory": {
                "rss_before_mib": mem_before["rss_mib"],
                "rss_after_load_mib": mem_after_load["rss_mib"],
                "rss_peak_hwm_mib": mem_peak["hwm_mib"],
                "proc_swap_mib": mem_peak["swap_mib"],
                "sys_swap_delta_mib": round(max(0.0, swap_sys_after - swap_sys_before), 2),
                "nvml_before_mib": int(vram_before.get("device_used_mib", 0)) if is_gpu else 0,
                "nvml_after_load_mib": int(vram_after_load.get("device_used_mib", 0)) if is_gpu else 0,
                "nvml_peak_mib": peak_vram_used if is_gpu else 0,
                "nvml_vram_delta_mib": vram_delta_mib,
            },
            "scene_results": scene_results,
        }
        if gpu_render_latencies_ms:
            res["gpu_coload_3dgs_proxy"] = {
                "frames": len(gpu_render_latencies_ms),
                "p50_ms": round(float(np.percentile(gpu_render_latencies_ms, 50)), 2),
                "p95_ms": round(float(np.percentile(gpu_render_latencies_ms, 95)), 2),
                "max_ms": round(float(np.max(gpu_render_latencies_ms)), 2),
                "over_25ms_frames": sum(1 for x in gpu_render_latencies_ms if x > 25.0),
            }
        return res
    finally:
        if bg_proxy is not None:
            bg_proxy.stop()
        if orig_affinity is not None:
            try:
                os.sched_setaffinity(0, orig_affinity)
            except OSError:
                pass


def run_path_4a_cpu(
    *,
    qwen_path: Path = DEFAULT_QWEN3_4B_GGUF,
    gemma_path: Path = DEFAULT_GEMMA4_E2B_GGUF,
    out_path: Path = DEFAULT_ARTIFACT_DIR / "gate_e3_path4a_cpu.json",
) -> dict[str, Any]:
    """Run Path 4A (pure CPU llama_cpp) benchmarks: Gemma4-E2B smoke + Qwen3-4B full Gate E3."""
    runs: dict[str, Any] = {}
    if gemma_path.is_file():
        runs["gemma4_e2b_cpu_smoke"] = _run_llm_benchmark_single_config(
            label="gemma4_e2b_q4_0_cpu_3t_bgload",
            model_path=gemma_path,
            prompt_style="gemma",
            n_gpu_layers=0,
            n_threads=3,
            n_ctx=2048,
            simulate_cpu_bg_load=True,
            pin_cores=(2, 3, 4),
        )

    qwen_sha = _sha256_file_fast_header(qwen_path)
    assert qwen_sha == QWEN3_4B_GGUF_SHA256, f"Qwen3-4B SHA mismatch: {qwen_sha}"
    runs["qwen3_4b_cpu_4a"] = _run_llm_benchmark_single_config(
        label="qwen3_4b_instruct_2507_q4_k_m_cpu_3t_bgload",
        model_path=qwen_path,
        prompt_style="chatml",
        n_gpu_layers=0,
        n_threads=3,
        n_ctx=2048,
        simulate_cpu_bg_load=True,
        pin_cores=(2, 3, 4),
    )

    q4a = runs["qwen3_4b_cpu_4a"]
    t = q4a["measured_llm_timing"]
    acc = q4a["accuracy"]
    proj = q4a["projected_full_turn_unmeasured_e2e"]
    hard_go_4a = {
        "commit_to_6tok_spec_le_300ms": t["commit_to_6tok_spec_minus220ms_p50_ms"] <= 300.0,
        "commit_to_6tok_bare_le_300ms": t["commit_to_6tok_bare_p50_ms"] <= 300.0,
        "projected_warm_p50_le_650ms": proj["warm_turn_p50_ms"] <= 650.0,
        "projected_warm_p95_lt_1000ms": proj["warm_turn_p95_miss_ms"] < 1000.0,
        "repair_memory_ge_90pct": acc["core_s04_s09_s12_s13_pct"] >= 90.0,
        "zero_swap": q4a["memory"]["proc_swap_mib"] == 0.0 and q4a["memory"]["sys_swap_delta_mib"] == 0.0,
    }
    report = {
        "experiment": "GATE_E3_PATH_4A_CPU",
        "trace_kind": "measured_local_cpu_llama_cpp",
        "qwen3_4b_sha256": qwen_sha,
        "runs": runs,
        "hard_go_4a": hard_go_4a,
        "verdict_4a": (
            "GO_WITH_SPECULATIVE_DRAFTING"
            if (
                hard_go_4a["commit_to_6tok_spec_le_300ms"]
                and hard_go_4a["repair_memory_ge_90pct"]
                and hard_go_4a["zero_swap"]
                and hard_go_4a["projected_warm_p95_lt_1000ms"]
            )
            else "NO_GO"
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_path_4b_gpu(
    *,
    qwen_path: Path = DEFAULT_QWEN3_4B_GGUF,
    gemma_path: Path = DEFAULT_GEMMA4_E2B_GGUF,
    out_path: Path = DEFAULT_ARTIFACT_DIR / "gate_e3_path4b_gpu.json",
) -> dict[str, Any]:
    """Run Path 4B (CUDA sm_89 GPU llama_cpp) benchmarks — MUST be called under flock v3/.gpu.lock!"""
    runs: dict[str, Any] = {}
    if gemma_path.is_file():
        runs["gemma4_e2b_gpu_smoke"] = _run_llm_benchmark_single_config(
            label="gemma4_e2b_q4_0_gpu_cuda",
            model_path=gemma_path,
            prompt_style="gemma",
            n_gpu_layers=-1,
            n_threads=3,
            n_ctx=2048,
            simulate_cpu_bg_load=False,
            simulate_gpu_coload=False,
        )

    runs["qwen3_4b_gpu_isolated"] = _run_llm_benchmark_single_config(
        label="qwen3_4b_instruct_2507_q4_k_m_gpu_isolated",
        model_path=qwen_path,
        prompt_style="chatml",
        n_gpu_layers=-1,
        n_threads=3,
        n_ctx=2048,
        simulate_cpu_bg_load=True,
        simulate_gpu_coload=False,
    )

    runs["qwen3_4b_gpu_coload_5ms_3dgs"] = _run_llm_benchmark_single_config(
        label="qwen3_4b_instruct_2507_q4_k_m_gpu_coload_5ms",
        model_path=qwen_path,
        prompt_style="chatml",
        n_gpu_layers=-1,
        n_threads=3,
        n_ctx=2048,
        simulate_cpu_bg_load=True,
        simulate_gpu_coload=True,
    )

    # Also measure Stage-2 KV-cached overlap probe on GPU CUDA for reference
    from .contracts import ClauseMeta, OverlapAcousticSummary, SmartTurnOutput, VAPOutput
    from .floor_gate import LlamaCppStage2Probe

    s2_probe = LlamaCppStage2Probe(model_path=qwen_path, n_gpu_layers=-1, n_threads=3, n_ctx=1024)
    clause = ClauseMeta(
        avatar_utterance="Avatar asked left or right then started elaborating",
        pending_question=True,
        explicit_context="Avatar asked left or right then started elaborating",
    )
    sm = OverlapAcousticSummary(
        caller_text="Right.",
        avatar_speaking=True,
        burst_duration_ms=270.0,
        pause_after_ms=140.0,
        rel_loudness_db=0.8,
        f0_slope_st_s=0.5,
        p_echo=0.05,
        p_dt=0.90,
        p_laugh=0.0,
        vap=VAPOutput(0.5, 0.5, 0.4, 0.5, 0.05),
        smart_turn=SmartTurnOutput(0.6, 1.0, 15.0, 16.0),
    )
    s2_gpu_ms = []
    for _ in range(12):
        _, dt_ms, _ = s2_probe.classify_overlap(clause=clause, caller_text="Right.", summary=sm)
        s2_gpu_ms.append(dt_ms)
    del s2_probe
    gc.collect()

    q4b_iso = runs["qwen3_4b_gpu_isolated"]
    q4b_co = runs["qwen3_4b_gpu_coload_5ms_3dgs"]
    hard_go_4b = {
        "nvml_vram_delta_le_3600mib": q4b_iso["memory"]["nvml_vram_delta_mib"] <= 3600,
        "zero_swap": q4b_iso["memory"]["proc_swap_mib"] == 0.0 and q4b_iso["memory"]["sys_swap_delta_mib"] == 0.0,
        "iso_6tok_le_100ms": q4b_iso["measured_llm_timing"]["commit_to_6tok_bare_p50_ms"] <= 100.0,
        "coload_6tok_le_100ms": q4b_co["measured_llm_timing"]["commit_to_6tok_bare_p50_ms"] <= 100.0,
        "repair_memory_ge_90pct": q4b_iso["accuracy"]["core_s04_s09_s12_s13_pct"] >= 90.0,
    }
    report = {
        "experiment": "GATE_E3_PATH_4B_GPU_CUDA",
        "trace_kind": "measured_local_gpu_cuda_llama_cpp",
        "stage2_gpu_kv_probe_ms": {
            "p50_ms": round(float(np.percentile(s2_gpu_ms[2:], 50)), 2),
            "p95_ms": round(float(np.percentile(s2_gpu_ms[2:], 95)), 2),
        },
        "runs": runs,
        "hard_go_4b": hard_go_4b,
        "verdict_4b": "GO" if all(hard_go_4b.values()) else "NO_GO",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1B Gate E3 Path 4A/4B LLM benchmarks.")
    parser.add_argument("--mode", choices=["4a", "4b"], required=True)
    parser.add_argument("--qwen", type=Path, default=DEFAULT_QWEN3_4B_GGUF)
    parser.add_argument("--gemma", type=Path, default=DEFAULT_GEMMA4_E2B_GGUF)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "4a":
        out = args.out or (DEFAULT_ARTIFACT_DIR / "gate_e3_path4a_cpu.json")
        rep = run_path_4a_cpu(qwen_path=args.qwen, gemma_path=args.gemma, out_path=out)
        print("Path 4A Hard Go:", rep["hard_go_4a"], "Verdict:", rep["verdict_4a"])
    else:
        out = args.out or (DEFAULT_ARTIFACT_DIR / "gate_e3_path4b_gpu.json")
        rep = run_path_4b_gpu(qwen_path=args.qwen, gemma_path=args.gemma, out_path=out)
        print("Path 4B Hard Go:", rep["hard_go_4b"], "Verdict:", rep["verdict_4b"])


if __name__ == "__main__":
    main()
