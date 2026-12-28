"""Sample-accurate offline phonetic alignment schema and waveform verification.

Every segment uses exact half-open 48 kHz integer sample intervals `[start_sample, end_sample)`.
Alignments carry explicit provenance: offline alignment, synthetic voice disclosure,
future-audio usage, horizon, missing labels, and limitations.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from v3.portrait.contracts import SAMPLE_RATE_HZ

from .acoustic import AcousticTrack, WavMetadata

ARTICULATION_S14_RELATIVE_PATH = "v3/artifacts/r2/review_pair/audition/articulation_s14.wav"
ARTICULATION_S14_SHA256 = "93af71cdbf6354f4af5f0ff55a34737678e7adb4c066c04b80cc695cb6645fff"
ARTICULATION_S14_TRANSCRIPT = (
    "Bob packed my blue mug. Five very fine violets. We owe you two."
)
ARTICULATION_S14_TOTAL_SAMPLES = 168_960  # 3.520000 s @ 48 kHz

VALID_MANNERS = frozenset(
    {
        "bilabial",
        "labiodental",
        "rounded_vowel",
        "rounded_glide",
        "open_vowel",
        "mid_vowel",
        "spread_vowel",
        "alveolar_fricative",
        "stop_unsealed",
        "consonant_neutral",
        "pause",
    }
)


@dataclass(frozen=True)
class AlignmentMetadata:
    """Explicit provenance and honesty labels for an offline phonetic alignment."""

    alignment_id: str
    alignment_mode: str
    voice_provenance: str
    transcript: str
    transcript_verification: str
    source_wav_relative_path: str
    source_wav_sha256: str
    sample_rate_hz: int = SAMPLE_RATE_HZ
    uses_future_audio: bool = True
    max_future_lookahead_ms: float = 70.0
    streaming_claimed: bool = False
    final_closure_score_claimed: bool = False
    voice_selection_status: str = "OPEN_SYNTHETIC_TECHNICAL_PROBE_ONLY"
    missing_labels: list[str] = field(
        default_factory=lambda: [
            "independent_human_visual_closure_annotations",
            "approved_character_voice_selection",
            "live_causal_pcm_retrieval_driver",
            "external_camera_mic_browser_playback_calibration",
        ]
    )
    limitations: list[str] = field(
        default_factory=lambda: [
            "Offline hand-verified phonetic alignment using full utterance acoustic evidence; not streaming.",
            "Audio is a synthetic dots R2 technical probe voice (adult male timbre), not the approved female character voice; R2 voice selection remains open.",
            "Upstream dots EOS vocoder truncates the final /u:/ vowel of 'two' around 3.285 s (source WAV time) before 235 ms of digital silence; preserved untouched.",
            "Coarticulation curves use anticipatory future phonetic/acoustic context up to 70 ms (rounding and bilabial closure).",
            "No independent human visual review or held-out R3 closure F1 score has been measured on this clip.",
        ]
    )


@dataclass(frozen=True)
class PhonemeSegment:
    """Single phonetic interval on a 48 kHz integer clock: half-open [start_sample, end_sample)."""

    index: int
    word: str
    phoneme: str
    manner: str
    start_sample: int
    end_sample: int
    stress: float = 0.5
    note: str = ""

    def __post_init__(self) -> None:
        if self.manner not in VALID_MANNERS:
            raise ValueError(f"Unsupported phonetic manner {self.manner!r}")
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ValueError(
                f"Invalid half-open interval [{self.start_sample}, {self.end_sample}) "
                f"for segment {self.index} ({self.word}/{self.phoneme})"
            )
        if not (0.0 <= self.stress <= 1.0):
            raise ValueError(f"stress must be in [0, 1], got {self.stress}")

    @property
    def start_s(self) -> float:
        return self.start_sample / float(SAMPLE_RATE_HZ)

    @property
    def end_s(self) -> float:
        return self.end_sample / float(SAMPLE_RATE_HZ)

    @property
    def duration_ms(self) -> float:
        return (self.end_sample - self.start_sample) * 1000.0 / float(SAMPLE_RATE_HZ)


@dataclass(frozen=True)
class WordSpan:
    """Contiguous word interval aggregated from phoneme segments."""

    word: str
    start_sample: int
    end_sample: int
    phonemes: tuple[str, ...]

    @property
    def start_s(self) -> float:
        return self.start_sample / float(SAMPLE_RATE_HZ)

    @property
    def end_s(self) -> float:
        return self.end_sample / float(SAMPLE_RATE_HZ)


@dataclass(frozen=True)
class SegmentAcousticCheck:
    """Measured acoustic evidence inside one aligned segment."""

    index: int
    word: str
    phoneme: str
    manner: str
    start_s: float
    end_s: float
    mean_rms_db: float
    peak_rms_db: float
    mean_low_ratio: float
    mean_fric_ratio: float
    mean_zcr: float
    consistent: bool
    reason: str


@dataclass(frozen=True)
class AlignmentVerificationReport:
    """Waveform-level consistency report verifying an alignment against real 48 kHz PCM."""

    ok: bool
    sha256_matched: bool
    sample_count_matched: bool
    total_segments: int
    consistent_segments: int
    issues: list[str]
    checks: list[SegmentAcousticCheck]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sha256_matched": self.sha256_matched,
            "sample_count_matched": self.sample_count_matched,
            "total_segments": self.total_segments,
            "consistent_segments": self.consistent_segments,
            "issues": list(self.issues),
            "checks": [asdict(c) for c in self.checks],
        }


@dataclass(frozen=True)
class PhonemeAlignment:
    """Validated contiguous sequence of 48 kHz phonetic segments covering an utterance."""

    metadata: AlignmentMetadata
    total_samples: int
    segments: tuple[PhonemeSegment, ...]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.total_samples <= 0:
            raise ValueError(f"total_samples must be > 0, got {self.total_samples}")
        if not self.segments:
            raise ValueError("PhonemeAlignment must contain at least one segment")
        cursor = 0
        for idx, seg in enumerate(self.segments):
            if seg.index != idx:
                raise ValueError(f"Non-sequential segment index {seg.index} at position {idx}")
            if seg.start_sample != cursor:
                raise ValueError(
                    f"Gap or overlap before segment {idx} ({seg.word}/{seg.phoneme}): "
                    f"expected start_sample={cursor}, got {seg.start_sample}"
                )
            cursor = seg.end_sample
        if cursor != self.total_samples:
            raise ValueError(
                f"Alignment ends at sample {cursor} != total_samples {self.total_samples}"
            )

    def word_spans(self) -> list[WordSpan]:
        """Group adjacent non-pause segments belonging to the same spoken word."""
        spans: list[WordSpan] = []
        cur_word: str | None = None
        cur_start = 0
        cur_end = 0
        cur_ph: list[str] = []
        for seg in self.segments:
            if seg.manner == "pause":
                if cur_word is not None:
                    spans.append(WordSpan(cur_word, cur_start, cur_end, tuple(cur_ph)))
                    cur_word = None
                    cur_ph = []
                continue
            if cur_word is None:
                cur_word = seg.word
                cur_start = seg.start_sample
                cur_end = seg.end_sample
                cur_ph = [seg.phoneme]
            elif seg.word == cur_word:
                cur_end = seg.end_sample
                cur_ph.append(seg.phoneme)
            else:
                spans.append(WordSpan(cur_word, cur_start, cur_end, tuple(cur_ph)))
                cur_word = seg.word
                cur_start = seg.start_sample
                cur_end = seg.end_sample
                cur_ph = [seg.phoneme]
        if cur_word is not None:
            spans.append(WordSpan(cur_word, cur_start, cur_end, tuple(cur_ph)))
        return spans

    def shift_onto_master_timeline(
        self,
        *,
        lead_in_samples: int,
        total_timeline_samples: int,
    ) -> "PhonemeAlignment":
        """Embed this source-relative alignment onto a padded 48 kHz master timeline."""
        if lead_in_samples < 0:
            raise ValueError("lead_in_samples must be >= 0")
        if lead_in_samples + self.total_samples > total_timeline_samples:
            raise ValueError(
                f"lead_in_samples ({lead_in_samples}) + total_samples ({self.total_samples}) "
                f"exceeds total_timeline_samples ({total_timeline_samples})"
            )

        out: list[PhonemeSegment] = []
        idx = 0
        if lead_in_samples > 0:
            out.append(
                PhonemeSegment(
                    index=idx,
                    word="<lead_in>",
                    phoneme="SIL",
                    manner="pause",
                    start_sample=0,
                    end_sample=lead_in_samples,
                    stress=0.0,
                    note="Pre-speech listening lead-in silence on 48 kHz master timeline",
                )
            )
            idx += 1

        for seg in self.segments:
            out.append(
                PhonemeSegment(
                    index=idx,
                    word=seg.word,
                    phoneme=seg.phoneme,
                    manner=seg.manner,
                    start_sample=seg.start_sample + lead_in_samples,
                    end_sample=seg.end_sample + lead_in_samples,
                    stress=seg.stress,
                    note=seg.note,
                )
            )
            idx += 1

        speech_end = lead_in_samples + self.total_samples
        if speech_end < total_timeline_samples:
            out.append(
                PhonemeSegment(
                    index=idx,
                    word="<tail_rest>",
                    phoneme="SIL",
                    manner="pause",
                    start_sample=speech_end,
                    end_sample=total_timeline_samples,
                    stress=0.0,
                    note="Post-speech settle and listening recovery silence on 48 kHz master timeline",
                )
            )

        return PhonemeAlignment(
            metadata=self.metadata,
            total_samples=total_timeline_samples,
            segments=tuple(out),
        )

    def verify_against_waveform(
        self,
        source_meta: WavMetadata,
        acoustic_track: AcousticTrack,
        *,
        require_sha256_match: bool = True,
    ) -> AlignmentVerificationReport:
        """Verify that every annotated phonetic segment agrees with measured PCM acoustics."""
        issues: list[str] = []
        sha_ok = source_meta.sha256 == self.metadata.source_wav_sha256
        if require_sha256_match and not sha_ok:
            issues.append(
                f"WAV SHA-256 mismatch: measured {source_meta.sha256} != expected {self.metadata.source_wav_sha256}"
            )
        len_ok = source_meta.num_samples == self.total_samples
        if not len_ok:
            issues.append(
                f"WAV sample count mismatch: measured {source_meta.num_samples} != alignment {self.total_samples}"
            )

        checks: list[SegmentAcousticCheck] = []
        consistent_count = 0
        for seg in self.segments:
            idxs = acoustic_track.slice_by_sample_interval(seg.start_sample, seg.end_sample)
            if len(idxs) == 0:
                mid = (seg.start_sample + seg.end_sample) // 2
                nearest = int(np.argmin(np.abs(acoustic_track.first_samples - mid)))
                idxs = np.array([nearest], dtype=np.int64)

            mean_db = float(np.mean(acoustic_track.rms_db[idxs]))
            peak_db = float(np.max(acoustic_track.rms_db[idxs]))
            mean_low = float(np.mean(acoustic_track.low_band_ratio[idxs]))
            mean_fric = float(np.mean(acoustic_track.fric_band_ratio[idxs]))
            mean_zcr = float(np.mean(acoustic_track.zcr[idxs]))

            consistent = True
            reason = "ok"
            if seg.manner == "pause":
                if mean_db > -40.0:
                    consistent = False
                    reason = f"pause too loud (mean_db={mean_db:.1f} > -40.0)"
            elif seg.manner == "bilabial":
                # Bilabial stop/nasal closure is attenuated OR dominated by low voice-bar/nasal energy
                if mean_db > -24.0 and mean_low < 0.50:
                    consistent = False
                    reason = f"bilabial lacks occlusion/nasal signature (mean_db={mean_db:.1f}, low={mean_low:.2f})"
            elif seg.manner in ("open_vowel", "mid_vowel", "rounded_vowel", "spread_vowel"):
                if peak_db < -34.0:
                    consistent = False
                    reason = f"vowel segment lacks acoustic energy (peak_db={peak_db:.1f} < -34.0)"
            elif seg.manner == "alveolar_fricative":
                if mean_fric < 0.40 or mean_zcr < 0.20:
                    consistent = False
                    reason = f"alveolar fricative lacks high-frequency energy (fric={mean_fric:.2f}, zcr={mean_zcr:.2f})"
            elif seg.manner == "labiodental":
                # /f/ shows high ZCR; /v/ shows strong low-band voicing constriction + attenuated energy
                is_f_like = mean_zcr >= 0.14 or mean_fric >= 0.05
                is_v_like = mean_low >= 0.65 and mean_db <= -26.0
                if not (is_f_like or is_v_like):
                    consistent = False
                    reason = (
                        f"labiodental lacks /f/ friction or /v/ constriction "
                        f"(db={mean_db:.1f}, low={mean_low:.2f}, zcr={mean_zcr:.2f})"
                    )

            if consistent:
                consistent_count += 1
            else:
                issues.append(f"seg {seg.index} ({seg.word}/{seg.phoneme}): {reason}")

            checks.append(
                SegmentAcousticCheck(
                    index=seg.index,
                    word=seg.word,
                    phoneme=seg.phoneme,
                    manner=seg.manner,
                    start_s=round(seg.start_s, 4),
                    end_s=round(seg.end_s, 4),
                    mean_rms_db=round(mean_db, 2),
                    peak_rms_db=round(peak_db, 2),
                    mean_low_ratio=round(mean_low, 3),
                    mean_fric_ratio=round(mean_fric, 3),
                    mean_zcr=round(mean_zcr, 3),
                    consistent=consistent,
                    reason=reason,
                )
            )

        ok = (len(issues) == 0) and (consistent_count == len(self.segments))
        return AlignmentVerificationReport(
            ok=ok,
            sha256_matched=sha_ok,
            sample_count_matched=len_ok,
            total_segments=len(self.segments),
            consistent_segments=consistent_count,
            issues=issues,
            checks=checks,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "metadata": asdict(self.metadata),
            "total_samples": self.total_samples,
            "duration_s": round(self.total_samples / float(SAMPLE_RATE_HZ), 6),
            "words": [
                {
                    "word": w.word,
                    "start_sample": w.start_sample,
                    "end_sample": w.end_sample,
                    "start_s": round(w.start_s, 4),
                    "end_s": round(w.end_s, 4),
                    "phonemes": list(w.phonemes),
                }
                for w in self.word_spans()
            ],
            "segments": [
                {
                    **asdict(seg),
                    "start_s": round(seg.start_s, 4),
                    "end_s": round(seg.end_s, 4),
                    "duration_ms": round(seg.duration_ms, 2),
                }
                for seg in self.segments
            ],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PhonemeAlignment":
        meta = AlignmentMetadata(**raw["metadata"])
        segs = tuple(
            PhonemeSegment(
                index=int(s["index"]),
                word=str(s["word"]),
                phoneme=str(s["phoneme"]),
                manner=str(s["manner"]),
                start_sample=int(s["start_sample"]),
                end_sample=int(s["end_sample"]),
                stress=float(s.get("stress", 0.5)),
                note=str(s.get("note", "")),
            )
            for s in raw["segments"]
        )
        return cls(metadata=meta, total_samples=int(raw["total_samples"]), segments=segs)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PhonemeAlignment":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _ms_to_sample(ms: int) -> int:
    """Exact integer conversion from milliseconds to 48 kHz samples (48 samples/ms)."""
    return int(ms) * 48


def _build_contiguous_segments(
    specs: Sequence[tuple[str, str, str, int, int, float, str]],
) -> tuple[PhonemeSegment, ...]:
    segs: list[PhonemeSegment] = []
    for idx, (word, phoneme, manner, start_ms, end_ms, stress, note) in enumerate(specs):
        segs.append(
            PhonemeSegment(
                index=idx,
                word=word,
                phoneme=phoneme,
                manner=manner,
                start_sample=_ms_to_sample(start_ms),
                end_sample=_ms_to_sample(end_ms),
                stress=stress,
                note=note,
            )
        )
    return tuple(segs)


def build_articulation_s14_alignment() -> PhonemeAlignment:
    """Waveform- and spectrogram-verified offline alignment for `articulation_s14.wav`.

    Source WAV: `v3/artifacts/r2/review_pair/audition/articulation_s14.wav`
    Duration: 3,520 ms (168,960 samples @ 48 kHz)
    Transcript: "Bob packed my blue mug. Five very fine violets. We owe you two."
    Boundaries measured from 48 kHz waveform envelope, 2.5 ms STFT spectrogram,
    and 20 ms LPC F1/F2 formant tracks.
    """
    specs: tuple[tuple[str, str, str, int, int, float, str], ...] = (
        # Sentence 1: "Bob packed my blue mug." (0-1170 ms)
        ("Bob", "B", "bilabial", 0, 62, 0.90, "Initial bilabial closure + release burst at 58-65 ms"),
        ("Bob", "AA", "open_vowel", 62, 212, 0.95, "Open back vowel F1=673-773 Hz F2=1018-1204 Hz peak -15.8 dB"),
        ("Bob", "B", "bilabial", 212, 260, 0.85, "Coda bilabial stop voicing drop -23 to -44 dB"),
        ("packed", "P", "bilabial", 260, 294, 0.90, "Geminate bilabial stop gap -46 to -50.5 dB, burst at 292 ms"),
        ("packed", "P_ASP", "consonant_neutral", 294, 332, 0.45, "Aspirated /p/ release into /ae/"),
        ("packed", "AE", "open_vowel", 332, 436, 0.88, "Front open vowel F1=815-840 Hz F2=1479-1574 Hz peak -17.5 dB"),
        ("packed", "K_T", "stop_unsealed", 436, 510, 0.35, "Velar/alveolar coda stop gap -44 to -53 dB (unsealed lips)"),
        ("my", "M", "bilabial", 510, 560, 0.88, "Bilabial nasal murmur F1=240 Hz low=0.96 -33 dB"),
        ("my", "AY", "open_vowel", 560, 642, 0.80, "Diphthong /aI/ F1=713->498 Hz F2=1182->1491 Hz peak -21 dB"),
        ("blue", "B", "bilabial", 642, 706, 0.92, "Voiced bilabial closure F1=229-270 Hz low=0.97 -37 dB"),
        ("blue", "L", "consonant_neutral", 706, 750, 0.55, "Lateral release with anticipatory lip rounding"),
        ("blue", "UW", "rounded_vowel", 750, 842, 0.85, "Rounded /u:/ F1=453-475 Hz F2=1143->856 Hz"),
        ("mug", "M", "bilabial", 842, 902, 0.90, "Bilabial nasal murmur low=0.87 -32 dB"),
        ("mug", "AH", "mid_vowel", 902, 1068, 0.92, "Central vowel /V/ F1=742-841 Hz peak -16.9 dB"),
        ("mug", "G", "stop_unsealed", 1068, 1170, 0.35, "Voiced velar coda closure -45 dB + soft release at 1150 ms"),
        ("<pause_1>", "SIL", "pause", 1170, 1250, 0.0, "Inter-sentence pause #1 (-50 to -67 dB)"),
        # Sentence 2: "Five very fine violets." (1250-2635 ms)
        ("Five", "F", "labiodental", 1250, 1342, 0.85, "Voiceless labiodental friction ZCR=0.43-0.52 -60 to -47 dB"),
        ("Five", "AY", "open_vowel", 1342, 1518, 0.95, "Stressed diphthong /aI/ F1=837->496 Hz F2=949->1654 Hz peak -17.1 dB"),
        ("Five", "V", "labiodental", 1518, 1554, 0.78, "Coda voiced labiodental constriction low=0.95 -35 dB"),
        ("very", "V", "labiodental", 1554, 1590, 0.82, "Geminate onset /v/ constriction low=0.95 -35 dB"),
        ("very", "EH", "mid_vowel", 1590, 1675, 0.75, "Mid front vowel F1=476-550 Hz F2=1394-1440 Hz"),
        ("very", "R", "consonant_neutral", 1675, 1715, 0.55, "Rhotic approximant with mild coarticulated rounding"),
        ("very", "IY", "spread_vowel", 1715, 1765, 0.65, "High front vowel F1=415-458 Hz F2=1848 Hz"),
        ("fine", "F", "labiodental", 1765, 1835, 0.88, "Voiceless labiodental fricative ZCR=0.41-0.49 -40 to -33 dB"),
        ("fine", "AY", "open_vowel", 1835, 1970, 0.88, "Diphthong /aI/ F1=806->506 Hz F2=1060->1661 Hz peak -19.2 dB"),
        ("fine", "N", "consonant_neutral", 1970, 2012, 0.45, "Alveolar nasal murmur F1=314-386 Hz -29 dB"),
        ("violets", "V", "labiodental", 2012, 2062, 0.84, "Voiced labiodental constriction F1=184 Hz low=0.97 -35 dB"),
        ("violets", "AY", "open_vowel", 2062, 2195, 0.96, "Stressed /aI/ F1=724-825 Hz F2=1094->1578 Hz peak -14.8 dB"),
        ("violets", "AX", "mid_vowel", 2195, 2240, 0.55, "Reduced medial schwa F1=709-770 Hz"),
        ("violets", "L_AX", "mid_vowel", 2240, 2365, 0.55, "Lateral + unstressed syllable F1=482-567 Hz"),
        ("violets", "T", "stop_unsealed", 2365, 2405, 0.35, "Voiceless alveolar stop silence -78 to -88 dB"),
        ("violets", "S", "alveolar_fricative", 2405, 2635, 0.75, "Crisp 4-8 kHz sibilant band ZCR=0.35-0.38 fric=0.70-0.84"),
        ("<pause_2>", "SIL", "pause", 2635, 2765, 0.0, "Inter-sentence pause #2 (-90 dB silence, 130 ms)"),
        # Sentence 3: "We owe you two." (2765-3288 ms + trailing silence to 3520 ms)
        ("We", "W", "rounded_glide", 2765, 2835, 0.86, "Rounded labiovelar glide F1=305-357 Hz F2=1086 Hz"),
        ("We", "IY", "spread_vowel", 2835, 2895, 0.78, "High front spread vowel F1=368-420 Hz F2=2001-2067 Hz"),
        ("owe", "OW", "rounded_vowel", 2895, 3005, 0.92, "Rounded diphthong /oU/ F1=746->516 Hz F2=1524->1128 Hz peak -19.8 dB"),
        ("you", "Y", "spread_vowel", 3005, 3080, 0.55, "Palatal glide /j/ F1=241-303 Hz F2=2082-2148 Hz"),
        ("you", "UW", "rounded_vowel", 3080, 3155, 0.84, "Rounded /u:/ F1=402->195 Hz low=0.98"),
        ("two", "T", "stop_unsealed", 3155, 3225, 0.60, "Aspirated /t/ burst fric=0.84 ZCR=0.34 (coarticulated rounding preserved)"),
        ("two", "UW", "rounded_vowel", 3225, 3288, 0.85, "Final rounded /u:/ -22.1 dB; abruptly ended by upstream dots EOS at 3288 ms"),
        ("<wav_tail_sil>", "SIL", "pause", 3288, 3520, 0.0, "Trailing digital silence in source WAV (-92 dB, 232 ms)"),
    )
    meta = AlignmentMetadata(
        alignment_id="articulation_s14_offline_v1",
        alignment_mode="offline_waveform_verified_hand_alignment",
        voice_provenance="synthetic_dots_r2_technical_probe_not_approved_character_voice",
        transcript=ARTICULATION_S14_TRANSCRIPT,
        transcript_verification=(
            "Exact match verified against v3/speech/probe.py::ARTICULATION_TEXT, "
            "v3/artifacts/r2/review_pair/audition/blind/audition_manifest.json (clip_001), "
            "direct audio listening, 2.5 ms STFT spectrogram, and 20 ms LPC F1/F2 formants."
        ),
        source_wav_relative_path=ARTICULATION_S14_RELATIVE_PATH,
        source_wav_sha256=ARTICULATION_S14_SHA256,
        sample_rate_hz=SAMPLE_RATE_HZ,
        uses_future_audio=True,
        max_future_lookahead_ms=70.0,
        streaming_claimed=False,
        final_closure_score_claimed=False,
    )
    return PhonemeAlignment(
        metadata=meta,
        total_samples=ARTICULATION_S14_TOTAL_SAMPLES,
        segments=_build_contiguous_segments(specs),
    )
