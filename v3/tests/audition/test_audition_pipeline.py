"""Offline CPU integration tests for the V3 blind voice audition runner and blind pack."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.speech.audition import (
    DEFAULT_EVALUATION_LINES,
    DEFAULT_VOICE_DIRECTIONS,
    REFERENCE_PROMPT_TEXT,
    main,
    run_voice_audition,
)
from v3.speech.audition_diagnostics import verify_blind_pack_hygiene
from v3.speech.dots import DotsFixtureBackend


def test_audition_specs_are_disjoint_and_cover_required_categories() -> None:
    categories = {line.category for line in DEFAULT_EVALUATION_LINES}
    assert categories == {
        "quiet_aside",
        "correction",
        "numbers",
        "extended_explanation",
        "restart",
    }
    assert len(DEFAULT_VOICE_DIRECTIONS) >= 3
    assert len({d.direction_id for d in DEFAULT_VOICE_DIRECTIONS}) == len(DEFAULT_VOICE_DIRECTIONS)
    assert len({d.design_seed for d in DEFAULT_VOICE_DIRECTIONS}) == len(DEFAULT_VOICE_DIRECTIONS)

    for line in DEFAULT_EVALUATION_LINES:
        assert line.text != REFERENCE_PROMPT_TEXT
        assert "".join(delta for delta, _ in line.paced_deltas) == line.text
        assert len(line.paced_deltas) >= 8


def test_fixture_voice_audition_end_to_end_cpu(tmp_path: Path) -> None:
    refs_dir = tmp_path / "refs"
    out_dir = tmp_path / "pilot"
    backend = DotsFixtureBackend()

    result = run_voice_audition(
        backend,
        output_dir=out_dir,
        references_dir=refs_dir,
        run_id="cpu_fixture_check",
        pace_scale=0.0,
        skip_asr=True,
        blind_seed=12345,
    )

    assert result["trace_kind"] == "synthetic_fixture"
    assert result["blind_hygiene_ok"] is True

    blind_dir = out_dir / "blind"
    private_dir = out_dir / "private"
    assert blind_dir.is_dir()
    assert private_dir.is_dir()

    # Blind pack must pass strict leakage + WAV integrity verification
    hygiene = verify_blind_pack_hygiene(blind_dir)
    assert hygiene["ok"] is True
    expected_part1 = len(DEFAULT_VOICE_DIRECTIONS) * len(DEFAULT_EVALUATION_LINES)
    expected_part2_wavs = expected_part1 * 2
    assert hygiene["wav_count"] == expected_part1 + expected_part2_wavs

    # Private key must live strictly outside blind/
    key_path = private_dir / "condition_key.json"
    assert key_path.is_file()
    assert not (blind_dir / "condition_key.json").exists()

    # Verify manifest, listener form, and CSV template completeness
    manifest = json.loads((blind_dir / "blind_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "blind_listening_open_no_winner_declared"
    assert len(manifest["part1_voice_candidates"]["voice_codes"]) == len(DEFAULT_VOICE_DIRECTIONS)
    assert len(manifest["part1_voice_candidates"]["clips"]) == expected_part1
    assert len(manifest["part2_delivery_ab_pairs"]) == expected_part1

    for clip in manifest["part1_voice_candidates"]["clips"]:
        assert (blind_dir / clip["wav_rel_path"]).is_file()
    for pair in manifest["part2_delivery_ab_pairs"]:
        assert (blind_dir / pair["sample_x_rel_path"]).is_file()
        assert (blind_dir / pair["sample_y_rel_path"]).is_file()

    assert (blind_dir / "blind_listener_form.md").is_file()
    with (blind_dir / "blind_ratings_template.csv").open("r", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == expected_part1 * 2

    # Verify both fulltext and paced incremental modes are represented in every A/B pair
    key = json.loads(key_path.read_text(encoding="utf-8"))
    for pair_key in key["part2_ab_pairs"]:
        assert {pair_key["sample_x_mode"], pair_key["sample_y_mode"]} == {
            "fulltext_paired",
            "paced_incremental_paired",
        }

    # Verify diagnostics prove incremental emission before last delta & zero prefix violations
    diag = json.loads((private_dir / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["human_preference_status"] == "open_pending_blind_human_review"
    inc_sum = diag["summary_by_delivery_mode"]["paced_incremental_paired"]
    assert inc_sum["clip_count"] == expected_part1
    assert inc_sum["prefix_stability_violations_total"] == 0
    assert inc_sum["clips_emitting_useful_speech_before_last_delta"] == expected_part1

    # Verify canonical R0 events.jsonl validates cleanly
    events_path = private_dir / "events.jsonl"
    assert events_path.is_file()
    events = read_jsonl(events_path)
    assert len(events) > 0
    # Re-validate with R0 schema
    from v3.eval.schema import TraceEvent

    parsed_events = [TraceEvent(**row) for row in events]
    assert validate_trace_events(parsed_events).ok is True


def test_cli_fixture_entrypoint_reproducible(tmp_path: Path) -> None:
    rc = main(
        [
            "--backend",
            "fixture",
            "--skip-asr",
            "--pace-scale",
            "0",
            "--run-id",
            "cli_smoke",
            "--references-dir",
            str(tmp_path / "refs"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "out" / "blind" / "blind_manifest.json").is_file()
    assert (tmp_path / "out" / "private" / "run_provenance.json").is_file()
    assert (tmp_path / "refs" / "manifest.json").is_file()
