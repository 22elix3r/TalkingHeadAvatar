"""Offline CPU tests for incremental UTF-8 text feeding, revisable suffix, and BPE prefix stability."""

from __future__ import annotations

import random

import pytest

from v3.speech.dots import SimpleFixtureTokenizer
from v3.speech.text_stream import IncrementalTextFeeder


@pytest.mark.parametrize(
    "text",
    [
        "We could plan a quiet stargazing evening outside town on Thursday.",
        "Read this back as a price and a time: $12.50 at 3:15 p.m. sharp.",
        "Dr. Reed met Mr. Chen at St. James Ave. in the U.S. at 9:30 a.m. yesterday.",
        "Wait... don't book anything! Just help me choose—okay?",
        "Café naïve résumé: Bob packed my blue mug.",
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
def test_prefix_stability_across_arbitrary_utf8_splits(text: str, chunk_size: int) -> None:
    tok = SimpleFixtureTokenizer()
    expected_tokens = tok.encode(text, add_special_tokens=False)

    feeder = IncrementalTextFeeder(tok, holdback_tokens=1)
    emitted: list[int] = []
    for i in range(0, len(text), chunk_size):
        res = feeder.push_text(text[i : i + chunk_size])
        emitted.extend(res.new_token_ids)
        # Every already-emitted token must remain an exact prefix of full encoding
        assert expected_tokens[: len(emitted)] == emitted

    final_res = feeder.finish()
    emitted.extend(final_res.new_token_ids)
    assert final_res.prefix_stable
    assert final_res.retracted_count == 0
    assert feeder.stability_violations == 0
    assert feeder.committed_text == text
    assert feeder.pending_suffix == ""
    assert emitted == expected_tokens


def test_revisable_suffix_holds_incomplete_prices_times_and_abbreviations() -> None:
    tok = SimpleFixtureTokenizer()
    feeder = IncrementalTextFeeder(tok, holdback_tokens=1)

    r1 = feeder.push_text("The price is $12")
    assert "$12" in r1.pending_suffix

    r2 = feeder.push_text(".50 at 3:15 ")
    assert "3:15" in r2.pending_suffix

    r3 = feeder.push_text("p.m.")
    assert "p.m." in r3.pending_suffix

    r4 = feeder.push_text(" for Dr.")
    assert "Dr." in r4.pending_suffix

    r5 = feeder.push_text(" Reed tonight.")
    final = feeder.finish()
    full = "The price is $12.50 at 3:15 p.m. for Dr. Reed tonight."
    assert feeder.committed_text == full
    assert final.prefix_stable
    assert list(feeder.emitted_token_ids) == tok.encode(full, add_special_tokens=False)


def test_random_irregular_splits_preserve_prefix_stability() -> None:
    tok = SimpleFixtureTokenizer()
    text = "I never said she took the bike. The receipt said $12.50 at 3:15 p.m., Dr. Lee!"
    expected = tok.encode(text, add_special_tokens=False)
    rng = random.Random(12345)

    for _ in range(10):
        feeder = IncrementalTextFeeder(tok, holdback_tokens=1)
        pos = 0
        emitted: list[int] = []
        while pos < len(text):
            step = rng.randint(1, 5)
            res = feeder.push_text(text[pos : pos + step])
            emitted.extend(res.new_token_ids)
            pos += step
        fin = feeder.finish()
        emitted.extend(fin.new_token_ids)
        assert emitted == expected
        assert feeder.stability_violations == 0


def test_feeder_rejects_foreign_token_ids_and_post_finish_pushes() -> None:
    tok = SimpleFixtureTokenizer()
    feeder = IncrementalTextFeeder(tok)
    with pytest.raises(TypeError):
        feeder.push_text([101, 102])  # type: ignore[arg-type]
    feeder.push_text("Hello world.")
    feeder.finish()
    with pytest.raises(RuntimeError):
        feeder.push_text(" more")
    with pytest.raises(RuntimeError):
        feeder.finish()
