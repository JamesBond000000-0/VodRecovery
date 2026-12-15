import pytest

import twitch_transcribe as tt


@pytest.mark.parametrize("seconds, expected", [
    (0, "00:00:00"),
    (59.9, "00:00:59"),
    (61, "00:01:01"),
    (3661, "01:01:01"),
    (100 * 3600 + 61, "100:01:01"),
])
def test_format_hms(seconds, expected):
    assert tt.format_hms(seconds) == expected


@pytest.mark.parametrize("seconds, expected", [
    (0, "00:00:00,000"),
    (12.34, "00:00:12,340"),
    (3661.007, "01:01:01,007"),
])
def test_format_srt_timestamp(seconds, expected):
    assert tt.format_srt_timestamp(seconds) == expected


def test_build_txt_and_srt():
    segments = [
        {"index": 0, "start": 12.34, "end": 30.0, "text": "こんにちは"},
        {"index": 1, "start": 30.0, "end": 45.5, "text": "世界"},
    ]
    assert tt.build_txt(segments) == "[00:00:12] こんにちは\n[00:00:30] 世界\n"
    srt = tt.build_srt(segments)
    assert "1\n00:00:12,340 --> 00:00:30,000\nこんにちは\n" in srt
    assert "2\n00:00:30,000 --> 00:00:45,500\n世界\n" in srt
