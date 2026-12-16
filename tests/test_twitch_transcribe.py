import numpy as np
import pytest
from types import SimpleNamespace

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


def test_wav_roundtrip(tmp_path):
    path = tmp_path / "a.wav"
    samples = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    tt.write_wav(path, samples)
    loaded = tt.read_wav_samples(path)
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, samples, atol=1e-4)


def test_vad_silence_only():
    assert tt.detect_speech_segments(np.zeros(16000 * 3, dtype=np.float32)) == []


def test_vad_finds_tone():
    samples = np.concatenate([
        np.zeros(16000, dtype=np.float32),
        (0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32),
        np.zeros(16000, dtype=np.float32),
    ])
    segments = tt.detect_speech_segments(samples)
    assert len(segments) == 1
    start, end = segments[0]
    assert start <= 1.0 and end >= 2.0


def test_vad_splits_long_audio_at_max_50s():
    samples = (0.5 * np.sin(2 * np.pi * 440 * np.arange(16000 * 60) / 16000)).astype(np.float32)
    segments = tt.detect_speech_segments(samples)
    assert len(segments) >= 2
    assert all(end - start <= 50.0 + 1e-6 for start, end in segments)
    assert sum(end - start for start, end in segments) >= 58.0


def test_parse_hls_playlist():
    text = "\n".join([
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        "#EXT-X-TARGETDURATION:6",
        "#EXT-X-MAP:URI=\"init.mp4\"",
        "#EXTINF:4.0,",
        "seg0.ts",
        "#EXTINF:6.0,",
        "https://example.com/seg1.ts",
    ])
    header, segments = tt.parse_hls_playlist(text)
    assert "#EXTM3U" in header
    assert "#EXT-X-MAP:URI=\"init.mp4\"" in header
    assert segments == [(4.0, "seg0.ts"), (6.0, "https://example.com/seg1.ts")]


def test_plan_timeline_groups_runs_and_fills_gaps():
    segments = [(2.0, "a"), (3.0, "b"), (4.0, "c"), (5.0, "d"), (6.0, "e")]
    valid = [True, False, True, True, False]
    plan = tt.plan_timeline(segments, valid)
    assert plan == [
        {"kind": "audio", "uris": ["a"]},
        {"kind": "silence", "duration": 3.0},
        {"kind": "audio", "uris": ["c", "d"]},
        {"kind": "silence", "duration": 6.0},
    ]


def test_assemble_pcm_preserves_timeline():
    plan = [
        {"kind": "audio", "uris": ["a", "b"]},
        {"kind": "silence", "duration": 1.0},
        {"kind": "audio", "uris": ["c"]},
    ]
    decode_run = lambda uris: np.full(len(uris) * 100, 0.25, dtype=np.float32)
    make_silence = lambda seconds: np.zeros(int(seconds * tt.SAMPLE_RATE), dtype=np.float32)
    pcm = tt.assemble_pcm(plan, decode_run, make_silence)
    assert len(pcm) == 200 + tt.SAMPLE_RATE + 100
    assert np.allclose(pcm[200:200 + tt.SAMPLE_RATE], 0.0)
    assert np.allclose(pcm[200 + tt.SAMPLE_RATE:], 0.25)


def test_checkpoint_resume_and_outputs(tmp_path):
    identity = {"vod_id": "123", "model": "kanaria-v1.0", "encoder": "q8"}
    cp = tt.Checkpoint(tmp_path, identity)
    cp.append({"index": 0, "start": 0.0, "end": 10.0, "text": "一つ目"})
    cp.append({"index": 1, "start": 10.0, "end": 20.0, "text": "二つ目"})

    cp2 = tt.Checkpoint(tmp_path, identity)
    assert cp2.same_source(identity) is True
    done = cp2.load()
    assert sorted(done) == [0, 1]
    txt, srt = cp2.write_outputs()
    assert "[00:00:00] 一つ目" in txt.read_text(encoding="utf-8")
    assert "二つ目" in srt.read_text(encoding="utf-8")

    cp2.append({"index": 2, "start": 20.0, "end": 30.0, "text": "三つ目"})
    cp2.write_outputs()
    assert txt.read_text(encoding="utf-8").count("\n") == 3


def test_checkpoint_ignores_malformed_last_line_and_other_source(tmp_path):
    identity = {"vod_id": "123"}
    cp = tt.Checkpoint(tmp_path, identity)
    cp.append({"index": 0, "start": 0.0, "end": 1.0, "text": "ok"})
    with open(tmp_path / "segments.jsonl", "a", encoding="utf-8") as f:
        f.write('{"index": 1, "start": 1.0')

    assert sorted(tt.Checkpoint(tmp_path, identity).load()) == [0]
    assert tt.Checkpoint(tmp_path, identity).same_source({"vod_id": "999"}) is False


def test_select_stream_interactive_paging():
    streams = [{"stream_id": str(i), "dt_utc": "2026-12-01 00:00:00", "title": f"t{i}", "duration": 1.0} for i in range(12)]
    answers = iter(["n", "1", ""])
    picked = tt.select_stream_interactive(streams, input_fn=lambda prompt="": next(answers))
    assert picked["stream_id"] == "10"


def test_get_stream_metadata_by_id():
    fake = SimpleNamespace(fetch_twitch_data=lambda vod_id: {
        "data": {"video": {"createdAt": "2026-12-01T10:00:00Z", "owner": {"login": "SomeStreamer"}}}
    })
    assert tt.get_stream_metadata_by_id(fake, "123") == ("somestreamer", "2026-12-01 10:00:00")


def test_pick_audio_quality_prefers_audio_only():
    fake = SimpleNamespace(detect_m3u8_quality=lambda url: "720p60")
    seen = []
    def available(url):
        seen.append(url)
        return "audio_only" in url
    result = tt.pick_audio_quality(fake, "https://cdn/x/720p60/index-dvr.m3u8", available)
    assert "/audio_only/" in result
    assert len(seen) == 1


def test_find_vod_recovery_file_prefers_main_script(tmp_path):
    assert tt.find_vod_recovery_file(tmp_path) is None
    (tmp_path / "vod_recovery-fork2.py").write_text("", encoding="utf-8")
    assert tt.find_vod_recovery_file(tmp_path).name == "vod_recovery-fork2.py"
    (tmp_path / "vod_recovery.py").write_text("", encoding="utf-8")
    assert tt.find_vod_recovery_file(tmp_path).name == "vod_recovery.py"


def test_load_vod_recovery_module_sets_noninteractive_flags(tmp_path):
    path = tmp_path / "fake_vod.py"
    path.write_text("CLI_MODE = False\nBULK_RECOVERY_MODE = False\n", encoding="utf-8")
    module = tt.load_vod_recovery_module(path)
    assert module.CLI_MODE is True
    assert module.BULK_RECOVERY_MODE is True


def test_list_recent_streams_handles_none():
    fake = SimpleNamespace(fetch_recent_streams_api=lambda name: None)
    assert tt.list_recent_streams(fake, "someone") == []


def test_write_local_playlist_and_unmute(tmp_path):
    written = tmp_path / "streamer_123.m3u8"
    calls = {"unmute": 0}
    def get_all_playlist_segments(url):
        written.write_text("#EXTM3U\n#EXTINF:1,\nu1\n", encoding="utf-8")
        return ["u1"]
    fake = SimpleNamespace(
        get_all_playlist_segments=get_all_playlist_segments,
        get_vod_filepath=lambda s, v: str(written),
        parse_streamer_from_m3u8_link=lambda u: "streamer",
        parse_video_id_from_m3u8_link=lambda u: "123",
        is_video_muted=lambda u: True,
        unmute_vod=lambda u: calls.__setitem__("unmute", calls["unmute"] + 1),
        get_default_directory=lambda: str(tmp_path),
    )
    path = tt.unmute_if_needed(fake, "https://cdn/x/index-dvr.m3u8", tmp_path)
    assert path == written
    assert calls["unmute"] == 1


def test_decode_playlist_text_fills_missing_segments():
    text = "#EXTM3U\n#EXTINF:2.0,\na\n#EXTINF:3.0,\nb\n#EXTINF:4.0,\nc\n"
    decode_run = lambda header, uris: np.full(len(uris) * 160, 0.5, dtype=np.float32)
    samples, stats = tt.decode_playlist_text(
        text,
        validate=lambda uris: ["a", "c"],
        decode_run=decode_run,
    )
    assert stats["missing"] == 1
    assert len(samples) == 160 * 2 + int(3.0 * tt.SAMPLE_RATE)


def test_build_ffmpeg_command(tmp_path):
    cmd = tt.build_ffmpeg_command("ffmpeg", tmp_path / "p.m3u8", tmp_path / "o.wav")
    assert cmd[0] == "ffmpeg"
    assert "-vn" in cmd and "16000" in cmd and "-nostdin" in cmd


def test_clean_token_text():
    assert tt.clean_token_text(["▁こんにちは", "▁世界", "。"]) == "こんにちは 世界。"


def test_greedy_decode_uses_blank_and_context():
    id_to_token = {0: "<blank>", 1: "▁あ", 2: "い"}
    joiner_outputs = iter([
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ])
    joiner_fn = lambda enc, dec: next(joiner_outputs)
    decoder_fn = lambda ctx: np.array([[ctx[0, 1], 0]])
    text = tt.greedy_decode(np.zeros((1, 3, 4), dtype=np.float32), 3, decoder_fn, joiner_fn, id_to_token)
    assert text == "あい"


def test_ensure_model_files_patterns(tmp_path, monkeypatch):
    calls = {}
    def fake_download(**kwargs):
        calls.update(kwargs)
        return str(tmp_path / "kanaria")
    monkeypatch.setattr(tt, "snapshot_download", fake_download)
    out = tt.ensure_model_files(tmp_path / "kanaria", "q8")
    assert out == tmp_path / "kanaria" / "onnx" / "v1_0"
    assert "onnx/v1_0/encoder.q8.onnx" in calls["allow_patterns"]
    assert calls["revision"] == "v1.0"


def test_compute_fbank_shape():
    pytest.importorskip("kaldi_native_fbank")
    features = tt.compute_fbank(np.zeros(16000, dtype=np.float32))
    assert features.shape == (100, 80)


class FakeASR:
    def __init__(self):
        self.seen = []

    def transcribe(self, samples):
        self.seen.append(len(samples))
        return f"text{len(self.seen)}"


def test_transcribe_segments_resumes(tmp_path):
    cp = tt.Checkpoint(tmp_path, {"vod_id": "1"})
    cp.append({"index": 0, "start": 0.0, "end": 1.0, "text": "done"})
    segments = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    asr = FakeASR()
    processed = tt.transcribe_segments(np.zeros(3 * tt.SAMPLE_RATE, dtype=np.float32), segments, asr, cp, progress=lambda *a: None)
    assert processed == 2
    assert len(asr.seen) == 2
    assert sorted(cp.load()) == [0, 1, 2]


def test_build_arg_parser_defaults():
    args = tt.build_arg_parser().parse_args([])
    assert args.output == "transcripts"
    assert args.encoder == "q8"
    assert args.max_segment == 50.0
    assert args.keep_audio is False


def test_finalize_audio_only_deletes_on_success(tmp_path):
    audio = tmp_path / "audio.wav"
    playlist = tmp_path / "streamer_123.m3u8"
    audio.write_bytes(b"x")
    playlist.write_text("#EXTM3U", encoding="utf-8")

    tt.finalize_audio(tmp_path, success=False, keep_audio=False)
    assert audio.exists() and playlist.exists()

    tt.finalize_audio(tmp_path, success=True, keep_audio=True)
    assert audio.exists()

    tt.finalize_audio(tmp_path, success=True, keep_audio=False)
    assert not audio.exists() and not playlist.exists()


def test_resolve_inputs_direct_m3u8():
    args = tt.build_arg_parser().parse_args(["--m3u8", "https://cdn/x/index-dvr.m3u8"])
    result = tt.resolve_inputs(args, module=None, input_fn=lambda p="": "")
    assert result["m3u8"] == "https://cdn/x/index-dvr.m3u8"


def test_resolve_inputs_vod_id_metadata():
    fake = SimpleNamespace(fetch_twitch_data=lambda vid: {
        "data": {"video": {"createdAt": "2026-12-01T10:00:00Z", "owner": {"login": "SomeStreamer"}}}
    })
    args = tt.build_arg_parser().parse_args(["--vod-id", "123"])
    result = tt.resolve_inputs(args, fake, input_fn=lambda p="": "")
    assert result["streamer"] == "somestreamer"
    assert result["timestamp"] == "2026-12-01 10:00:00"


def _make_hls_fixture(directory):
    import subprocess
    segment = directory / "seg0.ts"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:a", "aac", "-f", "mpegts", str(segment)],
        capture_output=True, check=True,
    )
    playlist = directory / "index.m3u8"
    playlist.write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXTINF:1.0,\nseg0.ts\n#EXT-X-ENDLIST\n",
        encoding="utf-8",
    )
    return playlist


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_run_ffmpeg_decode_decodes_real_hls(tmp_path):
    playlist = _make_hls_fixture(tmp_path)
    header, segments = tt.parse_hls_playlist(playlist.read_text(encoding="utf-8"))
    fake = SimpleNamespace(get_ffmpeg_path=lambda: "ffmpeg")
    samples = tt.run_ffmpeg_decode(fake, header, segments, tmp_path)
    assert len(samples) > 0


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_decode_remote_m3u8_to_wav(tmp_path):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import functools
    import threading

    _make_hls_fixture(tmp_path)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/index.m3u8"
        out = tmp_path / "out.wav"
        tt.decode_remote_m3u8_to_wav(url, out)
        assert len(tt.read_wav_samples(out)) > 0
    finally:
        server.shutdown()
        server.server_close()


def test_checkpoint_identity_mismatch_detected(tmp_path):
    first = {"vod_id": "123", "vad": {"max_segment": 50.0}}
    cp = tt.Checkpoint(tmp_path, first)
    cp.append({"index": 0, "start": 0.0, "end": 1.0, "text": "x"})
    other = {"vod_id": "123", "vad": {"max_segment": 25.0}}
    cp2 = tt.Checkpoint(tmp_path, other)
    assert cp2.same_source(other) is False
    cp2.note_audio_length(12.5)
    import json
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["audio_length"] == 12.5
    assert meta["identity"] == first


def test_decode_playlist_text_raises_when_all_missing():
    text = "#EXTM3U\n#EXTINF:2.0,\na\n"
    with pytest.raises(RuntimeError):
        tt.decode_playlist_text(text, validate=lambda uris: [], decode_run=lambda h, s: np.zeros(1, dtype=np.float32))


def test_decode_hls_to_wav_rejects_all_silence(tmp_path, monkeypatch):
    playlist = tmp_path / "index.m3u8"
    playlist.write_text("#EXTM3U\n#EXTINF:1.0,\nseg0.ts\n", encoding="utf-8")

    async def validate(uris):
        return uris

    fake = SimpleNamespace(validate_playlist_segments=validate)
    monkeypatch.setattr(tt, "run_ffmpeg_decode", lambda *a, **k: np.zeros(16000, dtype=np.float32))
    out = tmp_path / "audio.wav"
    with pytest.raises(RuntimeError):
        tt.decode_hls_to_wav(fake, playlist, out, validate=True, workdir=tmp_path)
    assert not out.exists()


def test_redirect_default_directory_restores(tmp_path):
    fake = SimpleNamespace(get_default_directory=lambda: "orig")
    with tt.redirect_default_directory(fake, tmp_path):
        assert fake.get_default_directory() == str(tmp_path)
    assert fake.get_default_directory() == "orig"


def test_max_segment_must_be_positive_and_at_most_60():
    with pytest.raises(SystemExit):
        tt.build_arg_parser().parse_args(["--max-segment", "0"])
    with pytest.raises(SystemExit):
        tt.build_arg_parser().parse_args(["--max-segment", "61"])



def test_resolve_m3u8_url_prefers_vod_metadata():
    fake = SimpleNamespace(
        get_vod_or_highlight_url=lambda vid: ("https://cdn/x/chunked/index-dvr.m3u8", "t", None),
        run_vod_recovery=lambda *a: "https://cdn/y/index-dvr.m3u8",
    )
    assert tt.resolve_m3u8_url(fake, "s", "1", "2026-01-01 00:00:00") == "https://cdn/x/chunked/index-dvr.m3u8"


def test_resolve_m3u8_url_falls_back_to_search():
    fake = SimpleNamespace(
        get_vod_or_highlight_url=lambda vid: (None, None, None),
        run_vod_recovery=lambda *a: "https://cdn/y/index-dvr.m3u8",
    )
    assert tt.resolve_m3u8_url(fake, "s", "1", "2026-01-01 00:00:00") == "https://cdn/y/index-dvr.m3u8"


class FakeSileroSession:
    def run(self, output_names, feeds):
        chunk = feeds["input"][0]
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        prob = 0.9 if rms > 0.1 else 0.01
        return [np.array([[prob]], dtype=np.float32), feeds["state"]]


def test_silero_probabilities_with_fake_session():
    samples = np.concatenate([
        np.zeros(16000, dtype=np.float32),
        np.full(16000, 0.5, dtype=np.float32),
    ])
    probs = tt.silero_probabilities(samples, FakeSileroSession())
    assert probs.ndim == 1
    assert probs.size == len(samples) // tt.SILERO_WINDOW
    assert probs[:10].max() < 0.5
    assert probs[-10:].min() > 0.5


def test_detect_speech_segments_silero_finds_tone():
    samples = np.concatenate([
        np.zeros(16000, dtype=np.float32),
        np.full(16000, 0.5, dtype=np.float32),
        np.zeros(16000, dtype=np.float32),
    ])
    segments = tt.detect_speech_segments_silero(samples, FakeSileroSession())
    assert len(segments) == 1
    start, end = segments[0]
    assert start <= 1.0 and end >= 2.0


def test_summarize_and_compare_vad_segments():
    energy = [(0.0, 10.0), (20.0, 30.0)]
    silero = [(5.0, 25.0)]
    summary = tt.summarize_segments(energy)
    assert summary["count"] == 2
    assert summary["speech_seconds"] == 20.0
    comparison = tt.compare_vad_segments(energy, silero)
    assert comparison["overlap_seconds"] == 10.0
    assert comparison["union_seconds"] == 30.0
    assert abs(comparison["jaccard"] - 10.0 / 30.0) < 1e-9


def test_compare_transcripts_bins():
    energy = [{"start": 0.0, "end": 5.0, "text": "こんにちは"}, {"start": 31.0, "end": 33.0, "text": "世界"}]
    silero = [{"start": 1.0, "end": 4.0, "text": "こんにちは"}, {"start": 32.0, "end": 35.0, "text": "世界"}]
    result = tt.compare_transcripts(energy, silero, bin_seconds=30.0)
    assert result["bins"] == 2
    assert result["exact_match_rate"] == 1.0


def test_build_arg_parser_vad_options():
    parser = tt.build_arg_parser()
    assert parser.parse_args([]).vad == "energy"
    assert parser.parse_args(["--vad", "silero"]).vad == "silero"
    assert parser.parse_args(["--compare-vad"]).compare_vad is True


def test_silero_probabilities_uses_context():
    class RecordingSession:
        def __init__(self):
            self.lengths = []

        def run(self, output_names, feeds):
            self.lengths.append(feeds["input"].shape[1])
            return [np.array([[0.1]], dtype=np.float32), feeds["state"]]

    session = RecordingSession()
    tt.silero_probabilities(np.zeros(16000 * 2, dtype=np.float32), session)
    assert session.lengths[0] == tt.SILERO_WINDOW
    assert session.lengths[1] == tt.SILERO_WINDOW + 64


def test_list_recent_streams_merges_vodvod_and_gql():
    fake = SimpleNamespace(
        fetch_vod_vod_streams=lambda name: [{"stream_id": "A", "dt_utc": "2026-12-16 01:57:37", "title": "vod"}],
        fetch_recent_streams_api=lambda name: [{"stream_id": "A", "dt_utc": "2026-12-16 01:57:37", "title": "gql"}],
        merge_api_and_vod_streams=lambda api, vod: [{**api[0], **vod[0]}] if api and vod else (api or vod),
    )
    streams = tt.list_recent_streams(fake, "someone")
    assert streams[0]["title"] == "vod"


def test_resolve_inputs_vod_id_from_vodvod_list():
    fake = SimpleNamespace(
        fetch_twitch_data=lambda vid: None,
        fetch_vod_vod_streams=lambda name: [{"stream_id": "316863905778", "dt_utc": "2026-12-16 01:57:37", "title": "t"}],
        fetch_recent_streams_api=lambda name: None,
    )
    args = tt.build_arg_parser().parse_args(["twitchreo", "--vod-id", "316863905778"])
    result = tt.resolve_inputs(args, fake, input_fn=lambda p="": "")
    assert result["timestamp"] == "2026-12-16 01:57:37"
    assert result["streamer"] == "twitchreo"


class FakeFireRedVad:
    def segment(self, path):
        return iter([(1.0, 2.0), (2.0, 2.05), (10.0, 70.0)])


def test_detect_speech_segments_firered_filters_and_splits(tmp_path):
    segments = tt.detect_speech_segments_firered(
        np.zeros(16000 * 80, dtype=np.float32), FakeFireRedVad(), workdir=tmp_path
    )
    assert (1.0, 2.0) in segments
    assert all(end - start >= tt.MIN_SEGMENT_SECONDS for start, end in segments)
    assert all(end - start <= 50.0 + 1e-6 for start, end in segments)
    assert not list(tmp_path.glob("*.wav"))


def test_load_firered_vad(monkeypatch):
    monkeypatch.setattr(tt, "onnx_asr", SimpleNamespace(load_vad=lambda name: f"vad:{name}"))
    assert tt.load_firered_vad() == "vad:firered-vad"


def test_compare_vad_segments_multi():
    result = tt.compare_vad_segments_multi({
        "energy": [(0.0, 10.0)],
        "silero": [(5.0, 15.0)],
        "firered": [(0.0, 5.0)],
    })
    assert result["summaries"]["energy"]["speech_seconds"] == 10.0
    assert result["pairwise"]["energy|silero"]["overlap_seconds"] == 5.0
    assert result["pairwise"]["energy|silero"]["union_seconds"] == 15.0
    assert abs(result["pairwise"]["energy|firered"]["jaccard"] - 0.5) < 1e-9


def test_compare_transcripts_multi():
    energy = [{"start": 0.0, "end": 5.0, "text": "あ"}]
    silero = [{"start": 0.0, "end": 5.0, "text": "あ"}]
    firered = [{"start": 0.0, "end": 5.0, "text": "い"}]
    result = tt.compare_transcripts_multi({"energy": energy, "silero": silero, "firered": firered})
    assert result["bins"] == 1
    assert result["pairwise"]["energy|silero"]["exact_match_rate"] == 1.0
    assert result["pairwise"]["energy|firered"]["exact_match_rate"] == 0.0
