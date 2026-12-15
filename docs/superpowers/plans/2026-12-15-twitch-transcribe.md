# Twitch 文字起こしツール Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Twitch の過去配信を選び、音声のみ取得 → 16 kHz mono → エネルギー VAD → Kanaria ONNX で区間ごとに文字起こしし、`[HH:MM:SS]` テキストと SRT をチェックポイント付きで出力する独立スクリプトを作る。

**Architecture:** 単一ファイル `twitch_transcribe.py`。VodRecovery(`vod_recovery.py` → 無ければ `vod_recovery-fork2.py`)を `importlib` で読み込み、配信一覧・m3u8 解決・unmute・セグメント検証だけを再利用する。音声処理・VAD・ASR・チェックポイントは自前実装。純粋関数を多めにして、ネットワークとモデルなしでテストできるようにする。

**Tech Stack:** Python 3.10+, numpy, onnxruntime, kaldi-native-fbank, huggingface_hub, ffmpeg(VodRecovery 経由で取得), pytest。

**Spec:** `docs/superpowers/specs/2026-12-15-twitch-transcribe-design.md`

## Global Constraints

- 実行環境は Windows + Python 3.10 以上。パスは `pathlib.Path` で扱う。
- `twitch_transcribe.py` は単一ファイルの独立ツール。`vod_recovery*.py` は編集しない(import して再利用するだけ)。
- VodRecovery を import したら `CLI_MODE = True`、属性があれば `BULK_RECOVERY_MODE = True` を設定し、対話プロンプトを出させない。
- VodRecovery の `get_default_directory` は処理中だけワークディレクトリへ差し替え、終了時に必ず元へ戻す。
- サンプリングレートは常に 16 kHz モノラル。モデル入力は 1 発話 0.09〜60 秒。
- VAD 区間は最大 50 秒。0.09 秒未満は前後へマージ、できなければ破棄。
- 文字起こし成功時のみ音声(と一時 m3u8)を削除する。失敗・Ctrl+C 時は残す。`--keep-audio` で常に残す。
- チェックポイントは区間ごとに JSONL へ追記 + flush + fsync。同じコマンドで再開できること。
- Kanaria は日本語専用。非日本語配信は警告を出すだけで続行する。
- テストはネットワークとモデルに依存しない(ASR の実モデルテストは環境変数がある場合だけ)。
- 出力 TXT は `[HH:MM:SS] text`、SRT は `HH:MM:SS,mmm`。

## Review Focus

- **途中再開**: Ctrl+C 後、同じコマンドで重複なく続きから文字起こしされる(チェックポイント)。
- **欠損セグメント**: 配信の一部が取れなくても無音で埋まり、SRT の時刻が VOD とずれない。
- **ミュート配信**: ミュート区間がある配信は unmute 後のプレイリストで文字起こしされる。
- **50 秒超の区間**: 最大 50 秒で分割され、分割で音声が落ちたり単語の途中で切れたりしない。
- **失敗時の扱い**: ASR や音声取得が失敗したら成功ログを出さず、音声を削除しない。

---

### Task 1: スクリプト基盤・タイムコード整形・依存関係

**Files:**
- Create: `twitch_transcribe.py`
- Create: `tests/test_twitch_transcribe.py`
- Create: `requirements-transcribe.txt`

**Interfaces:**
- Produces:
  - `format_hms(seconds: float) -> str` — `"HH:MM:SS"`(時間は 24 を超えてよい)
  - `format_srt_timestamp(seconds: float) -> str` — `"HH:MM:SS,mmm"`
  - `build_txt(segments: list[dict]) -> str` — 各行 `[HH:MM:SS] text`
  - `build_srt(segments: list[dict]) -> str`
  - segment は `{"index": int, "start": float, "end": float, "text": str}`

- [ ] **Step 1: 依存関係ファイルとテスト用インストール**

`requirements-transcribe.txt`:

```text
numpy
onnxruntime
kaldi-native-fbank
huggingface_hub
```

Run: `python -m pip install -r requirements-transcribe.txt pytest`
Expected: インストール成功(既に入っていれば `Requirement already satisfied`)

- [ ] **Step 2: 失敗するテストを書く**

`tests/test_twitch_transcribe.py`:

```python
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
```

- [ ] **Step 3: テストが失敗することを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -v`
Expected: FAIL(`ModuleNotFoundError: No module named 'twitch_transcribe'`)

- [ ] **Step 4: 最小実装**

`twitch_transcribe.py` に実装する。`format_srt_timestamp` は `total_ms = int(round(seconds * 1000))` から `divmod` で組み立てる(浮動小数の切り捨て誤差を避ける)。`build_srt` は 1 始まりの index でブロックを結合し、ブロック間は空行、末尾は改行。

- [ ] **Step 5: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -v`
Expected: PASS(9 passed)

- [ ] **Step 6: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py requirements-transcribe.txt
git commit -m "feat: add transcription script skeleton with timecode formatting"
```

---

### Task 2: WAV 入出力とエネルギー VAD

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: なし
- Produces:
  - `SAMPLE_RATE = 16000`, `FRAME_MS = 20`, `MIN_SEGMENT_SECONDS = 0.09`
  - `read_wav_samples(path: str | Path) -> np.ndarray`(float32, -1.0〜1.0)
  - `write_wav(path: str | Path, samples: np.ndarray) -> None`(16-bit PCM mono)
  - `detect_speech_segments(samples: np.ndarray, sr: int = SAMPLE_RATE, max_segment: float = 50.0, threshold_db: float | None = None, min_speech: float = 0.25, min_silence: float = 0.4, padding: float = 0.15) -> list[tuple[float, float]]`

**アルゴリズム:**
1. 20 ms フレームごとに RMS を計算し dB 化(`20*log10(rms + 1e-10)`)。
2. ノイズフロア = dB 値の 10 パーセンタイル。しきい値 = `max(ノイズフロア + 9.54, -45.0)`(`threshold_db` 指定時はそれ)。
3. しきい値超えの連続区間を作り、`min_silence` 未満の穴は埋め、`min_speech` 未満の区間は捨てる。
4. `padding` を前後に付けて 0〜音声長に clamp。
5. `max_segment` を超える区間は、`[0.7 * max_segment, max_segment]` の範囲で最も静かなフレームを切れ目に再帰分割。
6. 0.09 秒未満の断片は前後にマージ、できなければ破棄。

- [ ] **Step 1: 失敗するテストを書く**

```python
import numpy as np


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
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "wav or vad" -v`
Expected: FAIL(`AttributeError`)

- [ ] **Step 3: 実装**

`detect_speech_segments` は dB 配列に対する純粋な区間処理として書き、フレーム→秒変換は最後にまとめて行う。`read_wav_samples` は標準ライブラリ `wave` を使い、16-bit PCM を `np.frombuffer(...).astype(np.float32) / 32768.0` で変換する。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "wav or vad" -v`
Expected: PASS(4 passed)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: add wav io and energy-based VAD with 50s splitting"
```

---

### Task 3: HLS プレイリスト解析とタイムライン組み立て(無音埋め)

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: `write_wav`
- Produces:
  - `parse_hls_playlist(text: str) -> tuple[list[str], list[tuple[float, str]]]` — (ヘッダ行, [(duration, uri)])
  - `plan_timeline(segments: list[tuple[float, str]], valid: list[bool]) -> list[dict]` — 要素は `{"kind": "audio", "uris": list[str]}` または `{"kind": "silence", "duration": float}`
  - `assemble_pcm(plan: list[dict], decode_run: Callable[[list[str]], np.ndarray], make_silence: Callable[[float], np.ndarray]) -> np.ndarray`

- [ ] **Step 1: 失敗するテストを書く**

```python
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
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "hls or timeline or assemble" -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`parse_hls_playlist` は `#EXTINF:` の次の非コメント行を URI として拾い、それ以外の行はヘッダに積む。URI が相対の場合は呼び出し側で `urljoin` する。`plan_timeline` は連続する valid をまとめ、invalid は duration 合計の silence にする。`assemble_pcm` は plan を順に処理して `np.concatenate` する。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "hls or timeline or assemble" -v`
Expected: PASS(3 passed)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: parse HLS playlists and assemble timeline with silence gaps"
```

---

### Task 4: チェックポイントと TXT/SRT 再生成

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: `build_txt`, `build_srt`
- Produces:
  - `class Checkpoint`
    - `__init__(self, directory: Path, meta: dict)`
    - `load(self) -> dict[int, dict]`(壊れた最終行は無視)
    - `same_source(self, identity: dict) -> bool`
    - `append(self, segment: dict) -> None`(追記 + flush + `os.fsync`)
    - `write_outputs(self) -> tuple[Path, Path]`(`transcript.txt`, `transcript.srt`)
  - `meta.json` は `{"identity": {...}, "created": "...", "segments": N}`。`segments.jsonl` は 1 行 1 JSON。

- [ ] **Step 1: 失敗するテストを書く**

```python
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
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k checkpoint -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`__init__` で `directory.mkdir(parents=True, exist_ok=True)`。`meta.json` は `meta.json.tmp` に書いて `os.replace`。`load` は行ごとに `json.loads` し、例外が出た行は捨てる。`write_outputs` は毎回 JSONL から全量を作り直す。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k checkpoint -v`
Expected: PASS(2 passed)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: add resumable checkpoint store and transcript outputs"
```

---

### Task 5: VodRecovery ブリッジ(読み込み・配信選択・メタデータ・品質選択)

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: なし
- Produces:
  - `find_vod_recovery_file(script_dir: Path) -> Path | None`(`vod_recovery.py` 優先、無ければ `vod_recovery-fork2.py`)
  - `load_vod_recovery_module(path: Path)`(importlib。`CLI_MODE=True`、`BULK_RECOVERY_MODE` 属性があれば True)
  - `list_recent_streams(module, streamer: str) -> list[dict]`(要素は `stream_id`, `dt_utc`, `dt_local`, `title`, `duration`)
  - `select_stream_interactive(streams: list[dict], input_fn=input) -> dict | None`(10 件/ページ、`n` で次、`p` で前、番号で選択、空で中止)
  - `get_stream_metadata_by_id(module, vod_id: str) -> tuple[str, str] | None`(GQL `video(id)` から `(streamer_login, "YYYY-MM-DD HH:MM:SS")`)
  - `pick_audio_quality(module, m3u8_url: str, url_available: Callable[[str], bool]) -> str`

- [ ] **Step 1: 失敗するテストを書く(fake module を使用)**

```python
from types import SimpleNamespace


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
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "select_stream or metadata or quality" -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`load_vod_recovery_module` は `importlib.util.spec_from_file_location("vod_recovery_bridge", path)`。`select_stream_interactive` は `dt_local` があれば表示に使い、無ければ `dt_utc`。`get_stream_metadata_by_id` は `datetime.fromisoformat(createdAt.replace("Z", "+00:00"))` を UTC に正規化して `strftime("%Y-%m-%d %H:%M:%S")`。`pick_audio_quality` は `detect_m3u8_quality` が返した品質を `audio_only` → `160p30` → `360p30` の順に差し替えて `url_available` で確認し、最初に True のものを返す。品質が検出できなければ元 URL。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "select_stream or metadata or quality" -v`
Expected: PASS(3 passed)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: bridge to VodRecovery for streams, metadata and audio quality"
```

---

### Task 6: ローカルプレイリスト準備(unmute)と ffmpeg デコード

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: `parse_hls_playlist`, `plan_timeline`, `assemble_pcm`, `write_wav`
- Produces:
  - `redirect_default_directory(module, workdir: Path)`(context manager。`module.get_default_directory` を差し替えて必ず戻す)
  - `write_local_playlist(module, m3u8_url: str, workdir: Path) -> tuple[Path, list[str]]`
  - `unmute_if_needed(module, m3u8_url: str, workdir: Path) -> Path`
  - `build_ffmpeg_command(ffmpeg_path: str, playlist_path: Path, wav_path: Path) -> list[str]`
  - `decode_playlist_text(text: str, validate: Callable[[list[str]], list[str] | None], decode_run: Callable[[list[str], list[str]], np.ndarray]) -> tuple[np.ndarray, dict]`

**実装メモ:**
- `write_local_playlist`: `module.get_all_playlist_segments(m3u8_url)` を呼ぶ(ローカル m3u8 を書く副作用を利用)。パスは `module.get_vod_filepath(module.parse_streamer_from_m3u8_link(url), module.parse_video_id_from_m3u8_link(url))`、失敗時は `workdir / "video.m3u8"`(get_all_playlist_segments のフォールバックと一致させる)。
- `unmute_if_needed`: `module.is_video_muted(m3u8_url)` が True なら `module.unmute_vod(m3u8_url)` を実行し、`module.get_vod_filepath(...)` を返す。False なら `write_local_playlist` のパスを返す。設定 `UNMUTE_VIDEO` には依存しない。
- `build_ffmpeg_command`: `[ffmpeg, "-y", "-protocol_whitelist", "file,http,https,tcp,tls,crypto", "-i", playlist, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav]`。
- `decode_playlist_text`: 検証結果が None(検証スキップ)または全 valid なら `decode_run(header, 全 uri)` を 1 回。欠損があれば `plan_timeline` → `assemble_pcm`。`assemble_pcm` は 1 引数の `decode_run(uris)` を期待するので、`lambda uris: decode_run(header, uris)` を渡す。戻り値の stats は `{"missing": n, "segments": len}`。

- [ ] **Step 1: 失敗するテストを書く**

```python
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
    assert "-vn" in cmd and "16000" in cmd
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "playlist or decode or ffmpeg" -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`redirect_default_directory` は `contextlib.contextmanager` で、`original = getattr(module, "get_default_directory", None)` を保存し、`finally` で戻す。実 ffmpeg 実行部分 `run_ffmpeg_decode(module, header, uris, workdir)` は一時プレイリストを書いて `subprocess.run(cmd, capture_output=True, check=True)` し、WAV を `read_wav_samples` で読む。`decode_hls_to_wav(module, playlist_path, wav_path, validate=True)` が全体の入口。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "playlist or decode or ffmpeg" -v`
Expected: PASS(3 passed)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: prepare unmuted local playlist and decode audio with silence fill"
```

---

### Task 7: Kanaria ASR ラッパー

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: なし
- Produces:
  - `MODEL_REPO_ID = "Parakeet-Inc/kanaria"`, `MODEL_REVISION = "v1.0"`
  - `ensure_model_files(model_dir: Path, encoder: str = "q8") -> Path`(onnx ディレクトリを返す)
  - `compute_fbank(samples: np.ndarray) -> np.ndarray`(shape `(T, 80)`, float32)
  - `clean_token_text(tokens: list[str]) -> str`
  - `greedy_decode(encoder_out: np.ndarray, length: int, decoder_fn, joiner_fn, id_to_token: dict[int, str]) -> str`
  - `class KanariaASR`:`__init__(self, onnx_dir: Path, encoder: str = "q8", threads: int = 4)` / `transcribe(self, samples: np.ndarray) -> str`

**実装メモ(公式 `recognize.py` 準拠):**
- encoder inputs `x` `[1,T,80]` float32, `x_lens` `[1]` int64 → outputs `encoder_out`, `encoder_out_lens`
- decoder input `y` `[1,2]` int64(context `[-1, 0]`)→ output `decoder_out`
- joiner inputs `encoder_out` `[1,1,D]`, `decoder_out` → output `logit`
- blank は 0。`tokens.txt` は `token id` 形式。
- fbank: frame 25 ms / shift 10 ms、dither 0、`snip_edges=False`、povey、preemph 0.97、mel 80、low 20、high 7600。
- `ensure_model_files` は `huggingface_hub.snapshot_download` を使い、`allow_patterns` に `onnx/v1_0/decoder.onnx`, `onnx/v1_0/joiner.onnx`, `onnx/v1_0/tokens.txt`, `onnx/v1_0/model.json` と encoder(`q8` なら `encoder.q8.onnx`、`fp32` なら `encoder.onnx`)。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_clean_token_text():
    assert tt.clean_token_text(["▁こんにちは", "▁世界", "。"]) == "こんにちは 世界。"


def test_greedy_decode_uses_blank_and_context():
    id_to_token = {0: "<blank>", 1: "▁あ", 2: "い"}
    joiner_outputs = iter([np.array(1), np.array(0), np.array(2)])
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
```

`compute_fbank` は `pytest.importorskip("kaldi_native_fbank")` 付きで shape だけ確認する。

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "token or greedy or model_files or fbank" -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`greedy_decode` は公式ループをそのまま関数化する(context は 2 トークン、blank 以外で context をシフトして decoder を再実行)。`KanariaASR.__init__` で 3 つの `onnxruntime.InferenceSession` を 1 回だけ生成し、`transcribe` は `compute_fbank` → encoder → `greedy_decode`。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "token or greedy or model_files or fbank" -v`
Expected: PASS(4 passed、fbank は依存が無ければ skip)

- [ ] **Step 5: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: add Kanaria ONNX ASR wrapper loaded once per run"
```

---

### Task 8: オーケストレーター(CLI・再開・Ctrl+C・後片付け)

**Files:**
- Modify: `twitch_transcribe.py`
- Test: `tests/test_twitch_transcribe.py`

**Interfaces:**
- Consumes: これまでの全関数
- Produces:
  - `build_arg_parser() -> argparse.ArgumentParser`
  - `transcribe_segments(samples: np.ndarray, segments: list[tuple[float, float]], asr, checkpoint: Checkpoint, progress=print) -> int`(処理した区間数を返す)
  - `finalize_audio(workdir: Path, success: bool, keep_audio: bool) -> None`(成功かつ `keep_audio` でなければ `audio.wav` と一時 m3u8 を削除)
  - `resolve_inputs(args, module, input_fn=input) -> dict`(`{"streamer", "vod_id", "timestamp", "m3u8"}`)
  - `main(argv: list[str] | None = None) -> int`

**CLI:** `streamer`(位置引数、省略可)/ `--vod-id` / `--m3u8` / `--output`(既定 `transcripts`)/ `--model-dir` / `--encoder {q8,fp32}` / `--threads` / `--max-segment` / `--vad-threshold` / `--keep-audio` / `--no-srt` / `--fresh` / `--no-validate`。

**フロー:**
1. `args` を解析。`--m3u8` が無ければ VodRecovery をロード(失敗したら `--m3u8` を促して終了)。
2. `resolve_inputs` で streamer / vod_id / timestamp / m3u8 を決定(`--vod-id` は `get_stream_metadata_by_id` で補完、Recent 一覧は `select_stream_interactive`)。
3. ワークディレクトリ `<output>/<streamer>/<vod_id>/` を作る。
4. `redirect_default_directory` の中で `unmute_if_needed` → 最終ローカルプレイリストを得る。
5. `audio.wav` が無ければ `decode_hls_to_wav`。
6. `audio.wav` を読み、VAD → 区間リスト。
7. `identity` を作り `Checkpoint` を開く。`--fresh` なら既存の `segments.jsonl` / `meta.json` を削除。
8. `KanariaASR` を 1 回生成。
9. `transcribe_segments` で区間ごとに ASR → `checkpoint.append`。Ctrl+C は `checkpoint.write_outputs()` してから `130` を返す。
10. 成功時は `write_outputs` の後、`finalize_audio(workdir, success=True, keep_audio=args.keep_audio)`。失敗・Ctrl+C 時は `success=False` で音声を残す。

- [ ] **Step 1: 失敗するテストを書く**

```python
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
```

- [ ] **Step 2: 失敗を確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "transcribe_segments or parser or finalize" -v`
Expected: FAIL

- [ ] **Step 3: 実装**

`transcribe_segments` は `done = checkpoint.load()` を先に読み、`index in done` をスキップ。サンプル範囲は `int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)`。ASR の例外は握りつぶさず上位へ伝播。`KeyboardInterrupt` は `main` で捕捉し `checkpoint.write_outputs()` して 130。

- [ ] **Step 4: テストが通ることを確認**

Run: `python -m pytest tests/test_twitch_transcribe.py -k "transcribe_segments or parser or finalize" -v`
Expected: PASS(3 passed)

- [ ] **Step 5: 全テストと構文チェック**

Run: `python -m pytest tests/test_twitch_transcribe.py -v`
Expected: 全 PASS
Run: `python -m py_compile twitch_transcribe.py`
Expected: 終了コード 0

- [ ] **Step 6: コミット**

```bash
git add twitch_transcribe.py tests/test_twitch_transcribe.py
git commit -m "feat: orchestrate transcription with resume, interrupt and cleanup"
```

---

### Task 9: 仕上げ

**Files:**
- Modify: `twitch_transcribe.py`(docstring のみ)

- [ ] **Step 1: 全テストと構文チェック**

Run: `python -m pytest tests/test_twitch_transcribe.py -v`
Expected: 全 PASS
Run: `python -m py_compile twitch_transcribe.py`
Expected: 終了コード 0

- [ ] **Step 2: ヘルプと docstring**

Run: `python twitch_transcribe.py --help`
Expected: 全オプションが表示され、非対話で終了
`twitch_transcribe.py` 冒頭 docstring に使用方法・依存・モデルのライセンス(Apache-2.0)への参照を書く。

- [ ] **Step 3: 手動確認(任意・ユーザー環境)**

Run: `python twitch_transcribe.py <streamer>`(実 Twitch 配信で確認)
Expected: 配信一覧 → 選択 → 文字起こし → `transcripts/<streamer>/<vod_id>/transcript.txt` が生成される。ここだけはネットワークとモデルが必要なのでエージェント環境では省略してよい。

- [ ] **Step 4: 最終コミット**

```bash
git add twitch_transcribe.py
git commit -m "docs: add usage notes and finalize twitch transcription tool"
```
