"""Twitch 配信の文字起こしツール。

VodRecovery (vod_recovery.py / vod_recovery-fork2.py) と同じフォルダに置いて使う独立スクリプト。
Twitch ユーザー名から Recent 配信を選び、音声のみを取得して
ffmpeg で 16 kHz モノラルにデコードし、エネルギー VAD で区切った区間を
Kanaria (日本語 ASR, ONNX) で文字起こしする。
出力は transcript.txt ([HH:MM:SS] テキスト) と transcript.srt。
区間ごとにチェックポイントするので、Ctrl+C 後も同じコマンドで再開できる。

使い方:
    python twitch_transcribe.py                 # 対話で配信を選ぶ
    python twitch_transcribe.py <streamer>      # ユーザー名を指定
    python twitch_transcribe.py <streamer> --vod-id 123456789
    python twitch_transcribe.py --m3u8 <URL>    # m3u8 を直接指定
    python twitch_transcribe.py <streamer> --compare-vad  # energy と Silero を比較

依存: numpy, onnxruntime, kaldi-native-fbank, huggingface_hub
      (VodRecovery 側の依存と ffmpeg も必要)
モデル: Parakeet-Inc/kanaria (v1.0, Apache-2.0)
"""

import argparse
import asyncio
import contextlib
import difflib
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from huggingface_hub import snapshot_download
except ImportError:  # モデル取得時まで遅延させたい場合のフォールバック
    snapshot_download = None

try:
    import onnx_asr
except ImportError:
    onnx_asr = None

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SAMPLE_RATE = 16000
FRAME_MS = 20
MIN_SEGMENT_SECONDS = 0.09
MODEL_REPO_ID = "Parakeet-Inc/kanaria"
MODEL_REVISION = "v1.0"
SILERO_WINDOW = 512
SILERO_MODEL_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"


def format_hms(seconds: float) -> str:
    """秒を ``HH:MM:SS`` にする。時間は 24 を超えてよい。"""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """秒を SRT 用の ``HH:MM:SS,mmm`` にする。"""
    total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3600 * 1000)
    minutes, remainder = divmod(remainder, 60 * 1000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_txt(segments: list[dict]) -> str:
    """区間リストから ``[HH:MM:SS] text`` 形式のテキストを作る。"""
    return "".join(
        f"[{format_hms(segment['start'])}] {segment['text']}\n" for segment in segments
    )


def build_srt(segments: list[dict]) -> str:
    """区間リストから SRT を作る。"""
    blocks = []
    for number, segment in enumerate(segments, start=1):
        blocks.append(
            f"{number}\n"
            f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}\n"
            f"{segment['text']}\n"
        )
    return "\n".join(blocks)


def read_wav_samples(path) -> np.ndarray:
    """16-bit PCM の WAV を float32 (-1.0〜1.0) で読む。"""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        frames = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def write_wav(path, samples: np.ndarray) -> None:
    """float32 (-1.0〜1.0) を 16-bit PCM モノラルの WAV として書く。"""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm.tobytes())


def _frame_db(samples: np.ndarray, frame_len: int) -> np.ndarray:
    usable = len(samples) - (len(samples) % frame_len)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    frames = samples[:usable].reshape(-1, frame_len).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return (20.0 * np.log10(rms + 1e-10)).astype(np.float32)


def _mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _split_long_segment(start, end, db, frame_sec, max_segment, min_segment):
    pieces = []
    current = start
    while end - current > max_segment:
        lo_frame = int((current + max_segment * 0.7) / frame_sec)
        hi_frame = min(int((current + max_segment) / frame_sec), len(db) - 1)
        if hi_frame <= lo_frame:
            cut = current + max_segment
        else:
            cut_frame = lo_frame + int(np.argmin(db[lo_frame:hi_frame]))
            cut = cut_frame * frame_sec
        if cut - current < min_segment:
            cut = current + max_segment
        pieces.append((current, cut))
        current = cut
    if end - current >= min_segment:
        pieces.append((current, end))
    return pieces


def _segments_from_scores(scores: np.ndarray, frame_sec: float, threshold: float, total_seconds: float,
                          max_segment: float, min_speech: float, min_silence: float, padding: float) -> list[tuple[float, float]]:
    min_silence_frames = max(1, int(round(min_silence / frame_sec)))
    min_speech_frames = max(1, int(round(min_speech / frame_sec)))

    runs = _mask_runs(scores > threshold)
    merged = []
    for run_start, run_end in runs:
        if merged and run_start - merged[-1][1] < min_silence_frames:
            merged[-1] = (merged[-1][0], run_end)
        else:
            merged.append((run_start, run_end))
    merged = [(s, e) for s, e in merged if e - s >= min_speech_frames]

    segments = []
    for run_start, run_end in merged:
        start = max(0.0, run_start * frame_sec - padding)
        end = min(total_seconds, run_end * frame_sec + padding)
        if segments and start <= segments[-1][1]:
            segments[-1] = (segments[-1][0], end)
        else:
            segments.append((start, end))

    result = []
    for start, end in segments:
        if end - start <= max_segment:
            if end - start >= MIN_SEGMENT_SECONDS:
                result.append((start, end))
            continue
        result.extend(_split_long_segment(start, end, scores, frame_sec, max_segment, MIN_SEGMENT_SECONDS))
    return result


def detect_speech_segments(
    samples: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_segment: float = 50.0,
    threshold_db: float | None = None,
    min_speech: float = 0.25,
    min_silence: float = 0.4,
    padding: float = 0.15,
) -> list[tuple[float, float]]:
    """エネルギー VAD。発話区間を秒で返し、最大 ``max_segment`` 秒で分割する。"""
    samples = np.asarray(samples, dtype=np.float32)
    frame_len = max(1, int(sr * FRAME_MS / 1000))
    frame_sec = FRAME_MS / 1000.0
    db = _frame_db(samples, frame_len)
    if db.size == 0:
        return []

    if threshold_db is None:
        noise_floor = float(np.percentile(db, 10))
        peak = float(np.max(db))
        threshold = max(min(noise_floor + 9.54, peak - 10.0), -45.0)
    else:
        threshold = float(threshold_db)

    return _segments_from_scores(
        db, frame_sec, threshold, len(samples) / sr,
        max_segment, min_speech, min_silence, padding,
    )


def parse_hls_playlist(text: str) -> tuple[list[str], list[tuple[float, str]]]:
    """HLS プレイリストを (ヘッダ行, [(duration, uri)]) に分解する。"""
    header = []
    segments = []
    pending_duration = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#EXTINF:"):
            try:
                pending_duration = float(line.split(":", 1)[1].split(",")[0])
            except ValueError:
                pending_duration = None
            continue
        if line.startswith("#"):
            header.append(line)
            continue
        if pending_duration is not None:
            segments.append((pending_duration, line))
            pending_duration = None
    return header, segments


def plan_timeline(segments: list[tuple[float, str]], valid: list[bool]) -> list[dict]:
    """セグメントの可用性から、連続音声と無音埋めの並びを作る。"""
    plan = []
    current = []
    for (duration, uri), is_valid in zip(segments, valid):
        if is_valid:
            current.append(uri)
        else:
            if current:
                plan.append({"kind": "audio", "uris": current})
                current = []
            if plan and plan[-1]["kind"] == "silence":
                plan[-1]["duration"] += duration
            else:
                plan.append({"kind": "silence", "duration": duration})
    if current:
        plan.append({"kind": "audio", "uris": current})
    return plan


def assemble_pcm(plan: list[dict], decode_run, make_silence) -> np.ndarray:
    """plan に従って PCM を連結する。無音区間はタイムラインを保つために埋める。"""
    chunks = []
    for item in plan:
        if item["kind"] == "audio":
            chunks.append(np.asarray(decode_run(item["uris"]), dtype=np.float32))
        else:
            chunks.append(np.asarray(make_silence(item["duration"]), dtype=np.float32))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


class Checkpoint:
    """区間ごとの文字起こし結果を JSONL に追記し、途中再開できるようにする。"""

    def __init__(self, directory, identity: dict):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = dict(identity)
        self.meta_path = self.directory / "meta.json"
        self.segments_path = self.directory / "segments.jsonl"
        self._segments = self.load()
        self._created = self._read_meta().get("created") or datetime.now().isoformat(timespec="seconds")

    def _read_meta(self) -> dict:
        if not self.meta_path.exists():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_meta(self, audio_length: float | None = None) -> None:
        meta = self._read_meta()
        meta.setdefault("identity", self.identity)
        meta["created"] = meta.get("created") or self._created
        meta["segments"] = len(self._segments)
        if audio_length is not None:
            meta["audio_length"] = audio_length
        temp_path = self.meta_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, self.meta_path)

    def same_source(self, identity: dict) -> bool:
        """保存済みの identity と互換なら True(部分一致でよい)。"""
        if not identity:
            return False
        meta = self._read_meta()
        if not meta:
            return not self._segments
        stored = meta.get("identity", {})
        return all(stored.get(key) == value for key, value in identity.items())

    def load(self) -> dict[int, dict]:
        """完了済み区間を index で返す。壊れた行は無視する。"""
        done = {}
        if not self.segments_path.exists():
            return done
        with open(self.segments_path, "r", encoding="utf-8") as segments_file:
            for line in segments_file:
                line = line.strip()
                if not line:
                    continue
                try:
                    segment = json.loads(line)
                    done[int(segment["index"])] = segment
                except Exception:
                    continue
        return done

    def append(self, segment: dict) -> None:
        line = json.dumps(segment, ensure_ascii=False) + "\n"
        with open(self.segments_path, "a", encoding="utf-8") as segments_file:
            segments_file.write(line)
            segments_file.flush()
            os.fsync(segments_file.fileno())
        self._segments[int(segment["index"])] = segment
        self._write_meta()

    def note_audio_length(self, seconds: float) -> None:
        self._write_meta(audio_length=float(seconds))

    def write_outputs(self) -> tuple[Path, Path]:
        segments = [self._segments[index] for index in sorted(self._segments)]
        txt_path = self.directory / "transcript.txt"
        srt_path = self.directory / "transcript.srt"
        txt_path.write_text(build_txt(segments), encoding="utf-8")
        srt_path.write_text(build_srt(segments), encoding="utf-8")
        return txt_path, srt_path


def find_vod_recovery_file(script_dir) -> Path | None:
    """同じフォルダの VodRecovery 本体を探す(main スクリプト優先)。"""
    script_dir = Path(script_dir)
    for name in ("vod_recovery.py", "vod_recovery-fork2.py"):
        candidate = script_dir / name
        if candidate.exists():
            return candidate
    return None


def load_vod_recovery_module(path):
    """VodRecovery を import し、対話プロンプトを無効化する。"""
    path = Path(path)
    spec = importlib.util.spec_from_file_location("vod_recovery_bridge", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load VodRecovery from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.CLI_MODE = True
    if hasattr(module, "BULK_RECOVERY_MODE"):
        module.BULK_RECOVERY_MODE = True
    return module


def list_recent_streams(module, streamer: str) -> list[dict]:
    """Recent 配信(VOD)一覧。VodRecovery と同じく vodvod API と GQL を統合する。"""
    vod_streams = []
    try:
        if hasattr(module, "fetch_vod_vod_streams"):
            vod_streams = module.fetch_vod_vod_streams(streamer) or []
    except Exception:
        vod_streams = []
    try:
        api_streams = module.fetch_recent_streams_api(streamer) or []
    except Exception:
        api_streams = []
    if api_streams:
        try:
            merged = module.merge_api_and_vod_streams(api_streams, vod_streams)
            if merged:
                return merged
        except Exception:
            pass
    return vod_streams or api_streams


def find_recent_stream_by_id(module, streamer: str | None, vod_id: str) -> dict | None:
    if not streamer:
        return None
    for stream in list_recent_streams(module, streamer):
        if str(stream.get("stream_id")) == str(vod_id):
            return stream
    return None


def select_stream_interactive(streams: list[dict], input_fn=input) -> dict | None:
    """Recent 配信を 10 件/ページで表示し、番号で選ばせる。"""
    if not streams:
        return None
    page_size = 10
    page_count = max(1, math.ceil(len(streams) / page_size))
    page = 0
    while True:
        start = page * page_size
        chunk = streams[start:start + page_size]
        print(f"\nRecent streams ({page + 1}/{page_count}):")
        for number, stream in enumerate(chunk, start=1):
            when = stream.get("dt_local") or stream.get("dt_utc") or ""
            title = stream.get("title") or ""
            duration = stream.get("duration")
            duration_text = f" ({duration:.1f}h)" if isinstance(duration, (int, float)) else ""
            print(f"  {number}. {when}  {title}{duration_text}")
        if page_count > 1:
            print("  n) 次のページ  p) 前のページ")
        answer = (input_fn("\n番号を選択 (空で中止): ") or "").strip().lower()
        if not answer:
            return None
        if answer == "n" and page < page_count - 1:
            page += 1
            continue
        if answer == "p" and page > 0:
            page -= 1
            continue
        if answer.isdigit():
            number = int(answer)
            if 1 <= number <= len(chunk):
                return chunk[number - 1]
        print("無効な選択です。")


def get_stream_metadata_by_id(module, vod_id: str) -> tuple[str, str] | None:
    """VOD ID から (streamer, "YYYY-MM-DD HH:MM:SS") を引く。"""
    try:
        data = module.fetch_twitch_data(str(vod_id))
    except Exception:
        return None
    if not data:
        return None
    video = (data.get("data") or {}).get("video")
    if not video:
        return None
    login = ((video.get("owner") or {}).get("login") or "").lower()
    created_at = video.get("createdAt")
    if not login or not created_at:
        return None
    try:
        moment = datetime.fromisoformat(created_at.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None
    return login, moment.strftime("%Y-%m-%d %H:%M:%S")


def resolve_m3u8_url(module, streamer: str, vod_id: str, timestamp: str | None) -> str | None:
    """VOD の m3u8 を解決する。まず GQL メタデータ経由、だめなら総当たり検索。"""
    try:
        resolved, _title, _started = module.get_vod_or_highlight_url(vod_id)
    except Exception:
        resolved = None
    if resolved:
        return resolved
    try:
        return module.run_vod_recovery(streamer, vod_id, timestamp)
    except Exception:
        return None


def pick_audio_quality(module, m3u8_url: str, url_available) -> str:
    """文字起こし用に低帯域の音声品質を選ぶ(見つからなければ元 URL)。"""
    try:
        found = module.detect_m3u8_quality(m3u8_url)
    except Exception:
        found = None
    if not found or f"/{found}/" not in m3u8_url:
        return m3u8_url
    for quality in ("audio_only", "160p30", "360p30"):
        candidate = m3u8_url.replace(f"/{found}/", f"/{quality}/")
        try:
            if url_available(candidate):
                return candidate
        except Exception:
            continue
    return m3u8_url


@contextlib.contextmanager
def redirect_default_directory(module, workdir):
    """VodRecovery の出力先をワークディレクトリへ一時的に向ける。"""
    original = getattr(module, "get_default_directory", None)
    module.get_default_directory = lambda: str(workdir)
    try:
        yield module
    finally:
        if original is not None:
            module.get_default_directory = original
        elif hasattr(module, "get_default_directory"):
            del module.get_default_directory


def write_local_playlist(module, m3u8_url: str, workdir):
    """絶対 URL 化したローカル m3u8 を書き出し、(path, segments) を返す。"""
    try:
        segments = module.get_all_playlist_segments(m3u8_url) or []
    except Exception as error:
        print(f"プレイリストの取得に失敗しました: {error}")
        segments = []
    try:
        path = Path(module.get_vod_filepath(
            module.parse_streamer_from_m3u8_link(m3u8_url),
            module.parse_video_id_from_m3u8_link(m3u8_url),
        ))
    except Exception:
        path = Path(workdir) / "video.m3u8"
    return path, segments


def unmute_if_needed(module, m3u8_url: str, workdir) -> Path:
    """ミュート区間があれば unmute し、最終的なローカル m3u8 パスを返す。"""
    playlist_path, _segments = write_local_playlist(module, m3u8_url, workdir)
    try:
        muted = module.is_video_muted(m3u8_url)
    except Exception:
        muted = False
    if muted:
        print("ミュート区間を検出しました。unmute します...")
        module.unmute_vod(m3u8_url)
        try:
            return Path(module.get_vod_filepath(
                module.parse_streamer_from_m3u8_link(m3u8_url),
                module.parse_video_id_from_m3u8_link(m3u8_url),
            ))
        except Exception:
            return playlist_path
    return playlist_path


def build_ffmpeg_command(ffmpeg_path, playlist_path, wav_path) -> list[str]:
    return [
        str(ffmpeg_path), "-y", "-nostdin",
        "-protocol_whitelist", "file,http,https,tcp,tls,crypto",
        "-i", str(playlist_path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "wav", str(wav_path),
    ]


def decode_playlist_text(text: str, validate, decode_run) -> tuple[np.ndarray, dict]:
    """プレイリストを PCM にデコードする。欠損セグメントは無音で埋める。"""
    header, segments = parse_hls_playlist(text)
    uris = [uri for _duration, uri in segments]
    valid_uris = validate(uris) if validate is not None else None
    if valid_uris is None:
        valid_flags = [True] * len(segments)
    else:
        valid_set = set(valid_uris)
        valid_flags = [uri in valid_set for uri in uris]
    missing = sum(1 for flag in valid_flags if not flag)
    stats = {"missing": missing, "segments": len(segments)}
    if segments and missing == len(segments):
        raise RuntimeError("利用可能なセグメントがありません。")
    if missing == 0:
        return np.asarray(decode_run(header, segments), dtype=np.float32), stats

    plan = plan_timeline(segments, valid_flags)
    duration_by_uri = {}
    for duration, uri in segments:
        duration_by_uri.setdefault(uri, duration)

    def run(uris_subset):
        return decode_run(header, [(duration_by_uri.get(uri, 0.0), uri) for uri in uris_subset])

    def make_silence(seconds):
        return np.zeros(int(round(seconds * SAMPLE_RATE)), dtype=np.float32)

    return assemble_pcm(plan, run, make_silence), stats


def run_ffmpeg_decode(module, header: list[str], segments: list[tuple[float, str]], workdir) -> np.ndarray:
    """セグメント列を ffmpeg で 16 kHz mono PCM にデコードする。"""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}_{time.monotonic_ns()}"
    playlist_path = workdir / f"_decode_{token}.m3u8"
    wav_path = workdir / f"_decode_{token}.wav"

    lines = ["#EXTM3U"]
    seen = {"#EXTM3U"}
    for line in header:
        if line in seen or line == "#EXT-X-ENDLIST":
            continue
        seen.add(line)
        lines.append(line)
    for duration, uri in segments:
        lines.append(f"#EXTINF:{duration},")
        lines.append(uri)
    lines.append("#EXT-X-ENDLIST")
    playlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        ffmpeg_path = module.get_ffmpeg_path() if hasattr(module, "get_ffmpeg_path") else "ffmpeg"
        command = build_ffmpeg_command(ffmpeg_path, playlist_path, wav_path)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            tail = (result.stderr or "").strip()[-500:]
            raise RuntimeError(f"ffmpeg failed ({result.returncode}): {tail}")
        return read_wav_samples(wav_path)
    finally:
        for path in (playlist_path, wav_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def decode_remote_m3u8_to_wav(m3u8_url: str, wav_path, ffmpeg_path: str = "ffmpeg") -> None:
    """VodRecovery が無い環境向け: m3u8 URL を ffmpeg に直接渡して WAV にする。"""
    wav_path = Path(wav_path)
    command = build_ffmpeg_command(ffmpeg_path, m3u8_url, wav_path)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = (result.stderr or "").strip()[-500:]
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {tail}")


def decode_hls_to_wav(module, playlist_path, wav_path, validate: bool = True, workdir=None) -> dict:
    """ローカル m3u8 を WAV にデコードする。検証して欠損は無音埋めする。"""
    playlist_path = Path(playlist_path)
    wav_path = Path(wav_path)
    workdir = Path(workdir) if workdir is not None else playlist_path.parent
    text = playlist_path.read_text(encoding="utf-8")

    if validate:
        def validate_fn(uris):
            try:
                return asyncio.run(module.validate_playlist_segments(uris))
            except Exception as error:
                print(f"セグメント検証をスキップします: {error}")
                return None
    else:
        validate_fn = None

    def decode_run(header, uris):
        return run_ffmpeg_decode(module, header, uris, workdir)

    samples, stats = decode_playlist_text(text, validate_fn, decode_run)
    if samples.size == 0 or not np.any(samples):
        raise RuntimeError("音声が空でした(全セグメント欠損または無音)。")
    temp_path = wav_path.with_name(wav_path.name + ".tmp")
    write_wav(temp_path, samples)
    os.replace(temp_path, wav_path)
    if stats["missing"]:
        print(f"{stats['missing']} 個のセグメントが欠損していたため無音で埋めました。")
    return stats


def clean_token_text(tokens: list[str]) -> str:
    """RNN-T のトークン列を表示用テキストにする。"""
    return "".join(tokens).replace("▁", " ").strip()


def compute_fbank(samples: np.ndarray) -> np.ndarray:
    """16 kHz モノラル波形から 80 次元 fbank を作る(公式サンプル準拠)。"""
    import kaldi_native_fbank as knf

    samples = np.asarray(samples, dtype=np.float32)
    options = knf.FbankOptions()
    options.frame_opts.samp_freq = SAMPLE_RATE
    options.frame_opts.frame_length_ms = 25
    options.frame_opts.frame_shift_ms = 10
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.frame_opts.window_type = "povey"
    options.frame_opts.preemph_coeff = 0.97
    options.mel_opts.num_bins = 80
    options.mel_opts.low_freq = 20
    options.mel_opts.high_freq = 7600

    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(SAMPLE_RATE, samples.tolist())
    fbank.input_finished()
    return np.asarray(
        [fbank.get_frame(i) for i in range(fbank.num_frames_ready)], dtype=np.float32
    )


def ensure_model_files(model_dir, encoder: str = "q8") -> Path:
    """Kanaria の ONNX 一式を取得し、onnx ディレクトリを返す。"""
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub が必要です: pip install huggingface_hub")
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    encoder_file = "onnx/v1_0/encoder.q8.onnx" if encoder == "q8" else "onnx/v1_0/encoder.onnx"
    allow_patterns = [
        encoder_file,
        "onnx/v1_0/decoder.onnx",
        "onnx/v1_0/joiner.onnx",
        "onnx/v1_0/tokens.txt",
        "onnx/v1_0/model.json",
    ]
    snapshot_download(
        repo_id=MODEL_REPO_ID,
        revision=MODEL_REVISION,
        local_dir=str(model_dir),
        allow_patterns=allow_patterns,
    )
    return model_dir / "onnx" / "v1_0"


def greedy_decode(encoder_out: np.ndarray, length: int, decoder_fn, joiner_fn, id_to_token: dict[int, str]) -> str:
    """RNN-T の貪欲デコード。blank=0、context は2トークン。"""
    context = np.array([[-1, 0]], dtype=np.int64)
    decoder_out = decoder_fn(context)
    tokens = []
    for index in range(length):
        logits = np.asarray(joiner_fn(encoder_out[:, index:index + 1, :], decoder_out)).reshape(-1)
        token = int(np.argmax(logits))
        if token != 0:
            tokens.append(id_to_token.get(token, ""))
            context[0] = [context[0, 1], token]
            decoder_out = decoder_fn(context)
    return clean_token_text(tokens)


class KanariaASR:
    """Kanaria ONNX モデル。セッションは生成時に1回だけ作る。"""

    def __init__(self, onnx_dir, encoder: str = "q8", threads: int = 4):
        import onnxruntime as ort

        onnx_dir = Path(onnx_dir)
        encoder_file = "encoder.q8.onnx" if encoder == "q8" else "encoder.onnx"

        encoder_options = ort.SessionOptions()
        encoder_options.intra_op_num_threads = threads
        small_options = ort.SessionOptions()
        small_options.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(onnx_dir / encoder_file), encoder_options, providers=providers)
        self.decoder = ort.InferenceSession(str(onnx_dir / "decoder.onnx"), small_options, providers=providers)
        self.joiner = ort.InferenceSession(str(onnx_dir / "joiner.onnx"), small_options, providers=providers)

        self.id_to_token = {}
        tokens_text = (onnx_dir / "tokens.txt").read_text(encoding="utf-8")
        for line in tokens_text.splitlines():
            if not line.strip():
                continue
            token, index = line.rsplit(" ", 1)
            self.id_to_token[int(index)] = token

    def transcribe(self, samples: np.ndarray) -> str:
        features = compute_fbank(samples)
        if features.size == 0:
            return ""
        frames, lengths = self.encoder.run(
            ["encoder_out", "encoder_out_lens"],
            {
                "x": features[None],
                "x_lens": np.array([len(features)], dtype=np.int64),
            },
        )

        def decoder_fn(context):
            return self.decoder.run(["decoder_out"], {"y": context})[0]

        def joiner_fn(encoder_step, decoder_out):
            step = np.asarray(encoder_step).reshape(1, -1)
            return self.joiner.run(
                ["logit"], {"encoder_out": step, "decoder_out": decoder_out}
            )[0]

        return greedy_decode(frames, int(lengths[0]), decoder_fn, joiner_fn, self.id_to_token)


def url_available(url: str) -> bool:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return 200 <= response.status < 400
    except Exception:
        return False


def transcribe_segments(samples: np.ndarray, segments: list[tuple[float, float]], asr, checkpoint: Checkpoint, progress=print) -> int:
    """未処理の区間だけ ASR にかけ、区間ごとにチェックポイントへ書く。"""
    done = checkpoint.load()
    processed = 0
    total = len(segments)
    for index, (start, end) in enumerate(segments):
        if index in done:
            continue
        chunk = samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
        text = asr.transcribe(chunk)
        checkpoint.append({"index": index, "start": float(start), "end": float(end), "text": text})
        processed += 1
        progress(f"[{index + 1}/{total}] {format_hms(start)} {text}")
    return processed


def finalize_audio(workdir, success: bool, keep_audio: bool) -> None:
    """成功時のみ音声と一時プレイリストを削除する。"""
    if not success or keep_audio:
        return
    workdir = Path(workdir)
    targets = [workdir / "audio.wav", *workdir.glob("*.m3u8")]
    for path in targets:
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as error:
            print(f"削除できませんでした: {path} ({error})")


def max_segment_seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("数値で指定してください")
    if not 0 < number <= 60:
        raise argparse.ArgumentTypeError("0 より大きく 60 以下で指定してください")
    return number


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Twitch 配信の音声を日本語文字起こしする")
    parser.add_argument("streamer", nargs="?", help="Twitch ユーザー名")
    parser.add_argument("--vod-id", help="VOD ID(Recent 一覧を飛ばす)")
    parser.add_argument("--m3u8", help="m3u8 URL を直接指定")
    parser.add_argument("--output", default="transcripts", help="出力ディレクトリ")
    parser.add_argument("--model-dir", help="Kanaria モデルのキャッシュ先")
    parser.add_argument("--encoder", choices=("q8", "fp32"), default="q8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-segment", type=max_segment_seconds, default=50.0)
    parser.add_argument("--vad-threshold", type=float, default=None, help="VAD しきい値 dBFS")
    parser.add_argument("--vad", choices=("energy", "silero", "firered"), default="energy", help="VAD の種類")
    parser.add_argument("--compare-vad", action="store_true", help="energy と silero の両方で文字起こしして比較")
    parser.add_argument("--keep-audio", action="store_true", help="文字起こし後も音声を残す")
    parser.add_argument("--no-srt", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="チェックポイントを無視して最初から")
    parser.add_argument("--no-validate", action="store_true", help="セグメント検証を省略")
    return parser


def resolve_inputs(args, module, input_fn=input) -> dict:
    """CLI 引数と対話から streamer / vod_id / timestamp / m3u8 を決める。"""
    m3u8 = args.m3u8
    streamer = (args.streamer or "").strip().lower() or None
    vod_id = str(args.vod_id) if args.vod_id else None
    timestamp = None

    if vod_id and module is not None and not m3u8:
        meta = get_stream_metadata_by_id(module, vod_id)
        if meta:
            streamer_from_id, timestamp = meta
            streamer = streamer or streamer_from_id
        else:
            match = find_recent_stream_by_id(module, streamer, vod_id)
            if match:
                timestamp = match.get("dt_utc")

    if not m3u8 and module is not None:
        if not streamer:
            streamer = (input_fn("Twitch ユーザー名: ") or "").strip().lower()
        if not vod_id:
            streams = list_recent_streams(module, streamer)
            if not streams:
                raise RuntimeError(f"'{streamer}' の配信が見つかりませんでした。")
            selected = select_stream_interactive(streams, input_fn=input_fn)
            if selected is None:
                raise RuntimeError("配信選択がキャンセルされました。")
            vod_id = str(selected.get("stream_id") or "")
            timestamp = selected.get("dt_utc")

    if not m3u8 and (not streamer or not vod_id or not timestamp):
        raise ValueError("配信を特定できませんでした。--m3u8 で直接指定してください。")
    return {"streamer": streamer, "vod_id": vod_id, "timestamp": timestamp, "m3u8": m3u8}


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    script_dir = Path(__file__).resolve().parent

    module = None
    vod_file = find_vod_recovery_file(script_dir)
    if vod_file is not None:
        try:
            module = load_vod_recovery_module(vod_file)
        except Exception as error:
            print(f"VodRecovery を読み込めませんでした: {error}")

    try:
        inputs = resolve_inputs(args, module)
    except (ValueError, RuntimeError) as error:
        print(f"✖ {error}")
        return 2

    m3u8_url = inputs["m3u8"]
    streamer = inputs["streamer"]
    vod_id = inputs["vod_id"]
    if module is not None and m3u8_url:
        if not streamer:
            try:
                streamer = module.parse_streamer_from_m3u8_link(m3u8_url)
            except Exception:
                pass
        if not vod_id:
            try:
                vod_id = module.parse_video_id_from_m3u8_link(m3u8_url)
            except Exception:
                pass
    streamer = streamer or "manual"
    vod_id = str(vod_id or hashlib.sha1((m3u8_url or "").encode("utf-8")).hexdigest()[:8])

    if not m3u8_url:
        if module is None:
            print("✖ VodRecovery が見つからないため m3u8 を解決できません。--m3u8 を指定してください。")
            return 2
        print(f"\nVOD {vod_id} の m3u8 を検索します...")
        try:
            m3u8_url = resolve_m3u8_url(module, streamer, vod_id, inputs["timestamp"])
        except Exception as error:
            print(f"✖ m3u8 の取得に失敗しました: {error}")
            m3u8_url = None
        if not m3u8_url:
            try:
                m3u8_url = input("m3u8 URL を入力してください(空で中止): ").strip() or None
            except EOFError:
                m3u8_url = None
        if not m3u8_url:
            return 2
        m3u8_url = pick_audio_quality(module, m3u8_url, url_available)

    workdir = Path(args.output) / streamer / vod_id
    workdir.mkdir(parents=True, exist_ok=True)
    audio_path = workdir / "audio.wav"
    print(f"作業ディレクトリ: {workdir}")

    model_dir = Path(args.model_dir) if args.model_dir else script_dir / "models" / "kanaria-v1.0"
    identity = {
        "vod_id": vod_id,
        "m3u8": m3u8_url,
        "model": MODEL_REPO_ID,
        "revision": MODEL_REVISION,
        "encoder": args.encoder,
        "sample_rate": SAMPLE_RATE,
        "vad_kind": "compare" if args.compare_vad else args.vad,
        "vad": {"max_segment": args.max_segment, "threshold": args.vad_threshold},
    }
    if args.fresh:
        for name in ("segments.jsonl", "meta.json"):
            try:
                (workdir / name).unlink()
            except FileNotFoundError:
                pass
    checkpoint = Checkpoint(workdir, identity)
    if checkpoint.load() and not checkpoint.same_source(identity):
        print("✖ 前回と設定が違うチェックポイントがあります。--fresh で最初からやり直してください。")
        return 2

    try:
        if not audio_path.exists():
            if module is None:
                print("VodRecovery が無いため、m3u8 URL から直接音声をデコードします...")
                decode_remote_m3u8_to_wav(m3u8_url, audio_path)
            else:
                print("\nローカルプレイリストを準備します...")
                with redirect_default_directory(module, workdir):
                    playlist_path = unmute_if_needed(module, m3u8_url, workdir)
                print(f"プレイリスト: {playlist_path}")
                print("音声を 16 kHz モノラル WAV にデコードします...")
                decode_hls_to_wav(module, playlist_path, audio_path, validate=not args.no_validate, workdir=workdir)

        samples = read_wav_samples(audio_path)
        print(f"音声長: {format_hms(len(samples) / SAMPLE_RATE)}")
        checkpoint.note_audio_length(len(samples) / SAMPLE_RATE)

        if args.compare_vad:
            print("Silero VAD モデルを準備します...")
            silero_session = load_silero_session(ensure_silero_model(script_dir / "models" / "silero-vad"))
            print("FireRedVAD モデルを準備します...")
            firered_vad = load_firered_vad()
            segment_sets = {
                "energy": detect_speech_segments(samples, max_segment=args.max_segment, threshold_db=args.vad_threshold),
                "silero": detect_speech_segments_silero(samples, silero_session, max_segment=args.max_segment),
                "firered": detect_speech_segments_firered(samples, firered_vad, max_segment=args.max_segment, workdir=workdir),
            }
            for name, segment_list in segment_sets.items():
                print(f"{name}: {len(segment_list)} 区間")
            if not any(segment_sets.values()):
                print("✖ 発話区間が見つかりませんでした。")
                return 1
            print("モデルを読み込みます...")
            asr = KanariaASR(ensure_model_files(model_dir, args.encoder), encoder=args.encoder, threads=args.threads)
            compare_root = workdir / "compare"
            results = {}
            for name, segment_list in segment_sets.items():
                compare_checkpoint = Checkpoint(compare_root / name, {**identity, "vad_kind": name})
                transcribe_segments(samples, segment_list, asr, compare_checkpoint)
                compare_checkpoint.write_outputs()
                results[name] = list(compare_checkpoint.load().values())
            vad_stats = compare_vad_segments_multi(segment_sets)
            transcript_stats = compare_transcripts_multi(results)
            report_path = write_vad_comparison(workdir / "vad_comparison.txt", vad_stats, transcript_stats)
            finalize_audio(workdir, success=True, keep_audio=args.keep_audio)
            print(f"\n✓ 比較完了: {report_path}")
            return 0

        if args.vad == "silero":
            silero_session = load_silero_session(ensure_silero_model(script_dir / "models" / "silero-vad"))
            segments = detect_speech_segments_silero(samples, silero_session, max_segment=args.max_segment)
        elif args.vad == "firered":
            firered_vad = load_firered_vad()
            segments = detect_speech_segments_firered(samples, firered_vad, max_segment=args.max_segment, workdir=workdir)
        else:
            segments = detect_speech_segments(samples, max_segment=args.max_segment, threshold_db=args.vad_threshold)
        print(f"発話区間: {len(segments)}")
        if not segments:
            print("✖ 発話区間が見つかりませんでした。")
            return 1

        print("モデルを読み込みます...")
        asr = KanariaASR(ensure_model_files(model_dir, args.encoder), encoder=args.encoder, threads=args.threads)
        transcribe_segments(samples, segments, asr, checkpoint)
        txt_path, srt_path = checkpoint.write_outputs()
        if args.no_srt:
            srt_path.unlink(missing_ok=True)
        finalize_audio(workdir, success=True, keep_audio=args.keep_audio)
        print(f"\n✓ 完了: {txt_path}")
        if not args.no_srt:
            print(f"  SRT: {srt_path}")
        return 0
    except KeyboardInterrupt:
        try:
            checkpoint.write_outputs()
        except Exception:
            pass
        print("\n中断しました。同じコマンドで再開できます。")
        return 130
    except Exception as error:
        try:
            checkpoint.write_outputs()
        except Exception:
            pass
        print(f"✖ 失敗しました: {error}")
        print(f"  音声は削除せず残しています: {audio_path}")
        return 1


def ensure_silero_model(model_dir) -> Path:
    """Silero VAD の ONNX モデル(約2MB)を取得する。"""
    path = Path(model_dir) / "silero_vad.onnx"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Silero VAD モデルをダウンロードします...")
    with urllib.request.urlopen(SILERO_MODEL_URL, timeout=60) as response:
        payload = response.read()
    temp_path = path.with_suffix(".onnx.tmp")
    temp_path.write_bytes(payload)
    os.replace(temp_path, path)
    return path


def load_silero_session(model_path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


def silero_probabilities(samples: np.ndarray, session, window: int = SILERO_WINDOW) -> np.ndarray:
    """512サンプル窓ごとの発話確率を返す。公式実装同様に64サンプルの文脈を連結する。"""
    samples = np.asarray(samples, dtype=np.float32)
    usable = samples.size - (samples.size % window)
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples[:usable].reshape(-1, window)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(0, dtype=np.float32)
    context_size = 64
    sr = np.array(SAMPLE_RATE, dtype=np.int64)
    probabilities = []
    for frame in frames:
        window_with_context = np.concatenate([context, frame])[None, :]
        output, state = session.run(
            None, {"input": window_with_context, "state": state, "sr": sr}
        )
        probabilities.append(float(np.asarray(output).reshape(-1)[0]))
        context = window_with_context[0, -context_size:]
    return np.asarray(probabilities, dtype=np.float32)


def detect_speech_segments_silero(
    samples: np.ndarray,
    session,
    sr: int = SAMPLE_RATE,
    max_segment: float = 50.0,
    threshold: float = 0.5,
    min_speech: float = 0.25,
    min_silence: float = 0.4,
    padding: float = 0.15,
) -> list[tuple[float, float]]:
    """Silero VAD(ONNX)。発話区間を秒で返し、最大 ``max_segment`` 秒で分割する。"""
    samples = np.asarray(samples, dtype=np.float32)
    probabilities = silero_probabilities(samples, session)
    if probabilities.size == 0:
        return []
    frame_sec = SILERO_WINDOW / sr
    return _segments_from_scores(
        probabilities, frame_sec, threshold, len(samples) / sr,
        max_segment, min_speech, min_silence, padding,
    )


def summarize_segments(segments: list[tuple[float, float]]) -> dict:
    total = sum(max(0.0, end - start) for start, end in segments)
    return {
        "count": len(segments),
        "speech_seconds": total,
        "mean_seconds": total / len(segments) if segments else 0.0,
        "max_seconds": max((end - start for start, end in segments), default=0.0),
    }


def _merged_intervals(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    intervals = sorted((max(0.0, start), max(0.0, end)) for start, end in segments if end > start)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _intersection_seconds(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            total += end - start
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def compare_vad_segments(energy: list[tuple[float, float]], silero: list[tuple[float, float]]) -> dict:
    multi = compare_vad_segments_multi({"energy": energy, "silero": silero})
    pair = multi["pairwise"]["energy|silero"]
    return {
        "energy": multi["summaries"]["energy"],
        "silero": multi["summaries"]["silero"],
        "overlap_seconds": pair["overlap_seconds"],
        "union_seconds": pair["union_seconds"],
        "jaccard": pair["jaccard"],
    }


def compare_vad_segments_multi(segment_sets: dict[str, list[tuple[float, float]]]) -> dict:
    """複数VADの区間統計と全ペアの重なりを返す。"""
    merged = {name: _merged_intervals(segments) for name, segments in segment_sets.items()}
    summaries = {name: summarize_segments(segments) for name, segments in segment_sets.items()}
    pairwise = {}
    names = sorted(merged)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = _intersection_seconds(merged[first], merged[second])
            union = (
                sum(end - start for start, end in merged[first])
                + sum(end - start for start, end in merged[second])
                - overlap
            )
            pairwise[f"{first}|{second}"] = {
                "overlap_seconds": overlap,
                "union_seconds": union,
                "jaccard": overlap / union if union else 0.0,
            }
    return {"summaries": summaries, "pairwise": pairwise}


def bin_transcript_segments(segments: list[dict], bin_seconds: float = 30.0) -> dict[int, str]:
    bins: dict[int, list[str]] = {}
    for segment in segments:
        index = int(segment.get("start", 0.0) // bin_seconds)
        bins.setdefault(index, []).append(segment.get("text", ""))
    return {index: " ".join(parts).strip() for index, parts in bins.items()}


def _compare_bins(energy_bins: dict[int, str], silero_bins: dict[int, str], bin_seconds: float) -> dict:
    indexes = sorted(set(energy_bins) | set(silero_bins))
    exact = 0
    ratios = []
    worst = []
    for index in indexes:
        energy_text = energy_bins.get(index, "")
        silero_text = silero_bins.get(index, "")
        if energy_text == silero_text:
            exact += 1
        ratio = difflib.SequenceMatcher(None, energy_text, silero_text).ratio() if (energy_text or silero_text) else 1.0
        ratios.append(ratio)
        if ratio < 1.0:
            worst.append((ratio, index * bin_seconds, energy_text, silero_text))
    worst.sort(key=lambda item: item[0])
    return {
        "bins": len(indexes),
        "exact_match_rate": exact / len(indexes) if indexes else 1.0,
        "mean_ratio": sum(ratios) / len(ratios) if ratios else 1.0,
        "worst": worst[:10],
    }


def compare_transcripts(energy_segments: list[dict], silero_segments: list[dict], bin_seconds: float = 30.0) -> dict:
    return _compare_bins(
        bin_transcript_segments(energy_segments, bin_seconds),
        bin_transcript_segments(silero_segments, bin_seconds),
        bin_seconds,
    )


def compare_transcripts_multi(transcript_sets: dict[str, list[dict]], bin_seconds: float = 30.0) -> dict:
    """複数VADの文字起こしを30秒ビンで全ペア比較する。"""
    binned = {name: bin_transcript_segments(segments, bin_seconds) for name, segments in transcript_sets.items()}
    names = sorted(binned)
    pairwise = {}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            pairwise[f"{first}|{second}"] = _compare_bins(binned[first], binned[second], bin_seconds)
    all_bins = set()
    for bins in binned.values():
        all_bins |= set(bins)
    return {"bins": len(all_bins), "pairwise": pairwise}


def write_vad_comparison(path, vad_stats: dict, transcript_stats: dict) -> Path:
    path = Path(path)
    names = list(vad_stats["summaries"])
    lines = ["# VAD comparison", "", "## 区間統計"]
    lines.append(f"{'metric':14}" + "".join(f"{name:>12}" for name in names))
    for key in ("count", "speech_seconds", "mean_seconds", "max_seconds"):
        lines.append(f"{key:14}" + "".join(f"{vad_stats['summaries'][name][key]:>12.2f}" for name in names))
    lines.extend(["", "## ペア比較(区間の重なり)"])
    for pair, stats in vad_stats["pairwise"].items():
        lines.append(
            f"{pair}: overlap {stats['overlap_seconds']:.1f}s / union {stats['union_seconds']:.1f}s "
            f"(Jaccard {stats['jaccard']:.3f})"
        )
    lines.extend(["", "## 文字起こし比較(30秒ビン)", f"bins: {transcript_stats['bins']}"])
    for pair, stats in transcript_stats["pairwise"].items():
        lines.append(f"{pair}: exact {stats['exact_match_rate']:.1%}, mean similarity {stats['mean_ratio']:.3f}")
    lines.extend(["", "## 差分の大きいビン(各ペア上位3)"])
    for pair, stats in transcript_stats["pairwise"].items():
        first, second = pair.split("|")
        lines.append(f"--- {pair}")
        for ratio, start, first_text, second_text in stats["worst"][:3]:
            lines.append(f"  {format_hms(start)} (similarity {ratio:.3f})")
            lines.append(f"    {first}: {first_text}")
            lines.append(f"    {second}: {second_text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_firered_vad():
    if onnx_asr is None:
        raise RuntimeError('FireRedVAD を使うには onnx-asr が必要です: pip install "onnx-asr[cpu,hub]"')
    return onnx_asr.load_vad("firered-vad")


def detect_speech_segments_firered(samples, vad, sr=SAMPLE_RATE, max_segment=50.0, workdir=None) -> list[tuple[float, float]]:
    """FireRedVAD(onnx-asr)の発話区間。最大 max_segment 秒に分割し、最小長を捨てる。"""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        return []
    directory = Path(workdir) if workdir is not None else Path(tempfile.gettempdir())
    directory.mkdir(parents=True, exist_ok=True)
    wav_path = directory / f"_firered_{os.getpid()}_{time.monotonic_ns()}.wav"
    write_wav(wav_path, samples)
    try:
        raw_segments = list(vad.segment(str(wav_path)))
    finally:
        try:
            wav_path.unlink()
        except OSError:
            pass
    total_seconds = len(samples) / sr
    result = []
    for start, end in raw_segments:
        start = max(0.0, float(start))
        end = min(total_seconds, float(end))
        if end - start < MIN_SEGMENT_SECONDS:
            continue
        while end - start > max_segment:
            result.append((start, start + max_segment))
            start += max_segment
        if end - start >= MIN_SEGMENT_SECONDS:
            result.append((start, end))
    return result


if __name__ == "__main__":
    sys.exit(main())
