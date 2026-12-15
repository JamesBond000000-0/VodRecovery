"""Twitch 配信の文字起こしツール。

VodRecovery と同じフォルダに置いて使う独立スクリプト。
音声の取得・VAD・Kanaria ONNX による日本語文字起こしを行う。

依存: numpy, onnxruntime, kaldi-native-fbank, huggingface_hub
モデル: Parakeet-Inc/kanaria (Apache-2.0)
"""

import json
import os
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
MIN_SEGMENT_SECONDS = 0.09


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

    min_silence_frames = max(1, int(round(min_silence / frame_sec)))
    min_speech_frames = max(1, int(round(min_speech / frame_sec)))

    runs = _mask_runs(db > threshold)
    merged = []
    for run_start, run_end in runs:
        if merged and run_start - merged[-1][1] < min_silence_frames:
            merged[-1] = (merged[-1][0], run_end)
        else:
            merged.append((run_start, run_end))
    merged = [(s, e) for s, e in merged if e - s >= min_speech_frames]

    total_seconds = len(samples) / sr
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
        result.extend(_split_long_segment(start, end, db, frame_sec, max_segment, MIN_SEGMENT_SECONDS))
    return result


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
        self._write_meta()

    def _count_segments(self) -> int:
        return len(self.load()) if self.segments_path.exists() else 0

    def _write_meta(self) -> None:
        meta = {
            "identity": self.identity,
            "created": datetime.now().isoformat(timespec="seconds"),
            "segments": self._count_segments(),
        }
        temp_path = self.meta_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, self.meta_path)

    def same_source(self, identity: dict) -> bool:
        """保存済みの identity と互換なら True(部分一致でよい)。"""
        if not identity or not self.meta_path.exists():
            return False
        try:
            stored = json.loads(self.meta_path.read_text(encoding="utf-8")).get("identity", {})
        except Exception:
            return False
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
        self._write_meta()

    def write_outputs(self) -> tuple[Path, Path]:
        done = self.load()
        segments = [done[index] for index in sorted(done)]
        txt_path = self.directory / "transcript.txt"
        srt_path = self.directory / "transcript.srt"
        txt_path.write_text(build_txt(segments), encoding="utf-8")
        srt_path.write_text(build_srt(segments), encoding="utf-8")
        return txt_path, srt_path
