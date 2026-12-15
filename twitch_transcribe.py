"""Twitch 配信の文字起こしツール。

VodRecovery と同じフォルダに置いて使う独立スクリプト。
音声の取得・VAD・Kanaria ONNX による日本語文字起こしを行う。

依存: numpy, onnxruntime, kaldi-native-fbank, huggingface_hub
モデル: Parakeet-Inc/kanaria (Apache-2.0)
"""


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
