# Twitch 文字起こしツール 設計書

日付: 2026-12-15
状態: ドラフト(承認待ち)

## 目的

Twitch の過去配信を選び、音声だけを取得して日本語文字起こしを行い、タイムコード付きテキストと SRT を出力する。VodRecovery とは別の独立したスクリプトとして置き、使い終わったら音声は削除できるようにする。

## ゴール

- Twitch ユーザー名を入力 → Recent 配信一覧から選択 → 文字起こしする配信を選択
- m3u8 の解決は VodRecovery の既存ロジックを再利用する(方式 A)
- ミュート区間がある配信は unmute してから文字起こしする
- ffmpeg で 16 kHz モノラルにデコード
- エネルギー VAD で発話区間を切り出す(最大 50 秒)
- Kanaria v1.0 の ONNX モデルは 1 回だけ読み込み、全区間を処理
- 出力は `[HH:MM:SS] テキスト` 形式と SRT
- 区間ごとにチェックポイントへ書き、途中で止めても同じコマンドで続きから再開
- 文字起こし成功後、取得した音声は削除する(オプションで保持)

## 非ゴール

- ライブ配信のリアルタイム文字起こし
- 話者分離、句読点の補完、翻訳
- 日本語以外の高精度な認識(Kanaria は日本語モデル)
- VodRecovery 本体への統合やメニュー追加

## 制約

- Windows 上で動くこと(Python 3.10+)
- Kanaria は 1 発話 0.09〜60 秒を想定した日本語 ASR(ONNX RNN-T, 約 262M)
- `twitch_transcribe.py` は VodRecovery と同じフォルダに置く
- 追加依存: `onnxruntime`, `kaldi-native-fbank`, `numpy`, `scipy`, `soundfile`, `huggingface_hub`
- VodRecovery 側の依存(aiohttp, requests, bs4 など)が入っている環境を前提にする

## アプローチ

| 方式 | 内容 | トレードオフ |
|------|------|--------------|
| **A (採用)** | 単一スクリプト + `importlib` で VodRecovery を再利用 | 重複最小。VodRecovery 本体と依存環境に縛られる。import 失敗時は m3u8 URL 手入力にフォールバック |
| B | 必要な関数をコピーして完全独立 | 自己完結で削除も簡単。Twitch API 変更に弱く、数百行を重複保守 |
| C | 2 段構成(取得は VodRecovery、文字起こしは音声/m3u8 を受け取るだけ) | 最も疎結合。ただし操作が 2 段になる |

方式 A を採用する。理由: 「VodRecovery のコードを参考に」という意図に沿い、サブ限定 VOD など既存ツールの挙動と揃えられる。import できない環境では `--m3u8` 手入力で文字起こしだけでも使えるようにする。

## 構成

### ファイル

- `twitch_transcribe.py` — 本体(単一ファイル)
- `requirements-transcribe.txt` — 追加依存(任意)
- `tests/test_twitch_transcribe.py` — VAD / SRT / チェックポイントの単体テスト

### CLI

```
python twitch_transcribe.py                    # 対話: streamer 入力 → 配信選択
python twitch_transcribe.py <streamer>          # 同上
python twitch_transcribe.py <streamer> --vod-id 123456789
python twitch_transcribe.py --m3u8 <URL>        # 直接 m3u8 を指定
```

オプション:

- `--output DIR` 出力ディレクトリ(既定: `./transcripts/`)
- `--model-dir DIR` 既定: `<script>/models/kanaria-v1.0`
- `--encoder q8|fp32`(既定: q8)
- `--threads N`(既定: 4)
- `--max-segment 50` 最大区間長(秒)
- `--vad-threshold DB` しきい値の手動指定
- `--keep-audio` 音声を削除しない
- `--no-srt` SRT を出さない
- `--fresh` チェックポイントを無視して最初から

### データフロー

1. **Bootstrap**: `importlib` で `vod_recovery.py` を読み込む。無ければ `vod_recovery-fork2.py` を読み込む。`CLI_MODE=True`、`BULK_RECOVERY_MODE=True`(属性があれば)で非対話化。`get_default_directory` をワークディレクトリへ一時的に差し替え、VodRecovery が Downloads を汚さないようにする。
2. **配信選択**: `fetch_recent_streams_api(streamer)` を使い、日付降順で 10 件/ページ表示。ライブは対象外(GQL の videos は VOD のみ)。`--vod-id` 指定時はこれをスキップし、`fetch_twitch_data(vod_id)` の `createdAt` と `owner.login` から streamer / timestamp を補完する(Recent 一覧の 60 日制限は by-id には適用しない)。
3. **m3u8 解決**: `vod_recover(...)` は内部で `return_supported_qualities` を呼び品質プロンプトが出るため使わない。`run_vod_recovery(streamer, video_id, timestamp)` を直接呼び、品質選択は自分で行う。`CLI_MODE=True`、`BULK_RECOVERY_MODE=True`(属性があれば)で「Try more?」等の対話を抑止する。失敗時は URL 手入力、または `--m3u8` を促す。
4. **品質選択**: 帯域節約のため `audio_only` → `160p30` → `360p30` の順で URL の品質部分を差し替えて存在確認し、最初に有効なものを使う。見つからなければ元リンク。対話プロンプトは出さない。
5. **ローカルプレイリスト**: `get_all_playlist_segments(link)` で絶対 URL 化した m3u8 をワークディレクトリに書き出す。`is_video_muted(link)` が真なら `unmute_vod(link)` を実行し、同じローカルパスを未ミュート版で上書きする。unmute 後のパスは `get_vod_filepath(...)` から取得。
6. **音声デコード**: `ffmpeg -protocol_whitelist file,http,https,tcp,tls,crypto -i <local.m3u8> -vn -ac 1 -ar 16000 -f wav <work>/audio.wav`
7. **VAD**: 下記。
8. **ASR**: 下記。
9. **出力 / チェックポイント**: 下記。
10. **後片付け**: 下記。

### VAD 仕様

- 20 ms フレームの RMS でエネルギーを計算
- ノイズフロア = RMS の 10 パーセンタイル
- 発話しきい値 = `max(ノイズフロア * 3, -45 dBFS)`(`--vad-threshold` で上書き)
- 発話最小長 0.25 秒、無音最小長 0.4 秒、前後 0.15 秒パディング
- 50 秒を超える区間は、35〜50 秒の範囲で最も静かな点を切れ目にして分割(単語の途中で切らない)
- 0.09 秒未満(モデルの最小入力)は前後へマージ。できなければ破棄

### ASR 仕様

- `huggingface_hub.snapshot_download("Parakeet-Inc/kanaria", revision="v1.0", allow_patterns=["onnx/v1_0/encoder.q8.onnx", "onnx/v1_0/decoder.onnx", "onnx/v1_0/joiner.onnx", "onnx/v1_0/tokens.txt", "onnx/v1_0/model.json"])` で取得。`--encoder fp32` 時は `encoder.onnx` も追加。HF リポジトリは公開(認証不要)
- モデルキャッシュは `<script>/models/kanaria-v1.0`(削除しない)
- encoder / decoder / joiner の 3 セッションを 1 回だけ生成して全区間で再利用

推論コントラクト(公式 `examples/v1_0/python/recognize.py` 準拠):

- 前処理: 16 kHz モノラル。`kaldi-native-fbank` で fbank を計算
  - frame 25 ms / shift 10 ms、dither 0、`snip_edges=False`、povey window、preemph 0.97
  - mel 80 bins、low 20 Hz、high 7600 Hz
- encoder: inputs `x` `[1, T, 80]` float32, `x_lens` `[1]` int64 → outputs `encoder_out`, `encoder_out_lens`
- decoder: input `y` `[1, 2]` int64 → output `decoder_out`
- joiner: inputs `encoder_out` `[1, 1, D]`, `decoder_out` → output `logit`
- blank token = 0、context は `[-1, 0]` の 2 トークン(先頭はゼロパディング)
- `tokens.txt` は `token id` 形式 → id→token 辞書を作り、`▁` はスペースに置換
- デコードは公式サンプルと同じ greedy ループ(1 フレームずつ joiner → argmax)

### チェックポイントと再開

出力先: `<output>/<streamer>/<vod_id>/`

- `meta.json`: vod_id, m3u8, モデル revision, encoder, VAD 設定ハッシュ, 音声長
- `segments.jsonl`: `{"index", "start", "end", "text"}` を 1 区間ごとに追記 + flush
- 再開時: `meta.json` を照合し、完了済み index をスキップ。壊れた最終行は無視
- `transcript.txt` / `transcript.srt` は毎回 `segments.jsonl` から再生成(二重管理しない)

### 出力形式

- TXT: `[HH:MM:SS] text`(`HH` は 24 時間を超えてもよい)
- SRT: `00:00:12,340 --> 00:00:45,600`(終了時刻は VAD 区間の終端)

### 削除

- 成功後: `audio.wav` とローカル m3u8 を削除(既定)。`meta.json` / `segments.jsonl` / 出力テキストは保持
- 失敗・Ctrl+C 時: 音声は保持して再開しやすくする
- モデルキャッシュは削除しない

### エラー処理

- Ctrl+C: 直前の区間までを flush し、再開コマンドを表示
- m3u8 解決失敗: 手入力または `--m3u8`
- ffmpeg 失敗: コマンドと stderr の末尾を表示
- モデル取得失敗: リトライ後にヒント表示

### テスト

- VAD: 無音 + トーン + 無音の合成波形で区間が正しいこと
- TXT / SRT のフォーマット
- チェックポイント: 途中まで書いた状態から再開し、重複しないこと
- 結合(ネットワーク不要): ローカル HTTP サーバのダミー m3u8 + 正弦波で音声デコードと VAD まで。ASR はモデル必須なのでスキップ可

### リスク

- エネルギー VAD は BGM やゲーム音に弱い(しきい値と最短無音で緩和)
- Kanaria は日本語専用(非日本語配信は警告)
- 長時間配信は区間数が多く処理時間が長い(チェックポイントで中断可能)
- Twitch GQL / m3u8 の仕様変更
- VodRecovery を import する際の副作用(設定読み込みなど)

## 未決事項

なし。

## ユーザーが決めたこと

- 音声のみダウンロードでよい
- unmute が必要なら行う
- 方式 A(単一スクリプト + VodRecovery 再利用)
- 文字起こし後に音声を削除できる
- HLS セグメント欠損時は **(A) 無音で埋めてタイムコードを維持** する
  - 実装方針: まずセグメントを検証。全て利用可能なら一括デコードの速い経路
  - 欠損があれば、連続する利用可能区間をまとめてデコードし、欠損区間は `#EXTINF` の長さ分の無音 PCM を挿入して連結(タイムラインを保持)
  - 検証は既存の `validate_playlist_segments` を使い、`--no-validate` で省略可能

## ビルダーに任せる

- 関数分割、定数名、ログ文言
- VAD のパディングやマージの細かい調整
- 具体的なテストの書き方
