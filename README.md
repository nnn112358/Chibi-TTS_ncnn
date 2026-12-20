# Chibi-TTS for ncnn

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、`yamato` / `mio`）と読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を **C++17 と ncnn だけ** で動かす超軽量・省メモリ推論実装です。実行時に Python や ONNX Runtime は不要です。

- **極小メモリ（最大 29〜51 MiB）**: 読み込み後 25 MiB、29 秒の長文でも約 51 MiB（ONNX Runtime int8 版の約 1/3）。実行バイナリは約 6 MB。
- **高速推論（CPU 1 スレッド）**: 音声 15.4 秒（6 文）を 205 ms（**実時間の 75×**、読み込みで **64×**）、モデル読み込み 12 ms。
- **公式 int8 重みを無劣化転写**: 公式 GGUF（Q8_0）を再量子化せず ncnn の `quantize_term=900` へ直接変換。公式 int8 PyTorch 版と読み・長さ全件一致、波形 SNR 最小 48 dB。
- **C++ 単体で全パイプライン完結**: 日本語正規化（NFKC）・辞書置換・音素化・無声化・5 本の ncnn ネット・8-lane SIMD Source-Filter ボコーダをすべて C++17 で実装。

---

## ビルドと実行

### 1. ビルド

ncnn（`quantize_term=900` 対応コミット `ca64aee`）は CMake の `FetchContent` で自動取得され、推論に必要なレイヤーのみをビルドします。

```sh
cmake -S . -B build && cmake --build build -j
```

### 2. モデルの変換（初回のみ）

Hugging Face の公式重み（`tts/{config.json,chibi-runtime/chibi-tts-int8.gguf}`, `yomi/{config.json,words.tsv,chibi-runtime/chibi-yomi-int8.gguf}`）を `/path/to/chibi-weights` に配置して実行します（計 17 MB の `models/` を生成）。

```sh
uv run --no-project --with numpy \
  python tools/convert.py --weights /path/to/chibi-weights
```

### 3. 音声合成（CLI / C++ API）

```sh
./build/chibi "今日はとてもいい天気ですね。" -o out.wav
./build/chibi "おはようございます。" --voice mio --speed 1.1 --stream -o out_mio.wav
```

主なオプション: `--models models`, `--voice yamato|mio`, `--speed`, `--pitch-shift`, `--pitch-range`, `--seed`, `--threads`, `--stream`, `--integer 0|1|2`（既定 `1`: 読みのみ整数計算・声は公式 int8 と同じ計算。`2` で声も整数計算し約 2 割高速化）。

```cpp
#include "chibi/chibi.h"

chibi::ChibiTTS tts("models", /*threads=*/1);
std::vector<float> wave = tts.speak("おはようございます。", {.voice = "mio"});
```

---

## 構成

```text
Chibi-TTS_ncnn/
├── CMakeLists.txt              # C++17 + ncnn (必要レイヤーのみ自動取得・ビルド)
├── include/
│   └── chibi/
│       └── chibi.h             # 公開 C++ API (chibi::ChibiTTS / Options / Sink)
├── src/
│   ├── chibi.cpp               # 推論エンジン本体（reader / accent / encoder / prosody / acoustic）
│   ├── vocoder.cpp             # 乱数（torch.randn 互換）+ 8-lane SIMD STFT ボコーダ
│   ├── text.cpp                # Unicode NFKC・文分割・英単語置換・音素化・無声化
│   ├── tables.h                # Unicode / かな / 単位ルックアップ表
│   ├── main.cpp                # CLI エントリポイント (chibi)
│   └── capi.cpp                # 検証用 C API (-DCHIBI_TEST_LIBRARY=ON 時)
├── tools/
│   ├── convert.py              # 公式 int8 GGUF → models/ (.param / .bin / config.tsv / words.tsv)
│   ├── verify.py               # 公式 int8 PyTorch 版との読み・波形一致検証
│   └── bench.py                # 推論速度・消費メモリ (RSS) ベンチマーク
└── docs/
    └── memory_vs_length.png
```

---

## 性能とメモリ

Intel Core i9-12900H、CPU 1 スレッド、声 `yamato`。

| 項目 | **ncnn int8 (本実装)** | ONNX Runtime int8 | ONNX Runtime fp32 |
| --- | ---: | ---: | ---: |
| モデル合計サイズ | **17 MB** | 19 MB | 61 MB |
| 読み込み後 RSS | **25 MiB** | 93 MiB | 137 MiB |
| 合成時最大 RSS（1.7 s / 29.3 s） | **29 / 51 MiB** | 103 / 160 MiB | 146 / 212 MiB |
| 6 文（音声 15.4 s）合成時間 | **205 ms（75×）** | 261 ms（59×） | 243 ms（63×） |
| 読み（6 文） | **36 ms** | 39 ms | 47 ms |

![1 文の長さと消費メモリ](docs/memory_vs_length.png)

- 1 文の長さ $t$ 秒に対する最大 RSS はおおよそ **$0.8t + 28\text{ MiB}$**。
- 検証・計測: `-DCHIBI_TEST_LIBRARY=ON` でビルドして `tools/verify.py`（公式 int8 PyTorch 版と SNR 最小 48 dB）、`tools/bench.py`（速度・RSS 計測）。Linux x86-64 (AVX2) で確認済み（AddressSanitizer / UBSan 通過）。

---

## 関連リポジトリ・ライセンス

- 関連:
  - [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx): ONNX Runtime + NumPy 最小実装（fp32 / int8 `MatMulNBits`）
  - [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X / ESP32-P4 向け C++17 スタンドアロン実装
- 本リポジトリは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。元のモデル・コードは [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)・[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)（Apache License 2.0）、推論フレームワーク [Tencent/ncnn](https://github.com/Tencent/ncnn) は BSD 3-Clause License です。
