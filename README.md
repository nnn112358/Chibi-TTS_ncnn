# Chibi-TTS for ncnn

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、`yamato` / `mio`）と読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を **C++17 と ncnn だけ** で動かす超軽量・省メモリ推論実装です。実行時に Python や ONNX Runtime は不要です。

- **極小メモリ（最大 29〜51 MiB）**: 読込後 25 MiB、29.3 秒単文でも 51 MiB（ONNX Runtime int8 の約 1/3）。単一バイナリ 6.1 MB、モデル 17.0 MB、起動読込 12〜16 ms。
- **高速推論**: 1 スレッドで声 **75×**（`integer=2` で **91×**）、4 スレッドで声 **100×**（`integer=2` で **142×** / 読み込 **112×**）。
- **公式 int8 重みを無劣化転写**: GGUF `Q8_0` を再量子化せず ncnn の `quantize_term=900` へ直接変換。公式 int8 PyTorch 版と読み・長さ全件一致、波形 SNR 最小 48 dB。
- **C++17 単体完結**: 日本語 NFKC・辞書置換・音素化・無声化・5 本の ncnn ネット・8-lane SIMD Source-Filter ボコーダをすべて C++ で実装。

![推論速度と消費メモリの比較](docs/ncnn_overview.svg)

---

## ビルドと実行

### 1. ビルド

```sh
cmake -S . -B build && cmake --build build -j
```

ncnn は CMake の `FetchContent` で自動取得され、推論に使う 26 レイヤーのみをビルドします（ローカルの ncnn を使う場合は `-DFETCHCONTENT_SOURCE_DIR_NCNN=/path/to/ncnn`）。

### 2. モデルの変換（初回のみ）

Hugging Face の公式重み（`tts/{config.json,chibi-runtime/chibi-tts-int8.gguf}`, `yomi/{config.json,words.tsv,chibi-runtime/chibi-yomi-int8.gguf}`）を `/path/to/chibi-weights` に配置して実行します（計 17.0 MB の `models/` を生成）。

```sh
uv run --no-project --with numpy \
  python tools/convert.py --weights /path/to/chibi-weights
```

### 3. 音声合成（CLI / C++ API）

```sh
./build/chibi "今日はとてもいい天気ですね。" -o out.wav
./build/chibi "おはようございます。" --voice mio --threads 4 --stream -o out_mio.wav
```

オプション: `--models models`, `--voice yamato|mio`, `--speed`, `--pitch-shift`, `--pitch-range`, `--seed`, `--threads 1`（推奨 2〜4）, `--stream`, `--integer 0|1|2`（既定 `1`）。

```cpp
#include "chibi/chibi.h"

chibi::ChibiTTS tts("models", /*threads=*/4);
std::vector<float> wave = tts.speak("おはようございます。", {.voice = "mio"});
```

---

## ncnn バージョン情報と要件

| 項目 | 内容 |
| --- | --- |
| 固定コミット | **`Tencent/ncnn` `ca64aee9ac658bb0a30a4b8fa2631aef1e5b354b`（2026-12-18 `master`）** |
| 必須機能 | GGUF `Q8_0`（32 要素ブロック・fp16 スケール）を直接扱う **`quantize_term=900`** |
| 固定の理由 | 公式リリース `20261020` には `quantize_term=900` が未収録のため |
| 使用レイヤー | 標準レイヤー 26 種のみ（独自レイヤー不使用、Vulkan / tools 等は OFF） |
| 確認済み環境 | Linux x86-64（AVX2 / AVX-512）、GCC 13.3.0、AddressSanitizer / UBSan 通過 |

- 将来の公式リリースで `quantize_term=900` が収録された際は、[CMakeLists.txt](CMakeLists.txt) の `NCNN_COMMIT` を更新し `tools/verify.py` と `tools/bench.py` で一致・性能を検証してください。
- x86-64 の `SDPA` 実装は $T \times T$ のスコア行列を確保しないためメモリが文長に対し線形（$O(T)$）に収まります。ARM (NEON) 実装ではバージョンにより $T \times T$ を確保する挙動になり得る点に注意してください。

---

## 性能評価サマリ

詳細は **[docs/benchmark.md](docs/benchmark.md)**（生データ: [docs/bench_ncnn.json](docs/bench_ncnn.json)）を参照してください。  
測定環境: Intel Core i9-12900H / Linux x86-64 / 6 文（音声 15.39 s）・声 `yamato`。

| 設定 | 声合成 | 読み | 合計 (全体倍率) | 読込時間 | 最大 RSS (6 文 / 29.3 s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `integer=1`, 1 th *(既定・公式 int8 準拠)* | 205.4 ms (**74.9×**) | 36.0 ms | 241.5 ms (**63.7×**) | 15.7 ms | 30.1 / 51.0 MiB |
| `integer=2`, 1 th *(全整数)* | 169.2 ms (**91.0×**) | 35.8 ms | 205.0 ms (**75.1×**) | 12.2 ms | 30.5 / 52.5 MiB |
| `integer=1`, 4 th | 153.5 ms (**100.3×**) | 28.6 ms | 182.1 ms (**84.5×**) | 15.7 ms | 29.4 MiB *(6 文)* |
| `integer=2`, 4 th *(最速)* | **108.7 ms (141.6×)** | **28.5 ms** | **137.2 ms (112.2×)** | 12.2 ms | 29.9 MiB *(6 文)* |
| *(参考)* ONNX Runtime int8, 1 th | 260.0 ms (59.2×) | 38.8 ms | 298.8 ms (51.5×) | 120 ms | 103.3 / 160.1 MiB |

![ONNX Runtime vs ncnn 同一条件比較](docs/memory_vs_length.png)

![スレッド数・文長スケーリング特性](docs/ncnn_scaling.svg)

---

## 構成

```text
Chibi-TTS_ncnn/
├── CMakeLists.txt              # C++17 + ncnn (ca64aee、必要 26 レイヤーのみビルド)
├── include/
│   └── chibi/
│       └── chibi.h             # 公開 C++ API
├── src/
│   ├── chibi.cpp               # 推論エンジン本体（reader / accent / encoder / prosody / acoustic）
│   ├── vocoder.cpp             # 乱数（torch.randn 互換）+ 8-lane SIMD STFT ボコーダ
│   ├── text.cpp                # Unicode NFKC・文分割・英単語置換・音素化・無声化
│   ├── tables.h                # Unicode / かな / 単位ルックアップ表
│   ├── main.cpp                # CLI エントリポイント (chibi)
│   └── capi.cpp                # 検証用 C API (-DCHIBI_TEST_LIBRARY=ON)
├── tools/
│   ├── convert.py              # 公式重み (--weights) → models/
│   ├── verify.py               # 公式 int8 PyTorch 実装との読み・波形一致検証
│   └── bench.py                # 推論速度・最大 RSS ベンチマーク
└── docs/
    ├── benchmark.md            # ncnn 性能評価レポート
    ├── bench_ncnn.json         # ncnn 詳細実測データ JSON
    ├── bench_onnx_vs_ncnn.json # ONNX vs ncnn 同一条件比較データ JSON
    ├── memory_vs_length.png    # ONNX vs ncnn 消費メモリ・推論速度比較グラフ
    ├── ncnn_overview.svg       # ランタイム別 6 文速度・RSS 比較グラフ
    └── ncnn_scaling.svg        # スレッド数・文長スケーリンググラフ
```

---

## 関連リポジトリ・ライセンス

- 関連:
  - [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx): ONNX Runtime + NumPy 最小実装（fp32 / int8 `MatMulNBits`）
  - [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X / ESP32-P4 向け C++17 スタンドアロン実装
- 本リポジトリは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。元のモデル・コードは [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)・[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)（Apache License 2.0）、推論フレームワーク [Tencent/ncnn](https://github.com/Tencent/ncnn) は BSD 3-Clause License です。
