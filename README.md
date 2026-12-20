# Chibi-TTS for ncnn

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、`yamato` / `mio`）と読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を **C++17 と ncnn だけ** で動かす超軽量・高速・省メモリ推論実装です。実行時に Python や ONNX Runtime は不要です。

- **超高速（最小 RTF 0.0059 / 声 169×）**:
  - 1 スレッド: `integer=1`（公式 int8 準拠）で声 **RTF 0.0109（92×）** / 読み込 **RTF 0.0129（77×）**、`integer=2`（全整数）で声 **RTF 0.0090（111×）**。
  - マルチスレッド: `integer=1` 4 th で声 **RTF 0.0074（135×）**、`integer=2` 2 th で声 **RTF 0.0059（169×）** / 読み込 **RTF 0.0076（131×）**。29.3 秒単文も 6 th で **RTF 0.0082（123×）**。
- **省メモリ・高速起動**: 読込後 26 MiB、6 文合成時最大 32 MiB（ONNX Runtime int8 の約 1/3）。単一バイナリ 6.1 MB、モデル 17.0 MB、起動読込 16 ms。
- **公式 int8 重みを無劣化転写**: GGUF `Q8_0` を再量子化せず ncnn の `quantize_term=900` へ直接変換。推論スコープ共有 `PoolAllocator`・事前計算 Rotary キャッシュ・OpenMP 並列ボコーダにより、スレッド数に依らずビット完全一致のまま高速化。

![推論速度（RTF）・消費メモリ比較](docs/ncnn_overview.svg)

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
| 確認済み環境 | Linux x86-64（AVX2 / AVX-512）、GCC 13.3.0、OpenMP、AddressSanitizer / UBSan 通過 |

- 将来の公式リリースで `quantize_term=900` が収録された際は、[CMakeLists.txt](CMakeLists.txt) の `NCNN_COMMIT` を更新し `tools/verify.py` と `tools/bench.py` で一致・性能を検証してください。
- x86-64 の `SDPA` 実装は $T \times T$ のスコア行列を確保しないためメモリが文長に対し線形（$O(T)$）に収まります。ARM (NEON) 実装ではバージョンにより $T \times T$ を確保する挙動になり得る点に注意してください。

---

## 性能評価サマリ（RTF・速度・メモリ）

詳細は **[docs/benchmark.md](docs/benchmark.md)**（生データ: [docs/bench_ncnn.json](docs/bench_ncnn.json) / [docs/bench_onnx_vs_ncnn.json](docs/bench_onnx_vs_ncnn.json)）を参照してください。  
測定環境: Intel Core i9-12900H / Linux x86-64 / 6 文（音声 15.39 s）・声 `yamato`。

| 設定 | 声合成 (RTF / 倍率) | 読み | 全体 (RTF / 倍率) | 最大 RSS (6 文 / 29.3 s) |
| --- | ---: | ---: | ---: | ---: |
| `integer=1`, 1 th *(既定・公式 int8 準拠)* | 167.0 ms (**0.0109** / 92.2×) | 31.9 ms | 198.9 ms (**0.0129** / 77.4×) | 32.2 / 69.4 MiB |
| `integer=2`, 1 th *(全整数)* | 138.9 ms (**0.0090** / 110.8×) | 31.7 ms | 170.6 ms (**0.0111** / 90.2×) | 32.3 / 78.5 MiB |
| `integer=1`, 4 th | 113.9 ms (**0.0074** / 135.1×) | 26.7 ms | 140.6 ms (**0.0091** / 109.5×) | 31.8 / 69.5 MiB |
| `integer=2`, 2 th *(6 文最速)* | **91.2 ms (0.0059 / 168.7×)** | **26.4 ms** | **117.6 ms (0.0076 / 130.8×)** | 31.7 / 76.5 MiB |
| *(参考)* ONNX Runtime int8, 1 th | 260.0 ms (0.0169 / 59.2×) | 38.8 ms | 298.8 ms (0.0194 / 51.5×) | 103.0 / 160.2 MiB |

![ONNX Runtime vs ncnn 同一条件比較（消費メモリ・RTF）](docs/memory_vs_length.png)

![スレッド数・文長スケーリング（RTF・RSS）](docs/ncnn_scaling.svg)

---

## 構成

```text
Chibi-TTS_ncnn/
├── CMakeLists.txt              # C++17 + ncnn (ca64aee、必要 26 レイヤーのみビルド)
├── include/
│   └── chibi/
│       └── chibi.h             # 公開 C++ API
├── src/
│   ├── chibi.cpp               # 推論エンジン本体（PoolAllocator・Rotary キャッシュ・ネット別スレッド上限）
│   ├── vocoder.cpp             # 乱数（torch.randn 互換）+ OpenMP 並列 8-lane SIMD STFT ボコーダ
│   ├── text.cpp                # Unicode NFKC・文分割・英単語置換・音素化・無声化
│   ├── tables.h                # Unicode / かな / 単位ルックアップ表
│   ├── main.cpp                # CLI エントリポイント (chibi)
│   └── capi.cpp                # 検証用 C API (-DCHIBI_TEST_LIBRARY=ON)
├── tools/
│   ├── convert.py              # 公式重み (--weights) → models/
│   ├── verify.py               # 公式 int8 PyTorch 実装との読み・波形一致検証
│   └── bench.py                # 推論速度（RTF）・最大 RSS ベンチマーク
└── docs/
    ├── benchmark.md            # ncnn 性能評価レポート
    ├── bench_ncnn.json         # ncnn 詳細実測データ JSON
    ├── bench_onnx_vs_ncnn.json # ONNX vs ncnn 同一条件比較データ JSON
    ├── memory_vs_length.png    # ONNX vs ncnn 消費メモリ・RTF 比較グラフ
    ├── ncnn_overview.svg       # ランタイム別 6 文速度 (RTF)・RSS 比較グラフ
    └── ncnn_scaling.svg        # スレッド数・文長スケーリンググラフ
```

---

## 関連リポジトリ・ライセンス

- 関連:
  - [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx): ONNX Runtime + NumPy 最小実装（fp32 / int8 `MatMulNBits`）
  - [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X / ESP32-P4 向け C++17 スタンドアロン実装
- 本リポジトリは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。元のモデル・コードは [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)・[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)（Apache License 2.0）、推論フレームワーク [Tencent/ncnn](https://github.com/Tencent/ncnn) は BSD 3-Clause License です。
