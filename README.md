# Chibi-TTS for ncnn

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts) と、読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を、**C++17 と [ncnn](https://github.com/Tencent/ncnn) だけ**で動かす推論実装です。実行時に Python や ONNX Runtime は要りません。

- **出力**: 24 kHz、声は `yamato` と `mio` の 2 種類
- **サイズ**: 実行バイナリ 6.1 MB、モデル 17.0 MB（公式 int8 GGUF を再量子化せずに変換）
- **速度**: 1 スレッドで声 **RTF 0.0109（92 倍速）** / 全体 **RTF 0.0129（77 倍速）**、マルチスレッドで最小 **RTF 0.0059（169 倍速）**
- **メモリ**: 読込後 26 MiB、6 文合成時 32 MiB、29.3 秒単文でも 69 MiB
- **精度**: 公式 int8 PyTorch 版と読み・長さが一致し、波形の SNR は 48 dB 以上（[検証](#検証)）
- **Python 版**: 同じモデルを ncnn の Python バインディングと NumPy で動かす版もあります（[`python/`](#python-版python)）

## セットアップ

CMake 3.18 以上と C++17 コンパイラ（GCC / Clang）が必要です。変換済みモデルは [Releases](https://github.com/nnn112358/Chibi-TTS_ncnn/releases/latest) から直接ダウンロードできます。

### 1. リポジトリを取得してビルド

ncnn は CMake の `FetchContent` で自動取得され、推論に使う 26 レイヤーのみをビルドします（約 1 分）。

```sh
git clone https://github.com/nnn112358/Chibi-TTS_ncnn
cd Chibi-TTS_ncnn
cmake -S cpp -B build && cmake --build build -j
```

ローカルの ncnn ソースを使う場合は `-DFETCHCONTENT_SOURCE_DIR_NCNN=/path/to/ncnn` を付けます。

### 2. モデルを取得（`models/`）

**方法 A: Release から変換済みモデルを取得（推奨・Python 不要）**

```sh
curl -L https://github.com/nnn112358/Chibi-TTS_ncnn/releases/latest/download/chibi-tts-ncnn-models.tar.gz | tar -xz
```

<details>
<summary>方法 B: 公式 int8 GGUF から自分で変換する（uv + numpy が必要）</summary>

```sh
# 公式の int8 GGUF と設定ファイル（PyTorch 重みは不要）
uvx --from huggingface_hub hf download simulacra-inc/chibi-tts \
  config.json chibi-runtime/chibi-tts-int8.gguf \
  --local-dir ../chibi-weights/tts
uvx --from huggingface_hub hf download simulacra-inc/chibi-yomi \
  config.json words.tsv chibi-runtime/chibi-yomi-int8.gguf \
  --local-dir ../chibi-weights/yomi

# GGUF Q8_0 → ncnn (.param / .bin) へ再量子化なしで変換
uv run --no-project --with numpy \
  python tools/convert.py --weights ../chibi-weights
```

</details>

## 使い方

### CLI

```sh
./build/chibi "今日はとてもいい天気ですね。" -o out.wav
./build/chibi "おはようございます。" --voice mio --threads 4 --stream -o out_mio.wav
```

| オプション | 既定値 | 内容 |
| --- | --- | --- |
| `-o`, `--output` | `out.wav` | 出力 WAV のパス |
| `--models` | `models` | モデルのディレクトリ |
| `--voice` | `yamato` | 声（`yamato` / `mio`） |
| `--speed` | `1.0` | 話速（0.25〜4.0） |
| `--pitch-shift` | `0.0` | 声の高さ（log F0 に加算。0.058 で約半音） |
| `--pitch-range` | `1.0` | 抑揚の倍率（0.0〜3.0） |
| `--seed` | `0` | 乱数シード |
| `--threads` | `1` | スレッド数（推奨 2〜4。1 th / マルチ th 間で波形ビット一致） |
| `--integer` | `1` | 整数計算の範囲（`0`: なし、`1`: 読みのみ、`2`: 読みと声） |
| `--stream` | – | 波形を逐次書き出す（ピーク正規化なし） |

`--integer 1` は声モデルを公式 int8 と同じ計算（重み int8 × fp32 入力）で行うため高精度です。`--integer 2` は声も整数計算してさらに高速化しますが、公式 int8 とは波形位相が異なります。

### C++ API

```cpp
#include "chibi/chibi.h"

chibi::ChibiTTS tts("models", /*threads=*/4);

// 1 回の呼び出しで波形全体を取得（ピーク正規化あり）
std::vector<float> wave = tts.speak("おはようございます。", {.voice = "mio"});

// ストリーミング: 波形ブロック（最大約 0.7 秒）を順に受け取る
tts.speak_stream("おはようございます。", {.voice = "yamato"},
                 [](const float *samples, int count) { /* ... */ });
```

### Python 版（`python/`）

同じモデルを ncnn の Python バインディングと NumPy で動かす版です。処理は `cpp/src/chibi.cpp` と同じで、文字処理とボコーダは [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx) の `text.py`・`vocoder.py` をコピーして使います（onnxruntime は要りません）。

モデルが使う `quantize_term=900` は PyPI の `ncnn`（1.0.20261020）では読めないため（`load_param` が失敗する）、C++ 版と同じコミットの ncnn から Python モジュールをビルドします。`-DCHIBI_PYTHON=ON` を付けると、`build/ncnn/python/ncnn/` にモジュールができます。

```sh
uv venv .venv --python 3.12 && uv pip install --python .venv numpy pybind11
cmake -S cpp -B build -DCHIBI_PYTHON=ON \
  -DPython_EXECUTABLE=$PWD/.venv/bin/python -Dpybind11_DIR=$(.venv/bin/python -m pybind11 --cmakedir)
cmake --build build -j

PYTHONPATH=build/ncnn/python/ncnn .venv/bin/python python/chibi_ncnn.py "今日はとてもいい天気ですね。" -o out.wav --models models
```

オプションは `--voice`、`--threads`、`--integer`（C++ 版と同じ意味）です。Python から使うときは `ChibiTTS(models, threads, integer_yomi, integer_voice).speak(text, voice=...)` で波形（float32 の numpy 配列）を得られます。C++ 版との差は、`--integer 0` と `1` では SNR 70 dB でほぼ同じ波形です。`--integer 2`（全整数）では読みと長さは同じで、波形は少し変わります（丸めの違いと見られます）。

## 性能

Intel Core i9-12900H、Linux x86-64、6 文（音声 15.39 秒）、声 `yamato` での実測値です。スレッド数・文長スケーリングや詳細グラフは **[docs/benchmark.md](docs/benchmark.md)**（生データ: [bench_ncnn.json](docs/bench_ncnn.json) / [bench_onnx_vs_ncnn.json](docs/bench_onnx_vs_ncnn.json)）を参照してください。

| 設定 | 声合成 (RTF / 時間) | 全体 (RTF / 時間) | 最大 RSS (6 文 / 29.3 s) |
| --- | ---: | ---: | ---: |
| `integer=1`, 1 th *(既定)* | 0.0109 / 167 ms (92×) | 0.0129 / 199 ms (77×) | 32 / 69 MiB |
| `integer=2`, 1 th *(全整数)* | 0.0090 / 139 ms (111×) | 0.0111 / 171 ms (90×) | 32 / 79 MiB |
| `integer=1`, 4 th | 0.0074 / 114 ms (135×) | 0.0091 / 141 ms (110×) | 32 / 70 MiB |
| `integer=2`, 2 th *(6 文最速)* | **0.0059 / 91 ms (169×)** | **0.0076 / 118 ms (131×)** | **32 / 77 MiB** |
| *(比較)* ONNX int8, 1 th | 0.0169 / 260 ms (59×) | 0.0194 / 299 ms (52×) | 103 / 160 MiB |

![ONNX Runtime vs ncnn 同一条件比較（消費メモリ・RTF）](docs/memory_vs_length.png)

C++ 版と Python 版を、別の日に同じ条件（6 文 15.4 秒、読み＋声合成の合計、`integer=2`、1 回の慣らし＋5 回の中央値 × 3 プロセスの中央値）で比べた結果です。上の表とは測定日が違うため、値は少しずれます。

| 実装 | 1 スレッド（時間 / RTF） | 4 スレッド（時間 / RTF） | 最大 RSS（6 文 / 28.2 秒の 1 文、1 スレッド） |
| --- | ---: | ---: | ---: |
| C++ | **169 ms / 0.0110** | **127 ms / 0.0082** | **32 / 69 MiB** |
| Python | 245 ms / 0.0159 | 244 ms / 0.0159 | 70 / 115 MiB |

Python 版は C++ 版より時間が 1.4 倍（4 スレッドでは 1.9 倍）かかり、メモリも 6 文で約 38 MiB 多くなります。

手元の環境では次のコマンドで速度（RTF）と消費メモリを測定できます（Linux 専用、標準ライブラリのみ）。

```sh
python3 tools/bench.py --models models --integer 1 --threads 1
```

## ncnn バージョンとしくみ

### ncnn バージョン要件

- **固定コミット**: `Tencent/ncnn` **`ca64aee9ac658bb0a30a4b8fa2631aef1e5b354b`（2026-12-18 `master`）**
- **理由**: 公式 GGUF `Q8_0`（32 要素ブロック・fp16 スケール）をそのまま読み込む **`quantize_term=900`** を使用しています。リリース `20261020` には未収録のため master コミットに固定しています。将来の公式リリースへ移行する際は [cpp/CMakeLists.txt](cpp/CMakeLists.txt) の `NCNN_COMMIT` を更新し、`tools/verify.py` と `tools/bench.py` で検証してください。
- **アーキテクチャの注意**: Linux x86-64（AVX2 / AVX-512）で確認済みです。x86 の `SDPA` 実装は $T \times T$ のスコア行列を確保せずメモリが文長に比例（$O(T)$）しますが、ARM 実装ではバージョンにより $T \times T$ を確保する場合があります。

### 処理パイプラインと高速化

| 段階 | 実行 | 入力 → 出力 |
| --- | --- | --- |
| 読み | `reader` (ncnn) | 文字 → かな・文字特徴 |
| アクセント | `accent` (ncnn) | モーラ → 下がり目・境界・長音 |
| 音素化 | `cpp/src/text.cpp` | NFKC・英単語置換・かな → 音素とピッチ（無声化） |
| 継続長 | `encoder` (ncnn) | 音素 → 隠れ状態・フレーム数 |
| 韻律・音響 | `prosody` / `acoustic` (ncnn) | フレーム → F0・調波/雑音ケプストラム |
| ボコーダ | `cpp/src/vocoder.cpp` | F0・ケプストラム → 24 kHz 波形（8-lane SIMD STFT） |

- **メモリ・速度最適化**: 推論スコープ単位の共有 `ncnn::PoolAllocator`（終了時自動解放）、事前計算 Rotary テーブル、小ネット別スレッド上限、およびボコーダの OpenMP 並列化により、低 RSS のまま高速動作します。独自レイヤーは不使用です。

## 検証

`tools/verify.py` は、12 の文章 × 2 つの声 × 3 つの設定で、同じ公式 int8 GGUF を読ませた PyTorch 実装と比較します（読み・波形長すべて一致、最小 SNR 48 dB）。

```sh
cmake -S cpp -B build -DCHIBI_TEST_LIBRARY=ON && cmake --build build -j

uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors \
  python tools/verify.py --repos ../chibi-src --weights ../chibi-weights
```

## ファイル構成

```text
cpp/
├── CMakeLists.txt          ビルド設定（ncnn を固定コミットで取得）
├── include/chibi/
│   └── chibi.h             公開 C++ API（ChibiTTS / Options / Sink）
└── src/
    ├── chibi.cpp           推論本体（5 本の ncnn ネット制御）
    ├── vocoder.cpp         乱数（torch.randn 互換）・OpenMP 並列 8-lane SIMD ボコーダ
    ├── text.cpp            NFKC 正規化・文分割・英単語置換・音素化・無声化
    ├── tables.h            Unicode / かな / 単位テーブル
    ├── main.cpp            CLI（chibi コマンド）
    └── capi.cpp            検証用 C API（-DCHIBI_TEST_LIBRARY=ON）
python/
├── chibi_ncnn.py           Python 版の推論本体と CLI（ncnn Python バインディング）
├── text.py                 文字処理（Chibi-TTS_onnx からのコピー）
└── vocoder.py              NumPy ボコーダ（Chibi-TTS_onnx からのコピー）
tools/
├── convert.py              公式 int8 GGUF → models/
├── verify.py               公式 int8 PyTorch 版との一致検証
└── bench.py                速度（RTF）と最大 RSS の測定
docs/
├── benchmark.md            詳細な性能評価レポート
├── bench_ncnn.json         ncnn 実測データ
├── bench_onnx_vs_ncnn.json ONNX vs ncnn 同一条件比較データ
├── memory_vs_length.png    ONNX vs ncnn 比較グラフ（RSS・RTF）
├── ncnn_overview.svg       6 文推論時間（RTF）・RSS 比較グラフ
└── ncnn_scaling.svg        スレッド数・文長スケーリンググラフ
```

## 関連リポジトリ

- [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi): 元のモデルとコード（Apache License 2.0）
- [Chibi-TTS_onnx](https://github.com/nnn112358/Chibi-TTS_onnx): ONNX Runtime + NumPy 最小実装（fp32 / int8 `MatMulNBits`）
- [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X（ESP32-P4）向けの C++17 実装

## ライセンス・作者

- Author: [@nnn112358](https://github.com/nnn112358)
- License: [Apache License 2.0](LICENSE)（推論フレームワーク [Tencent/ncnn](https://github.com/Tencent/ncnn) は BSD 3-Clause License）
