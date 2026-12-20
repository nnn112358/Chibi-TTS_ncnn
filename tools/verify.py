# Author: @nnn112358
"""ncnn 版と公式 int8 重みを読ませた PyTorch 版の読み・波形一致を検証する（開発用）。

事前ビルド:
  cmake -S cpp -B build -DCHIBI_TEST_LIBRARY=ON && cmake --build build -j

実行:
  uv run --no-project --python 3.12 \\
    --with torch==2.12.0 --with numpy --with safetensors \\
    python tools/verify.py --repos /path/to/repos --weights /path/to/chibi-weights
"""
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from convert import dequantize, read_gguf  # noqa: E402

TEXTS = [
    "今日はとてもいい天気ですね。",
    "駅の近くに新しいパン屋ができました。",
    "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。",
    "この本は図書館で借りることができます。",
    "冷たい水を一杯いただけますか？",
    "はい。",
    "え",
    "Thank you と言って、iPhoneでGoogleを開いた！",
    "重さは１．５kg、電圧は12kVです。「本当？」と彼は聞いた。",
    "東京特許許可局の局長は、今日急遽休暇を許可したそうです。\nそして、次の日も、また次の日も、誰も来なかった……",
    "長い文章では、" + "季節が変わるたびに、山の色も川の音も少しずつ違って見えるので、" * 7 + "毎年来ても飽きません。",
]
OPTIONS = [
    {},
    {"speed": 1.4, "pitch_shift": 0.1, "pitch_range": 1.5, "seed": 7},
    {"speed": 0.7, "pitch_range": 0.0, "seed": 3},
]


class NativeLibrary:
    def __init__(self, path: Path, models: Path, threads: int = 1, integer=(False, False)):
        c = ctypes.CDLL(str(path.resolve()))
        for name in ("chibi_error", "chibi_prepare", "chibi_normalize", "chibi_read"):
            getattr(c, name).restype = ctypes.c_char_p
        c.chibi_open.restype = ctypes.c_void_p
        c.chibi_speak.restype = ctypes.c_long
        c.chibi_speak.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_long,
        ]
        handle = ctypes.c_void_p(c.chibi_open(str(models).encode(), threads, int(integer[0]), int(integer[1])))
        if not handle:
            raise RuntimeError(c.chibi_error().decode())
        self.c = c
        self.handle = handle

    def _decode(self, ptr) -> str:
        if ptr is None:
            raise ValueError(self.c.chibi_error().decode())
        return ptr.decode()

    def read(self, text: str):
        tokens, symbols, pitch, devoiced = self._decode(self.c.chibi_read(self.handle, text.encode())).split("\t")
        return tokens, symbols.split(" "), [int(p) for p in pitch], tuple(devoiced.split(" "))

    def speak(self, text: str, voice: str, speed: float = 1.0, pitch_shift: float = 0.0, pitch_range: float = 1.0, seed: int = 0) -> np.ndarray:
        buf = np.zeros(24000 * 200, np.float32)
        n = self.c.chibi_speak(self.handle, text.encode(), voice.encode(), speed, pitch_shift, pitch_range, seed, buf.ctypes.data, len(buf))
        if n < 0:
            raise ValueError(self.c.chibi_error().decode())
        return buf[:n]


def _load_int8_into_torch(weights: Path, tts_model, yomi_model):
    for kind, module in (("tts", tts_model), ("yomi", yomi_model)):
        state = module.state_dict()
        gguf = weights / kind / f"chibi-runtime/chibi-{kind}-int8.gguf"
        for name, tensor in read_gguf(gguf).items():
            value = torch.from_numpy(np.array(dequantize(tensor), np.float32))
            shape = state[name].shape
            if len(shape) == 3 and value.ndim == 2 and shape[1] > 1:
                value = value.reshape(shape[0], shape[2], shape[1]).transpose(1, 2)
            state[name] = value.reshape(shape)
        module.load_state_dict(state)


def main() -> int:
    parser = argparse.ArgumentParser(description="ncnn 版と公式 int8 PyTorch 実装の読み・波形一致を検証")
    parser.add_argument("--library", type=Path, default=ROOT / "build/libchibi_test.so", help="共有ライブラリパス")
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="ncnn モデルディレクトリ")
    parser.add_argument("--repos", type=Path, required=True, help="chibi-tts / chibi-yomi の clone 先")
    parser.add_argument("--weights", type=Path, required=True, help="公式重みディレクトリ")
    parser.add_argument("--voice", choices=("yamato", "mio"), help="片方の声のみ検証")
    args = parser.parse_args()

    sys.path[:0] = [str(args.repos / "chibi-tts/src"), str(args.repos / "chibi-yomi/src")]
    from chibi_tts.infer import load, speak
    from chibi_tts.text import finished, reader, sentences

    model = load(args.weights / "tts")
    yomi = reader(args.weights / "yomi", args.weights / "yomi/words.tsv")
    _load_int8_into_torch(args.weights, model, yomi.model)

    torch.set_num_threads(4)
    lib = NativeLibrary(args.library, args.models)

    worst_snr = np.inf
    failed = 0
    for text in TEXTS:
        for sent in sentences(finished(text)):
            if len(sent) <= 512:
                ref = yomi.read(sent)
                got = lib.read(sent)
                if got[:3] != (ref.tokens, list(ref.symbols), list(ref.pitch)):
                    failed += 1
                    print("読み不一致:", sent, ref.tokens, got[0])

        for voice in [args.voice] if args.voice else ("yamato", "mio"):
            for opts in OPTIONS:
                ref = speak(model, yomi, text, voice, **opts)[0].numpy().astype(np.float64)
                wave = lib.speak(text, voice, **opts)
                if len(ref) != len(wave):
                    failed += 1
                    print("長さ不一致:", text[:20], voice, opts, len(ref), len(wave))
                    continue

                snr = 10 * np.log10(np.sum(ref**2) / max(np.sum((ref - wave) ** 2), 1e-20))
                worst_snr = min(worst_snr, snr)
                max_diff = float(np.abs(ref - wave).max())
                print(f"{snr:6.1f} dB  max_diff={max_diff:.1e}  {len(wave) / 24000:6.2f} s  {voice} {opts} {text[:16]!r}")

    print(f"不一致 {failed} 件、最小 SNR {worst_snr:.1f} dB")
    return 1 if failed or worst_snr < 40 else 0


if __name__ == "__main__":
    raise SystemExit(main())
