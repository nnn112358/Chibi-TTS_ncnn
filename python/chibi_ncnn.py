# Author: @nnn112358
"""chibi-tts を ncnn の Python バインディングと numpy で動かす。処理は cpp/src/chibi.cpp と同じ。
文字処理とボコーダは、同じフォルダの text.py・vocoder.py（Chibi-TTS_onnx からのコピー）を使う。

  python python/chibi_ncnn.py "今日はとてもいい天気ですね。" -o out.wav --models models

モデルは Gemm の quantize_term=900（int8）を使うので、それを読める ncnn（cpp/CMakeLists.txt と同じコミット）の
Python モジュールが要る（README の「Python で動かす」）。
"""
import math
import sys
from pathlib import Path

import ncnn
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import text as text_  # noqa: E402
import vocoder  # noqa: E402

F32 = np.float32
PEAK, TOKEN_MARGIN, ROTARY = 0.99, 12, 24


class TooLong(ValueError):
    pass


def _number(v):
    try:
        return int(v)
    except ValueError:
        return float(v)


class ChibiTTS:
    def __init__(self, models, threads=1, integer_yomi=True, integer_voice=False):
        models = Path(models)
        table = {k: v for k, *v in (line.split("\t") for line in (models / "config.tsv").read_text(encoding="utf-8").split("\n") if line)}
        lists = {"symbols", "chars", "tokens", "moras", "boundaries", "voices"}
        self.config = {k: v if k in lists else [_number(x) for x in v] if k == "phase_noise" else _number(v[0]) for k, v in table.items()}
        self.voices, self.sample_rate = self.config["voices"], self.config["sample_rate"]
        self.chars = {c: i for i, c in enumerate(self.config["chars"])}
        self.moras = {m: i for i, m in enumerate(self.config["moras"])}
        self.words = dict(line.split("\t") for line in (models / "words.tsv").read_text(encoding="utf-8").splitlines()[1:])
        angle = np.arange(self.config["max_frames"], dtype=F32)[:, None] / F32(10000) ** (np.arange(ROTARY, dtype=F32) / ROTARY)
        self.cos, self.sin = np.cos(angle).astype(F32), np.sin(angle).astype(F32)
        self.nets = {}
        for name, integer, cap in (("reader", integer_yomi, 4), ("accent", integer_yomi, 2), ("encoder", integer_voice, 2), ("prosody", integer_voice, 6), ("acoustic", integer_voice, 6)):
            net = ncnn.Net()
            net.opt.num_threads = min(threads, cap)      # C++ 版と同じ上限
            net.opt.use_int8_inference = integer
            net.opt.use_fp16_storage = net.opt.use_fp16_packed = net.opt.use_fp16_arithmetic = False
            if net.load_param(str(models / f"{name}.param")) or net.load_model(str(models / f"{name}.bin")):
                raise RuntimeError(f"読み込めない: {name}")
            self.nets[name] = net

    def _run(self, name, inputs, outputs):
        pools = ncnn.PoolAllocator(), ncnn.PoolAllocator()
        for p in pools:
            p.set_size_compare_ratio(0.5)
        e = self.nets[name].create_extractor()
        e.set_blob_allocator(pools[0])
        e.set_workspace_allocator(pools[1])
        arrays = {k: np.ascontiguousarray(v) for k, v in inputs.items()}      # Mat は numpy の領域を指すので、終わるまで残す
        for k, v in arrays.items():
            if e.input(k, ncnn.Mat(v)):
                raise RuntimeError(f"ncnn: {k}")
        out = []
        for k in outputs:
            status, m = e.extract(k)
            if status:
                raise RuntimeError(f"ncnn: {k}")
            out.append(np.array(m))      # プールを返す前に写す
            del m
        del e
        return out

    def read(self, text):
        normalized = text_.substitute(text_.normalize(text), self.words)
        if len(normalized) > self.config["max_chars"]:
            raise TooLong(f"{len(normalized)} 文字")
        ids = np.array([self.chars.get(c, self.chars["<unk>"]) for c in normalized], np.int32)
        memory, kana = self._run("reader", {"chars": ids, "position": np.arange(len(ids), dtype=np.int32)}, ("memory", "kana"))
        best = kana.argmax(-1)
        fresh = (best != 0) & (best != np.concatenate(([0], best[:-1])))
        moras = text_.split_moras("".join(self.config["tokens"][i] for i in best[fresh]))
        if not moras:
            raise text_.NothingToRead("nothing to read")
        if len(moras) > self.config["accent_max_moras"]:
            raise TooLong(f"{len(moras)} モーラ")
        ids = np.array([self.moras.get(m, self.moras["<unk>"]) for m in moras], np.int32)
        fall, boundary, long_vowel = (v.argmax(-1).tolist() for v in self._run(
            "accent", {"moras": ids, "position": np.arange(len(ids), dtype=np.int32), "memory": memory}, ("fall", "boundary", "long")))
        tokens = text_.assemble(moras, fall, boundary, self.config["boundaries"])
        return tokens, *text_.layer1(normalized, tokens, [bool(v) for v in long_vowel])

    def synthesize_stream(self, symbols, pitch, voice, speed=1.0, pitch_shift=0.0, pitch_range=1.0, seed=0):
        cfg = self.config
        devoiced = np.array(text_.devoice(symbols, pitch))
        n = len(devoiced)
        if n > cfg["max_tokens"] - TOKEN_MARGIN:
            raise TooLong(f"{n} 音素")
        speaker = self.voices.index(voice)
        who = np.array([speaker], np.int32)
        hidden, duration = self._run("encoder", {
            "tokens": np.array([text_.SYMBOL_TO_ID[s] for s in devoiced], np.int32), "stress": np.array(pitch, np.int32), "voice": who,
            "cos": self.cos[:n], "sin": self.sin[:n]}, ("hidden", "duration"))

        log_frames, pause = duration.T
        length = np.maximum(np.round(np.expm1(np.clip(log_frames, 0, math.log1p(400))) / F32(speed)), 1).astype(np.int64)
        edge = np.isin(devoiced, (text_.BOS, text_.EOS))
        length[~(edge | np.isin(devoiced, text_.PHONES) | (pause > 0))] = 0
        frames = int(length.sum())
        if frames > cfg["max_frames"]:
            raise TooLong(f"{frames} フレーム")
        owner = np.repeat(np.arange(n), length)
        owned = length[owner].astype(F32)
        at = ((np.arange(frames) - (np.cumsum(length) - length)[owner]).astype(F32) + F32(0.5)) / owned
        offset = np.stack((at, 1 - at, np.log1p(owned) / 4), -1).astype(F32)
        rotary = {"cos": self.cos[:frames], "sin": self.sin[:frames]}
        hidden, prosody = self._run("prosody", {"frames": hidden[owner], "offset": offset, "voice": who, **rotary}, ("hidden", "prosody"))

        voiced = np.isin(devoiced, text_.VOWELS)[owner] | (prosody[:, 1] > 0)
        mean = F32(prosody[voiced, 0].sum(dtype=np.float64) / max(voiced.sum(), 1))
        contour = mean + (prosody[:, 0] - mean) * F32(pitch_range)
        f0 = np.clip(F32(cfg["pitch_reference_hz"]) * np.exp(contour + F32(pitch_shift)), cfg["f0_min"], cfg["f0_max"])
        condition = np.stack((np.clip(contour, -2, 1.8), voiced, np.clip(prosody[:, 2], -4.5, 3)), -1).astype(F32)
        harmonic, noise = self._run("acoustic", {"hidden": hidden, "condition": condition, **rotary}, ("harmonic", "noise"))

        lead, trail = int(length[0]) if edge[0] else 0, int(length[-1]) if edge[-1] else 0

        def blocks():
            start = 0
            for wave in vocoder.vocode(cfg, f0, harmonic, noise, seed, cfg["phase_noise"][speaker]):
                yield (wave * vocoder.edge_gain(lead, trail, frames * cfg["hop"], cfg["hop"], start, start + len(wave))).astype(F32)
                start += len(wave)
        return blocks()

    def synthesize(self, *args, **options):
        return np.concatenate(list(self.synthesize_stream(*args, **options)))

    def speak(self, text, voice="yamato", speed=1.0, pitch_shift=0.0, pitch_range=1.0, seed=0):
        stack, waves = text_.sentences(text_.finished(text))[::-1], []
        while stack:
            piece = stack.pop()
            try:
                _, symbols, pitch = self.read(piece)
                waves.append(self.synthesize(symbols, pitch, voice, speed, pitch_shift, pitch_range, seed + len(waves)))
            except text_.NothingToRead:
                continue
            except TooLong:
                parts = text_.shorter(piece)
                if not parts:
                    raise
                stack.extend(parts[::-1])
        if not waves:
            raise text_.NothingToRead("読める文がありません")
        wave = np.concatenate(waves)
        peak = float(np.abs(wave).max())
        return wave * F32(PEAK / peak) if peak > PEAK else wave


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("-o", "--output", default="out.wav")
    p.add_argument("--models", default=str(HERE.parent / "models"))
    p.add_argument("--voice", default="yamato")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--integer", type=int, default=1, help="0: なし、1: 読みだけ、2: 読みと声を整数で計算する")
    a = p.parse_args()
    tts = ChibiTTS(a.models, a.threads, a.integer >= 1, a.integer >= 2)
    vocoder.write_wav(a.output, tts.speak(a.text, a.voice), tts.sample_rate)
