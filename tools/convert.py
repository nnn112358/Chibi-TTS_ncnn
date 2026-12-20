# Author: @nnn112358
"""公式の int8 GGUF と設定ファイルから ncnn モデル（models/）を生成する（numpy のみ）。

  uv run --no-project --with numpy \\
    python tools/convert.py --weights /path/to/chibi-weights

必要なファイル（Hugging Face の公式配布物）:
  <weights>/tts/config.json
  <weights>/tts/chibi-runtime/chibi-tts-int8.gguf
  <weights>/yomi/config.json
  <weights>/yomi/words.tsv
  <weights>/yomi/chibi-runtime/chibi-yomi-int8.gguf

再量子化せず、GGUF の Q8_0 をそのまま ncnn の quantize_term=900 へ格納する。
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLOCK = 32
Q8_0 = np.dtype([("scale", "<f2"), ("q", "i1", BLOCK)])
GGUF_MAGIC = 0x46554747
_SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

SYMBOLS = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!",
    "a", "i", "u", "e", "o", "A", "I", "U", "E", "O",
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v",
    "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy",
    "kw", "gw",
]
TTS_CONFIG_KEYS = (
    "sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop", "noise_fft", "noise_hop",
    "cep_causal", "cep_anti", "noise_cep", "harmonic_limit", "phase_noise", "phase_noise_start",
    "phase_noise_full", "phase_noise_smooth", "max_tokens", "max_frames", "pitch_reference_hz", "voices",
)
YOMI_CONFIG_KEYS = ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")


def read_gguf(path: Path | str) -> dict:
    """GGUF v3 を読み込み {名前: fp32 配列 または (int8 配列, fp16 scale 配列)} を返す。"""
    data = Path(path).read_bytes()
    pos = 0

    def take(fmt: str):
        nonlocal pos
        (value,) = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return value

    def read_str() -> str:
        nonlocal pos
        n = take("Q")
        pos += n
        return data[pos - n : pos].decode()

    def read_val(kind: int):
        if kind == 8:
            return read_str()
        if kind == 9:
            elem_kind, n = take("I"), take("Q")
            return [read_val(elem_kind) for _ in range(n)]
        return take(_SCALAR_FMT[kind])

    if take("I") != GGUF_MAGIC or take("I") != 3:
        raise ValueError(f"{path} は GGUF v3 ではありません")

    n_tensors = take("Q")
    n_keys = take("Q")
    meta = {read_str(): read_val(take("I")) for _ in range(n_keys)}
    table = [
        (read_str(), [take("Q") for _ in range(take("I"))][::-1], take("I"), take("Q"))
        for _ in range(n_tensors)
    ]

    align = meta.get("general.alignment", 32)
    base = (pos + align - 1) // align * align
    tensors = {}
    for name, shape, kind, offset in table:
        count = int(np.prod(shape))
        if kind == 0:
            tensors[name] = np.frombuffer(data, "<f4", count, base + offset).reshape(shape)
        elif kind == 8:
            raw = np.frombuffer(data, Q8_0, count // BLOCK, base + offset)
            tensors[name] = (raw["q"].reshape(shape), raw["scale"].reshape(*shape[:-1], -1))
        else:
            raise ValueError(f"{name}: 未対応の型 {kind}（float32 と Q8_0 のみ対応）")
    return tensors


def dequantize(tensor) -> np.ndarray:
    if not isinstance(tensor, tuple):
        return tensor
    q, scale = tensor
    return (q.reshape(*scale.shape, BLOCK) * scale.astype(np.float32)[..., None]).reshape(q.shape)


class NetBuilder:
    """ncnn の .param / .bin を構築する。複数箇所で参照される blob には保存時に Split を自動挿入する。"""

    def __init__(self, tensors: dict, used: set[str]):
        self.tensors = tensors
        self.used = used
        self.layers: list[list] = []
        self.bin_chunks: list[bytes] = []
        self.count = 0

    def weight(self, name: str):
        self.used.add(name)
        return self.tensors[name]

    def add(self, kind: str, inputs: list[str], params: str = "", outputs: int = 1, blobs=()):
        self.count += 1
        tops = [f"b{self.count}" + (f"_{i}" if outputs > 1 else "") for i in range(outputs)]
        self.layers.append([kind, f"{kind.lower()}{self.count}", list(inputs), tops, params])
        for blob in blobs:
            raw = blob.tobytes()
            self.bin_chunks.append(raw + b"\0" * (-len(raw) % 4))
        return tops[0] if outputs == 1 else tops

    def input(self, name: str) -> str:
        self.layers.append(["Input", name, [], [name], ""])
        return name

    def linear(self, x: str, name: str, rows=slice(None), bias: bool = True, extra=0):
        sep = "" if name[-1] in "._" else "."
        w = self.weight(f"{name}{sep}weight")
        b = np.float32(self.weight(f"{name}{sep}bias")[rows] + extra) if bias else None
        fp32_flag = np.zeros(1, "<u4")
        if isinstance(w, tuple):
            q = np.ascontiguousarray(w[0][rows])
            scale = np.ascontiguousarray(w[1][rows])
            blobs = [q, *((fp32_flag, b) if bias else ()), scale]
            params = f"3=1 5=1 6=1 8={len(q)} 9={q.shape[1]} 10={4 if bias else -1} 18=900"
            return self.add("Gemm", [x], params, blobs=blobs)
        w = np.ascontiguousarray(w[rows])
        blobs = [fp32_flag, w, *((b,) if bias else ())]
        return self.add("InnerProduct", [x], f"0={len(w)} 1={int(bias)} 2={w.size}", blobs=blobs)

    def embed(self, x: str, name: str):
        w = self.weight(f"{name}.weight")
        if isinstance(w, tuple):
            return self.add("Embed", [x], f"0={w[0].shape[1]} 1={len(w[0])} 3={w[0].size} 18=900", blobs=[w[0], w[1]])
        return self.add("Embed", [x], f"0={w.shape[1]} 1={len(w)} 3={w.size}", blobs=[np.zeros(1, "<u4"), w])

    def add_op(self, a: str, b: str):
        return self.add("BinaryOp", [a, b], "0=0")

    def layer_norm(self, x: str, name: str):
        w = self.weight(f"{name}.weight")
        return self.add("LayerNorm", [x], f"0={len(w)} 1=1e-5", blobs=[w, self.weight(f"{name}.bias")])

    def attention(self, x: str, project: str, out: str, heads: int, memory: str | None = None, rotary=None):
        channels = self.tensors[project + "weight"][0].shape[1]

        def split_heads(source: str, idx: int) -> str:
            proj = self.linear(source, project, slice(idx * channels, (idx + 1) * channels))
            reshaped = self.add("Reshape", [proj], f"0={channels // heads} 1={heads} 2=-1")
            return self.add("Permute", [reshaped], "0=2")

        q = split_heads(x, 0)
        k = split_heads(memory or x, 1)
        v = split_heads(memory or x, 2)
        if rotary:
            q = self.add("RotaryEmbed", [q, *rotary], "0=1")
            k = self.add("RotaryEmbed", [k, *rotary], "0=1")
        attn = self.add("Permute", [self.add("SDPA", [q, k, v])], "0=2")
        merged = self.add("Reshape", [attn], f"0={channels} 1=-1")
        return self.linear(merged, out)

    def tts_stack(self, x: str, name: str, num_layers: int, heads: int, rotary):
        for i in range(num_layers):
            prefix = f"{name}.blocks.{i}."
            attn = self.attention(self.layer_norm(x, prefix + "norm1"), prefix + "attention.qkv.", prefix + "attention.out", heads, rotary=rotary)
            x = self.add_op(x, attn)

            w = self.weight(prefix + "depthwise.weight")
            y = self.add("Permute", [self.layer_norm(x, prefix + "norm2")], "0=1")
            y = self.add(
                "ConvolutionDepthWise1D",
                [y],
                f"0={len(w)} 1={w.shape[1]} 4={w.shape[1] // 2} 5=1 6={w.size} 7={len(w)}",
                blobs=[np.zeros(1, "<u4"), w, self.weight(prefix + "depthwise.bias")],
            )
            y = self.add("GELU", [self.linear(self.add("Permute", [y], "0=1"), prefix + "expand")])
            x = self.add_op(x, self.linear(y, prefix + "project"))
        return self.layer_norm(x, name + ".norm")

    def yomi_layers(self, x: str, name: str, num_layers: int, heads: int, memory: str | None = None):
        for i in range(num_layers):
            prefix = f"{name}.layers.{i}."
            norm_idx = 1
            parts = [("self_attn", None)] + ([("multihead_attn", memory)] if memory else [])
            for part, src in parts:
                attn = self.attention(self.layer_norm(x, f"{prefix}norm{norm_idx}"), f"{prefix}{part}.in_proj_", f"{prefix}{part}.out_proj", heads, memory=src)
                x = self.add_op(x, attn)
                norm_idx += 1
            ff = self.add("ReLU", [self.linear(self.layer_norm(x, f"{prefix}norm{norm_idx}"), prefix + "linear1")])
            x = self.add_op(x, self.linear(ff, prefix + "linear2"))
        return x

    def save(self, stem_path: Path, outputs: dict[str, str]):
        rename = {blob: name for name, blob in outputs.items()}
        users: dict[str, int] = {}
        for layer in self.layers:
            for blob in layer[2]:
                users[blob] = users.get(blob, 0) + 1

        out_layers = []
        seen: dict[str, int] = {}
        for kind, name, bottoms, tops, params in self.layers:
            resolved_bottoms = []
            for blob in bottoms:
                if users[blob] + (blob in rename) > 1:
                    idx = seen.get(blob, 0)
                    seen[blob] = idx + 1
                    resolved_bottoms.append(f"{blob}_s{idx}")
                else:
                    resolved_bottoms.append(blob)

            resolved_tops = [rename.get(b, b) if not users.get(b) else b for b in tops]
            out_layers.append((kind, name, resolved_bottoms, resolved_tops, params))

            for blob in tops:
                n_users = users.get(blob, 0)
                if n_users + (blob in rename) > 1:
                    split_tops = [f"{blob}_s{j}" for j in range(n_users)]
                    if blob in rename:
                        split_tops.append(rename[blob])
                    out_layers.append(("Split", "split_" + blob, [blob], split_tops, ""))

        total_blobs = sum(len(layer[3]) for layer in out_layers)
        lines = [f"{k} {n} {len(b)} {len(t)} {' '.join(b + t)} {p}".rstrip() for k, n, b, t, p in out_layers]
        stem_path.with_suffix(".param").write_text("\n".join(["7767517", f"{len(out_layers)} {total_blobs}", *lines]) + "\n", encoding="utf-8")
        stem_path.with_suffix(".bin").write_bytes(b"".join(self.bin_chunks))
        print(f"{stem_path.stem}: {len(out_layers)} 層, {stem_path.with_suffix('.bin').stat().st_size / 1e6:.2f} MB")


def _count_layers(tensors: dict, prefix: str) -> int:
    return 1 + max(int(k[len(prefix) :].split(".")[0]) for k in tensors if k.startswith(prefix))


def build_models(tts: dict, yomi: dict, out_dir: Path):
    used_tts: set[str] = set()
    used_yomi: set[str] = set()
    heads = 4

    # 1. reader (文字 → かな)
    net = NetBuilder(yomi, used_yomi)
    x = net.add_op(net.linear(net.embed(net.input("chars"), "embed.0"), "embed.1", bias=False), net.embed(net.input("position"), "pos"))
    memory = net.yomi_layers(x, "encoder", _count_layers(yomi, "encoder.layers."), heads)
    slot = dequantize(net.weight("slot.weight"))
    y = net.add("Reshape", [net.linear(memory, "expand", extra=slot.reshape(-1))], f"0={slot.shape[1]} 1=-1")
    y = net.layer_norm(net.yomi_layers(y, "slot_encoder", _count_layers(yomi, "slot_encoder.layers."), heads), "norm")
    net.save(out_dir / "reader", {"memory": memory, "kana": net.linear(y, "out")})

    # 2. accent (モーラ + 文字特徴 → アクセント・境界・長音)
    net = NetBuilder(yomi, used_yomi)
    x = net.add_op(net.embed(net.input("moras"), "accent.embed"), net.embed(net.input("position"), "accent.pos"))
    memory = net.input("memory")
    y = net.layer_norm(net.yomi_layers(x, "accent.decoder", _count_layers(yomi, "accent.decoder.layers."), heads, memory), "accent.norm")
    net.save(out_dir / "accent", {k: net.linear(y, f"accent.{k}") for k in ("fall", "boundary", "long")})

    # 3. encoder (音素 → 隠れ状態・継続長)
    net = NetBuilder(tts, used_tts)
    x = net.add_op(net.add_op(net.embed(net.input("tokens"), "tokens"), net.embed(net.input("stress"), "stress")), net.embed(net.input("voice"), "voices"))
    hidden = net.tts_stack(x, "encoder", _count_layers(tts, "encoder.blocks."), heads, (net.input("cos"), net.input("sin")))
    y = hidden
    for i in ("1", "2"):
        w = dequantize(net.weight(f"duration.conv{i}.weight"))
        b = net.weight(f"duration.conv{i}.bias")
        w = np.ascontiguousarray(w.reshape(len(w), 3, -1).transpose(0, 2, 1))
        y = net.add("Convolution1D", [net.add("Permute", [y], "0=1")], f"0={len(w)} 1=3 4=1 5=1 6={w.size}", blobs=[np.zeros(1, "<u4"), w, b])
        y = net.layer_norm(net.add("Permute", [net.add("GELU", [y])], "0=1"), f"duration.norm{i}")
    net.save(out_dir / "encoder", {"hidden": hidden, "duration": net.linear(y, "duration.out")})

    # 4. prosody (フレーム展開 → 隠れ状態・韻律)
    net = NetBuilder(tts, used_tts)
    x = net.add_op(net.add_op(net.input("frames"), net.linear(net.input("offset"), "frame_position")), net.embed(net.input("voice"), "frame_voices"))
    hidden = net.tts_stack(x, "prosody_stack", _count_layers(tts, "prosody_stack.blocks."), heads, (net.input("cos"), net.input("sin")))
    net.save(out_dir / "prosody", {"hidden": hidden, "prosody": net.linear(hidden, "prosody_head")})

    # 5. acoustic (隠れ状態 + 韻律条件 → 調波・雑音ケプストラム)
    net = NetBuilder(tts, used_tts)
    x = net.add_op(net.input("hidden"), net.linear(net.input("condition"), "prosody_projection"))
    y = net.tts_stack(x, "acoustic_stack", _count_layers(tts, "acoustic_stack.blocks."), heads, (net.input("cos"), net.input("sin")))
    net.save(out_dir / "acoustic", {"harmonic": net.linear(y, "vocoder.harmonic"), "noise": net.linear(y, "vocoder.noise")})

    for tensors, used in ((tts, used_tts), (yomi, used_yomi)):
        unused = sorted(set(tensors) - used)
        if unused:
            raise SystemExit(f"未使用の重みがあります: {unused}")


def write_config_tsv(tts_cfg: dict, yomi_cfg: dict, out_path: Path):
    items = [(k, tts_cfg[k]) for k in TTS_CONFIG_KEYS] + [("symbols", SYMBOLS)] + [(k, yomi_cfg[k]) for k in YOMI_CONFIG_KEYS]
    lines = []
    for key, val in items:
        vals = [str(x) for x in (val if isinstance(val, list) else [val])]
        assert not any(set(x) & set("\t\n\r") for x in vals), key
        lines.append("\t".join([key, *vals]))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description="公式 int8 GGUF と config.json から ncnn モデルを生成")
    parser.add_argument("--weights", type=Path, required=True, help="tts/・yomi/ を含む公式重みディレクトリ")
    parser.add_argument("--out", type=Path, default=ROOT / "models", help="出力先ディレクトリ（既定: models/）")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tts = read_gguf(args.weights / "tts/chibi-runtime/chibi-tts-int8.gguf")
    yomi = read_gguf(args.weights / "yomi/chibi-runtime/chibi-yomi-int8.gguf")
    tts_cfg = json.loads((args.weights / "tts/config.json").read_text(encoding="utf-8"))
    yomi_cfg = json.loads((args.weights / "yomi/config.json").read_text(encoding="utf-8"))

    build_models(tts, yomi, args.out)
    write_config_tsv(tts_cfg, yomi_cfg, args.out / "config.tsv")
    shutil.copyfile(args.weights / "yomi/words.tsv", args.out / "words.tsv")


if __name__ == "__main__":
    main()
