# Author: @nnn112358
"""ncnn 版の推論速度と消費メモリ（RSS）を測定する（Linux 専用・標準ライブラリのみ）。

  python3 tools/bench.py
  python3 tools/bench.py --models models --integer 1 --json bench.json
"""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STANDARD_TEXTS = [
    "今日はとてもいい天気ですね。",
    "駅の近くに新しいパン屋ができました。",
    "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。",
    "この本は図書館で借りることができます。",
    "冷たい水を一杯いただけますか？",
]
CLAUSE = "季節が変わるたびに、山の色も川の音も少しずつ違って見えるので、"
MEMORY_TEXTS = {
    "short": "今日はとてもいい天気ですね。",
    "medium": CLAUSE * 2 + "毎年来ても飽きません。",
    "long": CLAUSE * 5 + "毎年来ても飽きません。",
}


def _run_bench(program: Path, models: Path, integer: int, threads: int, texts: list[str], repeat: int) -> dict:
    cmd = [
        str(program),
        "--bench", str(repeat),
        "--models", str(models),
        "--integer", str(integer),
        "--threads", str(threads),
    ]
    out = subprocess.run(cmd, input="\n".join(texts) + "\n", check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def main():
    parser = argparse.ArgumentParser(description="Chibi-TTS ncnn 版の推論速度・RSS ベンチマーク")
    parser.add_argument("--program", type=Path, default=ROOT / "build/chibi", help="chibi 実行ファイル")
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="モデルディレクトリ")
    parser.add_argument("--integer", type=int, default=1, choices=(0, 1, 2), help="整数推論の範囲 (0/1/2)")
    parser.add_argument("--threads", type=int, default=1, help="スレッド数")
    parser.add_argument("--repeat", type=int, default=5, help="計測回数（予熱 1 回を除く）")
    parser.add_argument("--json", type=Path, help="結果 JSON の出力パス")
    args = parser.parse_args()

    res = _run_bench(args.program, args.models, args.integer, args.threads, STANDARD_TEXTS, args.repeat + 1)
    audio_s = sum(s["samples"] for s in res["sentences"]) / 24000
    voice_s = sum(statistics.median(s["voice_s"][1:]) for s in res["sentences"])
    yomi_s = sum(statistics.median(s["yomi_s"][1:]) for s in res["sentences"])

    speed = {
        "threads": args.threads,
        "integer": args.integer,
        "repeat": args.repeat,
        "audio_s": round(audio_s, 3),
        "voice_s": round(voice_s, 6),
        "yomi_s": round(yomi_s, 6),
        "rtf_voice": round(voice_s / audio_s, 5),
        "rtf_total": round((voice_s + yomi_s) / audio_s, 5),
        "xrt_voice": round(audio_s / voice_s, 2),
        "xrt_total": round(audio_s / (voice_s + yomi_s), 2),
        "load_s": round(res["load_s"], 5),
        "peak_rss_mib": round(res["peak_kib"] / 1024, 1),
    }
    print(
        f"速度 ({args.threads} thread, integer={args.integer}): "
        f"声 {voice_s * 1e3:.1f} ms (RTF {speed['rtf_voice']:.5f}, {speed['xrt_voice']:.1f}×), "
        f"読み {yomi_s * 1e3:.1f} ms 込み {(voice_s + yomi_s) * 1e3:.1f} ms (RTF {speed['rtf_total']:.5f}, {speed['xrt_total']:.1f}×), "
        f"読込 {res['load_s'] * 1e3:.1f} ms, 最大 RSS {speed['peak_rss_mib']:.1f} MiB"
    )

    memory = {}
    for label, text in MEMORY_TEXTS.items():
        runs = [_run_bench(args.program, args.models, args.integer, args.threads, [text], 3) for _ in range(3)]
        med_mib = lambda key: round(statistics.median(r[key] for r in runs) / 1024, 1)  # noqa: E731
        memory[label] = {
            "audio_s": round(runs[0]["sentences"][0]["samples"] / 24000, 2),
            "loaded_mib": med_mib("loaded_kib"),
            "peak_mib": med_mib("peak_kib"),
            "rss_mib": med_mib("rss_kib"),
        }
        print(f"メモリ ({label:6s}, {memory[label]['audio_s']:5.1f} s): 読込後 {memory[label]['loaded_mib']:4.1f} MiB / 最大 {memory[label]['peak_mib']:4.1f} MiB")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"speed": speed, "memory": memory}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
