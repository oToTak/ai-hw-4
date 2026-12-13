"""Зведення результатів: markdown-таблиця accuracy по skill для набору прогонів + приклади помилок.

python -m hw4.evaluate runs/val_*.jsonl --errors 3 > runs/summary.md
"""
import argparse
import collections
from pathlib import Path

from .common import load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--errors", type=int, default=0, help="скільки помилок показати на skill (для аналізу)")
    args = ap.parse_args()
    runs = {Path(p).stem: load_jsonl(p) for p in args.runs}
    names = list(runs)
    skills = sorted({it["skill"] for r in runs.values() for it in r})
    acc = {}
    for n, items in runs.items():
        tot, ok = collections.Counter(), collections.Counter()
        for it in items:
            tot[it["skill"]] += 1; ok[it["skill"]] += it["pred"] == it["gold"]
        acc[n] = ({s: ok[s] / tot[s] for s in tot}, sum(ok.values()) / sum(tot.values()))
    print("| skill | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for s in skills:
        print(f"| {s} | " + " | ".join(f"{acc[n][0].get(s, float('nan')):.2f}" for n in names) + " |")
    print("| **ALL** | " + " | ".join(f"**{acc[n][1]:.3f}**" for n in names) + " |")
    if args.errors:
        for n, items in runs.items():
            print(f"\n### Помилки: {n}")
            shown = collections.Counter()
            for it in items:
                if it["pred"] != it["gold"] and shown[it["skill"]] < args.errors:
                    shown[it["skill"]] += 1
                    print(f"- [{it['skill']}] {it['statement']} | gold={it['gold']} pred={it['pred']}")


if __name__ == "__main__":
    main()
