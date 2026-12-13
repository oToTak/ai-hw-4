"""Голосування прогонів: ft-модель (cot) + MamayLM з запуском коду (pot) + третій голос там, де двоє розійшлись.

python -m hw4.vote disagree --a runs/test_ft_m_fit_*.jsonl --b runs/test_m_pot_0.jsonl --out dis.jsonl
python -m hw4.vote merge --runs "runs/test_ft_m_fit_*.jsonl" "runs/test_m_pot_*.jsonl" "runs/test_ft_pot2_*.jsonl" --out runs/test_vote.jsonl
Перший прогін головний: при трьох різних відповідях (або без кворуму) лишається його відповідь.
"""
import argparse
import collections
import glob

from .common import dump_jsonl, load_jsonl


def load_run(patterns):
    items = {}
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            for it in load_jsonl(path):
                items[it["id"]] = it
    return items


def majority(preds):
    """preds[0] — головна відповідь; інша перемагає, лише якщо за неї строго більше голосів."""
    count = collections.Counter(p for p in preds if p is not None)
    if not count:
        return None
    top = max(count.values())
    return next(p for p in preds if p is not None and count[p] == top)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    d = sub.add_parser("disagree")
    d.add_argument("--a", nargs="+", required=True)
    d.add_argument("--b", nargs="+", required=True)
    d.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--runs", nargs="+", required=True, help="кожен аргумент — один голос (можна шаблон)")
    m.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.action == "disagree":
        a, b = load_run(args.a), load_run(args.b)
        rows = [{"id": i, "skill": it["skill"], "statement": it["statement"]}
                for i, it in b.items() if a[i]["pred"] != it["pred"]]
        dump_jsonl(args.out, rows)
        print(f"розбіжностей: {len(rows)} з {len(b)}")
        return

    voters = [load_run([p]) for p in args.runs]
    out, changed = [], 0
    for i, it in voters[0].items():
        pred = majority([v[i]["pred"] if i in v else None for v in voters])
        changed += pred != it["pred"]
        out.append({**{k: it[k] for k in ("id", "skill", "statement", "gold")}, "pred": pred})
    dump_jsonl(args.out, out)
    done = [x for x in out if x["gold"]]
    acc = f" acc={sum(x['pred'] == x['gold'] for x in done) / len(done):.4f}" if done else ""
    print(f"n={len(out)}, змінено голосуванням: {changed}{acc}")


if __name__ == "__main__":
    main()
