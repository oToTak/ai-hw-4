"""Зібрати submission.csv із прогону на test; порядок і id — як у sample_submission.csv."""
import argparse
import csv

from .common import DATA_DIR, canon, load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="прогін(и) на test, зокрема всі шарди")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    preds = {it["id"]: it["pred"] for p in args.runs for it in load_jsonl(p)}
    with open(DATA_DIR / "sample_submission.csv", encoding="utf-8", newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    missing = [i for i in ids if i not in preds]
    assert not missing, f"немає прогнозів для {len(missing)} id"
    none = 0
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "answer"])
        for i in ids:
            a = canon(preds[i]) if preds[i] is not None else None
            none += a is None
            w.writerow([i, a if a is not None else "0"])
    print(f"{len(ids)} rows -> {args.out}; без відповіді (записано 0): {none}")


if __name__ == "__main__":
    main()
