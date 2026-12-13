"""Спільні утиліти: дані, фіксований val-спліт, канонізація відповіді, парсинг виходу моделі."""
import csv
import hashlib
import json
import math
import os
import re
from decimal import Decimal
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

DATA_DIR = Path(os.environ.get("HW4_DATA") or Path(__file__).resolve().parent.parent / "data")
VAL_FRACTION = 0.2


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_train():
    return read_csv(DATA_DIR / "train.csv")


def load_test():
    return read_csv(DATA_DIR / "test.csv")


def split_train(rows, val_fraction=VAL_FRACTION):
    """Детермінований стратифікований за skill спліт (за sha1 від id).

    Повертає (fit, val). Не залежить від seed-ів і порядку рядків.
    """
    by_skill = defaultdict(list)
    for r in rows:
        by_skill[r["skill"]].append(r)
    fit, val = [], []
    for skill in sorted(by_skill):
        group = sorted(by_skill[skill], key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        n_val = max(1, math.ceil(len(group) * val_fraction))
        val += group[:n_val]
        fit += group[n_val:]
    return fit, val


# ---------- канонізація відповіді ----------

_NUM = r"[-−–]?\d[\d\s ]*(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def canon(text):
    """Привести рядок до канонічного формату змагання або повернути None.

    ціле: 1220; десяткове з крапкою без кінцевих нулів: 3.5; дріб a/b у найпростішому вигляді.
    Дріб зі знаменником 1 -> ціле. Змішані числа ('1 1/2') не підтримуються (None).
    """
    if text is None:
        return None
    s = str(text).strip().replace(" ", " ").replace("−", "-").replace("–", "-")
    s = s.strip(" .;:$*`\"'")
    if not s:
        return None
    try:
        if "/" in s:
            a, b = s.split("/")
            a, b = a.replace(" ", ""), b.replace(" ", "")
            fr = Fraction(int(a), int(b))
        else:
            s = s.replace(" ", "").replace(",", ".")
            fr = Fraction(s)
            dec = format(Decimal(s).normalize(), "f")
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None
    if fr.denominator == 1:
        return str(fr.numerator)
    if "/" in s:
        return f"{fr.numerator}/{fr.denominator}"
    return dec


_ANSWER_RE = re.compile(r"Відповідь\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(completion):
    """Дістати число після останнього 'Відповідь:'. Якщо його нема — останнє число у тексті."""
    if completion is None:
        return None
    matches = _ANSWER_RE.findall(completion)
    if matches:
        tail = matches[-1].strip()
        m = re.search(_NUM, tail)
        if m:
            return canon(m.group(0))
        return None
    nums = re.findall(_NUM, completion)
    return canon(nums[-1]) if nums else None


def skill_formats(rows):
    """Для кожного skill: який формат відповідей зустрічається в train ('int'/'dec'/'frac')."""
    fm = defaultdict(set)
    for r in rows:
        a = r["answer"]
        fm[r["skill"]].add("frac" if "/" in a else "dec" if "." in a else "int")
    return dict(fm)


def accuracy_by_skill(rows, preds):
    """rows: список dict з id,skill,answer; preds: {id: канонічна відповідь або None}."""
    tot, ok = defaultdict(int), defaultdict(int)
    for r in rows:
        tot[r["skill"]] += 1
        ok[r["skill"]] += int(preds.get(r["id"]) == canon(r["answer"]))
    per = {k: ok[k] / tot[k] for k in tot}
    overall = sum(ok.values()) / max(1, sum(tot.values()))
    return overall, per, dict(tot)


def dump_jsonl(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
