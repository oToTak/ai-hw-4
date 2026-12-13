"""Виконання коду, написаного МОДЕЛЛЮ (tool use). Ми лише запускаємо його у підпроцесі з таймаутом."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import canon

_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(completion):
    blocks = _BLOCK.findall(completion or "")
    return blocks[-1].strip() if blocks else None


def run_code(code, timeout=5):
    """Повертає канонізований stdout (останній рядок) або None."""
    if not code:
        return None
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "snippet.py"
        path.write_text(code, encoding="utf-8")
        try:
            res = subprocess.run([sys.executable, "-I", str(path)], capture_output=True,
                                 text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return None
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    if res.returncode != 0 or not lines:
        return None
    out = lines[-1].strip()
    try:  # float-шум: 17.700000000000003 -> 17.7
        if re.fullmatch(r"-?\d+\.\d{9,}", out):
            out = str(round(float(out), 8))
    except ValueError:
        pass
    return canon(out)


def pot_answer(completion):
    return run_code(extract_code(completion))
