"""Керування чергою з ПК (HTTP не потрібен, пише прямо в colab/_state).

python -m colab.cli submit --name smoke --env infer --cmd "python -m hw4.infer ..." [--worker w1] [--after ID] [--wait]
python -m colab.cli status | watch | log ID [-n 30] | wait ID | cancel ID
python -m colab.cli notebooks --server https://....trycloudflare.com
"""
import argparse
import json
import sys
import time

from .server import Queue


def tail(q, job_id, n):
    p = q.logs / f"{job_id}.log"
    if not p.exists():
        return ""
    text = p.read_bytes()[-20000:].decode("utf-8", "replace").replace("\r", "\n")
    return "\n".join([ln for ln in text.splitlines() if ln.strip()][-n:])


def wait(q, job_id, n):
    while q.load(job_id)["status"] in ("pending", "running"):
        time.sleep(5)
    job = q.load(job_id)
    print(tail(q, job_id, n))
    print(f"{job_id}: {job['status']} rc={job['rc']} outputs={job['outputs']}")
    return 0 if job["status"] == "done" else 1


def watch(q, n, until_all=False):
    """Повернутися, щойно будь-яке незавершене завдання закінчиться; з until_all — на першому збої або коли все готово."""
    open_ids = [j["id"] for j in q.all() if j["status"] in ("pending", "running")]
    while open_ids:
        finished = [i for i in open_ids if q.load(i)["status"] not in ("pending", "running")]
        failed = any(q.load(i)["status"] == "failed" for i in finished)
        if finished and (not until_all or failed or len(finished) == len(open_ids)):
            for job_id in finished:
                job = q.load(job_id)
                print(f"== {job_id}: {job['status']} rc={job['rc']} outputs={job['outputs']}")
                print(tail(q, job_id, n))
            return
        time.sleep(5)
    print("черга порожня")


def notebook(server, token, name):
    cells = [
        "# Colab: Runtime → Change runtime type → T4 GPU. Secrets (ключик зліва): HF_TOKEN. Потім Run all.\n"
        f"SERVER = {server!r}\nTOKEN = {token!r}\nNAME = {name!r}",
        "!nvidia-smi\n!pip install -q uv",
        "import os, urllib.request\n"
        "os.environ.update(HW4_SERVER=SERVER, HW4_TOKEN=TOKEN, HW4_NAME=NAME)\n"
        "try:\n"
        "    from google.colab import userdata\n"
        "    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')\n"
        "except Exception as e:\n"
        "    print('HF_TOKEN недоступний:', e)\n"
        "req = urllib.request.Request(SERVER + '/api/worker.py', headers={'Authorization': 'Bearer ' + TOKEN, "
        "'User-Agent': 'hw-worker'})\n"
        "open('/content/worker.py', 'wb').write(urllib.request.urlopen(req).read())",
        "!python -u /content/worker.py",
    ]
    return {"nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": c.splitlines(keepends=True)} for c in cells]}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--name", required=True)
    s.add_argument("--cmd", required=True)
    s.add_argument("--env", default="infer", choices=["none", "infer", "train"])
    s.add_argument("--worker")
    s.add_argument("--after")
    s.add_argument("--input", action="append", default=[], help="додаткові локальні файли для воркера (glob)")
    s.add_argument("--wait", action="store_true")
    sub.add_parser("status")
    w = sub.add_parser("watch")
    w.add_argument("-n", type=int, default=15)
    w.add_argument("--all", action="store_true", help="чекати всю чергу (або перший збій)")
    for name in ("log", "wait", "cancel"):
        p = sub.add_parser(name)
        p.add_argument("id")
        p.add_argument("-n", type=int, default=30)
    nb = sub.add_parser("notebooks")
    nb.add_argument("--server", required=True)
    nb.add_argument("--names", nargs="+", default=["w1", "w2"])
    args = ap.parse_args()
    q = Queue()

    if args.action == "submit":
        job_id = q.submit(args.cmd, args.env, args.worker, args.after, args.input, args.name)
        print(job_id)
        if args.wait:
            sys.exit(wait(q, job_id, 30))
    elif args.action == "status":
        for p in sorted(q.state.glob("seen-*")):
            print(f"worker {p.name[5:]}: останній запит черги {time.time() - float(p.read_text()):.0f} с тому")
        for j in q.all()[-20:]:
            beat = f"{time.time() - j['heartbeat']:.0f}с" if j["status"] == "running" else ""
            print(f"{j['id']:<40} {j['status']:<9} {j['assigned'] or j['worker'] or '-':<4} {beat}")
    elif args.action == "watch":
        watch(q, args.n, args.all)
    elif args.action == "log":
        print(tail(q, args.id, args.n))
    elif args.action == "wait":
        sys.exit(wait(q, args.id, args.n))
    elif args.action == "cancel":
        with q.lock:
            job = q.load(args.id)
            job["status"] = "cancelled"
            q.save(job)
    elif args.action == "notebooks":
        for name in args.names:
            path = q.state / f"{name}.ipynb"
            path.write_text(json.dumps(notebook(args.server, q.token(), name), ensure_ascii=False, indent=1),
                            encoding="utf-8")
            print(path)


if __name__ == "__main__":
    main()
