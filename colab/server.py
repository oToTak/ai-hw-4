"""Черга завдань для Colab-воркерів (stdlib). Спрощено з GreatSolutions/compute/colab-queue-workers.

Завдання створює ЛИШЕ локальний CLI (файлами в colab/_state/jobs). Через тунель воркер може тільки:
взяти завдання, скачати код, слати лог, залити результати в runs/ і сказати «готово».
"""
import argparse
import hmac
import io
import json
import os
import re
import secrets
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
GRACE_S = 10 * 60  # без heartbeat довше — завдання повертається в чергу
MAX_ATTEMPTS = 3
CODE_GLOBS = ["hw4/*.py", "data/*.csv", "data/*.jsonl", "colab/envs.json"]
SAFE_OUT = re.compile(r"^runs/[A-Za-z0-9_\-./]+$")


class Queue:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.state = self.root / "colab" / "_state"
        self.jobs = self.state / "jobs"
        self.logs = self.state / "logs"
        for d in (self.jobs, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def token(self):
        p = self.state / "token"
        if not p.exists():
            p.write_text(secrets.token_urlsafe(24), encoding="utf-8")
        return p.read_text(encoding="utf-8").strip()

    def _read(self, path):
        for _ in range(50):  # Windows: читання падає, якщо файл саме замінюють
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except PermissionError:
                time.sleep(0.05)
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self, job_id):
        return self._read(self.jobs / f"{job_id}.json")

    def save(self, job):
        tmp = self.jobs / f"{job['id']}.tmp"
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        for _ in range(50):  # Windows: replace падає, якщо файл саме читають
            try:
                os.replace(tmp, self.jobs / f"{job['id']}.json")
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, self.jobs / f"{job['id']}.json")

    def all(self):
        out = []
        for p in sorted(self.jobs.glob("*.json")):
            out.append(self._read(p))
        return out

    def submit(self, cmd, env="none", worker=None, after=None, inputs=(), name="job"):
        job_id = f"{time.strftime('%m%d-%H%M%S')}{int(time.time() * 1000) % 1000:03d}-" + re.sub(r"[^A-Za-z0-9_-]", "-", name)[:30]
        while (self.jobs / f"{job_id}.json").exists():
            job_id += "x"
        self.save({"id": job_id, "cmd": cmd, "env": env, "worker": worker, "after": after,
                   "inputs": list(inputs), "status": "pending", "assigned": None, "attempts": 0,
                   "heartbeat": None, "created": time.time(), "rc": None, "outputs": []})
        return job_id

    def requeue(self, job, why):
        job["attempts"] += 1
        job["status"] = "failed" if job["attempts"] >= MAX_ATTEMPTS else "pending"
        job["assigned"] = None
        self.save(job)
        self.append_log(job["id"], f"\n[server] requeue: {why} -> {job['status']}\n".encode())

    def append_log(self, job_id, data):
        with open(self.logs / f"{job_id}.log", "ab") as f:
            f.write(data)

    def lease(self, worker):
        with self.lock:
            (self.state / f"seen-{re.sub(r'[^A-Za-z0-9_-]', '', worker)}").write_text(str(time.time()))
            jobs = self.all()
            for j in jobs:
                if j["status"] == "running":
                    if j["assigned"] == worker:
                        self.requeue(j, "воркер перезапустився")
                    elif time.time() - j["heartbeat"] > GRACE_S:
                        self.requeue(j, "нема heartbeat")
            jobs = self.all()
            status = {j["id"]: j["status"] for j in jobs}
            for j in jobs:
                if j["status"] != "pending" or j["worker"] not in (None, worker):
                    continue
                if j["after"] and status.get(j["after"]) != "done":
                    continue
                j.update(status="running", assigned=worker, heartbeat=time.time())
                self.save(j)
                return j
        return None

    def bundle(self, job):
        buf = io.BytesIO()
        seen = set()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for pattern in CODE_GLOBS + job["inputs"]:
                for p in sorted(self.root.glob(pattern)):
                    rel = p.relative_to(self.root).as_posix()
                    if p.is_file() and rel not in seen:
                        seen.add(rel)
                        z.write(p, rel)
        return buf.getvalue()


def make_server(queue, port=8765):
    token = queue.token()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, body=b"", ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            got = self.headers.get("Authorization", "")
            return hmac.compare_digest(got.encode(), f"Bearer {token}".encode())

        def handle_request(self, method):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            length = int(self.headers.get("Content-Length") or 0)
            if not self.authorized() or length > 64 * 1024 * 1024:
                self.close_connection = True
                return self.reply(401 if length <= 64 * 1024 * 1024 else 413)
            body = self.rfile.read(length) if length else b""
            try:
                return self.route(method, url.path, q, body)
            except (KeyError, FileNotFoundError, ValueError) as e:
                return self.reply(400, {"error": repr(e)})

        def route(self, method, path, q, body):
            if path == "/api/worker.py":
                return self.reply(200, (queue.root / "colab" / "worker.py").read_bytes(), "text/plain")
            if path == "/api/lease":
                job = queue.lease(q["worker"])
                return self.reply(200, job) if job else self.reply(204)
            if not re.fullmatch(r"[A-Za-z0-9_-]+", q["job"]):
                raise ValueError("bad job id")
            if path == "/api/code":
                return self.reply(200, queue.bundle(queue.load(q["job"])), "application/zip")
            with queue.lock:
                job = queue.load(q["job"])
                mine = job["status"] == "running" and job["assigned"] == q["worker"]
                if path == "/api/log":
                    if mine:
                        queue.append_log(job["id"], body)
                        job["heartbeat"] = time.time()
                        queue.save(job)
                    return self.reply(200, {"cancel": not mine})
                if not mine:
                    return self.reply(409, {"error": "job is not yours"})
                if path == "/api/upload":
                    rel = q["rel"]
                    if not SAFE_OUT.match(rel) or ".." in rel:
                        raise ValueError("bad path")
                    dest = queue.root / rel
                    part = dest.with_name(dest.name + ".part")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with open(part, "wb" if int(q["offset"]) == 0 else "r+b") as f:
                        f.seek(int(q["offset"]))
                        f.write(body)
                    job["heartbeat"] = time.time()
                    if q.get("final") == "1":
                        os.replace(part, dest)
                        job["outputs"].append(rel)
                    queue.save(job)
                    return self.reply(200, {})
                if path == "/api/done":
                    rc = int(q["rc"])
                    job.update(status="done" if rc == 0 else "failed", rc=rc, finished=time.time())
                    queue.save(job)
                    return self.reply(200, {})
            return self.reply(404)

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = make_server(Queue(), args.port)
    print(f"server: 127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
