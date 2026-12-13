"""Colab-воркер (лише stdlib): бере завдання, качає свіжий код, виконує команду, віддає лог і runs/.

Його качає з сервера сам ноутбук. Параметри — env: HW4_SERVER, HW4_TOKEN, HW4_NAME.
"""
import hashlib
import io
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

CHUNK = 40 * 1024 * 1024  # quick tunnel не пропускає тіло понад ~100 МБ
MAX_OUTPUT = 600 * 1024 * 1024
POLL_S = 10


class Client:
    def __init__(self, server, token, name):
        self.server, self.token, self.name = server.rstrip("/"), token, name

    def call(self, path, data=None, tries=8, **q):
        q.setdefault("worker", self.name)
        url = f"{self.server}{path}?{urllib.parse.urlencode(q)}"
        for i in range(tries):
            req = urllib.request.Request(url, data=data, headers={
                "Authorization": f"Bearer {self.token}", "User-Agent": "hw-worker"},
                method="POST" if data is not None else "GET")
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    raise
                err = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = e
            if i == tries - 1:
                raise err
            time.sleep(min(60, 3 * 2 ** i))


def build_script(job, proj, venvs):
    """bash-скрипт: поставити venv потрібного env (один раз), потім виконати команду завдання."""
    lines = ["set -eo pipefail", f"cd '{proj}'"]
    env = job["env"]
    if env != "none":
        setup = json.loads((proj / "colab" / "envs.json").read_text(encoding="utf-8"))[env]
        venv = venvs / env
        marker = venv / f".ok-{hashlib.sha1(json.dumps(setup).encode()).hexdigest()[:10]}"
        if not marker.exists():
            lines += [c.replace("{venv}", str(venv)) for c in setup] + [f"touch '{marker}'"]
        lines += [f"export VIRTUAL_ENV='{venv}'", f"export PATH='{venv}/bin':\"$PATH\""]
    lines.append(job["cmd"])
    return "\n".join(lines) + "\n"


def run_job(api, job, proj, venvs):
    job_id = job["id"]
    _, blob = api.call("/api/code", job=job_id)
    zipfile.ZipFile(io.BytesIO(blob)).extractall(proj)
    (proj / "runs").mkdir(exist_ok=True)
    started = time.time() - 1
    log_path = proj / f".{job_id}.log"
    with open(log_path, "wb") as log:
        if os.name == "nt":  # лише для локального тесту
            proc = subprocess.Popen(job["cmd"], shell=True, cwd=proj, stdout=log, stderr=subprocess.STDOUT)
        else:
            script = proj / f".{job_id}.sh"
            script.write_text(build_script(job, proj, venvs), encoding="utf-8")
            proc = subprocess.Popen(["bash", str(script)], cwd=proj, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
        sent, cancelled, last = 0, False, 0.0
        while True:
            finished = proc.poll() is not None
            if finished or time.time() - last >= POLL_S:
                last = time.time()
                chunk = log_path.read_bytes()[sent:]
                sent += len(chunk)
                try:
                    _, resp = api.call("/api/log", data=chunk[-200_000:], job=job_id, tries=3)
                    stop = json.loads(resp)["cancel"]
                except Exception as e:  # зв'язок пропав — рахуємо далі, не губимо процес
                    print("heartbeat failed:", repr(e), flush=True)
                    sent -= len(chunk)
                    stop = False
                if stop and not finished:
                    cancelled = True
                    if os.name == "nt":
                        proc.kill()
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            if finished or cancelled:
                break
            time.sleep(1)
    if cancelled:
        return None
    for p in sorted((proj / "runs").rglob("*")):
        if p.is_file() and p.stat().st_mtime >= started and p.stat().st_size <= MAX_OUTPUT:
            upload(api, job_id, p, p.relative_to(proj).as_posix())
    api.call("/api/done", data=b"", job=job_id, rc=proc.returncode)
    return proc.returncode


def upload(api, job_id, path, rel):
    size, offset = path.stat().st_size, 0
    with open(path, "rb") as f:
        while True:
            data = f.read(CHUNK)
            final = offset + len(data) >= size
            api.call("/api/upload", data=data, job=job_id, rel=rel, offset=offset, final=int(final))
            offset += len(data)
            if final:
                return


def run(server, token, name, proj, venvs, once=False):
    api = Client(server, token, name)
    proj, venvs = Path(proj), Path(venvs)
    proj.mkdir(parents=True, exist_ok=True)
    print(f"worker {name} ready", flush=True)
    while True:
        try:
            code, body = api.call("/api/lease")
            if code == 200:
                job = json.loads(body)
                print(time.strftime("%H:%M:%S"), "job", job["id"], flush=True)
                rc = run_job(api, job, proj, venvs)
                print(time.strftime("%H:%M:%S"), "done rc", rc, flush=True)
            elif once:
                return
            else:
                time.sleep(POLL_S)
        except KeyboardInterrupt:
            return
        except Exception as e:  # воркер не має вмирати від одного завдання
            print("error:", repr(e), flush=True)
            if once:
                raise
            time.sleep(30)


if __name__ == "__main__":
    run(os.environ["HW4_SERVER"], os.environ["HW4_TOKEN"], os.environ["HW4_NAME"],
        os.environ.get("HW4_PROJ", "/content/proj"), os.environ.get("HW4_VENVS", "/content/venvs"))
