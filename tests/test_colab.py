"""Сервер + воркер локально, без Colab і тунелю."""
import shutil
import threading
from pathlib import Path

from colab.server import Queue, make_server
from colab.worker import run

REPO = Path(__file__).resolve().parent.parent


def test_job_roundtrip(tmp_path):
    root = tmp_path / "pc"
    (root / "hw4").mkdir(parents=True)
    (root / "colab").mkdir()
    shutil.copy(REPO / "colab" / "worker.py", root / "colab" / "worker.py")
    (root / "hw4" / "job.py").write_text("open('runs/out.txt','w').write('x'*10); print('hello')", encoding="utf-8")
    q = Queue(root)
    srv = make_server(q, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    ok = q.submit("python hw4/job.py", name="ok")
    bad = q.submit("python -c \"raise SystemExit(3)\"", name="bad")
    blocked = q.submit("python hw4/job.py", after=bad, name="blocked")
    pinned = q.submit("python hw4/job.py", worker="other", name="pinned")
    run(url, q.token(), "w1", tmp_path / "vm", tmp_path / "venvs", once=True)
    srv.shutdown()
    assert q.load(ok)["status"] == "done"
    assert (root / "runs" / "out.txt").read_text() == "x" * 10
    assert "hello" in (q.logs / f"{ok}.log").read_text()
    assert q.load(bad)["status"] == "failed" and q.load(bad)["rc"] == 3
    assert q.load(blocked)["status"] == "pending"
    assert q.load(pinned)["status"] == "pending"


def test_requeue_and_auth(tmp_path):
    import urllib.error
    import urllib.request

    q = Queue(tmp_path)
    job = q.submit("echo", name="a")
    assert q.lease("w1")["id"] == job
    assert q.lease("w1")["attempts"] == 1  # перезапуск воркера: те саме завдання ще раз
    srv = make_server(q, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/lease?worker=x")
        raise AssertionError("без токена пустило")
    except urllib.error.HTTPError as e:
        assert e.code == 401
    finally:
        srv.shutdown()
