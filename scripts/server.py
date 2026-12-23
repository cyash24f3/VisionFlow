"""Manage only the background process started by this project's ./demo."""

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path.cwd()
cache = root / ".cache"
cache.mkdir(exist_ok=True)
record = cache / "server.pid"
python = root / ".venv/bin/python"
cmd = [str(python), "-m", "uvicorn", "visionflow.api:app", "--host", "127.0.0.1", "--port"]


def owned(pid, port):
    result = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "command="], capture_output=True, text=True
    )
    return result.returncode == 0 and result.stdout.strip() == " ".join([*cmd, str(port)])


def main():
    if record.exists():
        pid, port = map(int, record.read_text().split())
        if pid > 1 and owned(pid, port):
            if sys.argv[1] == "start":
                print(f"Already running at http://127.0.0.1:{port}")
                return
            os.kill(pid, signal.SIGTERM)
            for _ in range(300):
                if not owned(pid, port):
                    record.unlink(missing_ok=True)
                    print("Stopped VisionFlow.")
                    return
                time.sleep(0.1)
            raise SystemExit("Shutdown still pending. Allow the active run to finish.")
        record.unlink(missing_ok=True)
    if sys.argv[1] == "stop":
        print("No matching VisionFlow process. Nothing stopped.")
        return
    port = int(os.getenv("VISIONFLOW_PORT", "8011"))
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit("Port unavailable. Set VISIONFLOW_PORT and retry.") from None
    with (cache / "server.log").open("w") as log:
        child = subprocess.Popen(
            [*cmd, str(port)],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    record.write_text(f"{child.pid} {port}")
    url = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if child.poll() is not None:
            break
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as response:
                if response.status == 200:
                    print(url)
                    return
        except urllib.error.HTTPError:
            break
        except OSError:
            time.sleep(0.5)
    raise SystemExit(
        "Health unavailable. Check .cache/server.log, then run ./demo stop before retrying."
    )


if __name__ == "__main__":
    main()
