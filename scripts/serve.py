"""Supervise a separate worker and API where the platform mounts one volume."""

import signal
import subprocess
import sys
import time


def main():
    processes = [
        subprocess.Popen([sys.executable, "-m", "backend.modelops.worker"]),
        subprocess.Popen([sys.executable, "-m", "backend.modelops.api"]),
    ]

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    status = 0
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(.5)
        status = 1
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    raise SystemExit(status)


if __name__ == "__main__":
    main()
