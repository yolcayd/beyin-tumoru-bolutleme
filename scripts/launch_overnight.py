"""run_overnight.py'yi bu oturumdan bağımsız bir arka plan süreci olarak başlatır.

Windows: DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB (izin verilmezse onsuz),
çıktı logs/overnight.log. macOS'ta caffeinate ile sarılır. Başlatılan PID'i yazdırır.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pipeline import child_env  # noqa: E402


def main() -> None:
    extra = sys.argv[1:]
    log = ROOT / "logs" / "overnight.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "run_overnight.py"), *extra]
    out = open(log, "a", encoding="utf-8")
    kw = dict(cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env(),
              close_fds=True)
    sysname = platform.system()
    if sysname == "Windows":
        base = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:
            p = subprocess.Popen(cmd, creationflags=base | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw)
        except OSError:
            p = subprocess.Popen(cmd, creationflags=base, **kw)
    else:
        if sysname == "Darwin":
            cmd = ["caffeinate", "-dimsu", *cmd]
        p = subprocess.Popen(cmd, start_new_session=True, **kw)
    print(p.pid)


if __name__ == "__main__":
    main()
