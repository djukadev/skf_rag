#!/usr/bin/env python3
"""Pokretanje i zaustavljanje lokalnog SKF web servera."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
APP = ROOT / 'app'
SERVER = APP / 'skf_chat' / 'server.py'
PYTHON = APP / '.venv' / 'bin' / 'python'
RUNTIME = APP / 'logs'
PID_FILE = RUNTIME / 'web-server.pid'
LOG_FILE = RUNTIME / 'web-server.log'
LOCK_FILE = RUNTIME / 'web-server.lock'


def identity(pid):
    """Proveri PID i vreme nastanka, da se ponovo upotrebljen PID ne ugasi."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        state_and_fields = stat[stat.rfind(')') + 2:].split()
        if state_and_fields[0] == 'Z':
            return None
        started = state_and_fields[19]
        arguments = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        if str(SERVER).encode() not in arguments:
            return None
        return started
    except (OSError, IndexError):
        return None


def tracked_process():
    try:
        record = json.loads(PID_FILE.read_text())
        pid = int(record['pid'])
        started = str(record['started'])
        if pid > 0 and identity(pid) == started:
            return pid
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def start():
    pid = tracked_process()
    if pid:
        print(f'Web server već radi (PID {pid}).')
        return 0
    PID_FILE.unlink(missing_ok=True)
    if not PYTHON.is_file():
        print(f'Nedostaje Python okruženje: {PYTHON}', file=sys.stderr)
        return 1
    # A fresh log makes the startup message unambiguous, including when the
    # port is already occupied. Never stop an untracked process.
    with LOG_FILE.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen([str(PYTHON), '-u', str(SERVER)], cwd=ROOT,
                                stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        content = LOG_FILE.read_text(encoding='utf-8', errors='replace')
        if proc.poll() is not None:
            print(f'Server nije pokrenut. Pogledajte {LOG_FILE}', file=sys.stderr)
            if content:
                print(content.strip(), file=sys.stderr)
            return 1
        if 'SKF chat: http://' in content:
            started = identity(proc.pid)
            if not started:
                print('Nije moguće potvrditi identitet servera.', file=sys.stderr)
                proc.terminate()
                proc.wait(timeout=5)
                return 1
            PID_FILE.write_text(json.dumps({'pid': proc.pid, 'started': started}))
            print(content.strip().splitlines()[-1])
            print(f'Server je pokrenut (PID {proc.pid}); log: {LOG_FILE}')
            return 0
        time.sleep(0.1)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    print(f'Server nije potvrdio pokretanje. Pogledajte {LOG_FILE}', file=sys.stderr)
    return 1


def stop():
    pid = tracked_process()
    if not pid:
        PID_FILE.unlink(missing_ok=True)
        print('Server kojim upravlja ova skripta nije pokrenut.')
        return 0
    started = identity(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        PID_FILE.unlink(missing_ok=True)
        print('Server je već zaustavljen.')
        return 0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if identity(pid) != started:
            PID_FILE.unlink(missing_ok=True)
            print('Web server je zaustavljen.')
            return 0
        time.sleep(0.1)
    print(f'Server (PID {pid}) se nije zaustavio; proverite proces.', file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--start', action='store_true', help='Pokreni server u pozadini')
    group.add_argument('--stop', action='store_true', help='Zaustavi server koji je ova skripta pokrenula')
    args = parser.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return start() if args.start else stop()


if __name__ == '__main__':
    sys.exit(main())
