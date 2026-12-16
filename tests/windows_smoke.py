"""Actual Windows entries, interrupted isolated replay, owned-tree cleanup."""
from contextlib import closing
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from windows_instance import Instance
ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


def read_metadata(label, command):
    try:
        return subprocess.run(command, cwd=ROOT, check=True, capture_output=True,
                              encoding='ascii', errors='replace', timeout=5).stdout.strip()[:64]
    except (OSError, subprocess.SubprocessError):
        LOG.warning('Could not read replay diagnostic %s', label)
        return None


def replay_summary(response, interrupt, elapsed, python_version, source_head):
    if not isinstance(response, dict):
        response = {}
    state = response.get('state')
    config = state.get('config') if isinstance(state, dict) else None
    paper = isinstance(config, dict) and config.get('execution') == 'paper'
    if not paper:
        state = {}
    summary = dict(execution='paper', interrupt=interrupt, elapsed_seconds=elapsed,
                   report_exists=bool(paper and response.get('report')),
                   python_version=python_version, source_head=source_head)
    for key in ('lifecycle_status', 'current_activity'):
        value = state.get(key)
        summary[key] = value[:64] if isinstance(value, str) else None
    for key in ('t', 'next_scan', 'deadline', 'heartbeat'):
        value = state.get(key)
        summary[key] = value if type(value) is int and 0 <= value < 2**63 else None
    return json.dumps(summary, ensure_ascii=True)


def archive_replay(tmp, target, run_id, summary):
    try:
        trace = Path(tmp) / 'acceptance-performance.jsonl'
        if trace.exists():
            with trace.open('rb') as source, (target / f'{run_id}.jsonl').open('xb') as output:
                shutil.copyfileobj(source, output)
    except OSError as error:
        LOG.warning('Could not archive replay trace %s (%s)', run_id, type(error).__name__)
    try:
        with (target / f'{run_id}.summary.json').open('x', encoding='utf-8') as output:
            output.write(summary + '\n')
    except OSError as error:
        LOG.warning('Could not archive replay summary %s (%s)', run_id, type(error).__name__)


def run(interrupt=True):
    sys.path.insert(0, str(ROOT))
    from scripts.launcher import VENV_PY, dependencies_ok
    if not dependencies_ok():
        raise RuntimeError("Precondition: run start.bat --install-only before Windows smoke")
    run_id = uuid.uuid4().hex
    target = Path(os.environ.get('SMART_MONEY_PERF_OUTPUT', ROOT / 'artifacts/replay-traces'))
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        LOG.warning('Could not prepare replay archive %s (%s)', run_id, type(error).__name__)
    python_version = read_metadata('Python version', [str(VENV_PY), '-I', '-S', '--version'])
    source_head = read_metadata('source HEAD', ['git', 'rev-parse', '--verify', 'HEAD'])
    with tempfile.TemporaryDirectory(prefix='smat-windows-') as tmp:
        first = Instance(ROOT, tmp)
        second = None
        d = {}
        run_started = time.monotonic()
        try:
            launched=time.perf_counter()
            first.start()
            startup=time.perf_counter()-launched
            first.request('/api/sessions', {'consent': True, 'speed': 3600, 'settlement': 'close', 'capital': 1000, 'profile': 'normal', 'loss_limit': 90, 'breaker': 50})
            first.request('/api/command', {'cmd': 'start', 'id': 1})
            if interrupt:
                time.sleep(4)
                first.crash()
                launched=time.perf_counter()
                second = Instance(ROOT, tmp, entry='start.cmd')
                second.start()
                startup=time.perf_counter()-launched
            else:
                second = first
            until = time.monotonic() + 100
            while time.monotonic() < until:
                d = second.request('/api/state')
                if d.get('report'):
                    break
                time.sleep(1)
            assert d['state']['lifecycle_status'] == 'COMPLETED', 'Paper replay did not complete'
            assert d['report']['fills'] == 272 and abs(d['report']['nav'] - 943.8943549007662) < 1e-7, d['report']
            assert d['report']['end']-d['report']['start']==86400
            with closing(sqlite3.connect(Path(tmp)/'terminal.db')) as db:
                assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                times=[r[0] for r in db.execute('SELECT t FROM market_snapshots ORDER BY t')]
                assert times==list(range(d['report']['start'],d['report']['end']+1,60))
                ledger=[(t,symbol,kind,json.loads(data)) for t,symbol,kind,data in db.execute('SELECT t,symbol,kind,data FROM fills ORDER BY id')]
            print('PERF',dict(interrupt=interrupt,startup_seconds=startup,recovery_seconds=time.monotonic()-(until-100)),flush=True)
            # Verify the legacy stop.bat entry with a required instance identity.
            result = subprocess.run(['cmd', '/c', 'stop.bat', '--port', second.url.rsplit(':', 1)[1], '--instance-id', second.identity], cwd=ROOT, timeout=20)
            assert result.returncode == 0
            second.process.wait(timeout=15)
            assert second.process.returncode == 0
            print('PASS Windows start.bat/start.cmd/stop.bat, isolated restart, 272 fills, exact NAV, owned cleanup.')
        finally:
            elapsed = time.monotonic() - run_started
            try:
                try:
                    if second is not None and second is not first:
                        second.close()
                finally:
                    first.close()
            finally:
                summary = replay_summary(d, interrupt, elapsed, python_version, source_head)
                if sys.exc_info()[0] is not None:
                    try:
                        print(f'REPLAY FAILURE {run_id} {summary}', flush=True)
                    except OSError as error:
                        LOG.warning('Could not print replay summary %s (%s)', run_id, type(error).__name__)
                archive_replay(tmp, target, run_id, summary)
    assert not Path(tmp).exists()
    return ledger


if __name__ == '__main__':
    baseline=run(False)
    for _ in range(3):
        assert run()==baseline
