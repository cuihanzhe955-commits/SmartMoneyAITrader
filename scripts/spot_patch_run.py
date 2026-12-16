"""Windows-only isolated runner for the fixed offline experiment on public archives."""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts import spot_train_scratch as scratch

ACTIONS = ("inputs", "train", "eval", "verify", "audit", "resume")


def command(exe, action):
    if action not in ACTIONS:
        raise ValueError("unsupported offline action")
    payload = (
        "import runpy,sys\n"
        "from scripts.spot_train_scratch import _worker,_offline\n"
        "_worker(False)\n"
        "sys.addaudithook(_offline)\n"
        f"sys.argv=['spot_patch_{action}']\n"
        f"runpy.run_module('scripts.spot_patch_{action}',run_name='__main__')"
    )
    return [str(exe), "-s", "-B", "-X", "utf8", "-u", "-c", payload]


def run():
    parser = argparse.ArgumentParser(description="仅离线读取已归档行情并训练或复验，不连接交易所。")
    parser.add_argument("action", choices=ACTIONS)
    action = parser.parse_args().action
    project = Path(__file__).resolve().parents[1]
    exe = project / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
    if sys.platform != "win32" or not exe.is_file():
        raise RuntimeError("需要项目在 Windows 上的独立训练环境。")
    with scratch.scratch() as temp:
        subprocess.run(
            command(exe, action),
            cwd=project,
            env=scratch.environment(temp),
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            check=True,
        )


if __name__ == "__main__":
    run()
