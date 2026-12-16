"""Isolated, low-priority historical training and assessment. No exchange execution route."""

import argparse
import subprocess
import sys
from pathlib import Path

from scripts import spot_train_scratch as scratch

ACTIONS = ("inputs", "train", "archives", "eval", "verify", "resume")


def command(exe, action):
    if action not in ACTIONS:
        raise ValueError("unsupported action")
    code = (
        "import runpy,sys\n"
        "from scripts.spot_train_scratch import _worker,_offline\n"
        "_worker(False)\n"
        + ("" if action == "archives" else "sys.addaudithook(_offline)\n")
        + f"sys.argv=['spot_calibrated_{action}']\n"
        f"runpy.run_module('scripts.spot_calibrated_{action}',run_name='__main__')"
    )
    return [str(exe), "-s", "-B", "-X", "utf8", "-u", "-c", code]


def run():
    parser = argparse.ArgumentParser(description="历史档案下载、GPU 训练和封存复验。不会交易。")
    parser.add_argument("action", choices=ACTIONS)
    action = parser.parse_args().action
    project = Path(__file__).resolve().parents[1]
    exe = project / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
    if sys.platform != "win32" or not exe.is_file():
        raise RuntimeError("需要项目的 Windows CUDA 训练环境")
    with scratch.scratch() as temp:
        proc = subprocess.run(
            command(exe, action),
            check=False,
            cwd=project,
            env=scratch.environment(temp),
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        )
    print("临时目录已清理", not temp.exists(), flush=True)
    if temp.exists():
        raise RuntimeError("临时目录未清理")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(run())
