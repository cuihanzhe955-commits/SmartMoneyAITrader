"""Windows offline GPU launcher. Default is a write/read/cleanup probe, never training.

python -B -s -m scripts.spot_train_scratch --check
python -B -s -m scripts.spot_train_scratch --train

Only the child process gets the scratch environment. Model archives and atomic
checkpoint writes stay on their existing volumes, independent of this location.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Volume:
    root: Path
    free: int
    volume_id: str


def select(volumes, system_id, allocate):
    if not system_id:
        raise RuntimeError("无法识别系统卷，训练未启动。")
    for v in sorted(volumes, key=lambda v: (-v.free, str(v.root))):
        if not v.volume_id or v.volume_id.casefold() == system_id.casefold() or v.free <= 0:
            continue
        try:
            return allocate(v.root)
        except OSError:
            continue
    raise RuntimeError("没有可写的非系统数据盘，训练未启动。")


def volumes():
    """Resolve aliases using OS volume GUIDs, excluding network and removable drives."""
    if os.name != "nt":
        raise RuntimeError("此训练入口仅支持 Windows。")
    win = ctypes.WinDLL("kernel32", use_last_error=True)
    buf = ctypes.create_unicode_buffer(32768)
    count = win.GetSystemWindowsDirectoryW(buf, len(buf))
    if not 0 < count < len(buf):
        raise RuntimeError("无法识别 Windows 所在目录。")
    os_drive = Path(buf.value).anchor

    def guid(root):
        dst = ctypes.create_unicode_buffer(80)
        return dst.value if win.GetVolumeNameForVolumeMountPointW(str(root), dst, len(dst)) else ""

    system = guid(os_drive)
    if not system:
        raise RuntimeError("无法识别 Windows 所在卷。")
    mask = win.GetLogicalDrives()
    candidates = []
    for i in range(26):
        root = Path(chr(65 + i) + ":\\")
        if not mask & (1 << i) or win.GetDriveTypeW(str(root)) != 3:
            continue
        vid = guid(root)
        if not vid or vid.casefold() == system.casefold() or str(root).casefold() == os_drive.casefold():
            continue
        try:
            candidates.append(Volume(root, shutil.disk_usage(root).free, vid))
        except OSError:
            continue
    return candidates, system


def paths(root):
    env = dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(root))
    for key in (
        "APPDATA",
        "LOCALAPPDATA",
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "PYTORCH_KERNEL_CACHE_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "TRANSFORMERS_CACHE",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "NUMBA_CACHE_DIR",
        "JOBLIB_TEMP_FOLDER",
        "MPLCONFIGDIR",
        "PYTHONPYCACHEPREFIX",
    ):
        env[key] = str(root / key.lower())
    env["USERPROFILE"] = env["HOME"] = str(root / "home")
    return env


@contextmanager
def scratch():
    candidates, system = volumes()
    with ExitStack() as cleanup:

        def allocate(drive):
            folder = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="SMAT-train-", dir=drive)))
            if (
                folder.resolve().parent != drive
                or folder.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise OSError("redirected temporary directory")
            for directory in set(paths(folder).values()):
                Path(directory).mkdir(exist_ok=True)
            with tempfile.TemporaryFile(dir=folder) as out:
                out.write(b"SMAT")
                out.flush()
                os.fsync(out.fileno())
            return folder

        yield select(candidates, system, allocate)


def environment(root):
    keep = {
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
        "PATH",
        "PATHEXT",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    env.update(paths(root))
    env.update(
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
    )
    return env


def _offline(event, _args):
    # Windows platform.uname() uses gethostname locally when torch is imported.
    if event.startswith("socket.") and event != "socket.gethostname":
        raise RuntimeError("离线训练不访问网络。")


def _worker(train=False):
    # Pin the actual tempfile implementation before importing any ML package.
    # This also prevents fallback when a drive becomes full during the run.
    root = Path(os.environ["TEMP"]).resolve(strict=True)
    if any(os.environ.get(k) != v for k, v in paths(root).items()):
        raise RuntimeError("临时目录或缓存设置不一致，训练未启动。")
    tempfile.tempdir = str(root)
    with tempfile.NamedTemporaryFile() as probe:
        if Path(probe.name).resolve().parent != root:
            raise RuntimeError("临时目录校验失败。")
    print("训练临时盘", root.drive, "路径", root, flush=True)
    if train:
        sys.addaudithook(_offline)
        from scripts.spot_edge_train import run

        run()


def main():
    parser = argparse.ArgumentParser(description="选择剩余空间最大的非系统盘作为本次离线训练的临时目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查和试写临时文件")
    mode.add_argument("--train", action="store_true", help="运行已有离线训练器或从检查点续训")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    python = project / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
    if not python.is_file():
        raise RuntimeError("未找到项目 GPU 训练环境。")
    with scratch() as folder:
        code = f"from scripts.spot_train_scratch import _worker; _worker(train={args.train!r})"
        subprocess.run(
            [str(python), "-s", "-B", "-X", "utf8", "-c", code],
            cwd=project,
            env=environment(folder),
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            check=True,
        )
    if folder.exists():
        raise RuntimeError("本次临时目录没有完全清理。")
    print("本次训练临时目录已清理。")


if __name__ == "__main__":
    main()
