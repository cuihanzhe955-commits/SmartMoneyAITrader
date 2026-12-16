"""Foreground CLI for the isolated research trainer. No account or scheduled jobs."""
import argparse
from datetime import date
import json

from scripts.weekly_learning_cycle import advance, inspect, offline, pin
from scripts.weekly_learning_data import ROOT, LOCK, development
from scripts.weekly_learning_model import DeviceBusy
from scripts.weekly_learning_store import Journal


def emit(value):
    print(json.dumps(value, allow_nan=False, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "verify", "status", "pin", "follow", "refresh",
                                           "evaluate", "benchmark", "audit"])
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--lane", choices=["versions", "reference-cpu", "replica-cuda"],
                        default="versions")
    parser.add_argument("--through", type=date.fromisoformat, help="UTC date of a historical prefix")
    parser.add_argument("--limit", type=int, help="Max new weekly models in this foreground run")
    parser.add_argument("--version", help="Full SHA256 from a previous local model")
    args = parser.parse_args()
    root = ROOT / args.lane
    offline()
    if args.action == "train":
        device = {"reference-cpu": "cpu", "replica-cuda": "cuda"}.get(args.lane, args.device)
        panel = development()
        emit(advance(panel, args.through or panel.end, device, root=root, limit=args.limit, emit=emit))
    elif args.action in ("pin", "follow"):
        if (args.action == "pin") != bool(args.version):
            parser.error("Use --version with pin only")
        emit({"selected": pin(args.version, root=root), "research_preview_only": True})
    elif args.action == "status":
        journal = Journal(root, LOCK)
        current = inspect(root=root)
        emit(dict(versions=len(journal.versions), latest=journal.latest, selected=journal.selected,
                  date=current and current["decision"], calibration=current and current["calibration"]))
    elif args.action == "benchmark":
        from scripts.benchmark_weekly_learning import run
        run("cpu" if args.device == "cpu" else "cuda")
    elif args.action == "refresh":
        from scripts.weekly_learning_stream import refresh
        if args.lane != "versions" or args.through or args.limit:
            parser.error("refresh uses only the canonical local inbox and all closed bars")
        emit(refresh(args.device, emit=emit))
    else:
        from scripts.weekly_learning_evaluation import evaluate, audit, verify
        emit({"evaluate": evaluate, "verify": verify, "audit": audit}[args.action](root))


if __name__ == "__main__":
    try:
        main()
    except DeviceBusy as err:
        print("Deferred GPU run:", err)
        raise SystemExit(75)
