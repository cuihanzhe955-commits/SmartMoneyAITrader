"""Run only restored, public historical samples through the frozen NumPy models.

Run with the absolute path to this file, followed by the target source root.
The two fingerprints can be compared without disclosing any input rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def probe(folder):
    import numpy as np

    folder = Path(folder).resolve(strict=True)
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    from scripts import spot_flow_archives as a
    from scripts import spot_flow_data as d
    from scripts import spot_flow_eval as e
    from scripts import spot_flow_train as t

    plan = a.plan()
    # Reopen both parent and child bundles, verifying their original contracts.
    d.frozen(plan)
    digest = a.read(a.ROOT / "sealed.json")["model"]
    model = t.load(plan, digest)
    data = d.arrays(plan, "calibration", t.RECEIPT)
    values = {"old_flag": data["old"]}
    e.attach(values, data["X"], data["scale"], model)
    if not all(
        Path(m.__file__).resolve().is_relative_to(folder)
        for n, m in sys.modules.items()
        if n.startswith("scripts.") and getattr(m, "__file__", None)
    ):
        raise ValueError("mixed restored and workspace modules")
    out = {"model": digest, "examples": len(data["X"]), "roles": {}}
    for arm in plan["roles"]:
        h = hashlib.sha256()
        fields = sorted(k for k in values if k.startswith(arm + "_"))
        if not fields or arm + "_flag" not in fields:
            raise ValueError("missing outputs")
        for key in fields:
            arr = np.ascontiguousarray(values[key])
            if arr.shape != data["old"].shape or not np.isfinite(arr).all():
                raise ValueError("bad forecast")
            h.update(f"{key}:{arr.dtype.str}:{arr.shape}".encode())
            h.update(arr.tobytes())
        out["roles"][arm] = {"members": len(model[1][arm]), "fields": fields, "sha256": h.hexdigest()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    print(json.dumps(probe(ap.parse_args().folder), sort_keys=True))
