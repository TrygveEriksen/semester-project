#!/usr/bin/env python3
"""Reuse aux data (nre-tools output) across conversions that differ only in camera
timestamps, instead of regenerating it (~10 min per camera per 30 s on the GPU).

Camera aux stores (semantic segmentation) key each frame by its END timestamp; this
copies them into <dst_dir> re-keyed from the source conversion's stamps to the new
one's, using the <seq>.camera_stamps.json sidecar ros2_to_ncore.py writes when it
changes camera stamps (bag stamp -> new frame END). The source conversion must have
stored frame END = bag stamp (no fit, no camera offset, timestamp_marks: end). A new
frame the source has no aux for (it fell outside the source's sequence) gets its
nearest source frame's. Lidar aux stores are keyed by lidar stamps, which don't
change, and are copied as they are.

Usage: rekey_aux.py <src_dir> <dst_dir> <sequence_id>
"""

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from ncore.impl.data.stores import IndexedTarStore, consolidate_compressed_metadata

TS_KEY = re.compile(r"^(aux/[^/]+/(?P<cam>[^/]+)/)(?P<ts>\d{16})(/.*)$")


def main(src_dir: str, dst_dir: str, seq: str) -> None:
    src, dst = Path(src_dir), Path(dst_dir)
    report = json.load(open(dst / f"{seq}.camera_stamps.json"))
    for f in sorted(src.glob(f"{seq}.aux*")):
        out = dst / f.name
        if not f.name.endswith(".zarr.itar"):
            shutil.copy2(f, out)  # aux-meta.json
            continue
        s = IndexedTarStore(str(f), mode="r")
        keys = list(s.keys())
        cams = {m.group("cam") for k in keys if (m := TS_KEY.match(k))}
        if not cams & set(report):  # lidar-keyed store: copy as is
            s.close()
            shutil.copy2(f, out)
            print(f"{f.name}: copied unchanged (keyed by {sorted(cams)})")
            continue
        d = IndexedTarStore(str(out), mode="w")
        for cam in sorted(cams):
            src_ts = np.array(sorted({int(m.group("ts")) for k in keys if (m := TS_KEY.match(k)) and m.group("cam") == cam}))
            pairs = report.get(cam, {}).get("bag_to_frame_end_us")
            if pairs is None:
                mapping = {int(t): int(t) for t in src_ts}
            else:
                mapping = {}
                n_nearest = 0
                for bag_us, end_us in pairs:
                    if bag_us in set_cache.setdefault(cam, set(src_ts.tolist())):
                        mapping[end_us] = bag_us
                    else:
                        mapping[end_us] = int(src_ts[np.argmin(np.abs(src_ts - bag_us))])
                        n_nearest += 1
                print(f"{f.name} {cam}: {len(mapping)} frames re-keyed ({n_nearest} from the nearest source frame)")
            prefix = next(m.group(1) for k in keys if (m := TS_KEY.match(k)) and m.group("cam") == cam)
            for new_ts, old_ts in mapping.items():
                old_prefix = f"{prefix}{old_ts}/"
                for k in [k for k in keys if k.startswith(old_prefix)]:
                    d[f"{prefix}{new_ts}/{k[len(old_prefix):]}"] = s[k]
        for k in keys:  # groups and attrs above the per-frame level
            if not TS_KEY.match(k) and k != ".zmetadata.cbor.xz":
                d[k] = s[k]
        consolidate_compressed_metadata(d)
        d.close()
        s.close()


set_cache: dict = {}

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
