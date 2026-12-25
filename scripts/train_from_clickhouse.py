"""Run the existing enterprise BERT or MoE with ClickHouse capture inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import mldb

CAPTURE = re.compile(r"ent/[A-Za-z0-9_-]+/(?:span|erspan)")
FAMILIES = {
    "benign", "brute_force", "c2_tasking_beacon", "exfiltration",
    "exploitation", "l2_attack", "lateral_movement", "recon_scan",
}


def connect():
    if not os.environ.get("IDSLAB_CH_PASSWORD"):
        os.environ["IDSLAB_CH_PASSWORD"] = (Path.home() / ".idslab_ch_pw").read_text().strip()


def check_partitions(train, test):
    for group in (train, test):
        if any(not CAPTURE.fullmatch(c) for c in group) or len(group) != len(set(group)):
            raise ValueError("Use unique ent/<run>/<span|erspan> capture IDs")
    shared = {c.rsplit("/", 1)[0] for c in train} & {c.rsplit("/", 1)[0] for c in test}
    if shared:
        raise ValueError(f"Training and test overlap at the mirrored capture level: {sorted(shared)}")


def load_capture(capture, provenance):
    fields = ["row_id", *mldb.NETFLOW, "FLOW_START", "Label", "Attack", "Scenario",
              "family", *mldb.EDR, *mldb.LAT]
    query = (f"SELECT {', '.join(fields)} FROM {mldb.DB}.flows "
             f"WHERE capture = '{capture}' ORDER BY row_id")
    expected = mldb.df(f"SELECT rows FROM {mldb.DB}.captures FINAL WHERE capture = '{capture}'")
    frame = mldb.df(query)
    if len(expected) != 1 or frame.empty or len(frame) != int(expected.rows.iloc[0]):
        raise ValueError(f"Incomplete ClickHouse capture: {capture}")
    if not frame.row_id.is_unique or not set(frame.family).issubset(FAMILIES):
        raise ValueError(f"Duplicate row IDs or unsupported labels: {capture}")
    provenance[capture] = {
        "query": query + " FORMAT TSVWithNames",
        "rows": len(frame),
        "sha256_canonical_csv": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        "family_counts": {k: int(v) for k, v in frame.family.value_counts().items()},
    }
    parts = capture.split("/")
    frame["capture"] = "/".join(parts[-2:])
    frame["run"] = parts[-2]
    return frame.drop(columns="row_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("bert", "moe"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--far", type=float, default=.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args, extra = parser.parse_known_args()
    if any(x.split("=")[0] in {"--train","--test","--far","--seed","--check-only"} for x in extra):
        parser.error("split and calibration options must be supplied through this wrapper")
    if not 0 < args.far < 1:
        parser.error("--far must be between 0 and 1")
    check_partitions(args.train, args.test)
    connect()
    provenance = {}
    frames = {c: load_capture(c, provenance) for c in (*args.train, *args.test)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.out.with_suffix(".inputs.json")
    with manifest.open("x") as handle:
        json.dump({"model": args.model, "train": args.train, "test": args.test, "seed": args.seed,
                   "far_target": args.far, "captures": provenance,
                   "calibration": "existing model split by run and source host within training"}, handle, indent=2)
    print(f"ClickHouse inputs verified: {manifest}", flush=True)
    if args.check_only:
        return
    import pandas as pd
    import ent_bert
    ent_bert.G.load = lambda caps: pd.concat([frames[c].copy() for c in caps], ignore_index=True)
    module = ent_bert
    if args.model == "moe":
        import ent_moe_true
        module = ent_moe_true
    sys.argv = [module.__file__, str(args.out), "--train", *args.train, "--test", *args.test,
                "--far", str(args.far), "--seed", str(args.seed), *extra]
    module.main()


if __name__ == "__main__":
    main()
