#!/usr/bin/env python3
"""Recover electronic populations from an MS-TTNS production log.

This is intentionally a log extractor, not a result-file repair tool: only
quantities actually printed in the log are written.  In particular, a step
whose memory line was printed but whose ``electronic occupations`` line is
missing is not synthesized.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


STATE_LABELS = [*(f"LE{i}" for i in range(1, 14)), *(f"CS{i}" for i in range(1, 14))]
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
OCCUPATION_RE = re.compile(
    rf"electronic occupations step=(\d+) time_fs=({FLOAT}):\s*(.*)$"
)
STATE_VALUE_RE = re.compile(rf"\b((?:LE|CS)\d+)=({FLOAT})")
SUMMARY_RE = re.compile(
    rf"\[INFO\] step=(\d+) time_fs=({FLOAT}) le1=({FLOAT}) "
    rf"cs_total=({FLOAT}) norm=({FLOAT}) .*?bond_dim_max=(\d+)"
)
RUN_RE = re.compile(
    rf"P3HT:PCBM multiset TTN \(([^)]+)\), 26 electronic rows, "
    rf"chi=(\d+), dt=({FLOAT}) fs, (\d+) steps to ({FLOAT}) fs"
)
SETTINGS_RE = re.compile(
    r"comparison settings: primitive_basis=(\S+) tree_family=(\S+) "
    r"tree_topology=(\S+)"
)
SHARD_RE = re.compile(
    r"shard: stage=(\d+), ranks=(\d+), (\d+) active pairs, "
    r"krylov block=(\d+)"
)


def parse_log(log_path: Path):
    records = {}
    summaries = {}
    metadata = {"source_log": str(log_path.resolve())}

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            match = OCCUPATION_RE.search(line)
            if match:
                step = int(match.group(1))
                time_fs = float(match.group(2))
                values = {key: float(value) for key, value in STATE_VALUE_RE.findall(match.group(3))}
                missing = [label for label in STATE_LABELS if label not in values]
                extra = sorted(set(values) - set(STATE_LABELS))
                if missing or extra:
                    raise ValueError(
                        f"line {line_number}: invalid state set; missing={missing}, extra={extra}"
                    )
                record = (time_fs, np.asarray([values[label] for label in STATE_LABELS]))
                if step in records:
                    old_time, old_values = records[step]
                    if old_time != time_fs or not np.array_equal(old_values, record[1]):
                        raise ValueError(f"conflicting duplicate occupation record for step {step}")
                records[step] = record
                continue

            match = SUMMARY_RE.search(line)
            if match:
                step = int(match.group(1))
                summaries[step] = {
                    "time_fs": float(match.group(2)),
                    "le1": float(match.group(3)),
                    "cs_total": float(match.group(4)),
                    "norm": float(match.group(5)),
                    "bond_dim_max": int(match.group(6)),
                }
                continue

            match = RUN_RE.search(line)
            if match:
                metadata.update(
                    tree_family=match.group(1),
                    max_bonddim=int(match.group(2)),
                    dt_fs=float(match.group(3)),
                    requested_steps=int(match.group(4)),
                    requested_total_fs=float(match.group(5)),
                )
                continue

            match = SETTINGS_RE.search(line)
            if match:
                metadata.update(
                    primitive_basis=match.group(1),
                    tree_family=match.group(2),
                    tree_topology=match.group(3),
                )
                continue

            match = SHARD_RE.search(line)
            if match:
                metadata.update(
                    shard_stage=int(match.group(1)),
                    mpi_size=int(match.group(2)),
                    active_pairs=int(match.group(3)),
                    krylov_block=int(match.group(4)),
                )

    if not records:
        raise ValueError(f"no electronic occupation records found in {log_path}")

    steps = np.asarray(sorted(records), dtype=int)
    expected_steps = np.arange(steps[0], steps[-1] + 1)
    if not np.array_equal(steps, expected_steps):
        missing_steps = sorted(set(expected_steps.tolist()) - set(steps.tolist()))
        raise ValueError(f"occupation records have gaps: {missing_steps}")

    time_fs = np.asarray([records[step][0] for step in steps], dtype=float)
    populations = np.stack([records[step][1] for step in steps])
    if not np.all(np.diff(time_fs) > 0):
        raise ValueError("occupation times are not strictly increasing")

    summary_bond_dims = np.asarray(
        [summaries.get(step, {}).get("bond_dim_max", -1) for step in steps], dtype=int
    )
    metadata.update(
        recovered_first_step=int(steps[0]),
        recovered_last_step=int(steps[-1]),
        recovered_points=int(steps.size),
        recovered_last_time_fs=float(time_fs[-1]),
        population_sum_min=float(populations.sum(axis=1).min()),
        population_sum_max=float(populations.sum(axis=1).max()),
        extraction_note=(
            "Only complete 'electronic occupations' records were recovered; "
            "no missing final point was inferred."
        ),
    )
    return steps, time_fs, populations, summary_bond_dims, metadata


def write_outputs(log_path: Path, output_stem: Path):
    steps, time_fs, populations, bond_dim_max, metadata = parse_log(log_path)
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    npz_path = output_stem.with_suffix(".npz")
    xlsx_path = output_stem.with_suffix(".xlsx")
    metadata_path = output_stem.parent / f"{output_stem.name}_log_extraction.json"

    np.savez(
        npz_path,
        time_fs=time_fs,
        step=steps,
        state_labels=np.asarray(STATE_LABELS, dtype=object),
        e_occupations=populations,
        le_occupations=populations[:, :13],
        cs_occupations=populations[:, 13:],
        le1_occupation=populations[:, 0],
        max_bonddim=np.array(metadata.get("max_bonddim", -1)),
        bond_dim_max=bond_dim_max,
        dt_fs=np.array(metadata.get("dt_fs", np.nan)),
        total_fs=np.array(metadata.get("requested_total_fs", np.nan)),
        primitive_basis=np.array(metadata.get("primitive_basis", "unknown")),
        tree_family=np.array(metadata.get("tree_family", "unknown")),
        tree_topology=np.array(metadata.get("tree_topology", "unknown")),
        mpi_size=np.array(metadata.get("mpi_size", -1)),
        shard_stage=np.array(metadata.get("shard_stage", -1)),
        active_pairs=np.array(metadata.get("active_pairs", -1)),
        krylov_block=np.array(metadata.get("krylov_block", -1)),
        source_log=np.array(metadata["source_log"]),
        measurements=np.array("electronic_populations_recovered_from_log"),
        extraction_note=np.array(metadata["extraction_note"]),
    )

    frame = pd.DataFrame(populations, columns=STATE_LABELS)
    frame.insert(0, "time_fs", time_fs)
    frame.insert(0, "step", steps)
    frame["LE_total"] = populations[:, :13].sum(axis=1)
    frame["CS_total"] = populations[:, 13:].sum(axis=1)
    frame["population_sum"] = populations.sum(axis=1)
    frame["bond_dim_max"] = bond_dim_max
    metadata_frame = pd.DataFrame(
        {"key": list(metadata), "value": [metadata[key] for key in metadata]}
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="electronic_populations", index=False)
        metadata_frame.to_excel(writer, sheet_name="metadata", index=False)

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return npz_path, xlsx_path, metadata_path, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="MS-TTNS production log")
    parser.add_argument(
        "--output-stem",
        type=Path,
        help="output path without extension (default: log directory / job stem)",
    )
    args = parser.parse_args()
    output_stem = args.output_stem or args.log.with_name(args.log.stem.rsplit("_", 1)[0])
    paths = write_outputs(args.log, output_stem)
    for path in paths[:3]:
        print(path)
    print(json.dumps(paths[3], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
