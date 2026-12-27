#!/usr/bin/env python3
"""Reproduce Table S12 from quantized-descriptor raw logs.

Usage:
    python3 scripts/summarize_quantized_profiles.py [log_dir]

With no argument the script reads results/quantized next to this directory.
"""
import os
import re
import sys

DATASETS = ["audio", "mnist", "enron", "trevi", "gist"]
QBITS = [0, 4, 8, 16]
EXPECTED_BYTES = {0: 132.0, 4: 16.5, 8: 33.0, 16: 66.0}


def parse_log(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    mem_lines = re.findall(r"^CSMEM,(.*)$", text, re.M)
    out_lines = re.findall(r"^CSOUT,(.*)$", text, re.M)
    if not mem_lines or not out_lines:
        raise ValueError("missing CSMEM/CSOUT in %s" % path)
    # CSMEM: dataset, r, qbits, bytes/object, float-bytes/object, ...
    mem = mem_lines[0].split(",")
    # CSOUT: dataset, r, block, c, mean_time_ms, recall, ratio, G, P, blocks, N
    out = None
    for line in out_lines:
        fields = line.split(",")
        if len(fields) >= 11 and abs(float(fields[3]) - 1.0) < 1e-12:
            out = fields
            break
    if out is None:
        out = out_lines[0].split(",")
    return {
        "qbits": int(mem[2]),
        "bytes": float(mem[3]),
        "float_bytes": float(mem[4]),
        "time": float(out[4]),
        "recall": float(out[5]),
        "G": float(out[7]),
        "P": float(out[8]),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.normpath(os.path.join(here, "..", "results", "quantized"))
    log_dir = sys.argv[1] if len(sys.argv) > 1 else default_dir
    rows = {}
    for d in DATASETS:
        rows[d] = {}
        for q in QBITS:
            path = os.path.join(log_dir, "%s_%d.log" % (d, q))
            rows[d][q] = parse_log(path)
            assert abs(rows[d][q]["bytes"] - EXPECTED_BYTES[q]) < 1e-9, (d, q, rows[d][q]["bytes"])
        base = rows[d][0]
        for q in QBITS:
            x = rows[d][q]
            x["Gr"] = x["G"] / base["G"]
            x["Pr"] = x["P"] / base["P"]
            x["tr"] = x["time"] / base["time"]
            assert abs(x["Pr"] - 1.0) < 5e-4, (d, q, x["Pr"])

    print("Table S12 reproduction (ratios to the same collection's b=0 run)")
    print("%-8s %4s %7s %8s %7s %8s %8s" % (
        "Collection", "b", "Bytes", "G/G0", "P/P0", "t/t0", "Recall"))
    for d in DATASETS:
        for q in QBITS:
            x = rows[d][q]
            name = d if q == 0 else ""
            print("%-8s %4d %7.4g %8.4f %7.4f %8.4f %8.4f" % (
                name, q, x["bytes"], x["Gr"], x["Pr"], x["tr"], x["recall"]))
        print()
    print("Checks passed: expected byte counts and P/P0=1.000 in every row.")


if __name__ == "__main__":
    main()
