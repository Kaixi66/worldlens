"""Merge the per-worker RoboTwin results of one evaluation into <out_dir>/summary.txt.

    python lila/utils/summarize_eval.py <out_dir> [run_name]
"""

import glob
import json
import os
import sys


def main(out_dir: str, name: str) -> None:
    results = []
    for path in sorted(glob.glob(os.path.join(out_dir, "results_*.json"))):
        if not path.endswith("_status.json"):
            results.extend(json.load(open(path))["results"])
    success = sum(r["success"] for r in results)
    total = sum(r["test_num"] for r in results)
    lines = [f"RoboTwin evaluation: {name}", "=" * 50]
    for r in sorted(results, key=lambda r: r["task_name"]):
        lines.append(f"{r['task_name']}: {r['success']}/{r['test_num']} ({r['success_rate'] * 100:.1f}%)")
    lines.append("=" * 50)
    lines.append(f"Average success: {success}/{total} ({success / total * 100:.2f}%)" if total else
                 "No results; check the worker logs.")
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.basename(sys.argv[1]))
