"""提取 3-seed run 的 test 指标并计算 mean±std，做组间对比（issue #32）。

用法::

    PYTHONPATH=src python -m scripts.analyze_3seed_ablation \
        --groups "D1=runs/20260711-165346*,runs/20260711-173318*,runs/20260711-181206*" \
                  "D2-1e4=runs/20260711-201316*,runs/20260711-205413*,runs/20260711-213644*" \
                  "D2-2e6=runs/20260712-*lphys2e-6*"
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from typing import Sequence


def _load_test_metrics(pattern: str) -> dict:
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        raise FileNotFoundError(f"no run dir matching: {pattern}")
    summary = json.load(open(f"{dirs[0]}/summary.json"))
    b = summary["best_validation"]["test"]
    return {
        "dir": dirs[0].split("/")[-1],
        "epoch": summary["best_validation"]["epoch"],
        "test_median": b.get("relative_field_error_median"),
        "test_p90": b.get("relative_field_error_p90"),
        "test_max": b.get("relative_field_error_max"),
        "val_median": summary["best_validation"].get(
            "validation_relative_field_error_median"
        ),
    }


def _stats(vals: list[float]) -> tuple[float, float]:
    if len(vals) < 2:
        return (vals[0], 0.0)
    return (statistics.mean(vals), statistics.stdev(vals))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-seed ablation analysis.")
    p.add_argument(
        "--groups",
        nargs="+",
        required=True,
        help='Groups as "Label=pat1,pat2,pat3" (one per group).',
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for grp in args.groups:
        label, patterns = grp.split("=", 1)
        pats = [p.strip() for p in patterns.split(",")]
        rows = [_load_test_metrics(p) for p in pats]
        medians = [r["test_median"] for r in rows]
        p90s = [r["test_p90"] for r in rows]
        maxs = [r["test_max"] for r in rows]
        vals = [r["val_median"] for r in rows]
        m_med, s_med = _stats(medians)
        m_p90, s_p90 = _stats(p90s)
        m_max, s_max = _stats(maxs)
        m_val, s_val = _stats(vals)
        print(f"\n=== {label} ({len(rows)} seeds) ===")
        for r in rows:
            print(
                f"  {r['dir'][:50]:50s} ep={r['epoch']:3d} "
                f"med={r['test_median']:.5f} p90={r['test_p90']:.5f} "
                f"max={r['test_max']:.5f} val={r['val_median']:.5f}"
            )
        print(
            f"  MEAN±STD: test_median={m_med:.5f}±{s_med:.5f}  "
            f"p90={m_p90:.5f}±{s_p90:.5f}  max={m_max:.5f}±{s_max:.5f}  "
            f"val_median={m_val:.5f}±{s_val:.5f}"
        )


if __name__ == "__main__":
    main()
