"""CLI entrypoint for unknot-gnn."""

from __future__ import annotations

import argparse

from unknot_gnn.pipeline import run_full_benchmark
from unknot_gnn.viz import generate_all_assets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="unknot-gnn", description="Topological unknot detection & search.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("benchmark", help="Train models and run full benchmark suite.")
    p_b.add_argument("--out-json", default="results/benchmark.json")
    p_b.add_argument("--seed", type=int, default=42)
    p_p = sub.add_parser("plot", help="Render dark-slate figures and unknotting GIF.")
    p_p.add_argument("--report-json", default="results/benchmark.json")
    p_p.add_argument("--ckpt", default="artifacts/r_gnn.pt")
    p_p.add_argument("--assets-dir", default="assets")
    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        run_full_benchmark(args.out_json, seed=args.seed)
    elif args.cmd == "plot":
        generate_all_assets(args.report_json, args.ckpt, args.assets_dir)


if __name__ == "__main__":
    main()
