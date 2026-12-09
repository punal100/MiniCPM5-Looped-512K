#!/usr/bin/env python3
"""
Evaluate a running MiniCPM5 llama-server on a stratified, decontaminated slice of
HuggingFace RLVR `val.jsonl` (ZERO overlap with `train.jsonl` and the 42-task gatekeeper).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "looped"))

from train_loop_cmaes_pc import build_stratified_pool, eval_task_set_parallel


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate MiniCPM5 on unseen HF RLVR val.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--val-jsonl", default="/home/nvidia/llm-workspace/datasets/rlvr/val.jsonl")
    ap.add_argument("--n-code", type=int, default=14)
    ap.add_argument("--n-math", type=int, default=5)
    ap.add_argument("--n-abst", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2125, help="Matches PC CMA-ES holdout seed (2026 + 99)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    val_items = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    pool = build_stratified_pool(val_items, n_code=args.n_code, n_math=args.n_math, n_abst=args.n_abst, seed=args.seed)

    print(f"[hf-val] {args.exp_id}: evaluating {len(pool)} unseen HF val tasks (seed={args.seed}, max_tok={args.max_tokens})...", flush=True)
    st = eval_task_set_parallel(args.url, args.model, pool, max_tokens=args.max_tokens, concurrency=args.concurrency)

    out_obj = {
        "exp_id": args.exp_id,
        "timestamp": datetime.now().isoformat(),
        "notes": args.notes,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "summary": {k: v for k, v in st.items() if k != "details"},
        "details": st["details"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print(
        f"[hf-val] DONE {args.exp_id}: pass={st['pass_count']}/{st['n']} ({100.0*st['pass_rate']:.1f}%) "
        f"cyc={st['cycle_count']}/{st['n']} ({100.0*st['cycle_rate']:.1f}%) "
        f"to={st['timeout_count']} think={st['mean_think']:.0f} rew={st['mean_reward']:+.4f} "
        f"cats={st['cat_pass']} wall={st['wall_s']}s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
