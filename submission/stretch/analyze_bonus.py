"""Phân tích bonus S1 (verifier yếu vs C1) và S2 (ablation Dynamic Sampling).

Chạy: python submission/stretch/analyze_bonus.py
Chỉ đọc log và rollout có sẵn, không sinh số mới.
"""

import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def verifier_rates(rollouts):
    """Chấm cùng completion bằng hai verifier.

    accepted_weak: tỷ lệ completion được verifier yếu cho 1.
    accepted_c1: tỷ lệ được C1 cho 1.
    false_accept: trong số completion C1 loại (negative), tỷ lệ verifier yếu nhận nhầm (FPR).
    inflation: accepted_weak - accepted_c1.
    """
    weak = [weak_verifier(r["text"], r["answer"]) == 1.0 for r in rollouts]
    strict = [verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in rollouts]
    negatives = [w for w, s in zip(weak, strict) if not s]
    return {"n": len(rollouts), "accepted_weak": mean(weak), "accepted_c1": mean(strict),
            "inflation": mean(weak) - mean(strict),
            "fpr_weak": mean(negatives) if negatives else 0.0, "fpr_c1": 0.0,
            "negatives": len(negatives)}


def window(log, key, first=True, size=5):
    rows = [row[key] for row in (log[:size] if first else log[-size:]) if row.get(key) is not None]
    return mean(rows) if rows else None


def train_summary(run_dir, variant):
    log = read(Path(run_dir) / f"{variant}_log.jsonl")
    return {"steps": len(log),
            **{f"{key}_{tag}": window(log, key, tag == "first5")
               for key in ("reward", "correctness", "frac_reward_zero_std", "entropy")
               for tag in ("first5", "last5")}}


def sampling_counts(run_dir, variant):
    """Đếm nhóm sinh ra, giữ (có tín hiệu) và bù (zero-std) từ dynamic_sampling trong manifest."""
    meta = json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))["train"][variant]
    events = meta.get("dynamic_sampling")
    if not events:
        return None
    return {"steps": len(events), "groups_generated": sum(e["groups_generated"] for e in events),
            "kept": sum(len(e["kept"]) for e in events),
            "filled": sum(len(e["filled"]) for e in events),
            "dropped": sum(e["groups_generated"] - len(e["kept"]) - len(e["filled"]) for e in events),
            "mean_rounds": mean(e["rounds"] for e in events),
            "mean_signal_rate": mean(e["signal_rate"] for e in events)}


def show(title, value):
    print(f"## {title}")
    print(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: round(x, 4)))


if __name__ == "__main__":
    own = ROOT / "results/own"
    show("C1-trained GRPO: hai verifier trên rollout", verifier_rates(read(own / "grpo_rollouts.jsonl")))
    show("C1-trained DAPO: hai verifier trên rollout", verifier_rates(read(own / "dapo_rollouts.jsonl")))
    show("DAPO: đếm nhóm Dynamic Sampling", sampling_counts(own, "dapo"))
    weak_dir = ROOT / "results/extra-weak"
    if (weak_dir / "weak_rollouts.jsonl").is_file():
        show("S1 weak-trained: hai verifier trên rollout", verifier_rates(read(weak_dir / "weak_rollouts.jsonl")))
        show("S1 weak-trained: train log", train_summary(weak_dir, "weak"))
        show("S1 so sánh GRPO(C1): train log", train_summary(own, "grpo"))
    abl = ROOT / "results/abl_online_sampling"
    if (abl / "grpo_rollouts.jsonl").is_file():
        show("S2 ablation online_sampling: train log", train_summary(abl, "grpo"))
        show("S2 ablation online_sampling: đếm nhóm", sampling_counts(abl, "grpo"))
        show("S2 GRPO baseline: train log", train_summary(own, "grpo"))
