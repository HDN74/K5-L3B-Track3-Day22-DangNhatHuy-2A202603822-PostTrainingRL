"""S4: hai biến thể objective, kèm ví dụ tính tay (xem test_objective_variants.py).

1. dr_grpo: gộp loss chia cho hằng số (số completion × max_len) thay vì độ dài
   từng completion (GRPO) hoặc tổng token giữ lại (DAPO), nên không còn thiên
   lệch độ dài.
2. sequence_level_loss: importance ratio theo chuỗi kiểu GSPO,
   s = exp(trung bình log ratio của token), clip một lần cho cả chuỗi.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr.objectives import aggregate_loss, clipped_token_loss  # noqa: E402


def dr_grpo_loss(per_token, mask, max_len):
    """Tổng loss token được giữ chia cho (số completion × max_len)."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not per_token:
        return 0.0
    # Dùng aggregate_loss để kiểm hình dạng và mask; DAPO × số token giữ = tổng loss.
    kept = sum(flag for row in mask for flag in row)
    total = aggregate_loss(per_token, mask, "dapo") * kept
    return total / (len(per_token) * max_len)


def sequence_ratio(token_ratios):
    """Trung bình hình học của ratio token: exp(mean(log ratio))."""
    if not token_ratios or any(r <= 0 for r in token_ratios):
        raise ValueError("Cần ratio dương và không rỗng.")
    return math.exp(math.fsum(math.log(r) for r in token_ratios) / len(token_ratios))


def sequence_level_loss(token_ratios, adv, eps_low=0.2, eps_high=None):
    """Loss clip một lần trên ratio chuỗi, dùng lại clipped_token_loss của CP2."""
    return clipped_token_loss(sequence_ratio(token_ratios), adv, eps_low, eps_high)
