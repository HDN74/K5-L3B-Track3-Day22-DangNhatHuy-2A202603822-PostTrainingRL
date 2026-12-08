import pytest

from objective_variants import dr_grpo_loss, sequence_level_loss, sequence_ratio
from rlvr.objectives import aggregate_loss, clipped_token_loss

pytestmark = pytest.mark.stretch


def test_dr_grpo_hand_calculation():
    """Hai completion: loss [-1] và [1, 1, 1], max_len = 4.

    GRPO : (-1 + 1) / 2 = 0,0       (completion ngắn có trọng số token lớn hơn)
    DAPO : (-1 + 3) / 4 = 0,5
    Dr.GRPO: (-1 + 3) / (2 * 4) = 0,25  (mọi token cùng trọng số 1/8)
    """
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, 4) == 0.25


def test_dr_grpo_respects_mask_and_empty():
    # Token có mask 0 không góp: (-1 + 2) / (2 * 4) = 0,125.
    assert dr_grpo_loss([[-1], [2, 99]], [[1], [1, 0]], 4) == 0.125
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[1]], 0)


def test_dr_grpo_length_invariance():
    """Mẫu số cố định (n × max_len): completion dài gấp đôi cho loss gấp đôi, không bị chia theo độ dài như GRPO."""
    short = dr_grpo_loss([[1, 1]], [[1, 1]], 8)    # 2 / 8 = 0,25
    long = dr_grpo_loss([[1] * 4], [[1] * 4], 8)   # 4 / 8 = 0,5
    assert (short, long) == (0.25, 0.5)


def test_sequence_ratio_hand_calculation():
    """ratio token [2, 0.5]: log = ln2 và -ln2, trung bình 0, nên ratio chuỗi = 1."""
    assert sequence_ratio([2.0, 0.5]) == pytest.approx(1.0)
    assert sequence_ratio([4.0, 1.0]) == pytest.approx(2.0)  # sqrt(4)


def test_sequence_level_vs_token_level_clip():
    """adv = 1, eps = 0,2, ratio token [2, 0,5].

    Token-level: token 1 clip về 1,2 → loss -1,2; token 2 min(0,5; 0,8)=0,5 → loss -0,5;
                 trung bình = -0,85.
    Sequence-level: ratio chuỗi 1 nằm trong [0,8; 1,2] → loss -1 (không clip).
    """
    ratios = [2.0, 0.5]
    token = sum(clipped_token_loss(r, 1.0) for r in ratios) / 2
    assert token == pytest.approx(-0.85)
    assert sequence_level_loss(ratios, 1.0) == pytest.approx(-1.0)


def test_sequence_level_clips_when_sequence_moves():
    # ratio token [1,5; 1,5]: ratio chuỗi 1,5; adv = 1 → clip về 1,2 → loss -1,2.
    assert sequence_level_loss([1.5, 1.5], 1.0) == pytest.approx(-1.2)
    # Clip-Higher 0,28: cận 1,28 → loss -1,28 khi ratio chuỗi vượt 1,28.
    assert sequence_level_loss([1.5, 1.5], 1.0, 0.2, 0.28) == pytest.approx(-1.28)
    with pytest.raises(ValueError):
        sequence_ratio([])
    with pytest.raises(ValueError):
        sequence_ratio([1.0, 0.0])
