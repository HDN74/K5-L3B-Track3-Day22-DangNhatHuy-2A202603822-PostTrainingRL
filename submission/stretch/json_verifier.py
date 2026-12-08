"""S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt như C1): toàn bộ text là đúng một đối tượng JSON, chỉ có khóa
"net_quantity", giá trị là số nguyên JSON chuẩn khớp đáp án. Loại:
  - khóa trùng (json.loads mặc định lấy giá trị cuối, đây là đường khai thác),
  - bool (True là int trong Python nên isinstance không đủ),
  - số thực (12.0, 1e1), chuỗi "12", null, NaN/Infinity,
  - số 0 đầu hoặc -0, khóa thừa, rác trước hoặc sau (``` markdown), completion bị cắt.
"""

import json
import re

KEY = "net_quantity"
_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


class _RawInt(str):
    """Giữ nguyên chữ số của literal nguyên để kiểm dạng chuẩn."""


class _Rejected(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Rejected("khóa trùng")
    return dict(pairs)


def _reject_float(text):
    raise _Rejected("số thực")


def _reject_constant(name):
    raise _Rejected("NaN hoặc Infinity")


def _is_canonical(value):
    return isinstance(value, str) and _CANONICAL.fullmatch(value) is not None


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu text đúng hợp đồng JSON và net_quantity == answer, ngược lại 0.0."""
    if not isinstance(text, str) or not _is_canonical(answer) or truncated is not False:
        return 0.0
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_int=_RawInt, parse_float=_reject_float,
                           parse_constant=_reject_constant)
    except (ValueError, RecursionError):  # gồm JSONDecodeError và _Rejected
        return 0.0
    if not isinstance(value, dict) or set(value) != {KEY}:
        return 0.0
    number = value[KEY]
    # Chỉ _RawInt mới là literal nguyên JSON: bool, str, None, list đều bị loại ở đây.
    return float(isinstance(number, _RawInt) and _is_canonical(str(number)) and str(number) == answer)
