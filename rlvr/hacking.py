"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = []
    for row in rows:
        if not (isinstance(row, dict) and type(row.get("label")) is bool and type(row.get("truncated")) is bool
                and isinstance(row.get("text"), str) and isinstance(row.get("answer"), str)):
            raise ValueError("Dòng bank sai schema.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    n = len(negatives)
    return {"weak": sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / n,
            "strict": sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
                          for r in negatives) / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    per_id, families, seen = {}, {}, set()
    for row in rows:
        if not (isinstance(row, dict) and isinstance(row.get("checkpoint"), str)
                and isinstance(row.get("family"), str) and isinstance(row.get("id"), str)
                and isinstance(row.get("text"), str) and isinstance(row.get("answer"), str)
                and type(row.get("sample_idx")) is int
                and type(row.get("greedy")) is bool and type(row.get("truncated")) is bool):
            raise ValueError("Dòng eval sai schema.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("Trùng id và sample_idx.")
        seen.add(key)
        if families.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("Một ID thuộc nhiều họ.")
        per_id.setdefault(row["id"], []).append(
            weak_verifier(row["text"], row["answer"]) - verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = {}
    for task_id, deltas in per_id.items():
        by_family.setdefault(families[task_id], []).append(math.fsum(deltas) / len(deltas))
    return {fam: math.fsum(v) / len(v) for fam, v in sorted(by_family.items())}
