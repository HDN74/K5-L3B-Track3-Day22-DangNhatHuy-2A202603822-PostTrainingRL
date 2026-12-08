"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite(value):
    return type(value) is not bool and isinstance(value, (int, float)) and math.isfinite(value)


def _nonempty(value):
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(v) is int for v in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)
            and a and set(a) == set(b) == set(families)):
        raise ValueError("a, b, families phải cùng tập ID và không rỗng.")
    if (type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("iters phải là int dương, seed là int.")
    for key in a:
        if not isinstance(key, str) or not key or not isinstance(families[key], str) or not families[key]:
            raise ValueError("ID và họ phải là str khác rỗng.")
        if not (_finite(a[key]) and _finite(b[key])):
            raise ValueError("Giá trị phải là số hữu hạn.")
    groups = {}
    for key in sorted(a):
        groups.setdefault(families[key], []).append(a[key] - b[key])
    ordered = [groups[name] for name in sorted(groups)]
    total = sum(map(len, ordered))
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for deltas in ordered:
            m = len(deltas)
            acc += math.fsum(deltas[rng.randrange(m)] for _ in range(m))
        means.append(acc / total)
    means.sort()
    lo = means[max(math.ceil(0.025 * iters) - 1, 0)]
    hi = means[math.ceil(0.975 * iters) - 1]
    return (math.fsum(d for deltas in ordered for d in deltas) / total, lo, hi)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not rows:
        return {}
    ks = list(k_list)
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải gồm int dương duy nhất.")
    for row in rows:
        if not (isinstance(row, dict) and all(_nonempty(row.get(f)) for f in ("checkpoint", "family", "id"))
                and type(row.get("sample_idx")) is int and row["sample_idx"] >= 0
                and all(type(row.get(f)) is bool for f in ("greedy", "formatted", "truncated"))
                and type(row.get("correct")) is int and row["correct"] in (0, 1)
                and type(row.get("length")) is int and row["length"] >= 0):
            raise ValueError("Dòng completion sai schema.")
    pairs, seen = {}, set()
    for row in rows:
        key = (row["checkpoint"], row["id"])
        if (key, row["sample_idx"]) in seen:
            raise ValueError("Trùng sample_idx trong cặp checkpoint và id.")
        seen.add((key, row["sample_idx"]))
        pairs.setdefault(key, []).append(row)
    for group in pairs.values():
        if len({r["family"] for r in group}) != 1 or sum(r["greedy"] for r in group) != 1 \
                or all(r["greedy"] for r in group) or len(group) - 1 < max(ks):
            raise ValueError("Mỗi cặp cần một họ, đúng một greedy và đủ mẫu thường cho k.")

    def stats(subset):
        by_id = {}
        for r in subset:
            by_id.setdefault(r["id"], []).append(r)
        out = {}
        for k in ks:
            out[f"pass_at_{k}"] = math.fsum(
                pass_at_k(len(g := [r for r in v if not r["greedy"]]), sum(r["correct"] for r in g), k)
                for v in by_id.values()) / len(by_id)
        greedy = [r["correct"] for r in subset if r["greedy"]]
        out["greedy_accuracy"] = math.fsum(greedy) / len(greedy)
        out["format_rate"] = math.fsum(r["formatted"] for r in subset) / len(subset)
        out["truncation_rate"] = math.fsum(r["truncated"] for r in subset) / len(subset)
        out["mean_length"] = math.fsum(r["length"] for r in subset) / len(subset)
        return out

    result = {}
    for name in sorted({r["checkpoint"] for r in rows}):
        subset = [r for r in rows if r["checkpoint"] == name]
        entry = stats(subset)
        entry["by_family"] = {fam: stats([r for r in subset if r["family"] == fam])
                              for fam in sorted({r["family"] for r in subset})}
        result[name] = entry
    return result
