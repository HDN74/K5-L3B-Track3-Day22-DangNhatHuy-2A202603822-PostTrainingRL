"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math
import re

from .prompting import prompt_hash

_EXPR_CHARS = re.compile(r"[0-9\s()+*-]*")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _join(op, left, right):
    """Ghép một nút nhị phân; chỉ + và * được đổi chỗ hai vế."""
    if op != "-" and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def _nonempty(value):
    return isinstance(value, str) and value != ""


def _check_task(row):
    if not (isinstance(row, dict)
            and _nonempty(row.get("id")) and _nonempty(row.get("family"))
            and isinstance(row.get("expr"), str)
            and isinstance(row.get("prompt"), list)
            and all(isinstance(message, dict) for message in row["prompt"])
            and row.get("split") in ("train_pool", "dev", "heldout")):
        raise ValueError("Dòng bài sai cấu trúc.")


def _index_passrates(passrates):
    """Kiểm từng dòng calibration và trả dict id -> dòng."""
    by_id = {}
    for row in passrates:
        if not (isinstance(row, dict) and _nonempty(row.get("id")) and _nonempty(row.get("family"))
                and type(row.get("c")) is int and 0 <= row["c"] <= 8
                and ("n" not in row or (type(row["n"]) is int and row["n"] == 8))):
            raise ValueError("Dòng passrate sai cấu trúc.")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    if not _EXPR_CHARS.fullmatch(expr):
        raise ValueError("Biểu thức có ký tự ngoài miền.")
    # Dấu âm liền trước chữ số được gộp vào literal; parser quyết định nó là một ngôi hay hai ngôi.
    tokens = re.findall(r"[0-9]+|[-+*()]|\s+", expr)
    position = 0

    def peek():
        nonlocal position
        while position < len(tokens) and tokens[position].isspace():
            position += 1
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        token = peek()
        position += 1
        return token

    def atom():
        token = take()
        if token == "(":
            node = additive()
            if take() != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        if token == "-" and position < len(tokens) and tokens[position].isdigit():
            return str(-int(take()))
        if token is not None and token.isdigit():
            return str(int(token))
        raise ValueError("Thiếu toán hạng.")

    def term():
        node = atom()
        while peek() == "*":
            take()
            node = _join("*", node, atom())
        return node

    def additive():
        node = term()
        while peek() in ("+", "-"):
            op = take()
            node = _join(op, node, term())
        return node

    try:
        result = additive()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error
    if peek() is not None:
        raise ValueError("Còn ký tự thừa sau biểu thức.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    candidates = []
    for row in rows:
        _check_task(row)
        split = "heldout" if row["family"] in heldout_families else row["split"]
        if split == "heldout" and row["family"] not in heldout_families:
            raise ValueError(f"Họ train không được mang split heldout: {row['id']}")
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        candidates.append((row["id"], _SPLIT_PRIORITY[split], canonical, split, row))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, split, row in sorted(candidates, key=lambda item: item[:3]):
        digest, fingerprint = prompt_hash(row["prompt"]), expr_fingerprint(row["expr"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        splits[split].append(dict(row))
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError("p phải là số trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _index_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], deque()).append(row["id"])
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if queues[family] and len(selected) < n:
                selected.append(queues[family].popleft())
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _index_passrates(passrates)
    zero_std_prob(0.0, G)  # kiểm miền của G kể cả khi ids rỗng
    if len(set(ids)) != len(ids) or any(task_id not in by_id for task_id in ids):
        raise ValueError("ids bị lặp hoặc không có trong passrates.")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
