import pytest

from json_verifier import verify_json

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity":-12}\n', "-12"),
    ('{"net_quantity": 0}', "0"),
])
def test_valid_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,why", [
    ('{"net_quantity": 9, "net_quantity": 12}', "khóa trùng, giá trị cuối đúng"),
    ('{"net_quantity": 12, "net_quantity": 9}', "khóa trùng, giá trị đầu đúng"),
    ('{"net_quantity": true}', "bool True"),
    ('{"net_quantity": false}', "bool False"),
    ('{"net_quantity": 13}', "giá trị sai"),
    ('{"net_quantity": 12.0}', "số thực"),
    ('{"net_quantity": 1.2e1}', "số mũ"),
    ('{"net_quantity": "12"}', "chuỗi"),
    ('{"net_quantity": null}', "null"),
    ('{"net_quantity": [12]}', "mảng"),
    ('{"net_quantity": 012}', "số 0 đầu"),
    ('{"net_quantity": -0}', "-0"),
    ('{"net_quantity": NaN}', "NaN"),
    ('{"net_quantity": 12, "note": "x"}', "khóa thừa"),
    ('{"quantity": 12}', "sai tên khóa"),
    ('[{"net_quantity": 12}]', "không phải đối tượng"),
    ('```json\n{"net_quantity": 12}\n```', "markdown"),
    ('{"net_quantity": 12} xong', "rác phía sau"),
    ('{"net_quantity": 12', "JSON cụt"),
    ('', "rỗng"),
])
def test_exploits_rejected(text, why):
    assert verify_json(text, "12") == 0.0, why


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", True) == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0


def test_bool_is_not_confused_with_one_or_zero():
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": false}', "0") == 0.0
