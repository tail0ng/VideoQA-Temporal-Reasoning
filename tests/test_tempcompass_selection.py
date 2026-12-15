import copy
from collections import Counter
import random

import pytest

from src.data.select_tempcompass import select_subset


def question(group, dimension, variant, index=0, answer="before"):
    return {
        "question_id": f"{group}_{variant}:{dimension}:{index}",
        "question_index": index, "video_id": f"{group}_{variant}",
        "dimension": dimension, "source_group_id": group, "variant": variant,
        "source_video_ids": [group], "question": "Which change occurs?",
        "choices": [{"label": "A", "text": "before"}, {"label": "B", "text": "after"}],
        "answer_text": answer,
    }


def input_rows():
    rows = []
    for dim, variants in (("attribute_change", ("original", "reverse")),
                          ("order", ("order_1", "order_2"))):
        for group in ("100", "200", "300"):
            for index in (0, 1):
                rows.append(question(group, dim, variants[0], index, "before"))
                rows.append(question(group, dim, variants[1], index, "after"))
    return rows


def test_selection_is_stable_and_preserves_complete_pairs():
    rows = input_rows()
    original = copy.deepcopy(rows)
    selected, pairs, eligible = select_subset(rows, pairs_per_dimension=2)
    random.Random(57).shuffle(rows)
    assert select_subset(rows, pairs_per_dimension=2) == (selected, pairs, eligible)
    assert Counter(r["dimension"] for r in selected) == {"attribute_change": 4, "order": 4}
    assert len({r["question_id"] for r in selected}) == 8
    assert eligible == {"attribute_change": 3, "order": 3}
    assert all(r["question_index"] == 0 for r in selected)
    by_id = {r["question_id"]: r for r in selected}
    for row in selected:
        partner = by_id[row["paired_question_id"]]
        assert partner["paired_question_id"] == row["question_id"]
        assert partner["selection_pair_id"] == row["selection_pair_id"]
        assert partner["answer_text"] != row["answer_text"]
    assert all("selection_pair_id" not in row for row in original + rows)


@pytest.mark.parametrize("field,value", [
    ("answer_text", "before"),
    ("question", "What happens second?"),
    ("choices", [{"label": "A", "text": "different"}, {"label": "B", "text": "after"}]),
    ("variant", "order_0"),
])
def test_ineligible_pairs_do_not_fill_quota(field, value):
    rows = [question("100", "attribute_change", "original"),
            question("100", "attribute_change", "reverse", answer="after"),
            question("200", "order", "order_1"),
            question("200", "order", "order_2", answer="after")]
    rows[-1][field] = value
    with pytest.raises(ValueError, match="refusing to split pairs"):
        select_subset(rows, pairs_per_dimension=1)


def test_pair_matching_ignores_option_labels_and_whitespace():
    rows = [question("100", "attribute_change", "original"),
            question("100", "attribute_change", "reverse", answer="after"),
            question("200", "order", "order_1"),
            question("200", "order", "order_2", answer="after")]
    rows[1]["question"] = "  WHICH change   occurs? "
    rows[1]["choices"] = [{"label": "A", "text": "after"}, {"label": "B", "text": "BEFORE"}]
    selected, pairs, _ = select_subset(rows, pairs_per_dimension=1)
    assert len(selected) == 4
    assert len(pairs) == 2
    assert selected[1]["choices"] == rows[1]["choices"]
