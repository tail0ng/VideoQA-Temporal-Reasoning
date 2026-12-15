import hashlib
import json
import zipfile

import pytest

from src.data.prepare_tempcompass import download, extract_videos
from src.data.tempcompass import iter_questions, parse_question, video_identity, write_jsonl


@pytest.fixture
def dataset(tmp_path):
    raw = tmp_path / "raw"
    (raw / "questions").mkdir(parents=True)
    annotations = {
        "123": {"direction": [
            {"question": "Which way?\nA. left\nB. right", "answer": "B. right"},
            {"question": "Which way?\nA. right\nB. left\nC.Both", "answer": "A. right"},
        ], "action": None},
        "123_reverse": {"direction": [
            {"question": "Which way?\nA. left\nB. right", "answer": "A. left"},
        ]},
        "123_456_2": {"order": [
            {"question": "Which order?\nA. first\nB. second\nC. together\nD. neither",
             "answer": "C. together"},
        ]},
    }
    metadata = {
        vid: {"eval_dim": {dim: None if dim == "order" else {"type": "object motion"}
                           for dim in dims}}
        for vid, dims in annotations.items()
    }
    (raw / "questions/multi-choice.json").write_text(json.dumps(annotations), encoding="utf-8")
    (raw / "meta_info.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "videos").mkdir()
    for vid in annotations:
        (tmp_path / "videos" / f"{vid}.mp4").write_bytes(b"video fixture; not decoded")
    return tmp_path


def test_reader_preserves_permutations_answers_and_stable_ids(dataset):
    rows = list(iter_questions(dataset))
    assert len(rows) == 4
    assert len({r["question_id"] for r in rows}) == 4
    assert [c["text"] for c in rows[0]["choices"]] == ["left", "right"]
    assert [c["text"] for c in rows[1]["choices"]] == ["right", "left", "Both"]
    assert (rows[0]["answer_label"], rows[0]["answer_index"], rows[0]["answer_text"]) == ("B", 1, "right")
    assert rows[1]["raw_question"].endswith("C.Both")
    assert rows[2]["source_video_ids"] == ["123"]
    assert rows[2]["variant"] == "reverse"
    assert rows[3]["source_video_ids"] == ["123", "456"]
    assert rows[3]["temporal_metadata"] is None
    assert rows[3]["dimension_type"] is None
    selected = list(iter_questions(dataset, dimension="direction", video_id="123_reverse"))
    assert selected == [rows[2]]
    out = dataset / "processed/questions.jsonl"
    write_jsonl(out, rows)
    assert [json.loads(line) for line in out.read_text().splitlines()] == rows


def test_reader_checks_missing_videos_and_filters(dataset):
    (dataset / "videos/123.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="123.mp4"):
        list(iter_questions(dataset))
    assert len(list(iter_questions(dataset, require_videos=False))) == 4
    with pytest.raises(ValueError, match="Unknown video"):
        list(iter_questions(dataset, video_id="missing"))
    with pytest.raises(ValueError, match="Unknown dimension"):
        list(iter_questions(dataset, dimension="invalid"))


def test_dimension_filter_requires_only_selected_videos(dataset):
    (dataset / "videos/123_456_2.mp4").unlink()
    rows = list(iter_questions(dataset, dimension="direction"))
    assert len(rows) == 3
    assert all(row["dimension"] == "direction" for row in rows)


@pytest.mark.parametrize("question,answer", [
    ("Which?\nA. one\nA. two", "A. one"),
    ("Which?\nA. one\nC. two", "A. one"),
    ("Which?\nA. one", "A. one"),
    ("Which?\nA. one\nB. two", "A. two"),
    ("Which?\nA. one\nB. two", "C"),
    ("Which?\nA. one\nB. two\nunlabeled text", "B. two"),
    ("A. one\nB. two", "A. one"),
])
def test_reader_rejects_ambiguous_or_malformed_answers(question, answer):
    with pytest.raises(ValueError):
        parse_question({"question": question, "answer": answer})


@pytest.mark.parametrize("vid,sources,group,variant", [
    ("123", ["123"], "123", "original"),
    ("123_reverse", ["123"], "123", "reverse"),
    ("123_concat_1", ["123"], "123", "concat_1"),
    ("123_456_0", ["123", "456"], "123_456", "order_0"),
])
def test_source_identity(vid, sources, group, variant):
    assert video_identity(vid) == {
        "source_video_ids": sources, "source_group_id": group, "variant": variant,
    }


def test_rejects_unsafe_video_id():
    with pytest.raises(ValueError):
        video_identity("../../123")


def test_download_verifies_cache_and_never_promotes_corrupt_file(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"released data")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "download/data.json"
    download(source.as_uri(), destination, checksum)
    source.unlink()
    download(source.as_uri(), destination, checksum, offline=True)
    destination.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        download(source.as_uri(), destination, checksum, offline=True)
    source.write_bytes(b"wrong data")
    with pytest.raises(ValueError, match="SHA-256"):
        download(source.as_uri(), destination, checksum)
    assert destination.read_bytes() == b"corrupted"
    assert not destination.with_name("data.json.part").exists()


def test_archive_extracts_only_exact_annotation_ids(tmp_path):
    archive = tmp_path / "videos.zip"
    root = tmp_path / "dataset"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("videos/123.mp4", b"video")
    extract_videos(archive, root, {"123"})
    assert (root / "videos/123.mp4").read_bytes() == b"video"
    (root / "videos/123.mp4").write_bytes(b"corrupted")
    extract_videos(archive, root, {"123"})
    assert (root / "videos/123.mp4").read_bytes() == b"video"
    with pytest.raises(ValueError, match="video IDs"):
        extract_videos(archive, root, {"123", "456"})
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("videos/123.mp4", b"video")
        bundle.writestr("../escape.mp4", b"unsafe")
    with pytest.raises(ValueError, match="video IDs"):
        extract_videos(archive, root, {"123"})
    assert not (tmp_path / "escape.mp4").exists()
