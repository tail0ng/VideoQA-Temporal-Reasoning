"""Download pinned TempCompass releases, validate, and export multiple-choice QA."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from urllib.request import urlopen
import zipfile

from .tempcompass import DEFAULT_ROOT, EXPECTED_COUNTS, iter_questions, summarize, write_jsonl

GITHUB_REVISION = "e1b463166400633e6061962d890a9ae85db29f70"
HF_REVISION = "c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722"
GITHUB_BASE = f"https://raw.githubusercontent.com/llyx97/TempCompass/{GITHUB_REVISION}"
VIDEO_URL = ("https://huggingface.co/datasets/lmms-eval/TempCompass/resolve/"
             f"{HF_REVISION}/tempcompass_videos.zip")
VIDEO_SHA256 = "fb7c8a2b742a3d10ae1bd1a6183fb602edb346a4c7fd91c631dba46b753e0f0b"
RAW_SHA256 = {
    "questions/multi-choice.json": "c5bbdd249bbeca2d8fc70adec639509d8b9cb6d0bb3edfe4b838477a5efc3bbd",
    "questions/yes_no.json": "f10910c595a30aff3104c48b9cddcd88e71d512ba14dd7eff77d30e39807768d",
    "questions/caption_matching.json": "ef8038edfbcd713e14a361cb617bc4fe815e3cafffe003cc024bcac86c9d764d",
    "questions/captioning.json": "49815114d9753ab26a63d410892950fb4577b4def096e7e4e523ac91fb98f1eb",
    "meta_info.json": "72144a7cb5aba97d12c3148ec734f7c8f27a04f6b3a7396ef41003a0a7178419",
    "LICENSE": "0afca3145596cd005f6f6ed977313ea31928094fc5b4aaabc21bb765ea369d09",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha256: str, *, offline: bool = False) -> None:
    """Use only checksum-verified files; interrupted downloads never become final."""
    if destination.is_file() and sha256(destination) == expected_sha256:
        return
    partial = destination.with_name(destination.name + ".part")
    if partial.is_file() and sha256(partial) == expected_sha256:
        partial.replace(destination)
        return
    if offline:
        raise ValueError(f"Missing or checksum-mismatched cached file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name}", flush=True)
    with urlopen(url, timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if sha256(partial) != expected_sha256:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch: {destination}")
    partial.replace(destination)


def extract_videos(archive: Path, root: Path, video_ids: set[str]) -> None:
    """Whitelist exact released filenames; never extract arbitrary ZIP paths."""
    expected = {f"videos/{vid}.mp4" for vid in video_ids}
    with zipfile.ZipFile(archive) as bundle:
        files = [item for item in bundle.infolist() if not item.is_dir()]
        names = [item.filename for item in files]
        if len(set(names)) != len(names) or set(names) != expected:
            raise ValueError("Video archive does not match annotation video IDs")
        (root / "videos").mkdir(parents=True, exist_ok=True)
        for item in files:
            destination = root / item.filename
            partial = destination.with_name(destination.name + ".part")
            # Reading the full ZIP member checks CRC even on repeated runs.
            with bundle.open(item) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output)
            partial.replace(destination)


def check_videos(root: Path, video_ids: set[str]) -> list[dict]:
    """Decode every frame and record resolution, FPS, and actual frame count."""
    import cv2  # Optional for annotation-only workflows; pinned in requirements.txt.

    inventory = []
    for index, vid in enumerate(sorted(video_ids), 1):
        path = root / "videos" / f"{vid}.mp4"
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(fps) or fps <= 0 or not math.isfinite(reported) or reported < 12:
                raise ValueError(f"Invalid video metadata: {path}")
            count, width, height = 0, 0, 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    raise ValueError(f"Empty decoded frame: {path}")
                height, width = frame.shape[:2]
                count += 1
            if count < 12 or count != int(reported):
                raise ValueError(f"{path}: decoded {count} frames; metadata reports {reported}")
            inventory.append({
                "video_id": vid, "video_path": f"videos/{vid}.mp4",
                "width": width, "height": height, "fps": fps,
                "reported_frame_count": int(reported), "decoded_frame_count": count,
                "duration_seconds_estimated": count / fps, "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
        finally:
            cap.release()
        if index % 50 == 0 or index == len(video_ids):
            print(f"Decoded {index}/{len(video_ids)} videos", flush=True)
    return inventory


def prepare(root: Path, *, offline: bool = False, annotations_only: bool = False,
            decode: bool = False) -> dict:
    if annotations_only and decode:
        raise ValueError("--check-videos requires videos; remove --annotations-only")
    sources = []
    for relative, checksum in RAW_SHA256.items():
        url = f"{GITHUB_BASE}/{relative}"
        download(url, root / "raw" / relative, checksum, offline=offline)
        sources.append({"path": f"raw/{relative}", "url": url, "sha256": checksum})
    rows = list(iter_questions(root, require_videos=False))
    summary = summarize(rows)
    if summary != {"questions": 1580, "videos": 410, "questions_by_dimension": EXPECTED_COUNTS}:
        raise ValueError(f"Released dataset counts differ from the proposal: {summary}")
    video_ids = {row["video_id"] for row in rows}
    if not annotations_only:
        archive = root / "archives/tempcompass_videos.zip"
        download(VIDEO_URL, archive, VIDEO_SHA256, offline=offline)
        extract_videos(archive, root, video_ids)
        sources.append({"path": "archives/tempcompass_videos.zip", "url": VIDEO_URL,
                        "sha256": VIDEO_SHA256})
        rows = list(iter_questions(root))
    inventory = check_videos(root, video_ids) if decode else []
    if decode:
        write_jsonl(root / "processed/videos.jsonl", inventory)
    write_jsonl(root / "processed/multi-choice.jsonl", rows)
    report = {
        "schema_version": 1, "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "github_revision": GITHUB_REVISION, "huggingface_revision": HF_REVISION,
        "sources": sources, "summary": summary,
        "annotation_notes": {
            "questions_with_null_temporal_metadata": sum(r["temporal_metadata"] is None for r in rows),
            "questions_without_dimension_type": sum(r["dimension_type"] is None for r in rows),
        },
        "videos_extracted": not annotations_only, "videos_fully_decoded_this_run": len(inventory),
        "license": "CC BY-NC 4.0; academic research only (see raw/LICENSE and upstream README)",
    }
    (root / "processed/provenance.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--offline", action="store_true", help="Require cached files with valid checksums")
    parser.add_argument("--annotations-only", action="store_true", help="Skip the 418 MB video archive")
    parser.add_argument("--check-videos", action="store_true", help="Decode every frame in all 410 videos")
    args = parser.parse_args()
    try:
        summary = prepare(args.root, offline=args.offline,
                          annotations_only=args.annotations_only, decode=args.check_videos)
    except (OSError, ValueError, zipfile.BadZipFile, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
