"""Measure A/B/C' CPU input preparation; never infer model inference or VRAM.

Run from repository root: python -m src.evaluation.measure_resources --repeats 3
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import multiprocessing
from pathlib import Path
import platform
import resource
import shutil
import statistics
import tempfile
import time


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def token_count(features, merge_size):
    return sum(int(t)*int(h)*int(w) for t, h, w in features['image_grid_thw']) // merge_size**2


def measure_configuration(task):
    import numpy as np
    from PIL import Image
    from transformers import Qwen2VLImageProcessor
    from src.preprocessing.core import process_video

    processor = Qwen2VLImageProcessor.from_pretrained(task['processor'], local_files_only=True)
    config = task['configuration']
    trials = []
    for trial in range(1, task['repeats'] + 1):
        row = dict(video_id=task['video_id'], configuration=config, trial=trial)
        images = []
        try:
            with tempfile.TemporaryDirectory(dir=task['scratch']) as directory:
                before = resource.getrusage(resource.RUSAGE_SELF)
                started = time.perf_counter()
                manifest = process_video(task['video_path'], directory, include_crops=config == 'B')
                row['preprocessing_time_s'] = time.perf_counter() - started
                after = resource.getrusage(resource.RUSAGE_SELF)
                row['preprocessing_cpu_time_s'] = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
                entries = manifest['B' if config == 'B' else 'A']
                paths = [Path(directory) / entry['image_path'] for entry in entries]
                if len(paths) != (60 if config == 'B' else 12) or not all(p.is_file() for p in paths):
                    raise ValueError('Incomplete preprocessing output')
                row['output_image_bytes'] = sum(path.stat().st_size for path in paths)
                started = time.perf_counter()
                for path in paths:
                    with Image.open(path) as image:
                        images.append(image.convert('RGB'))
                if config == 'C_prime':
                    match_started = time.perf_counter()
                    target = task['target_tokens_B']
                    # Propose sizes; accept only after measuring actual processor grids.
                    scale = math.sqrt(target / task['tokens_A'])
                    width, height = images[0].size
                    selected = None
                    for step in range(31):
                        for offset in ((0,) if step == 0 else (step/100, -step/100)):
                            factor = scale * (1 + offset)
                            size = (max(2, round(width*factor)), max(2, round(height*factor)))
                            probe = images[0].resize(size, Image.Resampling.BICUBIC)
                            probe_features = processor(images=[probe], return_tensors='np')
                            tokens = token_count(probe_features, processor.merge_size)
                            probe.close()
                            del probe_features
                            if abs(tokens * len(images) - target) / target <= 0.05:
                                selected = size
                                break
                        if selected is not None:
                            break
                    if selected is None:
                        raise ValueError('C_prime search did not match B within 5%')
                    row['token_matching_time_s'] = time.perf_counter() - match_started
                    resized = [image.resize(selected, Image.Resampling.BICUBIC) for image in images]
                    for image in images:
                        image.close()
                    images = resized
                    row['resized_width'], row['resized_height'] = selected
                features = processor(images=images, return_tensors='np')
                row['processor_time_s'] = time.perf_counter() - started
                row['visual_tokens'] = token_count(features, processor.merge_size)
                row['image_grid_thw'] = features['image_grid_thw'].tolist()
                row['processor_tensor_bytes'] = sum(value.nbytes for value in features.values() if isinstance(value, np.ndarray))
                row['processor_dtype'] = str(features['pixel_values'].dtype)
                row['input_images'] = len(images)
                row['peak_cpu_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                if config == 'C_prime':
                    row['token_match_relative_error'] = abs(row['visual_tokens'] - target) / target
                    row['token_match_pass'] = row['token_match_relative_error'] <= 0.05
                    if not row['token_match_pass']:
                        raise ValueError('Full C_prime processor input failed the 5% match')
                del features
                row['status'] = 'completed'
        except Exception as error:
            row.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            for image in images:
                image.close()
        trials.append(row)
    return dict(video_id=task['video_id'], configuration=config, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, default=Path('experimental_result_sheets/pilot40_samples.csv'))
    parser.add_argument('--out', type=Path, default=Path('experimental_result_sheets/pilot40_resource_usage.csv'))
    parser.add_argument('--processor', type=Path, default=Path('configs/qwen2_5_vl_7b_processor'))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--logs', type=Path, default=Path('experimental_result_sheets/resource_measurements'))
    args = parser.parse_args()
    if args.repeats < 1 or platform.system() != 'Linux':
        parser.error('Requires Linux ru_maxrss units and --repeats >= 1')
    if args.out.resolve() == args.samples.resolve():
        parser.error('Output must differ from Samples')
    with args.samples.open(encoding='utf-8-sig', newline='') as stream:
        samples = list(csv.DictReader(stream))
    if not samples or len({r['question_id'] for r in samples}) != len(samples):
        parser.error('Samples must be nonempty with unique question IDs')
    videos = {}
    for row in samples:
        path = Path(row['video_path']).resolve()
        if not path.is_file():
            parser.error(f'Missing video: {path}')
        if row['video_id'] in videos and videos[row['video_id']] != str(path):
            parser.error('Conflicting video paths')
        videos[row['video_id']] = str(path)
    if args.out.exists():
        with args.out.open(encoding='utf-8-sig', newline='') as stream:
            if any(r.get(k) for r in csv.DictReader(stream) for k in ('inference_time_s', 'peak_vram_mib')):
                parser.error('Output has inference measurements; choose another --out')
    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime('cpu_inputs_%Y%m%dT%H%M%S%fZ')
    log_dir = args.logs / run_id
    log_dir.mkdir(parents=True, exist_ok=False)
    scratch = Path('outputs/resource_benchmark') / run_id
    scratch.mkdir(parents=True, exist_ok=False)
    import torch
    source_paths = (Path(__file__), Path('src/preprocessing/core.py'), args.processor / 'preprocessor_config.json')
    metadata = dict(
        run_id=run_id, started_at_utc=started_at.isoformat(), python=platform.python_version(),
        platform=platform.platform(), repeats=args.repeats,
        packages={name: version(name) for name in ('opencv-python', 'numpy', 'torch', 'transformers', 'Pillow')},
        cuda_available=torch.cuda.is_available(), cuda_device_count=torch.cuda.device_count(),
        samples_sha256=sha256(args.samples), source_sha256={str(p): sha256(p) for p in source_paths},
        processor_source=json.loads((args.processor / 'source.json').read_text()),
        videos={vid: dict(path=path, sha256=sha256(path)) for vid, path in videos.items()},
        preprocessing_scope='Per configuration: inspect/decode/write PNGs and manifest; A/C_prime write 12 full frames, B writes 12 full + 48 crops; C_prime resizing is in processor_time_s',
        processor_scope='PNG loading to RGB PIL + actual Qwen2VLImageProcessor numpy tensors; C_prime includes search and BICUBIC resize; no prompt/tokenizer/model/generation',
        cache_policy='Fresh process per video/configuration; processor loaded before trials; fresh output directory per trial; OS cache not flushed; PNGs deleted after measurement',
        aggregation='Median wall/CPU time; maximum lifetime peak RSS across repeats; grids/counts/byte sizes must be consistent',
        rss_scope='Linux ru_maxrss in MiB, includes Python/torch/transformers imports and processor tensors; process shared across repeats of ONE configuration; excludes parent; not GPU VRAM',
        C_prime_resize='Scale proposed from measured B/A token ratio, then probes +/-1% through 30%; acceptance verified on complete actual processor grids at <=5% relative mismatch',
        unmeasured=dict(inference_time_s='Model weights not loaded; no model inference implementation',
                        peak_vram_mib='CUDA unavailable' if not torch.cuda.is_available() else 'No GPU inference run',
                        precision='Model not loaded; processor dtype is recorded separately'))
    (log_dir / 'source').mkdir()
    for path in source_paths:
        shutil.copy2(path, log_dir / 'source' / path.name)
    (log_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    def task(config, vid, path):
        return dict(configuration=config, video_id=vid, video_path=path, repeats=args.repeats,
                    processor=str(args.processor.resolve()), scratch=str(scratch.resolve()))
    results = {}
    with (log_dir / 'trials.jsonl').open('w', encoding='utf-8') as log:
        def collect(batch):
            with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1,
                                     mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(measure_configuration, batch):
                    key = (result['configuration'], result['video_id'])
                    results[key] = result['trials']
                    for row in result['trials']:
                        log.write(json.dumps(row) + '\n')
                    log.flush()
                    good = [r for r in result['trials'] if r['status'] == 'completed']
                    print(f"{len(results)}/{len(videos)*3} {key}: {len(good)}/{args.repeats} trials; tokens={good[0]['visual_tokens'] if good else 'failed'}", flush=True)
        collect([task(c, vid, path) for c in ('A', 'B') for vid, path in videos.items()])
        matched = []
        for vid, path in videos.items():
            a, b = results[('A', vid)], results[('B', vid)]
            if all(r['status'] == 'completed' for r in a + b):
                item = task('C_prime', vid, path)
                item.update(tokens_A=a[0]['visual_tokens'], target_tokens_B=b[0]['visual_tokens'])
                matched.append(item)
        collect(matched)
    scratch.rmdir()
    fields = ['run_id', 'configuration', 'question_id', 'video_id', 'category', 'visual_tokens',
              'preprocessing_time_s', 'inference_time_s', 'peak_vram_mib', 'gpu_name', 'precision',
              'token_match_relative_error', 'token_match_pass', 'status', 'notes', 'preprocessing_scope',
              'preprocessing_trials', 'preprocessing_cpu_time_s', 'peak_cpu_rss_mib', 'input_images',
              'output_image_bytes', 'processor_time_s', 'processor_tensor_bytes', 'processor_dtype',
              'token_matching_time_s', 'resized_width', 'resized_height']
    rows, failed = [], False
    stable = ('visual_tokens', 'input_images', 'output_image_bytes', 'processor_tensor_bytes', 'processor_dtype', 'image_grid_thw')
    for config in ('A', 'B', 'C_prime'):
        for sample in samples:
            row = {k: sample[k] for k in ('question_id', 'video_id', 'category')}
            row.update(run_id=run_id, configuration=config)
            good = [r for r in results.get((config, sample['video_id']), []) if r['status'] == 'completed']
            if len(good) != args.repeats or any(any(r[k] != good[0][k] for k in stable) for r in good):
                row.update(status='failed', notes='Missing/failed/inconsistent trials; inspect trials.jsonl')
                failed = True
            else:
                for key in stable[:-1]:
                    row[key] = good[0][key]
                for key in ('preprocessing_time_s', 'preprocessing_cpu_time_s', 'processor_time_s'):
                    row[key] = f'{statistics.median(r[key] for r in good):.9f}'
                row.update(peak_cpu_rss_mib=f"{max(r['peak_cpu_rss_mib'] for r in good):.6f}",
                           preprocessing_trials=len(good), status='partial',
                           preprocessing_scope='B_decode_png_crops' if config == 'B' else 'A_decode_png',
                           notes='Actual CPU preparation measured; model inference/precision not measured. '
                                 + ('CUDA unavailable; VRAM not applicable to this CPU run.' if not metadata['cuda_available'] else 'GPU inference not run.'))
                if config == 'C_prime':
                    row.update(token_match_relative_error=f"{good[0]['token_match_relative_error']:.9f}",
                               token_match_pass=str(all(r['token_match_pass'] for r in good)).lower(),
                               token_matching_time_s=f"{statistics.median(r['token_matching_time_s'] for r in good):.9f}",
                               resized_width=good[0]['resized_width'], resized_height=good[0]['resized_height'])
                    row['notes'] += ' C_prime resized in RAM; search/resize in processor_time_s; output_image_bytes is source PNG storage.'
            rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), resource_csv=str(args.out),
                    resource_csv_sha256=sha256(args.out), trials_sha256=sha256(log_dir / 'trials.jsonl'))
    (log_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved {args.out}; raw measurements: {log_dir}')
    if failed:
        raise SystemExit('Some configurations failed; inspect raw measurements')


if __name__ == '__main__':
    main()
