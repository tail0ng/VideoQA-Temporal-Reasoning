"""Measure real NF4 Qwen2.5-VL-7B generation on CPU and update pilot CSVs.

Requires the optional CPU environment and locally downloaded official weights.
The parent watches available RAM and terminates only its own worker if needed.
Every completed answer is saved immediately; resume skips completed rows.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_inputs(row, question, video_path, processor):
    from PIL import Image
    from src.preprocessing.core import process_video

    config = row['configuration']
    with tempfile.TemporaryDirectory(dir='outputs') as directory:
        manifest = process_video(video_path, directory, include_crops=config == 'B')
        entries = manifest['B' if config == 'B' else 'A']
        images, content = [], []
        try:
            for entry in entries:
                with Image.open(Path(directory)/entry['image_path']) as image:
                    rgb = image.convert('RGB')
                if config == 'C_prime':
                    resized = rgb.resize((int(row['resized_width']), int(row['resized_height'])), Image.Resampling.BICUBIC)
                    rgb.close()
                    rgb = resized
                images.append(rgb)
                content.extend([dict(type='text', text=f"Sample {entry['sample_index']}, time {entry['target_timestamp_s']:.6f} seconds, role {entry['role']}."),
                                dict(type='image', image=rgb)])
            content.append(dict(type='text', text=question['raw_question'] + '\nReturn exactly one option letter.'))
            messages = [dict(role='system', content='Answer the multiple-choice question about the video. Return only one option letter.'),
                        dict(role='user', content=content)]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=images, return_tensors='pt')
        finally:
            for image in images:
                image.close()
    return inputs, prompt


class RSSSampler:
    """Sample total process RSS during generation, including resident model."""
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak = self.process.memory_info().rss
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.wait(0.025):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def run_worker(args):
    import torch
    import bitsandbytes as bnb
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from src.evaluation.evaluate import evaluate_prediction
    from src.inference.cpu_quantization import install_bounded_cpu_quantizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_bounded_cpu_quantizer()
    fields, resources = read_csv(args.resources)
    prediction_fields, predictions = read_csv(args.predictions)
    accuracy_fields, accuracy = read_csv(args.accuracy)
    questions = {r['question_id']: r for r in (json.loads(line) for line in args.questions.read_text().splitlines() if line.strip())}
    _, samples = read_csv(Path('experimental_result_sheets/pilot40_samples.csv'))
    videos = {r['question_id']: r['video_path'] for r in samples}
    pred_by_key = {(r['configuration'], r['question_id']): r for r in predictions}
    extra = ['inference_run_id', 'inference_device', 'inference_threads', 'inference_trials',
             'inference_peak_cpu_rss_mib', 'input_tokens', 'output_tokens', 'model_revision']
    fields += [field for field in extra if field not in fields]
    source = json.loads(Path('configs/qwen2_5_vl_7b_processor/source.json').read_text())
    precision = 'NF4 double quant; BF16 nonquantized weights; FP32 4bit compute'
    metadata = dict(run_id=args.run_id, model_id=source['model_id'], model_revision=source['revision'],
                    device='cpu', threads=args.threads, torch=torch.__version__, transformers=transformers.__version__,
                    cpu_model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                                    if line.startswith('model name')), 'unavailable'),
                    available_logical_cpus=len(os.sched_getaffinity(0)),
                    bitsandbytes=bnb.__version__, requested_precision=precision, max_new_tokens=8, do_sample=False,
                    attention_implementation='sdpa', warmup='none; first measured query includes lazy initialization',
                    cpu_quantization='Native bitsandbytes default kernel in block-aligned <=262144-element chunks; library double quantization unchanged',
                    latency_scope='Only model.generate; excludes weight loading, video/processor preparation and decode',
                    rss_scope='Process RSS sampled every 25ms during generation; includes model and inputs; not VRAM',
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), Path('src/inference/cpu_quantization.py'),
                                    Path('src/preprocessing/core.py'), Path('src/evaluation/evaluate.py'))},
                    started_at_utc=datetime.now(timezone.utc).isoformat(), status='loading_model')
    metadata_path = args.log_dir / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float32)
    print('Loading official 7B weights on CPU with NF4 quantization', flush=True)
    started = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, quantization_config=quant, device_map={'': 'cpu'},
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation='sdpa').eval()
    metadata['model_load_time_s'] = time.perf_counter() - started
    quantized = [module for module in model.modules() if isinstance(module, bnb.nn.Linear4bit)]
    metadata['quantized_linear_layers'] = len(quantized)
    metadata['parameter_dtypes'] = sorted({str(param.dtype) for param in model.parameters()})
    if not metadata['quantized_linear_layers'] or any(p.device.type != 'cpu' for p in model.parameters()):
        raise RuntimeError('Expected an actual NF4 model fully resident on CPU')
    observed = dict(quant_types=sorted({module.weight.quant_state.quant_type for module in quantized}),
                    double_quant_states=sorted({module.weight.quant_state.nested for module in quantized}),
                    compute_dtypes=sorted({str(module.compute_dtype) for module in quantized}),
                    nonquantized_parameter_dtypes=sorted({str(param.dtype) for param in model.parameters()
                                                         if not isinstance(param, bnb.nn.Params4bit)}))
    metadata['observed_quantization'] = observed
    if observed['quant_types'] != ['nf4'] or observed['double_quant_states'] != [True]:
        raise RuntimeError('Loaded weights do not have the requested actual NF4 double quantization')
    precision = ('NF4 double quant; nonquantized=' + ','.join(observed['nonquantized_parameter_dtypes'])
                 + '; linear_compute=' + ','.join(observed['compute_dtypes']))
    metadata['precision'] = precision
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    metadata['processor_class'] = type(processor).__name__
    metadata['image_processor_class'] = type(processor.image_processor).__name__
    metadata['image_processor_config'] = processor.image_processor.to_dict()
    metadata['status'] = 'running'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f"Model loaded in {metadata['model_load_time_s']:.2f}s; quantized layers={metadata['quantized_linear_layers']}", flush=True)
    completed = 0
    with (args.log_dir / 'inference.jsonl').open('a', encoding='utf-8') as log:
        for row in resources:
            if row.get('inference_time_s'):
                continue
            question = questions[row['question_id']]
            config = row['configuration']
            inputs, prompt = prepare_inputs(row, question, videos[row['question_id']], processor)
            grids = inputs['image_grid_thw']
            actual_tokens = int(grids.prod(dim=1).sum().item()) // processor.image_processor.merge_size**2
            image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
            actual_prompt_image_tokens = int((inputs['input_ids'] == image_token_id).sum().item())
            if actual_tokens != int(row['visual_tokens']) or actual_tokens != actual_prompt_image_tokens:
                raise ValueError(f"Actual model input visual tokens differ from recorded processor input: {row['question_id']} {config}")
            prompt_path = args.log_dir / f"prompt_{completed:03d}.txt"
            prompt_path.write_text(prompt, encoding='utf-8')
            print(f"Generating {config} {row['question_id']}: {actual_tokens} visual tokens", flush=True)
            with torch.inference_mode(), RSSSampler() as memory:
                started = time.perf_counter()
                output = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
                elapsed = time.perf_counter() - started
            generated = output[0, inputs['input_ids'].shape[1]:]
            prediction = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
            score = evaluate_prediction(prediction, question['answer'], question['choices'])
            measurement = dict(run_id=args.run_id, question_id=row['question_id'], configuration=config,
                               inference_time_s=elapsed, inference_peak_cpu_rss_mib=memory.peak/2**20,
                               visual_tokens=actual_tokens, image_grid_thw=grids.tolist(),
                               input_tokens=inputs['input_ids'].shape[1], generated_token_ids=generated.tolist(),
                               output_tokens=len(generated), prediction=prediction, score=score,
                               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            log.write(json.dumps(measurement) + '\n')
            log.flush()
            row.update(inference_time_s=f'{elapsed:.9f}', inference_peak_cpu_rss_mib=f'{memory.peak/2**20:.6f}',
                       inference_run_id=args.run_id, inference_device='cpu', inference_threads=args.threads,
                       inference_trials=1, input_tokens=measurement['input_tokens'], output_tokens=len(generated),
                       precision=precision, model_revision=source['revision'], status='completed')
            row['notes'] = 'Actual CPU preparation and NF4 model generation measured; GPU VRAM not applicable. Input preparation and inference have separate run IDs. See raw logs.'
            pred = pred_by_key[(config, row['question_id'])]
            pred.update(run_id=args.run_id, prediction=prediction, prediction_label=score['prediction_label'] or '',
                        is_valid=str(score['is_valid']).lower(), is_correct=str(score['is_correct']).lower(),
                        error=score['error'] or '', status='completed')
            write_csv(args.resources, fields, resources)
            write_csv(args.predictions, prediction_fields, predictions)
            for aggregate in accuracy:
                selected = [p for p in predictions if p['configuration']==aggregate['configuration']
                            and (aggregate['category']=='Overall' or p['category']==aggregate['category'])]
                if all(p['status']=='completed' for p in selected):
                    valid = sum(p['is_valid']=='true' for p in selected)
                    correct = sum(p['is_correct']=='true' for p in selected)
                    source_runs = sorted({p['run_id'] for p in selected})
                    aggregate.update(run_id=source_runs[0] if len(source_runs)==1 else 'mixed_cpu_runs', total=len(selected), correct=correct,
                                     incorrect=len(selected)-correct, valid=valid, invalid=len(selected)-valid,
                                     missing=sum(p['error']=='missing_prediction' for p in selected),
                                     accuracy=f'{correct/len(selected):.9f}', status='completed',
                                     notes='Actual NF4 CPU predictions; GPU experiment not performed. Source runs: '+','.join(source_runs))
            write_csv(args.accuracy, accuracy_fields, accuracy)
            completed += 1
            print(f"Saved {config} {row['question_id']}: {elapsed:.3f}s; answer={prediction!r}", flush=True)
            del inputs, output, generated
            if args.limit and completed >= args.limit:
                break
    metadata.update(status='finished', completed_this_run=completed, finished_at_utc=datetime.now(timezone.utc).isoformat())
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/qwen2_5_vl_7b'))
    parser.add_argument('--resources', type=Path, default=Path('experimental_result_sheets/pilot40_resource_usage.csv'))
    parser.add_argument('--predictions', type=Path, default=Path('experimental_result_sheets/pilot40_predictions.csv'))
    parser.add_argument('--accuracy', type=Path, default=Path('experimental_result_sheets/pilot40_accuracy.csv'))
    parser.add_argument('--questions', type=Path, default=Path('data/tempcompass/subsets/pilot40_v1/questions.jsonl'))
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--run-id', default='', help=argparse.SUPPRESS)
    parser.add_argument('--log-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args)
        return
    if args.threads < 1 or args.limit < 0:
        parser.error('threads must be positive and limit nonnegative')
    import psutil
    args.run_id = datetime.now(timezone.utc).strftime('cpu_inference_%Y%m%dT%H%M%S%fZ')
    args.log_dir = Path('experimental_result_sheets/resource_measurements')/args.run_id
    args.log_dir.mkdir(parents=True)
    shutil.copy2(args.resources, args.log_dir/'input_preparation_reference.csv')
    for path in (Path(__file__), Path('src/inference/cpu_quantization.py'),
                 Path('src/preprocessing/core.py'), Path('src/evaluation/evaluate.py')):
        shutil.copy2(path, args.log_dir/path.name)
    command = [sys.executable, '-u', '-m', 'src.inference.run_cpu', *sys.argv[1:],
               '--worker', '--run-id', args.run_id, '--log-dir', str(args.log_dir)]
    with (args.log_dir/'console.log').open('w') as console:
        process = subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT)
        next_report = 0
        while process.poll() is None:
            available = psutil.virtual_memory().available
            try:
                rss = psutil.Process(process.pid).memory_info().rss
            except psutil.NoSuchProcess:
                break
            if available < 1024*2**20:
                evidence = dict(reason='Available RAM below 1024 MiB', available_bytes=available,
                                worker_rss_bytes=rss, timestamp_utc=datetime.now(timezone.utc).isoformat())
                (args.log_dir/'memory_guard.json').write_text(json.dumps(evidence, indent=2)+'\n')
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                print('Stopped CPU worker due to measured RAM pressure; see memory_guard.json', flush=True)
                break
            if time.monotonic() >= next_report:
                print(f'CPU worker running: RSS={rss/2**20:.1f} MiB; available RAM={available/2**20:.1f} MiB; log={args.log_dir}', flush=True)
                next_report = time.monotonic()+30
            time.sleep(0.25)
        code = process.wait()
    print(f'CPU worker exited with {code}; log: {args.log_dir}', flush=True)
    if code:
        path = args.log_dir/'metadata.json'
        meta = json.loads(path.read_text()) if path.exists() else {'run_id':args.run_id}
        meta.update(status='stopped_by_memory_guard' if (args.log_dir/'memory_guard.json').exists() else 'failed',
                    worker_exit_code=code, ended_at_utc=datetime.now(timezone.utc).isoformat())
        path.write_text(json.dumps(meta,indent=2)+'\n')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
