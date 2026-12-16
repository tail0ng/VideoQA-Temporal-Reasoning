"""User-approved low-token CPU pilot: all 40 questions, A/B/C', real measurements.

A/B images are letterboxed to 56x56; C' whole frames to 140x112. This gives
4 and 20 visual tokens/image with the official processor, verified at runtime.
Greedy one-token answers use one forward pass. Four questions run together;
latency and RSS are measured for the WHOLE batch, never divided into fake
serial latencies. The same observed completion latency applies to each member.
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
import time

from src.inference.run_cpu import RSSSampler, read_csv, write_csv


PROFILE = 'quick_cpu_letterbox4_v1'


def prepare(row, question, video_path, processor):
    import resource
    import torch
    from PIL import Image, ImageOps
    from src.preprocessing.core import process_video

    size = (140,112) if row['configuration']=='C_prime' else (56,56)
    images, content = [], [dict(type='text',text='F=full, TL=top-left, TR=top-right, BL=bottom-left, BR=bottom-right.')]
    roles = dict(full='F',top_left='TL',top_right='TR',bottom_left='BL',bottom_right='BR')
    with tempfile.TemporaryDirectory(dir='outputs') as directory, RSSSampler() as memory:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        start = time.perf_counter()
        manifest = process_video(video_path,directory,include_crops=row['configuration']=='B')
        preproc = time.perf_counter()-start
        after = resource.getrusage(resource.RUSAGE_SELF)
        entries = manifest['B' if row['configuration']=='B' else 'A']
        image_bytes = sum((Path(directory)/e['image_path']).stat().st_size for e in entries)
        start = time.perf_counter()
        previous = None
        try:
            for entry in entries:
                with Image.open(Path(directory)/entry['image_path']) as source:
                    rgb = source.convert('RGB')
                contained = ImageOps.contain(rgb,size,method=Image.Resampling.BICUBIC)
                rgb.close()
                image = Image.new('RGB',size,(0,0,0))
                image.paste(contained,((size[0]-contained.width)//2,(size[1]-contained.height)//2))
                contained.close()
                images.append(image)
                if previous != entry['sample_index']:
                    content.append(dict(type='text',text=f"t={entry['target_timestamp_s']}s"))
                    previous = entry['sample_index']
                content.extend([dict(type='text',text=roles[entry['role']]),dict(type='image',image=image)])
            content.append(dict(type='text',text=question['raw_question']))
            messages=[dict(role='system',content='Answer with exactly one option letter.'),dict(role='user',content=content)]
            prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[prompt],images=images,return_tensors='pt')
            processing=time.perf_counter()-start
        finally:
            for image in images:image.close()
    grids=inputs['image_grid_thw']
    tokens=int(grids.prod(dim=1).sum())//processor.image_processor.merge_size**2
    expected=240 if row['configuration'] in ('B','C_prime') else 48
    actual=int((inputs['input_ids']==processor.tokenizer.convert_tokens_to_ids(processor.image_token)).sum())
    if tokens!=expected or actual!=tokens:raise ValueError('Actual quick input token budget mismatch')
    measured=dict(preprocessing_time_s=preproc,processor_time_s=processing,
                  preprocessing_cpu_time_s=after.ru_utime+after.ru_stime-usage.ru_utime-usage.ru_stime,
                  peak_cpu_rss_mib=memory.peak/2**20,visual_tokens=tokens,input_images=len(entries),
                  input_tokens=inputs['input_ids'].shape[1],output_image_bytes=image_bytes,
                  processor_tensor_bytes=sum(t.numel()*t.element_size() for t in inputs.values() if isinstance(t,torch.Tensor)),
                  processor_dtype=str(inputs['pixel_values'].dtype),resized_width=size[0],resized_height=size[1],
                  image_grid_thw=grids.tolist(),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    return dict(inputs),prompt,measured


def worker(args):
    import torch,bitsandbytes as bnb,transformers
    from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2_5_VLForConditionalGeneration
    from src.evaluation.evaluate import evaluate_prediction
    from src.inference.cpu_quantization import install_bounded_cpu_quantizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_bounded_cpu_quantizer()
    _,samples=read_csv(Path('experimental_result_sheets/pilot40_samples.csv'))
    questions={q['question_id']:q for q in (json.loads(s) for s in Path('data/tempcompass/subsets/pilot40_v1/questions.jsonl').read_text().splitlines())}
    pred_fields,predictions=read_csv(args.root/'pilot40_predictions.csv')
    acc_fields,accuracy=read_csv(args.root/'pilot40_accuracy.csv')
    resource_fields,_=read_csv(args.root/'pilot40_resource_usage.csv')
    extras=['profile','batch_id','batch_size','batch_inference_time_s','batch_throughput_qps','latency_scope']
    resource_fields += [f for f in extras if f not in resource_fields]
    pred_fields += [f for f in ('profile',) if f not in pred_fields]
    for pred in predictions:
        for key in ('prediction','prediction_label','is_valid','is_correct','error'):pred[key]=''
        pred.update(run_id=args.run_id,status='pending',profile=PROFILE)
    for aggregate in accuracy:
        for key in ('total','correct','incorrect','valid','invalid','missing','accuracy'):aggregate[key]=''
        aggregate.update(run_id=args.run_id,status='pending',notes='Quick low-token CPU profile; generation not completed yet')
    rows=[dict(run_id=args.run_id,profile=PROFILE,configuration=c,question_id=s['question_id'],
               video_id=s['video_id'],category=s['category'],status='pending')
          for c in ('A','B','C_prime') for s in samples]
    videos={s['question_id']:s['video_path'] for s in samples}
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True,use_fast=False)
    processor.tokenizer.padding_side='left'
    cache=Path('outputs')/args.run_id
    cache.mkdir(parents=True)
    source=json.loads(Path('configs/qwen2_5_vl_7b_processor/source.json').read_text())
    metadata=dict(run_id=args.run_id,profile=PROFILE,model_source=source,device='cpu',threads=args.threads,
                  torch=torch.__version__,transformers=transformers.__version__,bitsandbytes=bnb.__version__,
                  max_new_tokens=1,do_sample=False,use_cache=False,batch_size=4,
                  input_policy='A/B: 56x56; C_prime: 140x112; aspect-preserving BICUBIC contain, centered black letterbox; all 12 original midpoint timestamps retained; crops before resize',
                  prompt_policy='Same question/options; compact per-timestamp labels and F/TL/TR/BL/BR legend',
                  latency_scope='Whole batch model.generate, simultaneous request completion latency; repeated per member, do not sum; no divided serial latency',
                  ram_scope='Process RSS sampled every 25 ms; input preparation before model load; generation includes resident model and batch inputs',
                  repeats_preprocessing=1,repeats_inference=1,warmup='none',status='preprocessing',
                  started_at_utc=datetime.now(timezone.utc).isoformat())
    metadata['cpu_model']=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unavailable')
    metadata['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (Path(__file__),Path('src/inference/run_cpu.py'),Path('src/inference/cpu_quantization.py'),Path('src/preprocessing/core.py'),Path('src/evaluation/evaluate.py'))}
    metadata['samples_sha256']=hashlib.sha256(Path('experimental_result_sheets/pilot40_samples.csv').read_bytes()).hexdigest()
    metadata['questions_sha256']=hashlib.sha256(Path('data/tempcompass/subsets/pilot40_v1/questions.jsonl').read_bytes()).hexdigest()
    metadata['weights_validation_sha256']=hashlib.sha256((args.root/'resource_measurements/model_weights_validation.json').read_bytes()).hexdigest()
    meta_path=args.log_dir/'metadata.json'
    meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    write_csv(args.root/'pilot40_predictions.csv',pred_fields,predictions)
    write_csv(args.root/'pilot40_accuracy.csv',acc_fields,accuracy)
    with (args.log_dir/'input_measurements.jsonl').open('w') as log:
        for index,row in enumerate(rows):
            features,prompt,measured=prepare(row,questions[row['question_id']],videos[row['question_id']],processor)
            torch.save(features,cache/f'{index:03d}.pt')
            (args.log_dir/f'prompt_{index:03d}.txt').write_text(prompt)
            log.write(json.dumps(dict(question_id=row['question_id'],configuration=row['configuration'],**measured))+'\n');log.flush()
            row.update({k:v for k,v in measured.items() if k in resource_fields})
            row.update(status='partial',preprocessing_trials=1,preprocessing_scope='A_decode_png' if row['configuration']!='B' else 'B_decode_png_crops',
                       notes='Quick low-token CPU input measured once; letterbox/processor/prompt in processor_time_s; source PNG bytes reported; model generation pending')
            if row['configuration']=='C_prime':row.update(token_match_relative_error=0,token_match_pass='true')
            write_csv(args.root/'pilot40_resource_usage.csv',resource_fields,rows)
            print(f'Prepared {index+1}/120 {row["configuration"]}: {row["visual_tokens"]} visual, {row["input_tokens"]} full input tokens',flush=True)
            del features
    # C' matching is checked using the two actual processor outputs, not sizes.
    for row in rows:
        if row['configuration']=='C_prime':
            b=next(r for r in rows if r['configuration']=='B' and r['question_id']==row['question_id'])
            if abs(row['visual_tokens']-b['visual_tokens'])/b['visual_tokens']>0.05:raise ValueError('Actual C_prime/B mismatch')
    metadata['status']='loading_model';meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    print('Loading official NF4 7B model for quick profile',flush=True)
    start=time.perf_counter()
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,local_files_only=True,
         quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float32),
         device_map={'':'cpu'},torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa').eval()
    quantized=[m for m in model.modules() if isinstance(m,bnb.nn.Linear4bit)]
    observed=dict(quant_types=sorted({m.weight.quant_state.quant_type for m in quantized}),
                  double_quant_states=sorted({m.weight.quant_state.nested for m in quantized}),
                  compute_dtypes=sorted({str(m.compute_dtype) for m in quantized}),
                  nonquantized_dtypes=sorted({str(p.dtype) for p in model.parameters() if not isinstance(p,bnb.nn.Params4bit)}))
    if observed['quant_types']!=['nf4'] or observed['double_quant_states']!=[True] or any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('Loaded precision/device mismatch')
    precision='NF4 double quant; nonquantized='+','.join(observed['nonquantized_dtypes'])+'; compute='+','.join(observed['compute_dtypes'])
    metadata.update(model_load_time_s=time.perf_counter()-start,observed_quantization=observed,precision=precision,status='running')
    meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    pred_by_key={(p['configuration'],p['question_id']):p for p in predictions}
    with (args.log_dir/'batches.jsonl').open('w') as log:
        for start_index in range(0,len(rows),4):
            members=rows[start_index:start_index+4]
            features=[torch.load(cache/f'{i:03d}.pt',weights_only=True) for i in range(start_index,start_index+len(members))]
            padded=processor.tokenizer.pad([dict(input_ids=f['input_ids'][0].tolist(),attention_mask=f['attention_mask'][0].tolist()) for f in features],padding=True,return_tensors='pt')
            batch=dict(padded,pixel_values=torch.cat([f['pixel_values'] for f in features]),image_grid_thw=torch.cat([f['image_grid_thw'] for f in features]))
            batch_id=f'{start_index//4:03d}'
            print(f'Generating batch {batch_id}: {members[0]["configuration"]}, {len(members)} questions',flush=True)
            with torch.inference_mode(),RSSSampler() as memory:
                started=time.perf_counter()
                output=model.generate(**batch,max_new_tokens=1,do_sample=False,use_cache=False)
                elapsed=time.perf_counter()-started
            records=[]
            for offset,row in enumerate(members):
                ids=output[offset,batch['input_ids'].shape[1]:].tolist()
                prediction=processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                q=questions[row['question_id']]
                score=evaluate_prediction(prediction,q['answer'],q['choices'])
                row.update(inference_run_id=args.run_id,inference_device='cpu',inference_threads=args.threads,inference_trials=1,
                           inference_time_s=elapsed,batch_inference_time_s=elapsed,batch_size=len(members),batch_id=batch_id,
                           batch_throughput_qps=len(members)/elapsed,inference_peak_cpu_rss_mib=memory.peak/2**20,
                           precision=precision,model_revision=source['revision'],output_tokens=len(ids),status='completed',
                           latency_scope='simultaneous_batch_completion',notes='Quick CPU profile. Shared batch completion latency/RSS repeated per member; do not sum as serial cost. One unconstrained greedy output token; GPU VRAM not applicable.')
                pred_by_key[(row['configuration'],row['question_id'])].update(prediction=prediction,prediction_label=score['prediction_label'] or '',is_valid=str(score['is_valid']).lower(),is_correct=str(score['is_correct']).lower(),error=score['error'] or '',status='completed')
                records.append(dict(question_id=row['question_id'],configuration=row['configuration'],generated_token_ids=ids,prediction=prediction,score=score))
            log.write(json.dumps(dict(batch_id=batch_id,batch_size=len(members),elapsed_s=elapsed,peak_cpu_rss_mib=memory.peak/2**20,records=records))+'\n');log.flush()
            write_csv(args.root/'pilot40_resource_usage.csv',resource_fields,rows)
            write_csv(args.root/'pilot40_predictions.csv',pred_fields,predictions)
            for a in accuracy:
                selected=[p for p in predictions if p['configuration']==a['configuration'] and (a['category']=='Overall' or p['category']==a['category'])]
                if all(p['status']=='completed' for p in selected):
                    correct=sum(p['is_correct']=='true' for p in selected);valid=sum(p['is_valid']=='true' for p in selected)
                    a.update(total=len(selected),correct=correct,incorrect=len(selected)-correct,valid=valid,invalid=len(selected)-valid,missing=0,accuracy=correct/len(selected),status='completed',notes='Quick CPU low-token profile, one-token greedy; all reference questions included, invalid answers wrong')
            write_csv(args.root/'pilot40_accuracy.csv',acc_fields,accuracy)
            print(f'Saved batch {batch_id}: {elapsed:.3f}s, completed {start_index+len(members)}/120',flush=True)
            del batch,output,features,padded
    metadata.update(status='finished',completed_questions=len(rows),finished_at_utc=datetime.now(timezone.utc).isoformat())
    meta_path.write_text(json.dumps(metadata,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('models/qwen2_5_vl_7b'))
    parser.add_argument('--root',type=Path,default=Path('experimental_result_sheets'))
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--run-id',default='',help=argparse.SUPPRESS)
    parser.add_argument('--log-dir',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:return worker(args)
    import psutil
    args.run_id=datetime.now(timezone.utc).strftime('cpu_quick_%Y%m%dT%H%M%S%fZ')
    args.log_dir=args.root/'resource_measurements'/args.run_id
    args.log_dir.mkdir(parents=True)
    for path in (Path(__file__),Path('src/inference/run_cpu.py'),Path('src/inference/cpu_quantization.py'),Path('src/preprocessing/core.py'),Path('src/evaluation/evaluate.py')):shutil.copy2(path,args.log_dir/path.name)
    command=[sys.executable,'-u','-m','src.inference.run_quick_cpu',*sys.argv[1:],'--worker','--run-id',args.run_id,'--log-dir',str(args.log_dir)]
    with (args.log_dir/'console.log').open('w') as console:
        process=subprocess.Popen(command,stdout=console,stderr=subprocess.STDOUT)
        report=0
        while process.poll() is None:
            available=psutil.virtual_memory().available
            try:rss=psutil.Process(process.pid).memory_info().rss
            except psutil.NoSuchProcess:break
            if available<1024*2**20:
                (args.log_dir/'memory_guard.json').write_text(json.dumps(dict(available_bytes=available,worker_rss_bytes=rss,reason='available RAM below 1024 MiB')))
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill()
                break
            if time.monotonic()>=report:
                print(f'Quick CPU worker running: RSS={rss/2**20:.1f} MiB; available={available/2**20:.1f} MiB; log={args.log_dir}',flush=True)
                report=time.monotonic()+30
            time.sleep(0.25)
        code=process.wait()
    print(f'Quick CPU worker exited {code}; log={args.log_dir}',flush=True)
    if code:
        path=args.log_dir/'metadata.json'
        meta=json.loads(path.read_text()) if path.exists() else dict(run_id=args.run_id)
        meta.update(status='stopped_by_memory_guard' if (args.log_dir/'memory_guard.json').exists() else 'failed',worker_exit_code=code)
        path.write_text(json.dumps(meta,indent=2)+'\n')
        raise SystemExit(1)


if __name__=='__main__':main()
