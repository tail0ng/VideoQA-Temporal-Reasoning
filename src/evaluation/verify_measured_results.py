"""Audit actual quick-pilot CSVs against raw measurements and reference data.

Default requires the entire run to be finished. --allow-incomplete only audits
completed rows and explicitly reports complete=false. --verify-cache additionally
checks actual cached tensors/token IDs and decoded model output (CPU env needed).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from src.evaluation.evaluate import evaluate_prediction


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        assert reader.fieldnames and len(reader.fieldnames)==len(set(reader.fieldnames)),path
        rows=list(reader)
    assert all(None not in row and all(v is not None for v in row.values()) for row in rows),path
    return rows


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(root,verify_cache=False):
    resources=read_csv(root/'pilot40_resource_usage.csv')
    predictions=read_csv(root/'pilot40_predictions.csv')
    accuracy=read_csv(root/'pilot40_accuracy.csv')
    samples=read_csv(root/'pilot40_samples.csv')
    questions_path=Path('data/tempcompass/subsets/pilot40_v1/questions.jsonl')
    questions={q['question_id']:q for q in (json.loads(line) for line in questions_path.read_text().splitlines())}
    assert len(samples)==len(questions)==40
    assert {s['question_id'] for s in samples}==set(questions)
    for sample in samples:
        q=questions[sample['question_id']]
        assert sample['video_id']==q['video_id'] and sample['ground_truth']==q['answer']
    expected={(c,q) for c in ('A','B','C_prime') for q in questions}
    key=lambda r:(r['configuration'],r['question_id'])
    assert len(resources)==len(predictions)==120 and len(accuracy)==9
    assert {key(r) for r in resources}=={key(p) for p in predictions}==expected
    assert len({key(r) for r in resources})==len(resources)
    assert len({key(p) for p in predictions})==len(predictions)
    run_ids={r['run_id'] for r in resources}
    assert len(run_ids)==1
    run_id=next(iter(run_ids));log_dir=root/'resource_measurements'/run_id
    metadata=json.loads((log_dir/'metadata.json').read_text())
    assert metadata['profile']=='quick_cpu_letterbox4_v1'
    assert metadata['samples_sha256']==digest(root/'pilot40_samples.csv')
    assert metadata['questions_sha256']==digest(questions_path)
    assert metadata['weights_validation_sha256']==digest(root/'resource_measurements/model_weights_validation.json')
    for source,sha in metadata['source_sha256'].items():
        assert digest(Path(source))==digest(log_dir/Path(source).name)==sha,source
    inputs=[json.loads(line) for line in (log_dir/'input_measurements.jsonl').read_text().splitlines()]
    assert len(inputs)==120 and {key(r) for r in inputs}==expected
    input_by_key={key(r):r for r in inputs}
    input_index_by_key={key(r):index for index,r in enumerate(inputs)}
    batches_path=log_dir/'batches.jsonl'
    batches=[json.loads(line) for line in batches_path.read_text().splitlines()] if batches_path.exists() else []
    raw={}
    for batch in batches:
        assert batch['batch_size']==len(batch['records'])==4
        assert math.isfinite(batch['elapsed_s']) and batch['elapsed_s']>0
        assert math.isfinite(batch['peak_cpu_rss_mib']) and batch['peak_cpu_rss_mib']>0
        assert len({r['configuration'] for r in batch['records']})==1
        for record in batch['records']:
            assert key(record) not in raw
            raw[key(record)]=(batch,record)
    pred_by_key={key(p):p for p in predictions}
    for row in resources:
        index=input_index_by_key[key(row)]
        source=input_by_key[key(row)]
        assert row['profile']==metadata['profile']
        assert int(row['visual_tokens'])==source['visual_tokens']==(48 if row['configuration']=='A' else 240)
        assert int(row['input_images'])==len(source['image_grid_thw'])==(60 if row['configuration']=='B' else 12)
        assert sum(math.prod(g) for g in source['image_grid_thw'])//4==int(row['visual_tokens'])
        assert int(row['input_tokens'])==source['input_tokens']
        assert digest(log_dir/f'prompt_{index:03d}.txt')==source['prompt_sha256']
        for field in ('preprocessing_time_s','processor_time_s','preprocessing_cpu_time_s','peak_cpu_rss_mib','output_image_bytes','processor_tensor_bytes'):
            assert math.isclose(float(row[field]),source[field],rel_tol=1e-12,abs_tol=1e-9),(key(row),field)
            assert math.isfinite(float(row[field])) and float(row[field])>0
        assert row['preprocessing_trials']=='1'
        assert row['peak_vram_mib']==row['gpu_name']==''
        if row['configuration']=='C_prime':assert row['token_match_pass']=='true' and float(row['token_match_relative_error'])==0
        pred=pred_by_key[key(row)]
        assert pred['run_id']==run_id and pred['profile']==metadata['profile']
        if row['status']!='completed':
            assert key(row) not in raw and pred['status']=='pending'
            assert row['inference_time_s']=='' and pred['prediction']==''
            continue
        assert key(row) in raw and pred['status']=='completed'
        batch,record=raw[key(row)]
        assert row['batch_id']==batch['batch_id'] and row['batch_size']=='4'
        assert row['inference_device']=='cpu' and row['inference_run_id']==run_id
        assert row['latency_scope']=='simultaneous_batch_completion'
        for field in ('inference_time_s','batch_inference_time_s'):
            assert math.isclose(float(row[field]),batch['elapsed_s'],rel_tol=1e-12)
        assert math.isclose(float(row['inference_peak_cpu_rss_mib']),batch['peak_cpu_rss_mib'],rel_tol=1e-12)
        assert math.isclose(float(row['batch_throughput_qps']),4/batch['elapsed_s'],rel_tol=1e-12)
        assert row['precision']==metadata['precision']
        assert pred['prediction']==record['prediction']
        assert len(record['generated_token_ids'])==int(row['output_tokens'])==1
        q=questions[row['question_id']]
        score=evaluate_prediction(record['prediction'],q['answer'],q['choices'])
        assert score==record['score']
        for field in ('is_valid','is_correct'):assert pred[field]==str(score[field]).lower()
        assert pred['prediction_label']==(score['prediction_label'] or '')
        assert pred['error']==(score['error'] or '')
    assert len(raw)==sum(r['status']=='completed' for r in resources)
    aggregates={(a['configuration'],a['category']) for a in accuracy}
    assert aggregates=={(c,t) for c in ('A','B','C_prime') for t in ('Overall','Attribute Change','Event Order')}
    for aggregate in accuracy:
        selected=[p for p in predictions if p['configuration']==aggregate['configuration'] and (aggregate['category']=='Overall' or p['category']==aggregate['category'])]
        assert len(selected)==int(aggregate['reference_samples'])==(40 if aggregate['category']=='Overall' else 20)
        ready=all(p['status']=='completed' for p in selected)
        assert (aggregate['status']=='completed')==ready
        if not ready:
            assert all(aggregate[f]=='' for f in ('total','correct','incorrect','valid','invalid','missing','accuracy'))
            continue
        correct=sum(p['is_correct']=='true' for p in selected);valid=sum(p['is_valid']=='true' for p in selected)
        expected_counts=dict(total=len(selected),correct=correct,incorrect=len(selected)-correct,valid=valid,invalid=len(selected)-valid,missing=0)
        assert all(int(aggregate[f])==value for f,value in expected_counts.items())
        assert math.isclose(float(aggregate['accuracy']),correct/len(selected),rel_tol=1e-12,abs_tol=1e-12)
    if raw:
        assert metadata['observed_quantization']['quant_types']==['nf4']
        assert metadata['observed_quantization']['double_quant_states']==[True]
    if verify_cache:
        import torch
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained('models/qwen2_5_vl_7b',local_files_only=True)
        image_id=tokenizer.convert_tokens_to_ids('<|image_pad|>')
        for row in resources:
            index=input_index_by_key[key(row)]
            features=torch.load(Path('outputs')/run_id/f'{index:03d}.pt',weights_only=True)
            source=input_by_key[key(row)]
            assert features['image_grid_thw'].tolist()==source['image_grid_thw']
            assert int((features['input_ids']==image_id).sum())==source['visual_tokens']
            assert features['input_ids'].shape[1]==source['input_tokens']
            assert features['pixel_values'].shape[0]==sum(math.prod(g) for g in source['image_grid_thw'])
            if key(row) in raw:
                _,record=raw[key(row)]
                assert tokenizer.decode(record['generated_token_ids'],skip_special_tokens=True).strip()==record['prediction']
            del features
    complete=len(raw)==120 and all(a['status']=='completed' for a in accuracy) and metadata['status']=='finished'
    return dict(run_id=run_id,complete=complete,verified_inputs=120,verified_completed_questions=len(raw),
                verified_batches=len(batches),verified_accuracy_rows=sum(a['status']=='completed' for a in accuracy),
                cache_and_decoding_verified=verify_cache,unmeasured_questions=120-len(raw),
                batch_generation_total_s=sum(b['elapsed_s'] for b in batches),
                csv_sha256={name:digest(root/name) for name in ('pilot40_samples.csv','pilot40_predictions.csv','pilot40_accuracy.csv','pilot40_resource_usage.csv')},
                metadata_sha256=digest(log_dir/'metadata.json'),
                input_log_sha256=digest(log_dir/'input_measurements.jsonl'),
                batch_log_sha256=digest(batches_path) if batches_path.exists() else None,
                scope='Quick CPU profile; GPU VRAM not applicable; incomplete queries are not counted as measurements')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experimental_result_sheets'))
    parser.add_argument('--allow-incomplete',action='store_true')
    parser.add_argument('--verify-cache',action='store_true')
    args=parser.parse_args()
    report=audit(args.root,args.verify_cache)
    print(json.dumps(report,indent=2))
    if report['complete']:
        path=args.root/'resource_measurements'/report['run_id']/'validation.json'
        path.write_text(json.dumps(report,indent=2)+'\n')
    elif not args.allow_incomplete:
        raise SystemExit('Run is incomplete; do not mark the goal complete')


if __name__=='__main__':main()
