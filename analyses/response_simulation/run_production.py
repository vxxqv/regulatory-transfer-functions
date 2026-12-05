"""Run the fixed 40-repetition extension and resume completed datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow
import scipy
import sklearn
import yaml
from threadpoolctl import threadpool_limits

from analyses.response_simulation.run_simulation import CONFIG, OUT, ROOT, generate, metrics
from src.models.response_scoring import crossfit

EXTENSION = ROOT / 'analyses/response_simulation/production_extension.json'
CHECKPOINTS = ROOT / 'work/response_simulation_checkpoints'
THREAD_LIMIT = None


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def specifications():
    extension = json.loads(EXTENSION.read_text())
    for filename, expected in extension['source_sha256_lf'].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f'Source checksum mismatch: {filename}')
    if digest(OUT / 'production_freeze.json') != extension['pilot_lock_sha256']:
        raise ValueError('Pilot record checksum mismatch')
    cfg = yaml.safe_load(CONFIG.read_text())
    s = cfg['simulation']
    jobs = []
    for rep in range(extension['replicates']):
        for i, family in enumerate(s['families']):
            for j, severity in enumerate(s['severities']):
                jobs.append((rep, family, severity, s['production_seed'] + rep * 100 + i * 2 + j))
    if len(jobs) != extension['datasets'] or len({j[3] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate seeds or inconsistent production denominator')
    return cfg, jobs


@contextmanager
def production_lock(path):
    with path.open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def one_thread():
    global THREAD_LIMIT
    THREAD_LIMIT = threadpool_limits(limits=1)


def validate_rows(df, job, methods, lock_hash):
    rep, family, severity, seed = job
    matched = (df.replicate.eq(rep) & df.family.eq(family) & df.severity.eq(severity)
               & df.seed.eq(seed) & df.extension_sha256.eq(lock_hash))
    if (len(df) != len(methods) or set(df.method) != set(methods)
            or not matched.all() or not df.status.isin(['complete', 'failed']).all()):
        raise ValueError(f'Invalid or stale checkpoint for seed {seed}')


def write_atomic(frame, path):
    temporary = path.with_name(path.name + f'.{os.getpid()}.partial')
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def run_dataset(job, cfg, lock_hash, checkpoint_folder):
    rep, family, severity, seed = job
    counts = cfg['simulation']
    start = time.perf_counter()
    diagnostics = {}
    try:
        frame, diagnostics = generate(family, severity, seed, counts['targets'], counts['gene_count'])
        scores, _ = crossfit(frame, folds=cfg['simulation_folds'], seed=cfg['seed'])
        records = metrics(frame, scores)
        status, error = 'complete', ''
    except Exception as exc:
        records = [{'method': m} for m in cfg['methods']]
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
    elapsed = time.perf_counter() - start
    memory = psutil.Process().memory_info()
    for row in records:
        row.update(replicate=rep, family=family, severity=severity, seed=seed,
                   dataset_seconds=elapsed, status=status, error=error, **diagnostics,
                   extension_sha256=lock_hash, worker_rss_after_bytes=memory.rss)
    result = pd.DataFrame(records)
    validate_rows(result, job, cfg['methods'], lock_hash)
    write_atomic(result, checkpoint_folder / f'{seed}.parquet')
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 6))
    args = parser.parse_args()
    for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[key] = '1'
    cfg, jobs = specifications()
    lock_hash = digest(EXTENSION)
    checkpoints = CHECKPOINTS / lock_hash
    checkpoints.mkdir(parents=True, exist_ok=True)
    with production_lock(checkpoints / 'run.lock'):
        run(cfg, jobs, args.workers, lock_hash, checkpoints)


def run(cfg, jobs, workers, lock_hash, checkpoints):
    methods = cfg['methods']
    output = OUT / 'all_simulation_results.parquet'
    completed = OUT / 'completion.json'
    if completed.exists():
        meta = json.loads(completed.read_text())
        if meta['extension_sha256'] != lock_hash or hashlib.sha256(output.read_bytes()).hexdigest() != meta['results_sha256']:
            raise RuntimeError('Published results do not match their completion record')
        print('Verified completed benchmark. No models refitted.', flush=True)
        return

    todo = []
    for job in jobs:
        file = checkpoints / f'{job[3]}.parquet'
        if file.exists():
            validate_rows(pd.read_parquet(file), job, methods, lock_hash)
        else:
            todo.append(job)
    print(f'{len(jobs)} fixed datasets, {len(todo)} pending, {workers} single-thread workers', flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=one_thread) as pool:
        tasks = [pool.submit(run_dataset, job, cfg, lock_hash, checkpoints) for job in todo]
        for n, future in enumerate(as_completed(tasks), 1):
            future.result()
            if n % 48 == 0 or n == len(todo):
                print(f'{len(jobs)-len(todo)+n}/{len(jobs)} datasets saved', flush=True)
    all_rows = []
    for job in jobs:
        df = pd.read_parquet(checkpoints / f'{job[3]}.parquet')
        validate_rows(df, job, methods, lock_hash)
        all_rows.append(df)
    data = pd.concat(all_rows, ignore_index=True)
    data = data.sort_values(['replicate', 'seed', 'method'], ignore_index=True)
    write_atomic(data, output)
    first = data.drop_duplicates('seed')
    receipt = {
        'extension_sha256': lock_hash,
        'runner_sha256': digest(Path(__file__)),
        'results_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'datasets': len(first), 'rows': len(data), 'workers_in_final_session': workers,
        'single_thread_per_worker': True, 'datasets_run_in_final_session': len(todo),
        'elapsed_final_session_seconds': time.perf_counter() - start,
        'dataset_seconds_sum': first.dataset_seconds.sum(), 'dataset_seconds_median': first.dataset_seconds.median(),
        'maximum_post_dataset_worker_rss_bytes': int(first.worker_rss_after_bytes.max()),
        'failed_datasets': int(first.status.ne('complete').sum()),
        'failed_method_rows': int(data.status.ne('complete').sum()),
        'versions': {m.__name__: m.__version__ for m in [np, pd, pyarrow, scipy, sklearn]},
        'python': platform.python_version()
    }
    partial = completed.with_suffix('.json.partial')
    partial.write_text(json.dumps(receipt, indent=2) + '\n')
    partial.replace(completed)
    print(f'Wrote {len(data)} method rows', flush=True)


if __name__ == '__main__':
    main()
