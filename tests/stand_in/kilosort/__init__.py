"""Stands in for Kilosort in the tests: a few made-up spikes, at once and without a GPU."""
import os
import time
from pathlib import Path

import numpy as np

__version__ = 'stand-in'


def run_kilosort(settings, probe, filename, results_dir, device, verbose_console, shank_idx=None):
    results_dir = Path(results_dir)
    if shank_idx is not None:
        results_dir = results_dir / f'shank_{shank_idx}'
    results_dir.mkdir(parents=True, exist_ok=True)

    print(os.environ.get('KILOSORT_SAYS', ''))
    end = time.time() + float(os.environ.get('KILOSORT_TAKES', 0))      # seconds
    while time.time() < end:
        (results_dir / 'at_work').touch()
        time.sleep(0.1)
    broken = os.environ.get('KILOSORT_FAILS_FOR')           # for example "ProbeB" or "shank_1"
    if broken and broken in results_dir.parts:
        raise ValueError('No spikes detected, cannot continue sorting.')

    samples = Path(filename).stat().st_size // 2 // settings['n_chan_bin']
    seed = [ord(c) for c in '/'.join(results_dir.parts[-3:])]
    np.save(results_dir / 'spike_times.npy', np.sort(np.random.default_rng(seed).integers(0, samples, 500)))
    np.save(results_dir / 'spike_clusters.npy', np.zeros(500, 'int32'))
    (results_dir / 'kilosort4.log').write_text(f"kilosort.run_kilosort INFO     N samples: {samples}\n")
    (results_dir / 'params.py').write_text(f"dat_path = r'{filename}'\nsample_rate = {settings['fs']}\n")
