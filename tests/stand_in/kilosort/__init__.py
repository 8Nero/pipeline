"""Stands in for Kilosort in the tests: a few made-up spikes, without a GPU. It writes the same log as Kilosort 4.1.7 and
prints the same bars, as if there were 400 batches. All that takes KILOSORT_TAKES seconds, or no time."""
import logging
import os
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

__version__ = 'stand-in'
BATCHES = 400


def run_kilosort(settings, probe, filename, results_dir, device, verbose_console, shank_idx=None):
    results_dir = Path(results_dir)
    if shank_idx is not None:
        results_dir = results_dir / f'shank_{shank_idx}'
    results_dir.mkdir(parents=True, exist_ok=True)

    print(os.environ.get('KILOSORT_SAYS', ''))
    samples = Path(filename).stat().st_size // 2 // settings['n_chan_bin']
    log = logging.getLogger('kilosort')
    log.setLevel('DEBUG')
    handlers = {logging.FileHandler(results_dir / 'kilosort4.log', mode='w'): ('DEBUG', '%(asctime)s %(name)-12s %(levelname)-8s %(message)s'),
                logging.StreamHandler(): ('INFO', '%(name)-12s: %(message)s')}
    for handler, (level, form) in handlers.items():
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(form))
        log.addHandler(handler)
    try:
        go_through_the_phases(samples, results_dir)
    except ValueError:
        logging.getLogger('kilosort.run_kilosort').exception('Encountered error in `run_kilosort`:')
        raise
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()

    seed = [ord(c) for c in '/'.join(results_dir.parts[-3:])]
    x, y, shanks = (np.asarray(probe[key], 'float32') for key in ('xc', 'yc', 'kcoords'))
    clusters = np.arange(500) % 5       # five units, two of them good
    for name, values in {'spike_times': np.sort(np.random.default_rng(seed).integers(0, samples, 500)), 'spike_clusters': clusters.astype('int32'),
                         'spike_positions': np.column_stack([x, y])[clusters * len(x) // 5], 'channel_positions': np.column_stack([x, y]),
                         'channel_shanks': shanks}.items():
        np.save(results_dir / f'{name}.npy', values)
    np.save(results_dir / 'ops.npy', {'fs': settings['fs'], 'batch_size': 60000, 'dshift': np.sin(np.arange(BATCHES))[:, None]}, allow_pickle=True)
    for name in ('KSLabel', 'group'):
        (results_dir / f'cluster_{name}.tsv').write_text(f'cluster_id\t{name}\n0\tgood\n1\tmua\n2\tgood\n3\tmua\n4\tnoise\n')
    (results_dir / 'params.py').write_text(f"dat_path = r'{filename}'\nsample_rate = {settings['fs']}\n")


def go_through_the_phases(samples, results_dir):
    say, debug = logging.getLogger('kilosort.run_kilosort').info, logging.getLogger('kilosort.spikedetect').debug
    seconds, broken = float(os.environ.get('KILOSORT_TAKES', 0)), os.environ.get('KILOSORT_FAILS_FOR')      # "ProbeB" or "shank_1"

    def heading(*texts):
        for text in (' ', *texts, '-' * 40):
            say(text)

    def loop(steps, share, every, text):
        """A bar on the screen, and a line in the log for every so many steps and for the last."""
        for i in tqdm(range(steps)):
            if i % every == 0 or i == steps - 1:
                for line in (' ', text(i), '*' * 56, 'CPU usage:    12.30 %', '*' * 56):
                    debug(line)
            if seconds:
                (results_dir / 'at_work').touch()
                time.sleep(seconds * share / steps)

    def batch(i):
        return f'Batch {i} of {BATCHES - 1} ({100 * i / BATCHES:.1f}%)'

    heading('Computing preprocessing variables.')
    say(f'N samples: {samples}')
    say(f'N batches: {BATCHES}')
    heading('Computing drift correction.')
    loop(BATCHES, .3, 300, batch)
    say('drift computed in 1.00s; total 2.00s')
    heading('Extracting spikes using templates')
    loop(BATCHES, .3, 300, batch)
    if broken and broken in results_dir.parts:
        raise ValueError('No spikes detected, cannot continue sorting.')
    say('500 spikes extracted in 1.00s; total 3.00s')
    heading('First clustering')
    loop(40, .1, 10, lambda i: f'Cluster center: {i} ({i + 1}/40)')
    say('1 clusters found, in 1.00s; total 4.00s')
    heading('Extracting spikes using cluster waveforms')
    loop(BATCHES, .2, 100, lambda i: f'Batch {i}')
    say('500 spikes extracted in 1.00s; total 5.00s')
    heading('Final clustering')
    loop(40, .1, 10, lambda i: f'Cluster center: {i} ({i + 1}/40)')
    say('1 clusters found, in 1.00s; total 6.00s')
    heading('Merging clusters')
    heading('Saving to phy and computing refractory periods')
    say('Sorting finished.')
