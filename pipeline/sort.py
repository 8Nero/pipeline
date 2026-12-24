"""Kilosort wrapper.
    python -m pipeline.sort <probe_path> [options]
    sort <probe_path> [options]
"""
import argparse
import os
import re
import sys
from pathlib import Path


FAILED = 'Failed: '     # begins the last line of the log if something went wrong


def is_sorted(results_dir: Path) -> bool:
    """Whether a sort is complete. Kilosort writes params.py after all the other results."""
    return (results_dir / 'spike_times.npy').exists() and (results_dir / 'params.py').exists()


def kilosort_fs(results_dir: Path) -> float:
    """Sampling frequency of a sort, from the params.py that Kilosort writes for phy."""
    params = (results_dir / 'params.py').read_bytes()
    return float(re.search(rb'^sample_rate\s*=\s*(\S+)', params, re.MULTILINE)[1])

def sorted_samples(results_dir: Path) -> int | None:
    """Length of the recording that was sorted, from Kilosort's own log. Older versions do not write it down."""
    log_file = results_dir / 'kilosort4.log'
    found = re.search(rb'N samples: (\d+)', log_file.read_bytes()) if log_file.exists() else None
    return int(found[1]) if found else None


def main():
    parser = argparse.ArgumentParser(description="Kilosort spike sorting (subprocess-safe)")
    parser.add_argument('probe_path', type=str, help='Path to concatenated recording directory')
    parser.add_argument('--per-shank', action='store_true', help='Sort each shank independently')
    parser.add_argument('--verbose', action='store_true', help='Enable kilosort console output')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing results')
    parser.add_argument('--openblas-threads', type=int, default=None,
                        help='OPENBLAS/MKL thread count (default: None)')
    parser.add_argument('--log-file', type=str, default=None,
                        help='Write log output to file instead of stderr')
    args = parser.parse_args()

    # Set threading env vars BEFORE importing numpy/torch/kilosort
    if args.openblas_threads is not None:
        os.environ['OPENBLAS_NUM_THREADS'] = str(args.openblas_threads)
        os.environ['MKL_NUM_THREADS'] = str(args.openblas_threads)

    import matplotlib
    matplotlib.use('Agg')

    import numpy as np
    import spikeinterface as si
    from loguru import logger

    from .probe import probe_to_kilosort
    from .utils import log_rec

    # Logging setup
    logger.remove()
    fmt = (
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level:<8}</level> | "
        "<cyan>kilosort</cyan> | "
        "<level>{message}</level>"
    )
    sink = args.log_file if args.log_file else sys.stderr
    logger.add(sink, format=fmt, level="DEBUG", colorize=(args.log_file is None))

    try:
        from kilosort import run_kilosort
    except ImportError:
        logger.error("kilosort is not installed. Install with: uv sync")
        sys.exit(1)

    probe_path = Path(args.probe_path)
    results_dir = probe_path.parent / 'kilosort'

    rec = si.read_binary_folder(probe_path)
    logger.info(f"Loaded concatenated recording: {probe_path}")
    log_rec(rec)

    settings = {
        'n_chan_bin': rec.get_num_channels(),
        'fs': rec.get_sampling_frequency(),
    }
    ks_probe = probe_to_kilosort(rec.get_probe())
    filename = probe_path / 'traces_cached_seg0.raw'

    # None is the whole probe. A shank that fails does not stop the others
    shanks = [int(k) for k in np.unique(ks_probe['kcoords'])] if args.per_shank else [None]
    failed = []
    for shank in shanks:
        shank_dir = results_dir if shank is None else results_dir / f'shank_{shank}'
        if is_sorted(shank_dir) and not args.overwrite:
            logger.info(f"Results already exist, skipping: {shank_dir}")
            continue

        logger.info(f"Saving Kilosort results to: {shank_dir}")
        try:
            run_kilosort(
                settings=settings,
                probe=ks_probe,
                filename=filename,
                results_dir=results_dir,
                device='cuda',
                verbose_console=args.verbose,
                shank_idx=shank,
            )
        except Exception as exc:
            logger.exception(f"Sorting failed: {shank_dir}")
            why = f"{type(exc).__name__}: {str(exc).partition('\n')[0]}"
            failed.append(why if shank is None else f"shank {shank}, {why}")

    if failed:
        logger.error(FAILED + '; '.join(failed))
        sys.exit(1)
    logger.info("Sorting complete")


if __name__ == '__main__':
    main()
