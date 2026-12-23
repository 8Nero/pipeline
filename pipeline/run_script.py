import argparse
import sys

import matplotlib
matplotlib.use('Agg')

from loguru import logger

from . import operations
from .probe import list_probes
from .status import check_sorts, table
from .utils import STEPS, check_gpu, copy_to_remote, has_step, load_config, probe_label, setup_logger, setup_pipeline


def plan(names: list[str], steps: list[str]) -> list[tuple[str, str]]:
    """The jobs of a run in their order: sync and join for all probes, then one probe after the other to the end."""
    jobs = [(step, name) for step in ('sync', 'join') for name in names]
    jobs += [(step, name) for name in names for step in ('sort', 'align', 'copy')]
    return [(step, name) for step, name in jobs if step in steps and has_step(name, step)]


def run(jobs: list[tuple[str, str]], config: dict) -> dict[tuple[str, str], str]:
    """Do one job after the other. A failed job stops only the jobs that need it. Returns what was not done, and why."""
    failed = {}
    for i, (step, name) in enumerate(jobs, 1):
        with logger.contextualize(stage=step, probe=probe_label(name)):
            logger.info(f"Job {i} of {len(jobs)}")
            missing = [need for need in STEPS[step] if (need, name) in failed]
            if missing:
                failed[step, name] = f"not started, because {missing[0]} failed"
                logger.warning(failed[step, name].capitalize())
                continue
            try:
                getattr(operations, step)(name, config)
            except Exception as exc:
                failed[step, name] = f"{type(exc).__name__}: {exc}"
                logger.error(failed[step, name])
                logger.opt(exception=True).debug("Details")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Automated spike sorting pipeline")
    parser.add_argument('config', nargs='?', type=str, default='config.yaml')
    parser.add_argument('--only', nargs='+', choices=STEPS, metavar='STEP',
                        help=f"run only these steps: {', '.join(STEPS)}")
    parser.add_argument('--probes', nargs='+', metavar='NAME',
                        help="run only these probes, for example: ProbeA ADC")
    parser.add_argument('--status', action='store_true', help="only show how far every probe is")
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    if args.status:
        setup_logger(debug=args.debug)
        sys.stdout.reconfigure(errors='backslashreplace')       # Windows cannot write every character into a file
        print(table(load_config(args.config)))
        return

    config = setup_pipeline(args.config, debug=args.debug)
    steps = args.only or [step for step in STEPS if step != 'copy' or config.get('remote_output') is not None]

    found = list_probes(config)
    labels = {probe_label(name): name for name in found}
    unknown = [p for p in args.probes or [] if p not in labels and p not in found]
    if unknown:
        parser.error(f"no {', '.join(unknown)} in these sessions, only {', '.join(labels)}")
    names = [name for label, name in labels.items() if not args.probes or label in args.probes or name in args.probes]

    jobs = plan(names, steps)
    if not jobs:
        parser.error("nothing to do for these steps and probes")
    if config.get('copy_mode') == 'prompt':
        jobs.sort(key=lambda job: job[0] == 'copy')     # it waits for an answer, so nothing may come after it
    try:
        for step, name in jobs:
            check_sorts(step, name, config)     # better now than after hours of sorting another probe
    except ValueError as exc:
        logger.error(exc)
        sys.exit(1)
    if 'sort' in steps:
        check_gpu()

    failed = run(jobs, config)

    logger.info('=' * 80)
    if failed:
        logger.error(f"{len(failed)} of {len(jobs)} jobs not done")
        for (step, name), why in failed.items():
            logger.bind(stage=step, probe=probe_label(name)).error(why)
    else:
        logger.success("All jobs done")

    if 'copy' in steps and config.get('remote_output') is not None:
        # The logs, and whatever else lies next to the folders of the probes
        copy_to_remote(
            local_path=config['local_output'],
            remote_path=config['remote_output'],
            overwrite_mode=config['copy_mode'],
            skip=list_probes({**config, 'probe_filter': None}),
        )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
