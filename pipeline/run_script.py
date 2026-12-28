import argparse
import sys
import threading

import matplotlib
matplotlib.use('Agg')

from loguru import logger

from . import operations
from .probe import list_probes
from .status import OLD_SYNC, check_sorts, done_since, is_elsewhere, not_done_there, old_sync, table, where
from .utils import (STEPS, add_choice, check_gpu, copy_to_remote, has_step, load_config, probe_label, setup_logger,
                    setup_pipeline, unmounted)

# Side by side, there is at most one job of each kind: one that reads the recordings, one on the GPU, and one on the network
LANES = [('sync', 'join'), ('sort', 'align'), ('copy',)]        # align only takes seconds


def plan(names: list[str], steps: list[str]) -> list[tuple[str, str]]:
    """The jobs of a run in their order: sync and join for all probes, then one probe after the other to the end."""
    jobs = [(step, name) for step in ('sync', 'join') for name in names]
    jobs += [(step, name) for name in names for step in ('sort', 'align', 'copy')]
    return [(step, name) for step, name in jobs if step in steps and has_step(name, step)]


def choose(config: dict, only: list[str] | None = None, probes: list[str] | None = None) -> list[tuple[str, str]]:
    """The jobs for a config and the options --only and --probes. Stops now if something cannot work, not after hours."""
    steps = only or [step for step in STEPS if step != 'copy' or config.get('remote_output') is not None]

    found = list_probes(config)
    labels = {probe_label(name): name for name in found}
    unknown = [p for p in probes or [] if p not in labels and p not in found]
    if unknown:
        raise argparse.ArgumentError(None, f"no {', '.join(unknown)} in these sessions, only {', '.join(labels)}")
    names = [name for label, name in labels.items() if not probes or label in probes or name in probes]
    there = [name for name in names if is_elsewhere(name, config)] if not probes and config['overwrite'] is not True else []
    if there:
        logger.info(f"On the server already, so not done here: {', '.join(map(probe_label, there))}. "
                    "To do it again here, use --probes and overwrite: True")
    old = [name for name in there if old_sync(name, where(name, config))]
    for name in there:
        if missing := [step for step in not_done_there(name, config) if step in steps and not (name in old and step in ('sync', 'align'))]:
            logger.warning(f"But {' and '.join(missing)} of {probe_label(name)} is not done there")
    if old:
        logger.warning(f"The sync of {', '.join(map(probe_label, old))} there was {OLD_SYNC}. To repair it without a new sort, set "
                       f"local_output to {config['remote_output'].parent} for one run, with --only sync align")

    jobs = plan([name for name in names if name not in there], steps)
    if not jobs and not there:
        raise argparse.ArgumentError(None, "nothing to do for these steps and probes")
    if config.get('copy_mode') == 'prompt':
        jobs.sort(key=lambda job: job[0] == 'copy')     # it waits for an answer, so nothing may come after it
    for step, name in jobs:
        check_sorts(step, name, config)
    return jobs


def run(jobs: list[tuple[str, str]], config: dict, side_by_side: bool = False) -> dict[tuple[str, str], str]:
    """Do the jobs, one after the other or side by side. A failed job stops only the jobs that need it.
    With `since` in the config, what was done after this time is left out. Returns what was not done, and why."""
    waiting, ended, failed, change = list(jobs), [], {}, threading.Condition()

    def next_job(steps):
        """The first job of these steps for which everything is there. Waits for it if necessary."""
        with change:
            while mine := [job for job in waiting if job[0] in steps]:
                for step, name in mine:
                    if all((need, name) in ended for need in STEPS[step] if (need, name) in jobs):
                        waiting.remove((step, name))
                        logger.bind(stage=step, probe=probe_label(name)).info(f"Job {len(jobs) - len(waiting)} of {len(jobs)}")
                        return step, name
                change.wait()

    def do(step, name):
        try:
            if config.get('since') and done_since(config['since'], step, name, config):     # not earlier: a new sort changes the rest
                logger.info("Already done")
                return
            missing = [need for need in STEPS[step] if (need, name) in failed]
            if missing:
                failed[step, name] = f"not started, because {missing[0]} failed"
                logger.warning(failed[step, name].capitalize())
                return
            getattr(operations, step)(name, config)
        except (Exception, SystemExit) as exc:      # the jobs side by side would wait for ever for one that just ends
            failed[step, name] = f"{type(exc).__name__}: {exc}"
            logger.error(failed[step, name])
            logger.opt(exception=True).debug("Details")

    def work(steps):
        while job := next_job(steps):
            with logger.contextualize(stage=job[0], probe=probe_label(job[1])):
                do(*job)
            with change:
                ended.append(job)
                change.notify_all()

    if side_by_side:
        lanes = [threading.Thread(target=work, args=(steps,)) for steps in LANES]
        for lane in lanes:
            lane.start()
        for lane in lanes:
            lane.join()
    else:
        work(STEPS)
    return failed


def carry_out(jobs: list[tuple[str, str]], config: dict, side_by_side: bool = False) -> dict[tuple[str, str], str]:
    """Do the jobs, say how it went, and copy the logs. Returns what was not done, and why."""
    if any(step == 'sort' for step, name in jobs):
        check_gpu()

    failed = run(jobs, config, side_by_side)

    logger.info('=' * 80)
    if failed:
        logger.error(f"{len(failed)} of {len(jobs)} jobs not done")
        for (step, name), why in failed.items():
            logger.bind(stage=step, probe=probe_label(name)).error(why)
    else:
        logger.success("All jobs done")

    if any(step == 'copy' for step, name in jobs) and config.get('remote_output') is not None:
        # The logs, and whatever else lies next to the folders of the probes
        try:
            if not unmounted(config['remote_output'].parent):       # the copy of each probe has said so already
                copy_to_remote(
                    local_path=config['local_output'],
                    remote_path=config['remote_output'],
                    overwrite_mode=config['copy_mode'],
                    skip=list_probes({**config, 'probe_filter': None}),
                )
        except OSError as exc:
            logger.error(f"The logs were not copied. {exc}")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Automated spike sorting pipeline")
    parser.add_argument('config', nargs='?', type=str, default='config.yaml')
    add_choice(parser)
    parser.add_argument('--status', action='store_true', help="only show how far every probe is")
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    if args.status:
        setup_logger(debug=args.debug)
        sys.stdout.reconfigure(errors='backslashreplace')       # Windows cannot write every character into a file
        print(table(load_config(args.config)))
        return

    config = setup_pipeline(args.config, debug=args.debug)
    try:
        jobs = choose(config, args.only, args.probes)
    except argparse.ArgumentError as exc:
        parser.error(str(exc))
    except ValueError as exc:
        logger.error(exc)
        logger.opt(exception=True).debug("Details")
        sys.exit(1)
    if carry_out(jobs, config):
        sys.exit(1)


if __name__ == "__main__":
    main()
