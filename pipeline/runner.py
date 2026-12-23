"""A waiting line for runs. One run at a time has the computer, the others wait.

    runner add config.yaml      put a run in the line, with the same options as pipe
    runner                      show the line
    runner stop 3               stop a run, or take it out of the line
    runner start 3              start it again, it goes on where it was

Every run is a program of its own, without a window. It waits until the runs before it are over, and then does the same as
pipe, but with a join, a sort and a copy side by side. So it does not matter if you close the terminal or the remote desktop.

The line is a folder on this computer with four small files for each run:

    3.yaml      a copy of the config, so you can use the same file for the next session
    3.json      what to do, and how it stands
    3.lock      locked as long as the program of the run is there, so a crash or a power cut shows at once
    3.log       what the program printed
"""
import argparse
import os
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from threading import Thread

from loguru import logger

from .utils import (add_choice, check_sessions, columns, load_config, patiently, probe_label, read_record, setup_logger,
                    setup_pipeline, timestamp, write_record)

PATIENCE = 5        # seconds for a server to answer
WINDOWS = os.name == 'nt'
if WINDOWS:
    import ctypes
    import msvcrt
else:
    import fcntl


# ── The files ─────────────────────────────────────────────────

def file(run: int | str, kind: str) -> Path:
    """One of the files of a run. The computer is in the path, because some home folders are on a server."""
    return Path.home() / '.pipeline' / platform.node() / f'{run}.{kind}'

def numbers() -> list[int]:
    return sorted(int(path.stem) for path in file(0, 'json').parent.glob('*.json'))

def lock(path: Path):
    """The open file, locked until it is closed or this program ends. None if someone else has locked it."""
    locked = open(path, 'ab')
    try:
        if WINDOWS:
            msvcrt.locking(locked.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked
    except (BlockingIOError, PermissionError):
        locked.close()
        return None

def alive(number: int) -> bool:
    """Whether the program of a run is there."""
    for _ in range(3):      # someone else may be looking at the very same moment
        if locked := lock(file(number, 'lock')):
            locked.close()
            return False
        time.sleep(0.01)
    return True

def jobs_now(run: dict, output: str) -> list[Path]:
    """The status files of the jobs that a run is doing at the moment."""
    now = {'state': 'running', 'computer': platform.node(), 'pid': run.get('pid')}
    return [path for path in sorted(Path(output).glob('*/status/*.json')) if now.items() <= read_record(path).items()]

def mark_stopped(run: dict) -> None:
    """The program of a run is gone, so its jobs do not run any more. Without this, it would show only after a minute."""
    def mark(output: str) -> None:
        for path in jobs_now(run, output):
            write_record(path, read_record(path) | {'state': 'stopped'})

    here, *server = run['output']
    mark(here)
    for output in server:       # it can take minutes until Windows says that a server does not answer
        marking = Thread(target=mark, args=(output,), daemon=True)
        marking.start()
        marking.join(PATIENCE)


# ── The line ──────────────────────────────────────────────────

def line() -> list[dict]:
    """All runs by number: those that are over, the one that is running, and those that wait."""
    runs = []
    for number in reversed(numbers()):      # from the end, or two would seem to run when one follows the other just now
        there = alive(number)               # comes first, or a run that ends just now would look broken off
        run = {'number': number, 'why': '', **read_record(file(number, 'json'))}
        if 'state' not in run:      # a power cut can leave an empty file
            continue
        if run['state'] in ('waiting', 'running') and not there and not is_starting(run):
            run['state'] = 'broken off'
        elif run['state'] == 'running':
            run['why'] = ', '.join(f'{probe_label(path.parts[-3])} {path.stem.partition("_")[0]}'
                                   for path in jobs_now(run, run['output'][0]))
        runs.append(run)
    return runs[::-1]

def is_starting(run: dict) -> bool:
    """Whether the program of a run was started just now, and has not said yet that it is there."""
    return 'pid' not in run and datetime.now().astimezone() - datetime.fromisoformat(run['since']) < timedelta(minutes=1)

def add(config_path: str, only: list[str] | None = None, probes: list[str] | None = None, again: list | None = None) -> int:
    """Put a run at the end of the line. Stops if something cannot work, because later nobody is there to see it.
    again: jobs that make their results again, each as [step, probe]."""
    from .run_script import choose      # takes seconds to import, so it is not at the top

    config = with_again(load_config(config_path), again)
    check_sessions(config)
    jobs = choose(config, only, probes)
    if config.get('copy_mode') == 'prompt' and any(step == 'copy' for step, name in jobs):
        raise ValueError("Nobody is there to answer copy_mode: 'prompt'. Use 'newer', 'all' or 'skip-all'")

    text = Path(config_path).read_bytes()
    run = {'name': config['run_name'], 'only': only, 'probes': probes, 'again': again, 'folder': os.getcwd(),
           'output': [str(config[place]) for place in ('local_output', 'remote_output') if config.get(place) is not None]}
    same = [old for old in line() if run.items() <= old.items() and file(old['number'], 'yaml').read_bytes() == text]
    for old in same:
        if old['state'] in ('waiting', 'running'):
            raise ValueError(f"This run is in the line already, it is number {old['number']}")

    number = launch(text, {**run, 'added': timestamp()})
    for old in same:
        remove(old['number'])
    return number

def with_again(config: dict, again: list | None) -> dict:
    """The config of a run, with the jobs that it does again. The page always says which, and that counts more than the file."""
    return config if again is None else {**config, 'overwrite': again}

def start(number: int, again: list | None = None) -> int:
    """Put a run at the end of the line again. It goes on where it was. again: as in add(), if this run has no such list yet."""
    run = read_record(file(number, 'json'))
    run['again'] = again if run.get('again') is None else run['again']
    if alive(number):
        raise ValueError(f"Run {number} is in the line already")
    mark_stopped(run)
    again = launch(file(number, 'yaml').read_bytes(), {key: run[key] for key in run if key not in ('pid', 'why')})
    remove(number)
    return again

def stop(number: int) -> None:
    """End the program of a run and everything that it has started."""
    run = read_record(file(number, 'json'))
    if 'pid' not in run or not alive(number):
        raise ValueError(f"Run {number} is not in the line")
    try:
        if WINDOWS:
            os.kill(run['pid'], signal.SIGTERM)     # takes its children along, see settle_in()
        else:
            os.killpg(run['pid'], signal.SIGKILL)
    except OSError:
        pass        # it has ended just now
    for _ in range(100):
        if not alive(number):
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f"Run {number} does not end. Its process ID is {run['pid']}")

    run = read_record(file(number, 'json'))
    if run['state'] in ('waiting', 'running'):
        write_record(file(number, 'json'), run | {'state': 'stopped', 'since': timestamp()})
        mark_stopped(run)

def remove(number: int) -> None:
    for kind in ('json', 'yaml', 'lock', 'log'):
        patiently(lambda: file(number, kind).unlink(missing_ok=True))

def table() -> str:
    """The line as text. Of the runs that are over, only the last ten."""
    runs = line()
    over = [run for run in runs if run['state'] not in ('waiting', 'running')]
    rows = []
    for run in runs:
        if run not in over[:-10]:
            part = ' '.join((run['only'] or []) + (run['probes'] or []))
            rows.append([str(run['number']), run['name'] + (f' ({part})' if part else ''), run['state'], run['since'][:16],
                         ' '.join(run['why'].split())])
    text = columns(rows) or ["Nothing in the line. Put a run in it with: runner add config.yaml"]
    if any(run['state'] == 'broken off' for run in runs):
        text += ['', "Go on with what was broken off, for example by a power cut: runner start"]
    return '\n'.join(text)


# ── The program of a run ──────────────────────────────────────

def launch(config_text: bytes, run: dict) -> int:
    """Start the program of a run. It goes on when this one ends. Returns the number of the run."""
    file(0, 'json').parent.mkdir(parents=True, exist_ok=True)
    number = max(numbers(), default=0) + 1
    while True:
        try:
            with open(file(number, 'yaml'), 'xb') as copy:
                copy.write(config_text)
            break
        except FileExistsError:     # someone else took this number just now
            number += 1
    write_record(file(number, 'json'), run | {'state': 'waiting', 'since': timestamp()})

    apart = {'creationflags': subprocess.CREATE_NO_WINDOW} if WINDOWS else {'start_new_session': True}
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}       # Windows cannot write every character into a file
    try:
        os.stat(run['folder'])      # says which folder is missing, Popen does not on Windows
        with open(file(number, 'log'), 'wb') as log:
            program = subprocess.Popen([sys.executable, '-m', 'pipeline.runner', 'work', str(number)], cwd=run['folder'],
                                       env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **apart)
        while 'pid' not in read_record(file(number, 'json')):
            if program.poll() is not None:
                raise RuntimeError(f"The run did not start:\n{file(number, 'log').read_text(errors='replace')}")
            time.sleep(0.05)
    except (OSError, RuntimeError):
        remove(number)
        raise
    return number

def settle_in() -> None:
    """Windows: when this program ends, everything that it has started ends too. Until then, the computer does not go to sleep."""
    kernel = ctypes.WinDLL('kernel32')
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    limits = (ctypes.c_uint32 * 36)()       # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    limits[4] = 0x2000                      # LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel.SetInformationJobObject(job, 9, limits, ctypes.sizeof(limits))
    kernel.AssignProcessToJobObject(job, ctypes.c_void_p(kernel.GetCurrentProcess()))
    kernel.SetThreadExecutionState(ctypes.c_uint32(0x80000001))     # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

def work(number: int) -> None:
    """Wait until the runs before this one are over, and then do it."""
    while not (mine := lock(file(number, 'lock'))):     # someone may be looking whether it is locked
        time.sleep(0.01)
    if WINDOWS:
        settle_in()
    run = read_record(file(number, 'json')) | {'pid': os.getpid()}
    write_record(file(number, 'json'), run)

    before = [other for other in numbers() if other < number]
    while (before := [other for other in before if alive(other)]) or not (computer := lock(file('running', 'lock'))):
        time.sleep(1)
    run |= {'state': 'running', 'since': timestamp()}
    write_record(file(number, 'json'), run)

    try:
        from .run_script import carry_out, choose
        config = with_again(setup_pipeline(file(number, 'yaml')), run.get('again')) | {'since': run['added']}
        config['job_kwargs'] = {**config.get('job_kwargs', {}), 'progress_bar': True}      # the page reads the bars in the log
        failed = carry_out(choose(config, run['only'], run['probes']), config, side_by_side=True, since=run['added'])
        reasons = [f'{probe_label(name)} {step}: {why}' for (step, name), why in failed.items()]
    except Exception as exc:
        logger.exception("The run failed")
        reasons = [f'{type(exc).__name__}: {exc}']
    run |= {'state': 'failed', 'why': reasons[0]} if reasons else {'state': 'done'}
    write_record(file(number, 'json'), run | {'since': timestamp()})
    logger.remove()     # closes the log
    sys.stdout.flush()
    os._exit(0)         # at once: if something hangs here, the next run would wait for ever


def main():
    parser = argparse.ArgumentParser(prog='runner', description="A waiting line for runs. They go on without this window.")
    commands = parser.add_subparsers(dest='command', metavar='add, stop, start or show')
    command = commands.add_parser('add', help="put a run in the line")
    command.add_argument('config', nargs='?', default='config.yaml')
    add_choice(command)
    command = commands.add_parser('stop', help="stop runs, or take them out of the line")
    command.add_argument('numbers', nargs='+', type=int, metavar='NUMBER')
    command = commands.add_parser('start', help="start runs again. Without a number: all that were broken off")
    command.add_argument('numbers', nargs='*', type=int, metavar='NUMBER')
    command = commands.add_parser('show', help="show the line, or with a number how far this run is")
    command.add_argument('numbers', nargs='*', type=int, metavar='NUMBER')
    commands.add_parser('work').add_argument('number', type=int)        # what launch() starts
    args = parser.parse_args()
    if args.command == 'work':
        work(args.number)

    setup_logger(debug=False)
    sys.stdout.reconfigure(errors='backslashreplace')       # Windows cannot write every character into a file
    runs, chosen = {run['number']: run for run in line()}, getattr(args, 'numbers', [])
    if unknown := [str(number) for number in chosen if number not in runs]:
        sys.exit(f"There is no run {', '.join(unknown)}")
    try:
        if args.command == 'add':
            add(args.config, args.only, args.probes)
        elif args.command == 'stop':
            for number in sorted(chosen, reverse=True):     # the one that is running last, or the next one would start
                stop(number)
        elif args.command == 'start':
            for number in chosen or [number for number, run in runs.items() if run['state'] == 'broken off']:
                start(number)
        elif chosen:
            from .status import table as steps
            for number in chosen:
                os.chdir(runs[number]['folder'])
                print(steps(load_config(file(number, 'yaml'))))
            return
    except (argparse.ArgumentError, ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
    print(table())


if __name__ == '__main__':
    main()
