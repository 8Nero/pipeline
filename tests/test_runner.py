"""The waiting line, `runner`, and jobs that are done side by side."""
import json
import os
import random
import shutil
import signal
import sys
import threading
import time

import pytest

from conftest import pipe, results, write_config
from pipeline import run_script, runner
from pipeline.run_script import LANES, carry_out, choose, plan, run
from pipeline.status import state, timestamp
from pipeline.utils import STEPS, load_config


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test has a waiting line of its own, and leaves nothing running."""
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path))
    yield
    for waiting in reversed(runner.line()):
        if waiting['state'] in ('waiting', 'running'):
            runner.stop(waiting['number'])


def command(*options):
    """The command `runner …`. Returns its exit code, or what went wrong."""
    sys.argv = ['runner', *map(str, options)]
    try:
        runner.main()
    except SystemExit as stop:
        return stop.code
    return 0


def wait_until(condition, seconds=600):
    """Looks again and again. Only the first in the line may be running."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        runs = {each['number']: each for each in runner.line()}
        assert 'running' not in [each['state'] for each in runs.values() if each['state'] in ('waiting', 'running')][1:]
        if condition(runs):
            return runs
        time.sleep(0.1)
    pytest.fail(f'waited for {seconds} s:\n{runner.table()}')


def over(runs):
    return not any(each['state'] in ('waiting', 'running') for each in runs.values())


def test_what_a_run_has_replaced_is_not_replaced_again(tmp_path, sessions, monkeypatch):
    """The first shank is sorted and the second one fails. Going on does only the second, and your work in phy stays."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'shank_1')
    config = write_config(tmp_path / 'one', sessions[:1], per_shank=True, overwrite=True)
    number = runner.add(str(config), only=['join', 'sort'], probes=['ProbeA'])
    wait_until(over)
    mine = tmp_path / 'one' / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'shank_0' / 'cluster_group.tsv'
    mine.write_text(mine.read_text() + '99\tgood\n')
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    number = runner.start(number)
    assert wait_until(over)[number]['state'] == 'done'
    assert '99\tgood' in mine.read_text() and (mine.parents[1] / 'shank_1' / 'params.py').exists()


def test_a_new_sort_is_copied_although_the_old_one_was_copied_meanwhile(finished, sessions):
    """The run was broken off before its sort. Then someone has worked in phy and copied that, and now the run goes on."""
    file, since = write_config(finished, sessions), timestamp()
    old = finished / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'cluster_group.tsv'
    old.write_text(old.read_text() + '99\tgood\n')
    assert pipe(file, '--only', 'align', 'copy') == 0
    config = load_config(file) | {'overwrite': [['sort', 'ProbeA']], 'since': since}
    assert carry_out(choose(config, probes=['ProbeA']), config) == {}
    assert [state(step, 'ProbeA', config)[0] for step in STEPS] == ['done'] * 5
    there = finished / 'remote' / 'test' / 'ProbeA'
    assert '99' not in (there / 'kilosort' / 'cluster_group.tsv').read_text()
    assert ['99' in file.read_text() for file in there.glob('old_sorts/*/kilosort/cluster_group.tsv')] == [True]


def test_what_may_be_replaced_when_a_run_goes_on(tmp_path, monkeypatch):
    """The page has just looked and says so anew. In the terminal, it is what the run was allowed before."""
    monkeypatch.setattr(runner, 'file', lambda number, kind: tmp_path / f'{number}.{kind}')
    began = []
    monkeypatch.setattr(runner, 'launch', lambda text, run: began.append(run['again']) or 2)
    for again in (None, []):
        (tmp_path / '1.yaml').write_text('')
        (tmp_path / '1.json').write_text(json.dumps({'state': 'stopped', 'again': [['sort', 'ProbeB']], 'output': [str(tmp_path)]}))
        runner.start(1, again)
    assert began == [[['sort', 'ProbeB']], []]


def test_a_server_that_does_not_answer_cannot_block_a_stop(tmp_path, monkeypatch):
    seen, answer = [], threading.Event()
    monkeypatch.setattr(runner, 'jobs_now', lambda run, output: seen.append(output) or output == 'server' and answer.wait(60) or [])
    monkeypatch.setattr(runner, 'PATIENCE', .1)
    begun = time.monotonic()
    runner.mark_stopped({'output': ['here', 'server']})
    answer.set()
    assert seen == ['here', 'server'] and time.monotonic() - begun < 5


# ── Side by side ──────────────────────────────────────────────

NAMES = ['OneBox-ADC', 'ProbeA', 'ProbeB', 'ProbeC']


@pytest.fixture
def fake(monkeypatch):
    """Operations that only write down who they are. What `fake.does[step, name]` holds is called in this job."""
    class Fake:
        does, log, busy = {}, [], {lane: threading.Lock() for lane in LANES}

    def operation(step):
        def do(name, config):
            lane = next(lane for lane in LANES if step in lane)
            assert Fake.busy[lane].acquire(blocking=False), f'two of {lane} at the same time'
            try:
                Fake.log.append((step, name))
                Fake.does.get((step, name), lambda: None)()
                Fake.log.append(('end of ' + step, name))
            finally:
                Fake.busy[lane].release()
        return do

    for step in STEPS:
        monkeypatch.setattr(run_script.operations, step, operation(step))
    return Fake


def test_a_join_a_sort_and_a_copy_at_the_same_time(fake):
    """Each of the three waits for the others. One after the other, this would never end well."""
    meet = threading.Barrier(3, timeout=20)
    for job in ('join', 'ProbeC'), ('sort', 'ProbeB'), ('copy', 'ProbeA'):
        fake.does[job] = meet.wait
    assert run(plan(NAMES, list(STEPS)), {}, side_by_side=True) == {}


def test_side_by_side_does_the_same_as_one_after_the_other(fake):
    """Whatever fails, each job is done once, after everything that it needs, and the same is missing in the end."""
    def fail():
        raise dice.choice([ValueError, SystemExit])('broken')

    dice, jobs = random.Random(1), plan(NAMES, list(STEPS))
    for _ in range(100):
        fake.does = {job: fail for job in jobs if dice.random() < 0.15}
        done, missing = {}, {}
        for side_by_side in (False, True):
            fake.log.clear()
            missing[side_by_side] = {job: why.split()[-1] for job, why in run(jobs, {}, side_by_side).items()}
            done[side_by_side] = list(fake.log)
            for step, name in jobs:
                if (step, name) in fake.log:
                    before = fake.log[:fake.log.index((step, name))]
                    assert all(('end of ' + need, name) in before for need in STEPS[step] if (need, name) in jobs)
        assert missing[True] == missing[False]
        assert sorted(done[True]) == sorted(done[False]) and len(set(done[True])) == len(done[True])
        assert [job for job in done[False] if job in jobs] == [job for job in jobs if job in done[False]]


# ── The waiting line ──────────────────────────────────────────

def test_two_runs_one_after_the_other(full, sessions, tmp_path, monkeypatch, capsys):
    """They give the same as `pipe`. Once a run is in the line, its config file can be used for something else."""
    monkeypatch.setenv('PYTHONIOENCODING', 'cp1252')        # as on Windows, when the output goes to a file
    monkeypatch.setenv('KILOSORT_SAYS', 'Ж')
    for name in ('one', 'two'):
        config = write_config(tmp_path / name, sessions, local_output='local', remote_output='remote')
        monkeypatch.chdir(tmp_path / name)
        assert command('add', 'config.yaml') == 0
        config.write_text('changed')
    monkeypatch.chdir(tmp_path)
    assert '1  test  running' in capsys.readouterr().out
    assert [each['state'] for each in runner.line()] == ['running', 'waiting']

    assert {each['state'] for each in wait_until(over).values()} == {'done'}
    for name in ('one', 'two'):
        for place in ('local', 'remote'):
            assert results(tmp_path / name / place) == results(full / place)
    assert 'Ж' in runner.file(2, 'log').read_text(encoding='utf-8')

    # A sort starts while the next probe is still being joined, or the one before is still being copied
    log = next((tmp_path / 'one' / 'local' / 'test' / 'logs').glob('test_*.log')).read_text(encoding='utf-8')
    when = lambda step, probe, what: log.index(f'{step:<8} | {probe:<10} | {what}')
    assert (when('sort', 'ProbeA', 'Running') < when('join', 'ProbeB', 'Done')
            or when('sort', 'ProbeB', 'Running') < when('copy', 'ProbeA', 'Done'))

    assert command('show', 2) == 0
    assert 'ProbeB  done  done  done  done   done' in capsys.readouterr().out


def test_stop_and_start_again(full, sessions, tmp_path, monkeypatch):
    """Kilosort ends too. The status says so at once, the next run gets the computer, and later it goes on where it was."""
    monkeypatch.setenv('KILOSORT_TAKES', '60')
    probe, config = tmp_path / 'one' / 'local' / 'test' / 'ProbeA', write_config(tmp_path / 'one', sessions)
    kilosort = probe / 'kilosort' / 'at_work'
    assert command('add', config, '--probes', 'ProbeA') == 0
    assert command('add', write_config(tmp_path / 'two', sessions), '--only', 'sync') == 0
    assert command('add', write_config(tmp_path / 'three', sessions)) == 0
    assert 'ProbeA sort' in wait_until(lambda runs: kilosort.exists())[1]['why']

    assert command('stop', 1, 3) == 0
    last_sign = kilosort.stat().st_mtime_ns
    assert state('sort', 'ProbeA', load_config(config))[0] == 'stopped'
    assert [each['state'] for each in runner.line()][::2] == ['stopped', 'stopped']
    wait_until(lambda runs: runs[2]['state'] == 'done')
    assert kilosort.stat().st_mtime_ns == last_sign
    assert not (tmp_path / 'three' / 'local').exists()

    joined, before = probe / 'concat' / 'traces_cached_seg0.raw', results(full / 'local' / 'test' / 'ProbeA')
    joined_at = joined.stat().st_mtime_ns
    monkeypatch.delenv('KILOSORT_TAKES')
    assert command('start', 1) == 0
    assert wait_until(over)[4]['state'] == 'done'
    assert results(probe) == before and joined.stat().st_mtime_ns == joined_at


def test_after_a_power_cut(finished, sessions, tmp_path, monkeypatch, capsys):
    """The run that was going on is broken off, and so is the one that waited. `runner start` goes on with both.
    With overwrite, only what was not made again yet is made again."""
    monkeypatch.setenv('KILOSORT_TAKES', '3')
    first, second = finished / 'local' / 'test' / 'ProbeA', finished / 'local' / 'test' / 'ProbeB'
    command('add', write_config(finished, sessions, overwrite=True), '--only', 'join', 'sort')
    command('add', write_config(tmp_path / 'two', sessions), '--only', 'sync')
    for each in reversed(wait_until(lambda runs: 'ProbeB sort' in runs[1]['why']).values()):
        os.kill(each['pid'], signal.SIGTERM) if os.name == 'nt' else os.killpg(each['pid'], signal.SIGKILL)
    wait_until(over)
    assert [each['state'] for each in runner.line()] == ['broken off', 'broken off']
    before = (first / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns, (second / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns

    capsys.readouterr()
    assert command() == 0 and 'runner start' in capsys.readouterr().out
    assert command('start') == 0
    runs = wait_until(over)
    assert [(each['number'], each['state']) for each in runs.values()] == [(3, 'done'), (4, 'done')]
    after = (first / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns, (second / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns
    assert after[0] == before[0] and after[1] > before[1]
    assert 'Seems to be running' not in runner.file(3, 'log').read_text(encoding='utf-8', errors='replace')
    assert command('start') == 0
    assert [each['number'] for each in runner.line()] == [3, 4]     # nothing is broken off any more


def test_a_run_that_is_just_starting_is_not_broken_off():
    """Its program needs a second or two until it can say that it is there."""
    runner.file(1, 'json').parent.mkdir(parents=True)
    for since, state in (('2026-12-22 18:40:00+01:00', 'broken off'), (runner.timestamp(), 'waiting')):
        runner.write_record(runner.file(1, 'json'), {'name': 'a', 'state': 'waiting', 'since': since, 'output': ['a']})
        assert runner.line()[0]['state'] == state
    runner.remove(1)


def test_a_run_that_fails_says_why(sessions, tmp_path, monkeypatch, capsys):
    """And the next ones still get their turn. The recordings of the second one cannot be reached any more by then."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    monkeypatch.setenv('KILOSORT_TAKES', '2')
    command('add', write_config(tmp_path / 'one', sessions), '--only', 'join', 'sort', '--probes', 'ProbeA')
    command('add', write_config(tmp_path / 'two', sessions), '--only', 'sync')
    shutil.copy(write_config(tmp_path / 'gone', ['/not/here']), runner.file(2, 'yaml'))
    for probe in ('ProbeA', 'ProbeB', 'ADC'):
        command('add', write_config(tmp_path / 'three', sessions), '--only', 'sync', '--probes', probe)

    assert [each['state'] for each in wait_until(over).values()] == ['failed', 'failed', 'done', 'done', 'done']
    capsys.readouterr()
    assert command() == 0
    text = capsys.readouterr().out
    assert 'ProbeA sort: RuntimeError: Kilosort failed: ValueError: No spikes detected' in text
    assert 'FileNotFoundError: Sessions not found: - /not/here' in text


def test_what_cannot_work_is_not_put_in_the_line(finished, sessions, tmp_path, monkeypatch, capfd):
    config = finished / 'config.yaml'
    assert 'no ProbeX in these sessions' in command('add', config, '--probes', 'ProbeX')
    assert 'Nobody is there' in command('add', write_config(tmp_path / 'one', sessions, copy_mode='prompt'))
    assert 'Sessions not found' in command('add', write_config(tmp_path / 'one', ['/not/here']))
    assert 'does not fit the config' in command('add', write_config(finished, sessions[::-1]))
    assert 'not/here.yaml' in command('add', 'not/here.yaml')
    assert runner.line() == [] and not (tmp_path / 'one' / 'local').exists()

    # Twice the same: not while it is in the line, and later it takes the place of the first one
    write_config(finished, sessions)
    assert command('add', config, '--only', 'sync') == 0
    assert 'in the line already, it is number 1' in command('add', config, '--only', 'sync')
    assert command('add', config, '--only', 'align') == 0
    wait_until(over)
    assert command('add', config, '--only', 'sync') == 0
    assert [*wait_until(over)] == [2, 3]

    assert command('stop', 7) == 'There is no run 7'
    assert 'is not in the line' in command('stop', 3)
    with monkeypatch.context() as patch:        # from the end, or the next one would start for a moment
        stopped = []
        patch.setattr(runner, 'stop', stopped.append)
        assert command('stop', 2, 3) == 0 and stopped == [3, 2]
    capfd.readouterr()
    assert command() == 0
    assert '3  test (sync)   done' in capfd.readouterr().out


def test_a_run_that_does_not_start_leaves_nothing(finished, monkeypatch):
    run_folder = finished / 'folder'
    run_folder.mkdir()
    monkeypatch.chdir(run_folder)
    assert command('add', finished / 'config.yaml', '--only', 'sync') == 0
    wait_until(over)
    monkeypatch.chdir(finished)
    run_folder.rmdir()
    assert 'folder' in command('start', 1)
    monkeypatch.setattr(sys, 'executable', shutil.which('hostname'))        # not a Python at all
    assert 'The run did not start' in command('add', finished / 'config.yaml')
    assert [each['state'] for each in runner.line()] == ['done']
    assert {path.stem for path in runner.file(1, 'json').parent.iterdir()} == {'1', 'running'}


def test_an_empty_line(tmp_path, capsys):
    assert command() == 0
    assert 'runner add config.yaml' in capsys.readouterr().out
    assert [*tmp_path.iterdir()] == []

    # A power cut can leave an empty file
    runner.file(1, 'json').parent.mkdir(parents=True)
    runner.file(1, 'json').write_text('')
    assert command() == 0 and command('stop', 1) == 'There is no run 1'
