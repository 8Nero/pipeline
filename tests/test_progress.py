"""How far a running job is, its log, and when a run will be over."""
import itertools
import os
import random
import shutil
import time
from datetime import datetime, timedelta

import pytest

from conftest import pipe, write_config
from pipeline import run_script, runner
from pipeline.gui import progress
from pipeline.run_script import LANES, choose, plan, run
from pipeline.status import state
from pipeline.utils import STEPS, files_in, load_config, write_record

HEADINGS = [*progress.KILOSORT]


def forward(numbers):
    """Whether they never get smaller."""
    return all(a <= b for a, b in itertools.pairwise(numbers))


def bar(done, of, name=''):
    """As tqdm writes it into a file. The line only ends when the bar is full."""
    return f'\r{name}{100 * done // of:3}%|███▌      | {done}/{of} [00:04<00:11, 5.52s/it]' + '\n' * (done == of)


@pytest.fixture
def config(finished):
    return load_config(finished / 'config.yaml')


@pytest.fixture
def printed(tmp_path):
    return tmp_path / '1.log'


# ── Sort ──────────────────────────────────────────────────────

def kilosort4_log(config, name='ProbeA', shank=''):
    return config['local_output'] / name / 'kilosort' / shank / 'kilosort4.log'


def test_a_sort_only_goes_forward(config, printed):
    """The log is cut after every byte or line, as if someone looked at it at this very moment."""
    log = kilosort4_log(config)
    text = log.read_bytes()
    lines = text.splitlines(keepends=True)
    cuts = [b''.join(lines[:i]) for i in range(len(lines) + 1)] + [text[:i] for i in range(0, len(text), 97)]
    seen = {}
    for cut in sorted(cuts, key=len):
        log.write_bytes(cut)
        now = progress.progress('sort', 'ProbeA', config, printed)
        seen[now['at'], now['share']] = now['whole']
    assert forward(seen.values()) and seen[5, 1.] == 1
    assert {at for at, share in seen} == set(range(6))
    assert [share for at, share in seen if at == 1] == [None, 0, .75, .9975, 1]
    log.unlink()
    assert progress.progress('sort', 'ProbeA', config, printed)['whole'] == 0


def test_the_bars_of_kilosort_are_finer_than_its_log(config, printed):
    log, start = kilosort4_log(config), '2099-01-01 10:00:00,000 kilosort.run_kilosort INFO     '
    log.write_text(f'{start}Computing preprocessing variables.\n{start}N batches: 400\n')
    before = f'kilosort.run_kilosort: {HEADINGS[0]}\n{bar(400, 400)}'       # of the sort before this one
    printed.write_text(before, encoding='utf-8')
    share = lambda: progress.progress('sort', 'ProbeA', config, printed)['share']
    assert share() is None

    with open(log, 'a') as more:
        more.write(f'{start}{HEADINGS[0]}\n{start}Batch 300 of 399 (75.0%)\n')
    now = f'{before}kilosort.run_kilosort: {HEADINGS[0]}\n' + bar(0, 400)
    for text, expected in (now, .75), (now + bar(310, 400), .775), (now + bar(310, 400) + bar(9, 10, 'write_binary (workers: 4): '), .775), \
            (now + bar(310, 400) + '\x1b[32m10:00:01\x1b[0m | INFO     | join     | ProbeB   | Done\r\n', .775), (now + '\r 99%|', .75):
        printed.write_text(text, encoding='utf-8')
        assert share() == expected
    assert progress.progress('sort', 'ProbeA', config)['share'] == .75       # without this file


def test_every_shank_has_a_log_of_its_own(config, sessions, finished, printed):
    config = load_config(write_config(finished, sessions, per_shank=True))
    now = lambda: progress.progress('sort', 'ProbeA', config, printed)
    write_record(config['local_output'] / 'ProbeA' / 'status' / 'sort_per_shank.json', {'state': 'running', 'started': '2026-05-01 10:00:00+02:00'})
    for shank in 'shank_0', 'shank_1':
        kilosort4_log(config, shank=shank).parent.mkdir()
    assert now() == {'phases': progress.PHASES['sort'], 'at': 0, 'share': None, 'note': 'shank 1 of 2', 'whole': 0}

    kilosort4_log(config, shank='shank_0').write_text(f'2026-05-01 10:00:03,308 kilosort.run_kilosort INFO     {HEADINGS[5]}\n')
    old = f'2026-05-01 09:59:00,308 kilosort.run_kilosort INFO     {HEADINGS[5]}\n'
    kilosort4_log(config, shank='shank_1').write_text(old)
    assert (now()['at'], now()['note']) == (5, 'shank 1 of 2')
    kilosort4_log(config, shank='shank_1').write_text(old.replace('09:59', '10:04').replace(HEADINGS[5], HEADINGS[0]))
    assert (now()['at'], now()['note'], now()['whole']) == (0, 'shank 2 of 2', .5)


def test_other_versions_and_no_drift_correction():
    """Before 4.0.31, a batch did not say of how many. Before 4.0.13, there was no number of batches anywhere."""
    def phase(*messages):
        return progress.kilosort_phase('\n'.join(f'2025-01-01 10:00:00,000 kilosort.run_kilosort INFO     {text}' for text in messages))

    assert phase('N batches: 1200', HEADINGS[0], 'Batch 300') == (0, .25)
    assert phase(HEADINGS[0], 'Batch 300') == (0, None)
    assert phase('N batches: 1200', HEADINGS[0], 'nblocks = 0, skipping drift correction', 'drift computed in 0.00s; total 0.19s') == (0, 1)
    assert phase('N batches: 1200', HEADINGS[0], 'nblocks = 0, skipping drift correction', HEADINGS[1]) == (1, None)
    assert phase(HEADINGS[2], 'Cluster center: 10') == (2, None)
    assert phase('ops = {', HEADINGS[0] + ' or not') == phase('') == progress.kilosort_phase('') == (0, None)


# ── Join and copy ─────────────────────────────────────────────

@pytest.mark.parametrize('name', ['write_binary_recording (no parallelization): ', 'write_binary (workers: 4 processes spawn): '])
def test_a_join_only_goes_forward(config, printed, name):
    """A sort and a copy write into the same file, and the log of the join before is still in there."""
    say = lambda step, probe, text: f'\x1b[32m10:00:00\x1b[0m | \x1b[1mINFO    \x1b[0m | \x1b[36m{step:<8}\x1b[0m | \x1b[33m{probe:<8}\x1b[0m | {text}\r\n'
    text = say('join', 'ProbeB', 'Job 1 of 9') + ''.join(bar(i, 50, name) for i in range(51)) + say('join', 'ProbeB', 'Done in 3 s')
    start = len(text)
    text += say('join', 'ProbeA', 'Job 2 of 9') + 'write_binary_recording \r\nengine=process - n_jobs=4\r\n'
    for i in range(601):
        text += bar(i, 600, name) + (bar(i % 40, 40) + say('copy', 'ProbeB', f'[{i}/700] a.npy')) * (i % 7 == 0)
    text += say('eeg', 'ProbeA', '30 kHz → 1.25 kHz (factor=24)') + ''.join(bar(i, 100, name) for i in range(101)) + say('join', 'ProbeA', 'Done in 9 s')

    seen = {}
    for end in range(0, len(text), 53):
        printed.write_bytes(text[:end].encode())
        now = progress.progress('join', 'ProbeA', config, printed)
        if end < start:
            assert now['whole'] is None
        seen[now['whole']] = now['at'], now['share']
    del seen[None]
    assert forward(seen) and len(seen) > 400 and [*seen.values()][0] == (0, 0) and [*seen.values()][-1][0] == 1
    assert progress.progress('join', 'ProbeA', {**config, 'target_fs': None}, printed)['phases'] == ['Join']
    assert progress.progress('join', 'ProbeA', config)['whole'] is None


def test_the_log_of_a_run_can_be_long(config, printed):
    """Only the end is read, so it does not take long."""
    start = '10:00:00 | INFO     | join     | ProbeA   | Job 2 of 9\n'
    printed.write_text('x' * 2**25 + start + bar(1, 4, 'write_binary: '), encoding='utf-8')
    t0 = time.perf_counter()
    assert progress.progress('join', 'ProbeA', config, printed)['share'] == .25
    assert time.perf_counter() - t0 < .1
    printed.write_text(start + bar(1, 4, 'write_binary: ') + 'x' * 2**23, encoding='utf-8')      # the start is far away
    assert progress.progress('join', 'ProbeA', config, printed)['share'] == .25


def test_a_copy_only_goes_forward(config):
    """Files that are on the server already are passed over without a word."""
    local, remote = config['local_output'] / 'ProbeA', config['remote_output'] / 'ProbeA'
    big = local / 'concat' / 'traces_cached_seg0.raw'
    shutil.rmtree(remote)
    files = files_in(local, progress.left_out('ProbeA', config))
    total, seen = sum(file.stat().st_size for file in files), []
    log = config['local_output'] / 'logs' / 'test_20990101_000000.log'
    say = lambda text: f'2099-01-01 00:00:01 | DEBUG    | copy     | ProbeA     | {text}\n'
    log.write_text(say('Job 9 of 9') + say(f'Found {len(files)} files'), encoding='utf-8')

    def look():
        seen.append(progress.progress('copy', 'ProbeA', config)['share'])

    look()
    for i, file in enumerate(files, 1):
        there = remote / file.relative_to(local)
        there.parent.mkdir(parents=True, exist_ok=True)
        if file == big:
            for part in range(1, 5):
                (there.parent / (there.name + '.tmp')).write_bytes(b'x' * (file.stat().st_size * part // 5))
                look()
            (there.parent / (there.name + '.tmp')).unlink()
        shutil.copy2(file, there)
        look()
        if i % 3:       # the others were there already
            with open(log, 'a', encoding='utf-8') as more:
                more.write(say(f'[{i}/{len(files)}] {file.relative_to(local)} (1.00 KB) — 1.00 KB/1.00 KB'))
        look()
    assert forward(seen) and seen[0] == 0 and seen[-1] > .95 and len(set(seen)) > 6
    assert any(abs(share * total - big.stat().st_size / 2) < big.stat().st_size / 2 for share in seen)


# ── The log of one job ────────────────────────────────────────

def test_the_log_of_each_job(config, finished):
    texts = {(step, name): [text for _, text, _ in progress.job_log(step, name, config)]
             for step in STEPS for name in ('ProbeA', 'ProbeB', 'OneBox-ADC') if name != 'OneBox-ADC' or step in ('sync', 'join', 'copy')}
    for (step, name), lines in texts.items():
        assert lines[0].startswith('Job ') and lines[-1].startswith('Done in'), (step, name)
        assert not any('ProbeA' in line for line in lines if name == 'ProbeB')
    assert any('30 kHz → 1.25 kHz' in line for line in texts['join', 'ProbeA'])
    assert [line for line in texts['sort', 'ProbeA'] if line in HEADINGS] == HEADINGS
    assert 'Batch 300 of 399 (75.0%)' in texts['sort', 'ProbeA']
    assert not any('CPU' in line or '***' in line or '---' in line for line in texts['sort', 'ProbeA'])
    assert any(line.startswith('[1/') for line in texts['copy', 'ProbeA'])
    assert len(progress.job_log('sort', 'ProbeA', config, last=10)) == 10

    time.sleep(1.1)     # the name of a log has whole seconds
    assert pipe(finished / 'config.yaml') == 0
    assert len([*(config['local_output'] / 'logs').glob('test_*.log')]) == 2
    assert [text for _, text, _ in progress.job_log('sort', 'ProbeA', config)] == texts['sort', 'ProbeA']       # not "Already done"


def test_the_log_of_a_run(config, finished, sessions, monkeypatch):
    """All jobs in the order in which they ran, but only those of the latest run."""
    lines = progress.run_log(config, last=10000)
    assert [(probe, step) for _, probe, step, text, _ in lines if text.startswith('Job ')][:2] == [('ADC', 'sync'), ('ProbeA', 'sync')]
    assert lines[-1][3].startswith('Copied') and not any(wrong for *_, wrong in lines) and not any('---' in text or '===' in text for *_, text, _ in lines)
    assert progress.run_log(config, last=3) == lines[-3:]
    assert {probe for _, probe, *_ in lines} == {'', 'ADC', 'ProbeA', 'ProbeB'}      # and not the name of a recording

    time.sleep(1.1)
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(write_config(finished, sessions, overwrite=True), '--only', 'sort') == 1
    lines = progress.run_log(config)
    assert {step for _, _, step, *_ in lines} & {'sync', 'join'} == set()
    assert any(probe == 'ProbeA' and 'No spikes detected' in text for _, probe, _, text, wrong in lines if wrong)
    assert progress.run_log({**config, 'run_name': 'other'}) == []


def test_the_log_of_a_failed_sort(config, finished, sessions, monkeypatch):
    """Says once what went wrong, without the lines of code."""
    time.sleep(1.1)
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(write_config(finished, sessions, overwrite=True), '--only', 'sort', 'align') == 1
    lines = progress.job_log('sort', 'ProbeA', config)
    errors = [text for _, text, wrong in lines if wrong]
    assert errors[0] == 'Encountered error in `run_kilosort`:\nValueError: No spikes detected, cannot continue sorting.'
    assert errors[-1].startswith('RuntimeError: Kilosort failed: ValueError: No spikes detected') and len(errors) == 2
    assert 'First clustering' not in [text for _, text, _ in lines]
    assert [text for _, text, _ in progress.job_log('align', 'ProbeA', config)][-1] == 'Not started, because sort failed'
    assert progress.job_log('sort', 'ProbeC', config) == []


# ── When it will be done ──────────────────────────────────────

def test_the_rest_of_a_run_as_it_really_goes(monkeypatch):
    """Jobs that only wait, side by side in run_script.run."""
    dice, names, took, scale = random.Random(1), ['OneBox-ADC', 'ProbeA', 'ProbeB', 'ProbeC'], {}, .04

    def wait(seconds):
        """In many short sleeps, because a Mac can wake up late from a long one."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            time.sleep(.001)

    for step in STEPS:
        monkeypatch.setattr(run_script.operations, step, lambda name, config, step=step: wait(took[step, name] * scale))
    for _ in range(8):
        steps = [step for step in STEPS if dice.random() < .8] or ['copy']
        jobs = plan(names, steps)
        took.update({job: dice.choice([1, 2, 3, 5]) for job in jobs})
        for attempt in range(5):        # a busy computer takes longer
            t0 = time.perf_counter()
            assert run(jobs, {}, side_by_side=True) == {}
            if (time.perf_counter() - t0) / scale == pytest.approx(progress.run_left(jobs, took), abs=2):
                break
        else:
            pytest.fail(f'{progress.run_left(jobs, took)} was never right for {jobs}')


def test_the_rest_does_not_depend_on_when_one_looks(monkeypatch):
    """What is left at any moment of a run is the end minus this moment."""
    dice, jobs = random.Random(2), plan(['OneBox-ADC', 'ProbeA', 'ProbeB', 'ProbeC'], list(STEPS))
    for _ in range(50):
        took = {job: dice.randint(1, 20) for job in jobs}
        end, begun = progress.run_left(jobs, took), starts(jobs, took)
        assert max(begun[job] + took[job] for job in jobs) == end
        now = dice.uniform(0, end)
        left = {job: max(min(begun[job] + took[job] - now, took[job]), 0) for job in jobs}
        running = [job for job in jobs if begun[job] <= now < begun[job] + took[job]]
        assert progress.run_left(jobs, left, running) == pytest.approx(end - now)


def starts(jobs, took):
    """When each job starts, looking at every whole second."""
    begun, waiting, now = {}, list(jobs), 0
    over = lambda job: job in begun and begun[job] + took[job] <= now
    while waiting:
        for lane in LANES:
            if all(over(job) for job in begun if job[0] in lane):
                for step, name in [job for job in waiting if job[0] in lane]:
                    if all(over((need, name)) for need in STEPS[step] if (need, name) in jobs):
                        begun[step, name] = now
                        waiting.remove((step, name))
                        break
        now += 1
    return begun


def test_how_long_a_job_takes_goes_by_earlier_ones(config, sessions, tmp_path):
    before = progress.earlier([config['local_output'], config['remote_output']])
    assert len(before) == 13       # each job once, although the copy on the server has status files too
    samples = sum(length for _, length in progress.names_and_lengths('ProbeA', config))
    job = lambda seconds, times=1, **more: {'step': 'sort', 'adc': False, 'length': samples * times, 'seconds': seconds, 'started': '', **more}
    takes = lambda *jobs, **more: progress.takes('sort', 'ProbeA', {**config, **more}, [*jobs])
    assert takes() is takes(job(5, step='join')) is takes(job(5, adc=True)) is None
    assert takes(job(60, times=3)) == pytest.approx(20)
    assert takes(job(20), job(1), job(21), job(22), job(23), *[job(900, times=9)] * 5) == pytest.approx(22)      # 1: only did the rest
    whole, shanks = job(20, settings={'per_shank': False}), job(50, settings={'per_shank': True})
    assert (takes(whole, shanks), takes(whole, shanks, per_shank=True)) == (20, 50)
    assert takes(job(20), session_paths=['/not/here']) is None


def test_the_time_that_is_left(config, finished, sessions, printed):
    """A sort is running, everything before it is done, and the jobs of ProbeB are still to come."""
    config, now = load_config(write_config(finished, sessions)), datetime.now().astimezone()
    before = [{'step': step, 'adc': adc, 'length': 480000, 'seconds': seconds, 'started': ''} for adc in (True, False)
              for step, seconds in (('sync', 0), ('join', 10), ('sort', 100), ('align', 0), ('copy', 20))]
    samples = progress.earlier([config['local_output']])[0]['length']
    jobs, scale = choose(config), samples / 480000
    run_ = {'state': 'running', 'added': str(now), 'since': str(now)}
    words = {job: 'done' for job in jobs}

    def left(run_=run_, **changes):
        usual = {job: progress.takes(*job, config, before) for job in jobs}
        seen = {job: progress.progress(*job, config, printed) for job in jobs if words[job] == 'running'}
        return progress.time_left(jobs, words, {**config, **changes}, run_, usual, seen)

    assert left() < 1       # all done before this run, only sync and align are done again
    assert left(copy_mode='all') == pytest.approx(60 * scale, rel=.05)
    assert left(overwrite=[['sort', 'ProbeB']]) == pytest.approx(100 * scale, rel=.05)
    assert left(run_={}) == 0

    words |= {('sort', 'ProbeB'): '', ('align', 'ProbeB'): '', ('copy', 'ProbeB'): ''}
    assert left() == pytest.approx(120 * scale, rel=.05)
    write_record(config['local_output'] / 'ProbeB' / 'status' / 'sort.json', {'state': 'running', 'started': str(now - timedelta(seconds=50 * scale))})
    words['sort', 'ProbeB'] = 'running'
    kilosort4_log(config, 'ProbeB').unlink()
    assert left() == pytest.approx(70 * scale, rel=.05)        # there is no sign of it yet, but it has run for 50
    kilosort4_log(config, 'ProbeB').write_text(f'2099-01-01 10:00:00,000 kilosort.run_kilosort INFO     {HEADINGS[2]}\n')
    assert left() == pytest.approx((.45 * (50 + .45 * 100) + 20) * scale, rel=.05)

    write_record(config['local_output'] / 'ProbeB' / 'status' / 'sort.json', {'state': 'failed', 'started': str(now)})
    words['sort', 'ProbeB'] = 'failed'
    assert left() < 1       # nothing after it is started
    run_['since'] = str(now + timedelta(minutes=1))
    assert left() == pytest.approx(120 * scale, rel=.05)       # it failed in an earlier run, so it is done again
    before.clear()
    assert left() is None


# ── A real run in the background ──────────────────────────────

def test_a_run_while_it_goes_on(sessions, tmp_path, monkeypatch):
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv('KILOSORT_TAKES', '6')
    kwargs = {'n_jobs': 1, 'chunk_duration': '0.1s', 'progress_bar': True}
    file = write_config(tmp_path / 'one', sessions, job_kwargs=kwargs, per_shank=True)
    config, seen = load_config(file), {}
    jobs, number = choose(config), runner.add(file)
    end = time.monotonic() + 300
    while (now := runner.line()[0])['state'] in ('waiting', 'running') and time.monotonic() < end:
        for step, name in jobs:
            if state(step, name, config)[0] == 'running':
                seen.setdefault((step, name), []).append(progress.progress(step, name, config, runner.file(number, 'log')))
                progress.job_log(step, name, config)
        time.sleep(.02)
    assert now['state'] == 'done', runner.file(number, 'log').read_text(encoding='utf-8')
    for name in ('ProbeA', 'ProbeB'):
        sort, join = seen['sort', name], seen.get(('join', name), [])
        assert forward(each['whole'] for each in sort) and len({each['whole'] for each in sort}) > min(20, len(sort) / 4)
        phases = {(each['note'], each['at']) for each in sort}       # a slow computer does not see all of them
        assert {note for note, _ in phases} == {'shank 1 of 2', 'shank 2 of 2'} and len(phases) > 6
        assert forward(each['whole'] or 0 for each in join)       # it takes too short here to say more
    before = progress.earlier([config['local_output']])
    assert 5 < progress.takes('sort', 'ProbeA', config, before) < 60
