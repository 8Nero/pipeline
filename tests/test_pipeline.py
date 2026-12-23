"""Runs the pipeline on a small fake session. Needs no GPU: Kilosort is replaced by tests/stand_in.

    uv run --with pytest pytest
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from fake_session import write_session
from pipeline import run_script
from pipeline.operations import join
from pipeline.utils import load_config

HERE = Path(__file__).parent
os.environ['PYTHONPATH'] = os.pathsep.join([str(HERE / 'stand_in'), str(HERE.parent)])     # for the sort process


@pytest.fixture(scope='session')
def sessions(tmp_path_factory):
    """Two recordings of ProbeA, ProbeB and the ADC."""
    folder = tmp_path_factory.mktemp('raw')
    for i in range(2):
        write_session(folder / f'recording_{i}', seed=i)
    return [str(folder / 'recording_0'), str(folder / 'recording_1')]


@pytest.fixture(scope='session')
def full(tmp_path_factory, sessions):
    """The folder of one complete run."""
    folder = tmp_path_factory.mktemp('full')
    assert pipe(write_config(folder, sessions)) == 0
    return folder


def write_config(folder, sessions, **changes):
    config = {
        'run_name': 'Test', 'session_paths': sessions, 'target_fs': 1250.0, 'copy_mode': 'newer',
        'local_output': str(folder / 'local'), 'remote_output': str(folder / 'remote'),
        'verbose': False, 'overwrite': False, 'per_shank': False,
        'job_kwargs': {'n_jobs': 1, 'chunk_duration': '2s', 'progress_bar': False},
    }
    folder.mkdir(exist_ok=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump({**config, **changes}, allow_unicode=True), encoding='utf-8')
    return folder / 'config.yaml'


def pipe(config, *options):
    """The command `pipe config.yaml --options`. Returns its exit code."""
    sys.argv = ['pipe', str(config), *options]
    try:
        run_script.main()
    except SystemExit as stop:
        return stop.code
    return 0


def results(folder):
    """Every result below the folder with its content."""
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob('*') if p.suffix in ('.npy', '.dat', '.raw', '.png')}


def test_spikes_get_the_right_adc_time(full):
    """ProbeA starts 40 ms before the ADC, in both recordings. So its spikes are 40 ms off in the first and 80 ms in the second.
    In between, from the last pulse at 7.5 s to the next one at 8.5 s, the shift is only interpolated."""
    probe = full / 'local' / 'test' / 'ProbeA'
    spikes = np.load(probe / 'kilosort' / 'spike_times.npy') / 30000
    shift = np.load(probe / 'adc_spike_times.npy') - spikes
    assert np.allclose(shift[spikes < 7.5], -0.04, atol=1e-4)
    assert np.allclose(shift[spikes > 8.6], -0.08, atol=1e-4)


def test_everything_is_copied(full):
    there = results(full / 'remote' / 'test')
    assert there == results(full / 'local' / 'test')
    assert {'ProbeB/eeg.dat', 'ProbeB/sync_drift.png', 'ProbeB/adc_spike_times.npy', 'OneBox-ADC/periods_samples.npy'} <= set(there)
    assert len(list((full / 'remote' / 'test' / 'logs').glob('*.log'))) == 3


def test_two_workstations_give_the_same_as_one(full, sessions, tmp_path):
    """One does ProbeA and the ADC in one go, the other does ProbeB step by step. Both copy to the same server."""
    server = str(tmp_path / 'server')
    one = write_config(tmp_path / 'one', sessions, remote_output=server)
    two = write_config(tmp_path / 'two', sessions, remote_output=server)
    assert pipe(one, '--probes', 'ProbeA', 'ADC') == 0
    for step in ('sync', 'join', 'sort', 'align', 'copy'):
        assert pipe(two, '--only', step, '--probes', 'ProbeB') == 0
    assert results(tmp_path / 'server') == results(full / 'remote')
    assert {p.name for p in (tmp_path / 'two' / 'local' / 'test').iterdir()} == {'ProbeB', 'logs'}


def test_a_failed_sort_stops_only_its_probe(sessions, tmp_path, monkeypatch):
    config, local, remote = write_config(tmp_path, sessions), tmp_path / 'local' / 'test', tmp_path / 'remote' / 'test'
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(config) == 1
    assert (remote / 'ProbeB' / 'adc_spike_times.npy').exists()
    assert not (remote / 'ProbeA').exists()

    # The next run does only what is missing
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    sorted_at = (local / 'ProbeB' / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns
    assert pipe(config) == 0
    assert (remote / 'ProbeA' / 'adc_spike_times.npy').exists()
    assert (local / 'ProbeB' / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns == sorted_at


def test_a_loose_sync_cable_does_not_stop_the_sort(sessions, tmp_path, capfd):
    write_session(tmp_path / 'loose', silent=['ProbeA'])
    config, probe = write_config(tmp_path, [sessions[0], str(tmp_path / 'loose')]), tmp_path / 'local' / 'test' / 'ProbeA'
    assert pipe(config, '--probes', 'ProbeA') == 1
    assert 'No sync pulses from ProbeA in recording 1' in capfd.readouterr().err
    assert (probe / 'kilosort' / 'spike_times.npy').exists()
    assert not (probe / 'adc_spike_times.npy').exists()


def test_each_shank_is_a_sort_of_its_own(sessions, tmp_path, monkeypatch):
    config, probe = write_config(tmp_path, sessions, per_shank=True), tmp_path / 'local' / 'test' / 'ProbeA'
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'shank_0')
    assert pipe(config, '--probes', 'ProbeA') == 1
    in_phy = probe / 'kilosort' / 'shank_1' / 'spike_clusters.npy'
    np.save(in_phy, np.full(500, 7))

    # The next run sorts only the other shank, and leaves the work done in phy alone
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    assert pipe(config, '--probes', 'ProbeA') == 0
    assert np.all(np.load(in_phy) == 7)
    assert {p.name for p in probe.glob('adc_spike_times*')} == {'adc_spike_times_0.npy', 'adc_spike_times_1.npy'}


def test_a_broken_off_join_starts_again(full, sessions, tmp_path):
    config, probe = write_config(tmp_path, sessions), tmp_path / 'local' / 'test' / 'ProbeA'
    (probe / 'concat').mkdir(parents=True)
    (probe / 'concat' / 'traces_cached_seg0.raw').write_bytes(bytes(1000))
    (probe / 'eeg.part').write_bytes(bytes(1000))
    assert pipe(config, '--only', 'sort', '--probes', 'ProbeA') == 1
    assert pipe(config, '--only', 'join', '--probes', 'ProbeA') == 0
    whole = results(full / 'local' / 'test' / 'ProbeA')
    assert all(whole[name] == content for name, content in results(probe).items())
    assert not (probe / 'eeg.part').exists()


def test_joining_again_in_the_same_process(full, sessions, tmp_path):
    """On Windows this fails as long as the first joined file is still open."""
    config = load_config(write_config(tmp_path, sessions, overwrite=True))
    for _ in range(2):
        join('ProbeA', config)
    assert results(tmp_path / 'local' / 'test' / 'ProbeA' / 'concat') == results(full / 'local' / 'test' / 'ProbeA' / 'concat')


def test_a_probe_was_added_later(tmp_path, capfd):
    """ProbeA is only in the second session. ProbeB has another stream ID there, but must still get its own data."""
    write_session(tmp_path / 'one', probes=['ProbeB'])
    write_session(tmp_path / 'two', probes=['ProbeA', 'ProbeB'])
    config = write_config(tmp_path, [str(tmp_path / 'one'), str(tmp_path / 'two')])
    assert pipe(config) == 1

    recorded = [np.fromfile(next((tmp_path / session).rglob('continuous/OneBox-100.ProbeB/continuous.dat')), 'int16')
                for session in ('one', 'two')]
    joined = np.fromfile(tmp_path / 'local' / 'test' / 'ProbeB' / 'concat' / 'traces_cached_seg0.raw', 'int16')
    assert np.array_equal(joined, np.concatenate(recorded))
    assert (tmp_path / 'remote' / 'test' / 'ProbeB' / 'adc_spike_times.npy').exists()

    assert (tmp_path / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'spike_times.npy').exists()
    assert not (tmp_path / 'local' / 'test' / 'ProbeA' / 'adc_spike_times.npy').exists()
    assert 'ProbeA has 1 recordings, ADC has 2. Use only sessions that have both' in capfd.readouterr().err


def test_joined_recordings_can_stay_here(full, sessions, tmp_path):
    config = write_config(tmp_path, sessions, local_output=str(full / 'local'), copy_joined=False)
    assert pipe(config, '--only', 'copy') == 0
    copied = tmp_path / 'remote' / 'test'
    assert (copied / 'ProbeA' / 'adc_spike_times.npy').exists()
    assert not (copied / 'ProbeA' / 'concat').exists()
    assert (copied / 'OneBox-ADC' / 'concat' / 'traces_cached_seg0.raw').exists()


def test_a_question_does_not_hold_up_a_sort(sessions, tmp_path, monkeypatch):
    """copy_mode prompt waits for an answer, so all the copying comes last."""
    steps = []
    monkeypatch.setattr(run_script, 'run', lambda jobs, config: steps.extend(step for step, name in jobs))
    pipe(write_config(tmp_path, sessions, copy_mode='prompt'))
    assert steps[-3:] == ['copy'] * 3 and 'copy' not in steps[:-3]


def test_one_answer_counts_for_the_whole_run(sessions, tmp_path, monkeypatch):
    """copy_mode prompt: after "all" it does not ask again for the next probe."""
    questions = []
    monkeypatch.setattr('builtins.input', lambda question: questions.append(question) or 'all')
    for place in ('local', 'remote'):
        for name in ('OneBox-ADC', 'ProbeA', 'ProbeB', 'notes'):
            (tmp_path / place / 'test' / name).mkdir(parents=True)
            (tmp_path / place / 'test' / name / 'sync_map.npy').write_text(place)
    assert pipe(write_config(tmp_path, sessions, copy_mode='prompt'), '--only', 'copy') == 0
    assert len(questions) == 1 and 'OneBox-ADC' in questions[0]
    assert {file.read_text() for file in (tmp_path / 'remote').rglob('*.npy')} == {'local'}


def test_reading_the_config_creates_nothing(sessions, tmp_path):
    config = load_config(write_config(tmp_path, sessions, local_output=str(tmp_path / 'Müller'), run_name=' Mouse 1 '))
    assert config['local_output'] == tmp_path.resolve() / 'Müller' / 'mouse_1'
    assert [p.name for p in tmp_path.iterdir()] == ['config.yaml']


def test_a_wrong_command_says_what_is_wrong(sessions, tmp_path, capsys):
    config = write_config(tmp_path, sessions, remote_output=None)
    assert pipe(config, '--probes', 'ProbeX') == 2
    assert 'no ProbeX in these sessions, only ADC, ProbeA, ProbeB' in capsys.readouterr().err
    assert pipe(config, '--only', 'sort', '--probes', 'ADC') == 2
    assert pipe(config, '--only', 'copy') == 1
    assert 'The config has no remote_output' in capsys.readouterr().err
