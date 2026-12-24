"""The status files, `pipe --status`, and what happens to results when the recordings or settings change."""
import gc
import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from conftest import pipe, results, write_config
from pipeline import operations, status
from pipeline.status import read, state
from pipeline.utils import STEPS, load_config


def states(config, name='ProbeA'):
    """How every step of a probe stands."""
    return {step: state(step, name, load_config(config))[0] for step in STEPS}


def why(config, step, name='ProbeA'):
    return state(step, name, load_config(config))[1]


ALL_DONE = dict.fromkeys(STEPS, 'done')


# ── The files ─────────────────────────────────────────────────

def test_an_old_sort_that_is_put_back(finished, sessions, monkeypatch):
    """It still knows which recordings it is from, so it cannot get the times of others."""
    config = write_config(finished, sessions[::-1], overwrite=True)
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 1
    probe = finished / 'local' / 'test' / 'ProbeA'
    (probe / 'kilosort' / 'params.old').rename(probe / 'kilosort' / 'params.py')
    os.replace(probe / 'status' / 'sort.old', probe / 'status' / 'sort.json')
    monkeypatch.delenv('KILOSORT_FAILS_FOR')

    config = write_config(finished, sessions[::-1])
    assert states(config)['sort'] == 'out of date' and why(config, 'sort') == 'made from recording_0, recording_1'
    config = write_config(finished, sessions)
    spikes = (probe / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns
    assert pipe(config) == 0
    assert states(config) == ALL_DONE and (probe / 'kilosort' / 'spike_times.npy').stat().st_mtime_ns == spikes


def test_a_damaged_result_is_made_again(finished, sessions):
    config, file = write_config(finished, sessions), finished / 'local' / 'test' / 'ProbeA' / 'adc_spike_times.npy'
    good = file.read_bytes()
    file.write_bytes(b'')
    assert states(config)['align'] == 'out of date'
    assert pipe(config) == 0 and file.read_bytes() == good


def test_every_job_leaves_a_status_file(full):
    for place in ('local', 'remote'):
        folder = full / place / 'test'
        assert {p.name for p in (folder / 'ProbeA' / 'status').iterdir()} == {f'{step}.json' for step in STEPS}
        assert {p.name for p in (folder / 'OneBox-ADC' / 'status').iterdir()} == {'sync.json', 'join.json', 'copy.json'}
        assert {read(file)['state'] for file in folder.glob('*/status/*.json')} == {'done'}

    record = read(full / 'remote' / 'test' / 'ProbeA' / 'status' / 'sort.json')
    assert record['recordings'] == [['recording_0', 240000], ['recording_1', 240000]]
    assert record['settings'] == {'per_shank': False}
    assert record['seconds'] > 0 and record['computer'] and 'spikeinterface' in record['versions']


def test_a_failed_sort_says_why(sessions, tmp_path, monkeypatch):
    config = write_config(tmp_path, sessions)
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(config, '--only', 'join', 'sort', '--probes', 'ProbeA') == 1
    assert states(config) == {'sync': '', 'join': 'done', 'sort': 'failed', 'align': '', 'copy': ''}
    assert 'ValueError: No spikes detected' in why(config, 'sort')

    # Kilosort does not even start: the reason from before must not be told again
    monkeypatch.setenv('PYTHONPATH', os.environ['PYTHONPATH'].split(os.pathsep)[1])
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    assert pipe(config, '--only', 'sort', '--probes', 'ProbeA') == 1
    assert 'exit code 1' in why(config, 'sort')


def test_a_running_job_gives_signs_of_life(sessions, tmp_path, monkeypatch):
    monkeypatch.setattr(status, 'BEAT', 0.05)
    config = load_config(write_config(tmp_path, sessions))
    file, seen = status.status_file('sync', 'ProbeA', config), []

    @status.operation
    def sync(name, config):
        for _ in range(2):
            time.sleep(0.3)
            seen.append((state('sync', name, config)[0], file.stat().st_mtime_ns))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sync('ProbeA', config)
    assert [word for word, _ in seen] == ['running', 'running'] and seen[0][1] < seen[1][1]
    assert state('sync', 'ProbeA', config)[0] == 'stopped'


def test_a_job_does_not_run_twice_at_the_same_time(finished, monkeypatch):
    monkeypatch.setattr(status, 'BEAT', 0.1)
    config, file = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA' / 'status' / 'sync.json'
    file.write_text(file.read_text().replace('"done"', '"running"'))
    ended = threading.Event()

    def beat():
        while not ended.wait(0.02):
            os.utime(file)

    other = threading.Thread(target=beat, daemon=True)
    other.start()
    assert states(config)['sync'] == 'running'
    assert pipe(config, '--only', 'sync', '--probes', 'ProbeA') == 1
    ended.set()
    other.join()

    # The other one was broken off, so there are no more signs of life
    assert pipe(config, '--only', 'sync', '--probes', 'ProbeA') == 0
    file.write_text(file.read_text().replace('"done"', '"running"'))
    os.utime(file, (time.time() - 100, time.time() - 100))
    assert states(config)['sync'] == 'stopped'


# ── Other recordings or settings ──────────────────────────────

def test_a_sort_of_other_recordings_is_protected(finished, sessions, capfd):
    """It can hold hours of work in phy. So nothing of it, and nothing it belongs to, is replaced without being asked."""
    before = results(finished)
    config = write_config(finished, sessions[::-1])
    assert states(config) == {**ALL_DONE, **dict.fromkeys(['sync', 'join', 'sort', 'align'], 'out of date')}
    assert why(config, 'sort') == 'made from recording_0, recording_1'
    for options in [], ['--only', 'align'], ['--only', 'join', '--probes', 'ADC']:
        assert pipe(config, *options) == 1
    assert 'The sort of ProbeA does not fit the config' in capfd.readouterr().err
    with pytest.raises(ValueError, match='To keep it, change run_name'):
        operations.join('OneBox-ADC', load_config(config))
    assert results(finished) == before

    # Only one probe is replaced. Then the run as a whole stops, but this probe can go on
    config = write_config(finished, sessions[::-1], overwrite=True)
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 0
    config = write_config(finished, sessions[::-1])
    assert states(config) == ALL_DONE and states(config, 'ProbeB')['sort'] == 'out of date'
    synced = read(finished / 'local' / 'test' / 'ProbeA' / 'status' / 'sync.json')
    assert pipe(config) == 1
    assert read(finished / 'local' / 'test' / 'ProbeA' / 'status' / 'sync.json') == synced       # it did not even start
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 0


def test_only_one_sort_is_made_again(finished, sessions, capfd):
    """overwrite can also be a list of jobs. All other results stay, and other recordings are not a reason to replace them."""
    files = {(probe, name): finished / 'local' / 'test' / probe / name for probe in ('ProbeA', 'ProbeB')
             for name in ('concat/traces_cached_seg0.raw', 'kilosort/spike_times.npy')}
    before = {key: file.stat().st_mtime_ns for key, file in files.items()}
    assert pipe(write_config(finished, sessions, overwrite=[['sort', 'ProbeB']]), '--only', 'join', 'sort') == 0
    assert [key for key, file in files.items() if file.stat().st_mtime_ns != before[key]] == [('ProbeB', 'kilosort/spike_times.npy')]

    changed = write_config(finished, sessions[:1], overwrite=[['sort', 'ProbeB']])
    assert pipe(changed) == 1 and 'The sort of ProbeA does not fit the config' in capfd.readouterr().err
    assert pipe(changed, '--probes', 'ProbeB') == 0
    assert states(changed, 'ProbeB') == ALL_DONE and states(changed, 'ProbeA')['sort'] == 'out of date'


def test_an_old_sort_does_not_pass_for_the_new_one(finished, sessions, monkeypatch):
    """The new sort does not even start. The old one is still there and could be used again, but does not count."""
    monkeypatch.setenv('PYTHONPATH', os.environ['PYTHONPATH'].split(os.pathsep)[1])       # without Kilosort
    config, sorted_dir = write_config(finished, sessions[::-1], overwrite=True), finished / 'local' / 'test' / 'ProbeA' / 'kilosort'
    before = {file.read_bytes() for file in sorted_dir.iterdir()}
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 1
    assert states(config)['sort'] == 'failed'
    assert {file.read_bytes() for file in sorted_dir.iterdir()} == before

    monkeypatch.undo()
    config = write_config(finished, sessions[::-1])
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 0
    assert states(config) == ALL_DONE
    assert not (sorted_dir / 'params.old').exists()


def test_a_sort_is_not_given_up_for_nothing(finished, sessions):
    """There is no joined recording, so there will be no new sort."""
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA' / 'concat')
    config = write_config(finished, sessions, overwrite=True)
    assert pipe(config, '--only', 'sort', '--probes', 'ProbeA') == 1
    assert states(config)['sort'] == 'done'


def test_without_a_sort_the_join_is_made_again(finished, sessions):
    for name in ('ProbeA', 'ProbeB'):
        shutil.rmtree(finished / 'local' / 'test' / name / 'kilosort')
    config = write_config(finished, sessions[:1])
    assert pipe(config, '--only', 'sync', 'join') == 0
    assert (finished / 'local' / 'test' / 'ProbeA' / 'concat' / 'traces_cached_seg0.raw').stat().st_size == 240000 * 8 * 2
    assert (finished / 'local' / 'test' / 'ProbeA' / 'eeg.dat').stat().st_size == 240000 // 24 * 8 * 2


def test_another_eeg_rate_makes_only_the_eeg_again(finished, sessions):
    probe, config = finished / 'local' / 'test' / 'ProbeA', write_config(finished, sessions, target_fs=1000.0)
    assert states(config) == {**ALL_DONE, 'join': 'out of date'}
    files = [probe / 'concat' / 'traces_cached_seg0.raw', probe / 'status' / 'sort.json']
    before = [file.stat().st_mtime_ns for file in files]
    assert pipe(config, '--probes', 'ProbeA') == 0
    assert (probe / 'eeg.dat').stat().st_size == 480000 // 30 * 8 * 2
    assert [file.stat().st_mtime_ns for file in files] == before
    assert states(config) == ALL_DONE


def test_the_other_kind_of_sort(finished, sessions):
    """Each shank was sorted, now the whole probe is wanted, with other recordings. The sort of each shank is protected too.
    Once it is out of date, it does not get in the way any more."""
    assert pipe(write_config(finished, sessions, per_shank=True), '--probes', 'ProbeA') == 0
    (finished / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'params.py').unlink()
    before = {file: file.read_bytes() for file in finished.glob('local/test/ProbeA/adc_spike_times_*.npy')}
    assert pipe(write_config(finished, sessions[::-1]), '--only', 'join', '--probes', 'ProbeA') == 1
    assert pipe(write_config(finished, sessions[::-1], overwrite=True), '--probes', 'ProbeA', 'ADC') == 0
    assert len(before) == 2 and all(file.read_bytes() == times for file, times in before.items())     # these are of the other recordings
    config = write_config(finished, sessions[::-1])
    assert states(config) == ALL_DONE
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 0
    config = write_config(finished, sessions[::-1], per_shank=True)
    assert states(config)['sort'] == 'out of date'
    assert pipe(config, '--probes', 'ProbeA') == 1


def test_a_renamed_session_is_no_other_recording(finished, sessions, tmp_path):
    renamed = shutil.copytree(sessions[0], tmp_path / 'mouse 1, day 1')
    assert states(write_config(finished, [str(renamed), sessions[1]])) == ALL_DONE


def test_runs_from_before_there_were_status_files(finished, sessions, capsys):
    for folder in finished.rglob('status'):
        shutil.rmtree(folder)
    config, probe = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA'
    pipe(config, '--status')
    assert capsys.readouterr().out.count('done*') == 13
    sorted_at = (probe / 'kilosort' / 'params.py').stat().st_mtime_ns
    assert pipe(config, '--probes', 'ProbeA') == 0
    assert (probe / 'kilosort' / 'params.py').stat().st_mtime_ns == sorted_at


def test_an_old_sort_without_its_joined_file(finished, sessions):
    """It is from before there were status files, and the big joined file was deleted. Only its length is still known."""
    probe = finished / 'local' / 'test' / 'ProbeA'
    shutil.rmtree(probe / 'status')
    shutil.rmtree(probe / 'concat')
    before = results(finished)
    config = write_config(finished, sessions[:1])
    assert why(config, 'sort') == 'made from other recordings'
    assert pipe(config, '--probes', 'ProbeA') == 1
    assert results(finished) == before
    assert pipe(write_config(finished, sessions), '--probes', 'ProbeA') == 0


@pytest.mark.parametrize('from_before', [True, False])
def test_the_joined_file_holds_another_probe(finished, from_before):
    """An old mistake of the pipeline. The data show it, whatever the status file says."""
    config, probe, joined = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA', 'concat/traces_cached_seg0.raw'
    shutil.copy(probe.parent / 'ProbeB' / joined, probe / joined)
    if from_before:
        shutil.rmtree(probe / 'status')
    assert why(config, 'join') == 'made from other recordings'
    assert pipe(config, '--only', 'join') == (1 if from_before else 0)


# ── The table ─────────────────────────────────────────────────

def test_the_table_changes_nothing(sessions, tmp_path, capsys):
    config = write_config(tmp_path, sessions)
    assert pipe(config, '--status') == 0
    assert 'ProbeB  -     -     -     -      -' in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ['config.yaml']


def test_the_table_on_another_computer(finished, sessions, tmp_path, capsys):
    """What is not there is looked up on the server. The sessions do not have to be reachable."""
    config = write_config(tmp_path / 'other', ['/not/here'], remote_output=str(finished / 'remote'))
    assert pipe(config, '--status') == 0
    text = capsys.readouterr().out
    assert 'ProbeA  done  done  done  done   done' in text and 'The sessions cannot be reached' in text

    # Here the joined recordings were not copied
    shutil.rmtree(finished / 'remote' / 'test' / 'ProbeA' / 'concat')
    assert pipe(config, '--status') == 0
    assert 'ProbeA  done  done  done  done   done' in capsys.readouterr().out


def test_work_in_phy_is_not_on_the_server_yet(finished):
    config, sorted_dir = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA' / 'kilosort'
    (sorted_dir / '.phy').mkdir()
    (sorted_dir / '.phy' / 'state.json').write_text('{}')
    (sorted_dir / 'phy.log').write_text('opened')
    assert states(config) == ALL_DONE       # only looked at it

    (sorted_dir / 'cluster_info.tsv').write_text('cluster_id\tgroup\n0\tgood\n')
    assert why(config, 'copy') == 'kilosort/cluster_info.tsv is not on the server'
    assert pipe(config, '--only', 'copy', '--probes', 'ProbeA') == 0
    assert states(config) == ALL_DONE

    later = time.time() + 10
    os.utime(sorted_dir / 'spike_clusters.npy', (later, later))
    assert why(config, 'copy') == 'kilosort/spike_clusters.npy was changed after the copy'


def test_copying_what_is_not_here_leaves_the_server_alone(finished):
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB')
    assert pipe(finished / 'config.yaml', '--only', 'copy') == 0
    assert pipe(finished / 'config.yaml', '--only', 'copy', '--probes', 'ProbeB') == 1
    assert read(finished / 'remote' / 'test' / 'ProbeB' / 'status' / 'copy.json')['state'] == 'done'
    assert not (finished / 'local' / 'test' / 'ProbeB').exists()


def test_a_sort_that_is_only_on_the_server_is_not_replaced(finished, sessions, capfd):
    """It is from another workstation, or it was deleted here after the copy. It can hold hours of work in phy."""
    config, there = finished / 'config.yaml', finished / 'remote' / 'test' / 'ProbeA'
    mine = there / 'kilosort' / 'cluster_group.tsv'
    mine.write_text(mine.read_text() + '99\tgood\n')
    before = results(there)

    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA')
    assert pipe(config) == 0        # the other probe goes on
    assert not (finished / 'local' / 'test' / 'ProbeA').exists()
    assert pipe(config, '--probes', 'ProbeA') == 1 and 'only on the server' in capfd.readouterr().err

    assert pipe(write_config(finished, sessions, remote_output=None), '--probes', 'ProbeA', '--only', 'join') == 0
    assert pipe(write_config(finished, sessions)) == 1          # now a part of it is here
    assert results(there) == before and mine.read_text().endswith('99\tgood\n')

    assert pipe(write_config(finished, sessions, overwrite=True), '--probes', 'ProbeA') == 0
    assert '99\tgood' not in mine.read_text()

    gc.collect()        # Windows does not delete the joined file while the run above still has it open
    for name in ('ProbeA', 'ProbeB', 'OneBox-ADC'):
        shutil.rmtree(finished / 'local' / 'test' / name)
    assert pipe(write_config(finished, sessions)) == 0 and 'On the server already, so not done here: ' in capfd.readouterr().err
    assert not (finished / 'local' / 'test' / 'ProbeA').exists()


def test_a_deleted_sort_whose_status_file_is_still_here(finished, sessions):
    there = finished / 'remote' / 'test' / 'ProbeA'
    before = results(there)
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA' / 'kilosort')
    assert pipe(finished / 'config.yaml', '--probes', 'ProbeA') == 1
    assert pipe(write_config(finished, sessions[:1]), '--probes', 'ProbeA') == 1
    assert results(there) == before


def rig_2(finished):
    """Someone has sorted ProbeA on another workstation, copied it to the server, and given labels there."""
    folder = finished / 'remote' / 'test' / 'ProbeA'
    file, labels = folder / 'status' / 'sort.json', folder / 'kilosort' / 'cluster_group.tsv'
    file.write_text(json.dumps(read(file) | {'computer': 'RIG-2', 'started': '2001-01-01 10:00:00+01:00'}))
    labels.write_text('cluster_id\tgroup\n77\tgood\n')
    (folder / 'kilosort' / 'cluster_info.tsv').write_text('written by phy')
    os.utime(folder / 'kilosort' / 'spike_times.npy', (1e9, 1e9))
    os.utime(labels, (4e9, 4e9))
    return on_the_server(finished)


def on_the_server(finished, folder='ProbeA'):
    folder = finished / 'remote' / 'test' / folder
    return results(folder) | {file.name: file.read_bytes() for file in folder.glob('kilosort/*.tsv')}


def failed_sort(monkeypatch, config, *options):
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    assert pipe(config, '--probes', 'ProbeA', *options) == 1
    monkeypatch.delenv('KILOSORT_FAILS_FOR')


def test_a_sort_of_another_workstation(finished, sessions, monkeypatch, capfd):
    """The sort here has not asked about it: it came meanwhile, or the server was away. It does not matter which one is older."""
    config, theirs = finished / 'config.yaml', rig_2(finished)
    os.utime(finished / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'spike_times.npy')
    assert pipe(config) == 1 and 'another sort of ProbeA, started on RIG-2' in capfd.readouterr().err
    assert on_the_server(finished) == theirs

    failed_sort(monkeypatch, write_config(finished, sessions, remote_output=None, overwrite=True), '--only', 'sort')
    assert states(write_config(finished, sessions))['sort'] == 'failed'
    assert pipe(config) == 1 and 'only on the server' in capfd.readouterr().err
    assert on_the_server(finished) == theirs

    # Now someone agrees. It fails, and goes on without another question. No label stays, also if it is newer
    here, there = (finished / place / 'test' / 'ProbeA' for place in ('local', 'remote'))
    (there / 'adc_spike_times.npy').write_bytes(b'theirs')
    os.utime(there / 'adc_spike_times.npy', (4e9, 4e9))
    failed_sort(monkeypatch, write_config(finished, sessions, overwrite=True))
    assert pipe(write_config(finished, sessions)) == 0 and states(config) == ALL_DONE
    for file in ('kilosort/cluster_group.tsv', 'adc_spike_times.npy'):
        assert (here / file).read_bytes() == (there / file).read_bytes()
    assert not (there / 'kilosort' / 'cluster_info.tsv').exists()
    kept = on_the_server(finished, 'ProbeA/old_sorts/2001-01-01_10.00')
    assert kept.items() <= (theirs | {'adc_spike_times.npy': b'theirs'}).items() and b'77' in kept['cluster_group.tsv']
    assert {file.name for file in there.glob('old_sorts/*/status/*')} == {'sort.json', 'align.json'}


def test_the_way_out_of_two_sorts(finished, sessions):
    theirs = rig_2(finished)
    assert pipe(finished / 'config.yaml', '--only', 'copy') == 1 and on_the_server(finished) == theirs
    assert pipe(write_config(finished, sessions, overwrite=True), '--only', 'copy') == 0
    assert '77' not in (finished / 'remote' / 'test' / 'ProbeA' / 'kilosort' / 'cluster_group.tsv').read_text()
    assert pipe(write_config(finished, sessions)) == 0


@pytest.mark.parametrize('old_run', [False, True])
def test_the_server_was_away_during_the_sort(finished, sessions, old_run):
    """The same workstation as before. The new sort replaces its own old one, but not one that was only on the server."""
    here, there = finished / 'local' / 'test', finished / 'remote' / 'test'
    if old_run:     # from before there were status files
        for folder in finished.glob('*/test/*/status'):
            shutil.rmtree(folder)
    shutil.rmtree(here / 'ProbeB')
    before = results(there / 'ProbeB')
    away = write_config(finished, sessions, remote_output=None, overwrite=True)
    assert pipe(away) == 0
    config = write_config(finished, sessions)
    assert pipe(config, '--probes', 'ProbeB') == 1 and results(there / 'ProbeB') == before
    assert pipe(config, '--probes', 'ProbeA', 'ADC') == 0 and states(config) == ALL_DONE


@pytest.mark.parametrize('mode', ['newer', 'skip-all'])
def test_a_copy_that_was_broken_off(finished, sessions, mode):
    """Half of the new sort is there, the rest is from the old one. This is no other workstation."""
    there = finished / 'remote' / 'test' / 'ProbeA'
    assert pipe(write_config(finished, sessions, copy_mode='skip-all', overwrite=True), '--probes', 'ProbeA') == 0
    shutil.copy2(finished / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'spike_clusters.npy', there / 'kilosort')
    config = write_config(finished, sessions, copy_mode=mode)
    assert pipe(config) == 0
    assert (states(config) == ALL_DONE) is (mode == 'newer')


def test_skip_all_does_not_fill_the_gaps_of_another_sort(finished, sessions):
    """Otherwise the status file of the new sort is there with the spikes of the old one, and its labels stay for ever."""
    there = finished / 'remote' / 'test' / 'ProbeA'
    for gone in ('kilosort/spike_positions.npy', 'status/sort.json', 'adc_spike_times.npy'):
        (there / gone).unlink(missing_ok=True)
    labels = there / 'kilosort' / 'cluster_group.tsv'
    labels.write_text('cluster_id\tgroup\n77\tgood\n')
    os.utime(labels, (4e9, 4e9))
    before = results(there / 'kilosort')
    assert pipe(write_config(finished, sessions, copy_mode='skip-all', overwrite=True), '--probes', 'ProbeA') == 0
    assert results(there / 'kilosort') == before and not (there / 'status' / 'sort.json').exists()
    config = write_config(finished, sessions)
    assert pipe(config) == 0 and states(config) == ALL_DONE and '77' not in labels.read_text()
    assert ['77' in file.read_text() for file in there.glob('old_sorts/*/kilosort/cluster_group.tsv')] == [True]


def test_a_server_that_does_not_keep_times(finished):
    """It is still the same sort, so your labels there stay. Also without status files."""
    there, config = finished / 'remote' / 'test' / 'ProbeA', finished / 'config.yaml'
    labels = there / 'kilosort' / 'cluster_group.tsv'
    labels.write_text('cluster_id\tgroup\n77\tgood\n')
    for file in there.rglob('*'):
        os.utime(file)
    assert pipe(config) == 0 and '77' in labels.read_text()
    for folder in finished.glob('*/test/*/status'):
        shutil.rmtree(folder)
    assert pipe(config) == 0 and '77' in labels.read_text() and not (there / 'old_sorts').exists()


def test_the_server_cannot_be_reached(finished, sessions, capfd):
    (finished / 'away').write_text('')
    assert pipe(write_config(finished, sessions, remote_output=str(finished / 'away' / 'remote')), '--only', 'copy') == 1
    said = capfd.readouterr().err
    assert '3 of 3 jobs not done' in said and 'The logs were not copied' in said and 'Traceback' not in said


def test_the_old_sort_is_open_in_phy(finished, sessions, monkeypatch, capfd):
    """Then Windows does not move a file. Nothing is half moved, and the next copy does it."""
    rig_2(finished)
    there = finished / 'remote' / 'test' / 'ProbeA'
    before = {file for file in there.rglob('*') if file.is_file()}
    monkeypatch.setattr(Path, 'replace', lambda self, target, real=Path.replace: real(self, target) if self.name != 'spike_clusters.npy'
                        else raise_(PermissionError(13, 'It is open in another program', str(self))))
    assert pipe(write_config(finished, sessions, overwrite=True), '--only', 'copy', '--probes', 'ProbeA') == 1
    assert 'open in another program' in capfd.readouterr().err
    assert {file for file in there.rglob('*') if file.is_file()} == before


def raise_(error):
    raise error


def test_another_workstation_is_copying(finished, monkeypatch, capfd):
    monkeypatch.setattr(status, 'BEAT', .2)
    file = finished / 'remote' / 'test' / 'ProbeA' / 'status' / 'copy.json'
    file.write_text(json.dumps(read(file) | {'state': 'running', 'computer': 'RIG-2'}))
    ended = threading.Event()
    threading.Thread(target=lambda: [os.utime(file) for _ in iter(lambda: ended.wait(.05), True)], daemon=True).start()
    try:
        assert pipe(finished / 'config.yaml', '--only', 'copy') == 1 and 'Already running, started on RIG-2' in capfd.readouterr().err
    finally:
        ended.set()
    assert read(file)['computer'] == 'RIG-2'


def test_half_a_sort_is_not_copied_over_another_one(finished, sessions, monkeypatch, capfd):
    """It was broken off, and did not know about the one there, because the server was away. To try it again is no yes."""
    here, theirs = finished / 'local' / 'test' / 'ProbeA', rig_2(finished)
    shutil.rmtree(here / 'kilosort')
    (here / 'status' / 'sort.json').unlink()
    failed_sort(monkeypatch, write_config(finished, sessions, remote_output=None), '--only', 'sort')
    np.save(here / 'kilosort' / 'spike_times.npy', np.arange(5))
    config = write_config(finished, sessions)
    for only in ('copy', 'sort', 'copy'):
        assert pipe(config, '--only', only, '--probes', 'ProbeA') == 1 and on_the_server(finished) == theirs


def test_one_shank_is_sorted_later(finished, sessions, monkeypatch):
    """Meanwhile, the other one gets its labels on the server."""
    config = write_config(finished, sessions, per_shank=True)
    assert pipe(config, '--only', 'sort', 'align', 'copy') == 0
    here, there = (finished / place / 'test' / 'ProbeA' for place in ('local', 'remote'))
    for folder in (here, there):
        shutil.rmtree(folder / 'kilosort' / 'shank_1')
    labels = there / 'kilosort' / 'shank_0' / 'cluster_group.tsv'
    labels.write_text('cluster_id\tgroup\n77\tgood\n')
    os.utime(labels, (4e9, 4e9))
    failed_sort(monkeypatch, config)
    assert pipe(config, '--only', 'align', 'copy') == 0
    assert pipe(config) == 0 and '77' in labels.read_text() and (there / 'kilosort' / 'shank_1' / 'spike_times.npy').exists()


def test_a_sort_that_was_brought_back_without_its_status_file(finished):
    """It is the same as the one on the server, so new labels are copied."""
    here, there = (finished / place / 'test' / 'ProbeA' for place in ('local', 'remote'))
    (here / 'status' / 'sort.json').unlink()
    (here / 'kilosort' / 'cluster_group.tsv').write_text('cluster_id\tgroup\n77\tgood\n')
    assert pipe(finished / 'config.yaml', '--only', 'copy') == 0
    assert '77' in (there / 'kilosort' / 'cluster_group.tsv').read_text()

    spikes = here / 'kilosort' / 'spike_times.npy'
    spikes.write_bytes(spikes.read_bytes()[:-8] + b'12345678')
    assert pipe(finished / 'config.yaml', '--only', 'copy') == 1


@pytest.mark.parametrize('more, options', [({'per_shank': True}, []), ({}, ['--only', 'sync', 'join', 'copy']), ({}, ['--probes', 'ProbeB', 'ADC'])])
def test_the_joined_file_of_a_sort_on_the_server(finished, sessions, more, options):
    """It stays too, and also the ADC that this sort was aligned to."""
    before = results(finished / 'remote')
    shutil.rmtree(finished / 'local' / 'test')
    assert pipe(write_config(finished, sessions[:1], **more), *options) == 1
    assert results(finished / 'remote') == before


def test_what_the_other_workstation_has_not_finished(finished, capfd):
    """A sorted probe is left alone, but nobody says that all of it is done. An ADC that was never joined is done here."""
    there = finished / 'remote' / 'test'
    for file in (there / 'ProbeA' / 'adc_spike_times.npy', there / 'ProbeA' / 'status' / 'align.json', there / 'OneBox-ADC' / 'status' / 'join.json'):
        file.unlink()
    shutil.rmtree(there / 'OneBox-ADC' / 'concat')
    shutil.rmtree(finished / 'local' / 'test')
    assert pipe(finished / 'config.yaml') == 0
    said = capfd.readouterr().err
    assert 'not done here: ProbeA, ProbeB.' in said and 'But align of ProbeA is not done there' in said
    assert {folder.name for folder in (finished / 'local' / 'test').iterdir()} == {'OneBox-ADC', 'logs'}
    assert (there / 'OneBox-ADC' / 'concat' / 'binary.json').exists()


def test_the_recordings_go_away_while_a_run_goes_on(finished, sessions, tmp_path):
    """The run still knows them, so the results of other recordings do not pass for the ones of these."""
    raw = [shutil.copytree(path, tmp_path / 'raw' / f'other_{i}') for i, path in enumerate(sessions)]
    config = load_config(write_config(finished, [str(path) for path in raw][::-1])) | {'overwrite': [['sort', 'ProbeB']]}
    assert state('join', 'ProbeB', config)[0] == 'out of date'
    shutil.rmtree(tmp_path / 'raw')
    assert state('join', 'ProbeB', config)[0] == 'out of date'
    with pytest.raises((OSError, ValueError)):
        operations.join('ProbeB', config)
    assert (finished / 'local' / 'test' / 'ProbeB' / 'kilosort' / 'params.py').exists()


def test_a_probe_that_was_deleted_from_the_recordings(finished, sessions, tmp_path):
    """Its results are still right."""
    raw = [shutil.copytree(path, tmp_path / 'raw' / Path(path).name) for path in sessions]
    for path in raw:
        shutil.rmtree(next(path.rglob('continuous/OneBox-100.ProbeB')))
    config = write_config(finished, [str(path) for path in raw])
    assert states(config, 'ProbeB') == ALL_DONE
    config = write_config(finished, [str(path) for path in raw][::-1])
    assert states(config, 'ProbeB')['sort'] == 'out of date'


def test_a_probe_that_was_deleted_from_one_recording(finished, sessions, tmp_path):
    """The joined file is the last one with all of it, so a shorter one does not replace it."""
    raw = [shutil.copytree(path, tmp_path / 'raw' / Path(path).name) for path in sessions]
    for name in ('ProbeB', 'OneBox-ADC'):
        shutil.rmtree(next(raw[1].rglob(f'continuous/OneBox-100.{name}')))
    before = results(finished)
    assert pipe(write_config(finished, [str(path) for path in raw]), '--probes', 'ProbeB', 'ADC') == 1
    assert results(finished) == before


def test_a_first_copy_asks_nothing(finished, sessions, tmp_path, monkeypatch):
    """With copy_mode prompt. The status file of the copy itself is on the server from the start."""
    monkeypatch.setattr('builtins.input', lambda question: pytest.fail(question))
    config = write_config(finished, sessions, copy_mode='prompt', remote_output=str(tmp_path / 'new server'))
    assert pipe(config, '--only', 'copy') == 0


def test_new_spikes_need_a_new_align(finished):
    config, probe = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA'
    spikes = np.load(probe / 'kilosort' / 'spike_times.npy')
    spikes[-1] += 30        # 1 ms
    np.save(probe / 'kilosort' / 'spike_times.npy', spikes)
    assert states(config)['align'] == 'out of date'
    assert pipe(config, '--only', 'align', '--probes', 'ProbeA') == 0
    assert states(config)['align'] == 'done'


def test_a_sort_that_was_finished_after_all(finished):
    """The computer went off after the last file of the sort, but before the status file said so."""
    config, file = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA' / 'status' / 'sort.json'
    file.write_text(file.read_text().replace('"done"', '"stopped"'))
    assert states(config) == {**ALL_DONE, 'copy': states(config)['copy']}


def test_removed_files_are_made_again(finished):
    config, probe = finished / 'config.yaml', finished / 'local' / 'test' / 'ProbeA'
    before = results(probe)
    shutil.rmtree(probe / 'concat')
    assert states(config) == {**ALL_DONE, 'join': 'removed'}
    assert pipe(config, '--probes', 'ProbeA') == 0
    assert results(probe) == before
