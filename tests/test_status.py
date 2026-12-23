"""The status files, `pipe --status`, and what happens to results when the recordings or settings change."""
import os
import shutil
import threading
import time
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
    assert pipe(write_config(finished, sessions[::-1]), '--only', 'join', '--probes', 'ProbeA') == 1
    assert pipe(write_config(finished, sessions[::-1], overwrite=True), '--probes', 'ProbeA', 'ADC') == 0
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

    shutil.rmtree(finished / 'local' / 'test')
    assert pipe(write_config(finished, sessions)) == 0 and 'Finished on the server already: ' in capfd.readouterr().err
    assert not (finished / 'local' / 'test' / 'ProbeA').exists()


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
