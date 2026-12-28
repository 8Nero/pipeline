"""What is read quickly from the files of Open Ephys is what SpikeInterface finds in them."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from spikeinterface.core import NumpyRecording

from fake_session import write_session
from pipeline.decimation import decimate, is_decimated
from pipeline.probe import can_read, get_layout, get_streams, list_probes, read_recording, streams_in


def oebin(session: Path) -> Path:
    return next(session.rglob('structure.oebin'))

def same(session: Path) -> dict:
    """Compares all probes and the ADC with SpikeInterface, and returns what was found."""
    found = streams_in(str(session))
    assert list(found) == list(get_streams(str(session)))
    for name, streams in found.items():
        rec = read_recording(str(session), name)
        assert [stream.samples for stream in streams] == [rec.get_num_samples(i) for i in range(rec.get_num_segments())]
        assert {stream.fs for stream in streams} == {rec.get_sampling_frequency()}
        assert {len(stream.channels) for stream in streams} == {rec.get_num_channels()}
        first = [np.fromfile(stream.folder / 'continuous.dat', 'int16', 20 * stream.in_file).reshape(20, -1) for stream in streams]
        for i, stream in enumerate(streams):
            assert np.array_equal(first[i][:, :len(stream.channels)], rec.get_traces(i, 0, 20))
        if name != 'OneBox-ADC':
            mine, theirs = get_layout(str(session), name), rec.get_probe()
            assert np.array_equal(mine.contact_positions, theirs.contact_positions) and np.array_equal(mine.shank_ids, theirs.shank_ids)
    return found


def test_a_session(tmp_path):
    write_session(tmp_path, seconds=2.0)
    assert set(same(tmp_path)) == {'OneBox-ADC', 'ProbeA', 'ProbeB'}

def test_many_recordings_in_a_session(tmp_path):
    """Recording 10 comes after recording 2."""
    write_session(tmp_path / 'session', seconds=1.0)
    write_session(tmp_path / 'other', seconds=1.5, seed=1)
    write_session(tmp_path / 'last', seconds=2.0, seed=2)
    first = oebin(tmp_path / 'session').parent
    shutil.copytree(oebin(tmp_path / 'other').parent, first.with_name('recording2'))
    shutil.copytree(oebin(tmp_path / 'last').parent, first.with_name('recording10'))
    lengths = [stream.samples for stream in same(tmp_path / 'session')['ProbeA']]
    assert len(lengths) == 3 and lengths == sorted(lengths)

def test_the_second_experiment_has_settings_of_its_own(tmp_path):
    """And the first one was deleted. Two of them cannot be read together."""
    write_session(tmp_path, seconds=1.0)
    node = tmp_path / 'Record Node 101'
    text = (node / 'settings.xml').read_text()
    shutil.copytree(node / 'experiment1', node / 'experiment2')
    (node / 'settings_2.xml').write_text(text)
    with pytest.raises(ValueError, match='more than one experiment'):
        streams_in(str(tmp_path))
    shutil.rmtree(node / 'experiment1')
    (node / 'settings.xml').write_text(text.replace('electrode0="0"', 'electrode0="5"'))
    streams_in.cache_clear()
    assert set(same(tmp_path)) == {'OneBox-ADC', 'ProbeA', 'ProbeB'}

def test_a_probe_whose_folder_was_deleted(tmp_path):
    write_session(tmp_path, seconds=1.0)
    shutil.rmtree(next(tmp_path.rglob('continuous/OneBox-100.ProbeB')))
    assert set(same(tmp_path)) == {'OneBox-ADC', 'ProbeA'}

def test_a_session_that_goes_away(tmp_path):
    """What was read before is remembered, but does not count as reachable."""
    write_session(tmp_path / 'one', seconds=1.0)
    config = {'session_paths': [str(tmp_path / 'one')]}
    assert can_read(config)
    (tmp_path / 'one').rename(tmp_path / 'away')
    assert not can_read(config)

def test_a_second_record_node_has_the_same_again(tmp_path):
    write_session(tmp_path, seconds=1.0)
    shutil.copytree(tmp_path / 'Record Node 101', tmp_path / 'Record Node 102')
    assert [len(streams) for streams in same(tmp_path).values()] == [1, 1, 1]

def test_a_sync_channel_is_no_probe(tmp_path):
    write_session(tmp_path, seconds=1.0)
    file = oebin(tmp_path)
    about = json.loads(file.read_text())
    stream = next(stream for stream in about['continuous'] if 'ProbeA' in stream['folder_name'])
    data = file.parent / 'continuous' / stream['folder_name'] / 'continuous.dat'
    samples = np.fromfile(data, 'int16').reshape(-1, len(stream['channels']))
    np.column_stack([samples, samples[:, 0]]).tofile(data)
    stream['channels'].append({**stream['channels'][0], 'channel_name': 'CH_SYNC'})
    stream['num_channels'] += 1
    file.write_text(json.dumps(about))
    found, = same(tmp_path)['ProbeA']
    assert (found.in_file, found.samples) == (samples.shape[1] + 1, len(samples))

def test_a_session_that_is_not_complete(tmp_path):
    """It cannot be sorted by mistake, and the message names it."""
    write_session(tmp_path / 'whole', seconds=1.0)
    whole, half, empty = (str(tmp_path / name) for name in ('whole', 'half', 'empty'))
    shutil.copytree(whole, half)
    Path(empty).mkdir()
    file = oebin(Path(half))
    file.write_text(file.read_text()[:500])
    assert can_read({'session_paths': [whole]})
    for path, why in ((half, 'still being uploaded'), (empty, 'no recording of Open Ephys in .*empty')):
        assert not can_read({'session_paths': [whole, path]})
        with pytest.raises(ValueError, match=why):
            list_probes({'session_paths': [whole, path]})
    assert not can_read({'session_paths': [whole, '/not/here']})

def test_the_size_of_a_decimated_file(tmp_path):
    write_session(tmp_path, seconds=1.0)
    rec = read_recording(str(tmp_path), 'ProbeA')
    for target_fs in (500, 1000, 1024.5):
        small = decimate(rec, target_fs)
        (tmp_path / 'eeg.dat').write_bytes(small.get_traces().tobytes())
        fits = lambda fs: is_decimated(tmp_path / 'eeg.dat', rec.get_num_samples(), rec.get_num_channels(), rec.get_sampling_frequency(), fs)
        assert fits(target_fs) and not fits(700)

@pytest.mark.parametrize('tone, left', [(8, 1), (300, 1), (700, 0), (2508, 0), (12000, 0)])
def test_the_eeg_has_only_what_is_in_its_band(tone, left):
    """A file with 1250 samples a second ends at 625 Hz. Without a low-pass, 2508 Hz would come back as 8 Hz."""
    wave = 10000 * np.sin(2 * np.pi * tone * np.arange(60000) / 30000)
    small = decimate(NumpyRecording([np.column_stack([wave, -wave]).astype('int16')], 30000), 1250)
    eeg = small.get_traces()
    assert eeg.shape == (2500, 2) and eeg.dtype == 'int16'
    expected = left * np.column_stack([wave, -wave])[::24]       # nothing is late
    assert np.abs(eeg - expected)[10:-10].max() < 100
    pieces = [small.get_traces(start_frame=i, end_frame=min(i + 333, 2500)) for i in range(0, 2500, 333)]
    assert np.array_equal(np.concatenate(pieces), eeg)           # wherever a chunk begins
