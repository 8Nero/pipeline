"""Writes a small Open Ephys session: probes with two shanks each and the ADC, all listening to the same chirp."""
import json
from pathlib import Path

import numpy as np

CHIRP = [.64, .56, .48, .41, .35, .30, .25, .21, .18, .15, .13, .11]    # seconds between two edges, then it starts again
ELECTRODES = [*range(192), *range(1280, 1472)]                          # Neuropixels 2.0: half on shank 0, half on shank 1
RECORDED = [0, 1, 2, 3, 192, 193, 194, 195]                             # four channels of each shank
ADC = 'OneBox-ADC'


def write_session(folder, probes=('ProbeA', 'ProbeB'), seconds=8.0, seed=0, silent=(), edges=None, lost={}, stops={}, ppm={}, main=None,
                  part='NP2014'):
    """Every stream starts at another moment, counts from another number and has a slightly wrong clock, as in a real recording.
    Its first sample is at 20 ms for the second probe, and so on.
        silent      streams that hear no pulses, as with a loose cable
        edges       seconds at which the sync line changes, instead of a chirp
        lost        {stream: numbers of the edges that it does not hear}
        stops       {stream: second at which it ends}
        ppm         {stream: how much too fast its clock is}
        main        the stream that Open Ephys counts time with, or '' if it has not compared the clocks. Without it, its
                    timestamps are the true time
        part        what kind of probes they are. NP2014 has four shanks, NP2003 has one"""
    node = Path(folder) / 'Record Node 101'
    recording = node / 'experiment1' / 'recording1'
    recording.mkdir(parents=True)
    (node / 'settings.xml').write_text(_settings(probes, part))

    rng = np.random.default_rng(seed)
    if edges is None:       # some streams miss the first one
        edges = np.cumsum(np.tile(CHIRP, int(seconds / sum(CHIRP)) + 2)) - 1.21 + .05 * rng.random()
    high = np.arange(len(edges)) % 2 == 0
    ppm = {name: 5 * i for i, name in enumerate([*probes, ADC])} | dict(ppm)
    jumps = rng.uniform(-5e-4, 5e-4, len(edges) + 1)        # each time that Open Ephys compares the clocks

    def timestamps(name, start, clock, samples):
        if main == '':
            return np.full(len(samples), -1.0)
        moments = start + samples / clock
        if main is None:
            return 5 + moments
        return 5 + moments * (1 + ppm[main] * 1e-6) + (jumps[np.searchsorted(edges, moments)] if name != main else 0)

    continuous, events = [], []
    for i, name in enumerate([*probes, ADC]):
        rate, channels = (30300.5, 12) if name == ADC else (30000.0, len(RECORDED))
        start, first, clock = .02 * i, 1000 * (i + 1), rate * (1 + ppm[name] * 1e-6)
        samples = int((stops.get(name, seconds) - start) * clock)
        stream = f'OneBox-100.{name}'

        path = recording / 'continuous' / stream
        path.mkdir(parents=True)
        rng.integers(-40, 40, (samples, channels), dtype='int16').tofile(path / 'continuous.dat')
        np.save(path / 'sample_numbers.npy', first + np.arange(samples))
        np.save(path / 'timestamps.npy', timestamps(name, start, clock, np.arange(samples)))

        heard = (edges > start) & (edges < stops.get(name, seconds)) & (name not in silent)
        heard[list(lost.get(name, []))] = False
        at = np.floor((edges[heard] - start) * clock).astype('int64')
        path = recording / 'events' / stream / 'TTL'
        path.mkdir(parents=True)
        np.save(path / 'sample_numbers.npy', first + at)
        np.save(path / 'timestamps.npy', timestamps(name, start, clock, at))
        np.save(path / 'states.npy', np.where(high[heard], 1, -1).astype('int16'))
        np.save(path / 'full_words.npy', high[heard].astype('uint64'))

        about = {'source_processor_id': 100, 'source_processor_name': 'OneBox', 'stream_name': name, 'sample_rate': rate,
                 'recorded_processor': 'Record Node', 'recorded_processor_id': 101}
        unit = {'bit_volts': .195, 'units': 'V' if name == ADC else 'uV', 'description': '', 'identifier': '', 'history': ''}
        continuous.append({**about, 'folder_name': f'{stream}/', 'num_channels': channels, 'channels': [
            {**unit, 'channel_name': f'{"ADC" if name == ADC else "CH"}{c}', 'source_processor_index': c, 'recorded_processor_index': c}
            for c in range(channels)]})
        events.append({**about, 'folder_name': f'{stream}/TTL/', 'channel_name': f'{name} TTL', 'description': '', 'identifier': '',
                       'type': 'int16', 'num_channels': 1, 'initial_state': 0})

    (recording / 'structure.oebin').write_text(json.dumps(
        {'GUI version': '1.0.1', 'continuous': continuous, 'events': events, 'spikes': []}))


def _settings(probes, part):
    electrodes = ' '.join(f'electrode{i}="{e}"' for i, e in enumerate(ELECTRODES if part == 'NP2014' else range(384)))
    streams = ''.join(f'<STREAM name="{name}"/>' for name in [*probes, ADC])
    recorded = ''.join('1' if i in RECORDED else '0' for i in range(len(ELECTRODES)))
    states = ''.join(f'<STREAM name="{name}" recording_state="{"ALL" if name == ADC else recorded}"/>' for name in [*probes, ADC])
    layout = ''.join(f'<NP_PROBE slot="0" port="{i + 1}" dock="1" probe_serial_number="2205998877{i}" probe_part_number="{part}" isEnabled="1">'
                     f'<SELECTED_ELECTRODES {electrodes}/></NP_PROBE>' for i in range(len(probes)))
    return (f'<SETTINGS><INFO><VERSION>1.0.1</VERSION></INFO><SIGNALCHAIN>'
            f'<PROCESSOR name="OneBox" nodeId="100" libraryVersion="1.0.0">{streams}'
            f'<EDITOR><CUSTOM_PARAMETERS>{layout}</CUSTOM_PARAMETERS></EDITOR></PROCESSOR>'
            f'<PROCESSOR name="Record Node" nodeId="101"><CUSTOM_PARAMETERS>{states}</CUSTOM_PARAMETERS></PROCESSOR>'
            f'</SIGNALCHAIN></SETTINGS>')
