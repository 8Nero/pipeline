"""The time view beside the probes: viz with what a session has so far. Before the sort these are the recordings of the probes and the ADC as
they come from Open Ephys, and after it the EEG and the units.

    python -m pipeline.gui.when config.yaml --port 8200

viz draws on the graphics card and sends pictures to the browser. One process can have one figure, so each session gets a process of its
own. Most of the start is Python reading its packages, so one process waits with them in memory, and begins as soon as it is told a session.
server.py starts them. They end when it does, when a session is sorted, and some time after nobody looks any more. viz is optional:
pipeline[viz] brings it along.

All times are seconds of the ADC with all recordings joined, as in adc_spike_times.npy. Everything stays on the disk until it is in sight.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from http.client import HTTPConnection
from importlib.util import find_spec
from socket import socket
from pathlib import Path, PureWindowsPath

import numpy as np

ALONE = 300             # seconds without a page until it ends. Until then it opens again at once, where it was
KEPT = 3                # sessions that stay open at once
FIRST = 120             # the same, until the first page has come
ADC_RATE = 1000         # about so many samples per second of the joined ADC, where the sessions are not there
FIRST_LOOK = 2          # seconds to begin with on the recordings of a probe
SYNC = 'Sync'           # the plot with the sync lines
SILENT = 'no pulses'
COLOURS = {'A': ('#1f4fd8', '#6d95ee'), 'B': ('#a56800', '#c98f34'), 'C': ('#08856a', '#49c4aa'), 'D': ('#a955af', '#c678cb'),     # as in style.css
           '': ('#787878', '#7c7c7c'), SILENT: ('#b3201c', '#ff8f86')}
SHANK = 10_000          # unit 7 of the second shank is 10007, if each shank has a sort of its own

PAGE = """<!doctype html><meta charset="utf-8"><title>viz</title><link rel="stylesheet" href="renderview.css">
<style>html,body{margin:0;height:100%;overflow:hidden;background:BACKGROUND}#canvas{border:0!important}</style>
<div id="canvas" class="renderview-wrapper" style="width:100vw;height:100vh"></div><div id="status" hidden></div>
<script type="module" src="renderview.js"></script><script type="module" src="renderview-client.js"></script>
<script type="module">
// Between the page of the pipeline around this one, and the figure
const from = event => parent !== window && event.source === parent && /^http:\\/\\/(127\\.0\\.0\\.1|localhost):\\d+$/.test(event.origin)
let page = '*'
addEventListener('message', event => {
  if (!from(event)) return
  page = event.origin
  fetch('do', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(event.data)})
})
new EventSource('said').onmessage = event => parent.postMessage(JSON.parse(event.data), page)
</script>"""


# ── Starting it, from the server of the page ──────────────────

SHOWN, LOCK = {}, threading.Lock()      # {path of the config: (process, port, theme, file with what it says)}
SPARE = []                              # a process that waits for a session, with that file
MISSING = 'viz is not installed here. Get it with: uv tool install "pipeline[viz] @ git+https://github.com/8Nero/pipeline.git"'

def show(path: Path, theme: str) -> str:
    """The address where viz shows this session. Starts it if it is not there yet, and comes back when it is."""
    if not find_spec('viz') or not find_spec('uvicorn'):
        raise ValueError(MISSING)
    with LOCK:
        process, port, was, said = SHOWN.get(path, (None, 0, '', None))
        if process and process.poll() is None and was == theme:
            return f'http://127.0.0.1:{port}/'
    close(path)
    with LOCK:
        with socket() as free:
            free.bind(('127.0.0.1', 0))
            port = free.getsockname()[1]
        process, said = SPARE.pop() if SPARE and SPARE[0][0].poll() is None else start()
        with suppress(OSError):         # it has ended. The loop below says why
            process.stdin.write(json.dumps([str(path.resolve()), '--port', str(port), '--theme', theme]).encode() + b'\n')
            process.stdin.flush()
        SHOWN[path] = process, port, theme, said
        for old in [*SHOWN][:-KEPT]:
            end(SHOWN.pop(old)[0])
    while process.poll() is None:
        with suppress(OSError):
            asked = HTTPConnection('127.0.0.1', port, timeout=2)
            asked.request('GET', '/')
            if asked.getresponse().status == 200:
                threading.Thread(target=warm, daemon=True).start()
                return f'http://127.0.0.1:{port}/'
        time.sleep(.05)
    if SHOWN.get(path, (None,))[0] is not process:
        raise ValueError('viz has been closed')
    said.seek(0)
    last = said.read().decode('utf-8', 'replace').strip().rpartition('\n')[2]
    raise ValueError(f'viz has ended. {last.partition(": ")[2] or last}')

def start() -> tuple:
    said = tempfile.TemporaryFile()
    return subprocess.Popen([sys.executable, '-m', 'pipeline.gui.when'], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=said), said

def warm() -> None:
    """Have a process ready for the next session, if viz is there."""
    if find_spec('viz') and find_spec('uvicorn'):
        with LOCK:
            if not SPARE or SPARE[0][0].poll() is not None:
                SPARE[:] = [start()]

def close(path: Path | None = None) -> None:
    """End viz for this session, or for all."""
    with LOCK:
        for one in [path] if path else [*SHOWN]:
            process, *_ = SHOWN.pop(one, (None,))
            end(process)
        if path is None and SPARE:
            end(SPARE.pop()[0])

def end(process) -> None:
    if process and process.poll() is None:
        process.kill()
        process.wait()


# ── The data ──────────────────────────────────────────────────

def on_adc(sync_map: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """Seconds of a probe as seconds of the ADC. Beyond the first and the last row, time goes on as between the nearest two."""
    found = np.interp(seconds, *sync_map.T)
    for outside, (a, b) in ((seconds < sync_map[0, 0], sync_map[:2]), (seconds > sync_map[-1, 0], sync_map[-2:])):
        found[outside] = a[1] + (seconds[outside] - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    return found

def session(run, light: bool = False) -> tuple[dict, list]:
    """What viz shows of a run, by name, and how it is arranged. Leaves out what is not there yet, and what was made from other recordings,
    because its times are not those of these. The recording of a probe is only in sight until there is an EEG."""
    import viz
    from ..status import has_step
    from . import look, raw, view

    paths = [one.path for one in run.sessions if not one.missing]
    names = [name for name in run.probes if name not in run.off and name != look.ADC]
    sessions = [PureWindowsPath(one.path).name for one in run.sessions]
    has = lambda step, name: look.has_result(run, step, name) and [one for one, _ in look.recorded(run, step, name)] == sessions
    synced = [name for name in names if has('sync', name)]
    if synced and len(paths) < len(run.sessions):       # the results count the time of all recordings
        paths = []
    config = run.config | {'session_paths': paths}
    there = raw.heard(config, [*names, look.ADC])
    adc, clocks, shown, plots, lines = there.get(look.ADC), {}, {}, [], {}
    for name, probe in there.items():
        with suppress(LookupError):
            clocks[name] = raw.clock(probe, adc)
            at, up = raw.edges(probe, clocks[name])
            lines[name if len(at) else f'{name}: {SILENT}'] = at, up

    for name in names:
        if name not in synced and name not in clocks:
            continue
        made, probe, about = look.probe_file(run, name), name, {}
        if made is not None:
            xy, shanks = np.asarray(made['contact_positions'], float), made.get('shank_ids')
            shanks = [0] * len(xy) if shanks is None else [int(k or 0) for k in shanks]      # with one shank there may be no numbers
            probe, about = viz.Probe(name, range(len(xy)), xy, shanks), {'contact_id': np.arange(len(xy)), 'row': rows_of(xy, shanks)}
        drawn = {'unit': 'counts', 'probe': probe, 'sort_by': 'row'}
        if name in synced:
            folder = look.where(name, run.config)['local_output'] / name
            sync_map = np.load(folder / 'sync_map.npy')
            eeg = read_eeg(folder, sync_map, about, run.config.get('target_fs')) if made and has('join', name) else None
            if eeg is not None:
                shown[f'{name} EEG'] = viz.Image(eeg, **drawn)
                plots.append(f'{name} EEG')
            units = read_units(run, name, sync_map) if has('sort', name) else None
            if units is not None:
                shown[f'{name} units'] = viz.Raster(units, probe=probe, sort_by='row', color_by='shank' if made and len(set(shanks)) > 1 else None)
                plots.append(f'{name} units')
            if name not in clocks:          # the sessions are away
                at = np.unique(sync_map[1:-1, 1])
                lines[name] = at, np.arange(len(at)) % 2 == 0
        if name in clocks and about:
            shown[f'{name} raw'] = viz.Image(raw.frame(there[name], clocks[name], config, metadata=about), **drawn)
            if f'{name} EEG' not in shown:
                plots.append(f'{name} raw')
    if look.ADC in clocks:
        adc = raw.frame(adc, clocks[look.ADC], config, raw.ADC_SAMPLES)
    else:
        adc = read_adc(run) if has_step(look.ADC, 'join') and has('sync', look.ADC) else None
    if adc is not None:
        shown['ADC'] = viz.Traces(adc, unit='counts', scale='independent')
        plots.append('ADC')
    if not plots:
        raise ValueError('There is nothing to see. The sessions cannot be read')
    if any(len(at) for at, _ in lines.values()):
        ends = [data.time_support.values for data in (one.data for one in shown.values()) if len(data)]
        colours = {name: COLOURS[SILENT if name.endswith(SILENT) else view.colour(run.probes, name)][not light] for name in lines}
        shown[SYNC] = viz.Traces(raw.lines(lines, min(one[0, 0] for one in ends), max(one[-1, 1] for one in ends)), color=colours)
        plots += [.2 + .15 * len(lines), SYNC]          # a low plot
    return shown, plots

def rows_of(xy: np.ndarray, shanks: list) -> np.ndarray:
    """One shank after the other, each from its top down."""
    row = np.empty(len(xy), int)
    row[np.lexsort((xy[:, 0], -xy[:, 1], shanks))] = range(len(xy))
    return row

def read_eeg(folder: Path, sync_map: np.ndarray, metadata: dict, target: float | None):
    import pynapple as nap
    from ..decimation import is_decimated
    file, about, channels = folder / 'eeg.dat', folder / 'concat/binary.json', len(metadata['row'])
    if not file.exists() or not about.exists() or not target:
        return None
    fs = json.loads(about.read_text(encoding='utf-8'))['kwargs']['sampling_frequency']
    raw = folder / 'concat/traces_cached_seg0.raw'
    if raw.exists() and not is_decimated(file, raw.stat().st_size // channels // 2, channels, fs, target):       # made for another rate
        return None
    samples = np.memmap(file, '<i2', 'r').reshape(-1, channels)
    return nap.TsdFrame(t=on_adc(sync_map, np.arange(len(samples)) * int(fs / target) / fs), d=samples, load_array=False,
                        metadata=metadata)

def read_units(run, name: str, sync_map: np.ndarray):
    """The good units, or all if none is good."""
    import pynapple as nap
    from ..status import sort_results
    from . import look, results
    config = look.where(name, run.config)
    folders = [*sort_results(name, config)]
    found = results.units([folder for folder in folders if (folder / 'spike_clusters.npy').exists()])
    found = [unit for unit in found if unit['good']] or found
    if not found:
        return None
    spikes, about = {}, []
    for i, folder in enumerate(folders):
        if not any(unit['folder'] == folder.name for unit in found):
            continue
        times = on_adc(sync_map, np.load(folder / 'spike_times.npy').ravel() / results.rate_of(folder))
        clusters = np.load(folder / 'spike_clusters.npy').ravel()
        for unit in (one for one in found if one['folder'] == folder.name):
            spikes[i * SHANK + unit['id']] = nap.Ts(np.sort(times[clusters == unit['id']]))
            about.append(unit)
    row = np.empty(len(about), int)
    row[np.lexsort(([-u['y'] for u in about], [u['shank'] for u in about]))] = range(len(about))
    return nap.TsGroup(spikes, metadata={'row': row, 'x_um': [u['x'] for u in about], 'y_um': [u['y'] for u in about], 'shank': [u['shank'] for u in about]})

def read_adc(run):
    import pynapple as nap
    from . import look
    folder = look.where(look.ADC, run.config)['local_output'] / look.ADC
    file, about, sync_map = folder / 'concat/traces_cached_seg0.raw', folder / 'concat/binary.json', folder / 'sync_map.npy'
    if not (file.exists() and about.exists() and sync_map.exists()):
        return None
    about = json.loads(about.read_text(encoding='utf-8'))['kwargs']
    every = max(round(about['sampling_frequency'] / ADC_RATE), 1)
    samples = np.memmap(file, '<i2', 'r').reshape(-1, about['num_channels'])[::every]
    return nap.TsdFrame(t=on_adc(np.load(sync_map).astype(float), np.arange(len(samples), dtype=float) * every), d=samples, load_array=False)


# ── The figure in the browser ─────────────────────────────────

class Figure:
    """What the browser gets from this process: the pictures of viz, what it says, and a way to tell it something."""

    def __init__(self, viewer, shown: dict, port: int, light: bool):
        from rendercanvas.http import asgi
        self.page = PAGE.replace('BACKGROUND', '#ffffff' if light else '#0d0d0d').encode()
        self.bright, self.pale = ('#171717', '#d0d0d0') if light else ('#fee35b', '#454545')
        self.synced = SYNC in shown
        self.units = {name: one for name, one in shown.items() if name.endswith(' units')}
        self.viewer, self.pictures, self.hosts, self.listeners = viewer, asgi, [f'127.0.0.1:{port}'.encode(), f'localhost:{port}'.encode()], set()
        self.seen, self.marked = time.monotonic() + FIRST - ALONE, None
        viewer.on_change(self.tell)

    def tell(self, change: dict) -> None:
        said = {name: change[name] for name in ('time', 'playing', 'selection') if name in change}
        for listener in self.listeners if said else ():
            listener.put_nowait(said)

    def do(self, unit: list | None = None, time: float | None = None, span: float | None = None, sync: bool = False) -> None:
        """unit: [name of the plot, number], with all others in gray, or [] for none. time: go there. sync: show the sync lines"""
        if unit is not None:
            if self.marked:
                self.viewer.set_color(self.marked, by=self.units[self.marked].color_by)
            self.marked = None
            if unit and unit[1] in self.units[unit[0]].data.index:        # one that is not good is not in the plot
                self.viewer.set_color(unit[0], self.pale)
                self.viewer.set_color(unit[0], {unit[1]: self.bright})
                self.marked = unit[0]
        if sync and self.synced:
            self.viewer.show(SYNC)
        if time is not None:
            self.viewer.jump(float(time), span)

    async def __call__(self, scope, receive, send) -> None:
        if scope['type'] == 'lifespan':
            return await self.pictures(scope, receive, send)
        heads = dict(scope['headers'])
        # Another website in the same browser could ask as well
        if heads.get(b'host') not in self.hosts or b'origin' in heads and heads[b'origin'].removeprefix(b'http://') not in self.hosts:
            return await send({'type': 'websocket.close'}) if scope['type'] == 'websocket' else await self.answer(send, 403)
        if scope['type'] == 'websocket':
            return await self.pictures(scope, receive, send)
        what = scope['path'].rpartition('/')[2]
        if what == 'do' and scope['method'] == 'POST' and heads.get(b'content-type') == b'application/json':
            body, more = b'', True
            while more:
                part = await receive()
                body, more = body + part.get('body', b''), part.get('more_body', False)
            try:
                self.do(**json.loads(body))
            except (TypeError, ValueError, KeyError) as exc:
                return await self.answer(send, 400, str(exc).encode())
            return await self.answer(send, 200)
        if what == '':
            return await self.answer(send, 200, self.page, b'text/html; charset=utf-8')
        if what == 'said':
            return await self.say(receive, send)
        await self.pictures(scope, receive, send)

    async def answer(self, send, status: int, body: bytes = b'', kind: bytes = b'text/plain') -> None:
        around = b'frame-ancestors http://127.0.0.1:* http://localhost:*'      # only the page of the pipeline can show it
        await send({'type': 'http.response.start', 'status': status, 'headers': [(b'content-type', kind), (b'content-security-policy', around)]})
        await send({'type': 'http.response.body', 'body': body})

    async def say(self, receive, send) -> None:
        """A line for every change, as long as the page is there."""
        await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-type', b'text/event-stream'), (b'cache-control', b'no-cache')]})
        mine, gone = asyncio.Queue(), asyncio.create_task(self.left(receive))
        mine.put_nowait({'ready': True, 'time': self.viewer.time})
        self.listeners.add(mine)
        try:
            while not gone.done():
                try:
                    said = await asyncio.wait_for(mine.get(), 1)
                except TimeoutError:
                    continue
                await send({'type': 'http.response.body', 'body': f'data: {json.dumps(said, default=lambda item: item.item())}\n\n'.encode(), 'more_body': True})
        finally:
            self.listeners.discard(mine)
            gone.cancel()

    async def left(self, receive) -> None:
        while (await receive())['type'] != 'http.disconnect':
            pass

    async def until_alone(self) -> None:
        while time.monotonic() - self.seen < ALONE:
            if self.pictures.get_count():
                self.seen = time.monotonic()
            await asyncio.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition('\n')[0])
    parser.add_argument('config', type=Path)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--theme', choices=('light', 'dark'), default='dark')
    told = sys.argv[1:]
    args = parser.parse_args(told) if told else None
    os.environ['RENDERCANVAS_BACKEND'] = 'http'         # before viz is there

    import fastplotlib      # noqa: F401, viz takes it only for its first figure
    import uvicorn
    import viz
    from .. import runner
    from . import look, raw

    if args is None:        # the spare one
        line = sys.stdin.readline()
        if not line:
            return
        args = parser.parse_args(json.loads(line))
    threading.Thread(target=with_the_server, daemon=True).start() if not told else None

    shown, plots = session(look.look(args.config, runner.line()), args.theme == 'light')
    close_up = {'span': FIRST_LOOK} if any(str(name).endswith(' raw') for name in plots) else {}
    viewer = viz.show(shown, theme=args.theme, layout=plots, **close_up)
    for name, one in shown.items():
        if name.endswith(' raw'):
            one.data.d.hidden = lambda: f'Zoom in to {raw.WIDEST} s to see the recording' if viewer.span > raw.WIDEST else ''
    figure = Figure(viewer, shown, args.port, args.theme == 'light')
    server = uvicorn.Server(uvicorn.Config(figure, host='127.0.0.1', port=args.port, log_level='warning'))

    async def serve():
        task = asyncio.create_task(server.serve())
        await asyncio.wait([task, asyncio.create_task(figure.until_alone())], return_when=asyncio.FIRST_COMPLETED)
        os._exit(0)         # nothing is open that has to be written
    asyncio.run(serve())


def with_the_server() -> None:
    """End when the server of the page does, however that ends."""
    sys.stdin.read()
    os._exit(0)


if __name__ == '__main__':
    main()
