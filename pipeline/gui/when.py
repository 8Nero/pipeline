"""The time view beside the probes: viz with the EEG, the units and the ADC of a session.

    python -m pipeline.gui.when config.yaml --port 8200

viz draws on the graphics card and sends pictures to the browser. One process can have one figure, so each session gets a process of its
own. server.py starts it, and it ends by itself when nobody looks any more. viz is optional: pipeline[viz] brings it along.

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
from pathlib import Path

import numpy as np

ALONE = 20              # seconds without a page until it ends
FIRST = 120             # the same, until the first page has come
ADC_RATE = 1000         # about so many samples per second of the ADC are shown, because each needs a time in memory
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

SHOWN, LOCK = {}, threading.Lock()      # {path of the config: (process, port, theme)}
MISSING = 'viz is not installed here. Get it with: uv tool install "pipeline[viz] @ git+https://github.com/8Nero/pipeline.git"'

def show(path: Path, theme: str) -> str:
    """The address where viz shows this session. Starts it if it is not there yet, and comes back when it is."""
    if not find_spec('viz') or not find_spec('uvicorn'):
        raise ValueError(MISSING)
    with LOCK:
        process, port, was = SHOWN.get(path, (None, 0, ''))
        if process and process.poll() is None and was == theme:
            return f'http://127.0.0.1:{port}/'
    close(path)
    with LOCK:
        with socket() as free:
            free.bind(('127.0.0.1', 0))
            port = free.getsockname()[1]
        said = tempfile.TemporaryFile()
        process = subprocess.Popen([sys.executable, '-m', 'pipeline.gui.when', str(path.resolve()), '--port', str(port), '--theme', theme],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=said)
        SHOWN[path] = process, port, theme
    while process.poll() is None:
        with suppress(OSError):
            asked = HTTPConnection('127.0.0.1', port, timeout=2)
            asked.request('GET', '/')
            if asked.getresponse().status == 200:
                return f'http://127.0.0.1:{port}/'
        time.sleep(.1)
    said.seek(0)
    last = said.read().decode('utf-8', 'replace').strip().rpartition('\n')[2]
    raise ValueError(f'viz has ended. {last.partition(": ")[2] or last}')

def close(path: Path | None = None) -> None:
    """End viz for this session, or for all."""
    with LOCK:
        for one in [path] if path else [*SHOWN]:
            process, *_ = SHOWN.pop(one, (None,))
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

def session(run) -> tuple[dict, list]:
    """What viz shows of a run, by name, and how it is arranged. Leaves out what is not there yet."""
    import viz
    from ..status import has_step
    from . import look

    shown, plots = {}, []
    for name in run.probes:
        if name == look.ADC or name in run.off or not look.has_result(run, 'sync', name):
            continue
        folder = look.where(name, run.config)['local_output'] / name
        sync_map = np.load(folder / 'sync_map.npy')
        probe = made = look.probe_file(run, name)
        if made is not None:
            xy, shanks = np.asarray(made['contact_positions'], float), [int(k or 0) for k in made.get('shank_ids') or [0] * len(made['contact_positions'])]
            probe = viz.Probe(name, range(len(xy)), xy, shanks)
        eeg = read_eeg(folder, sync_map, len(xy) if made else 0, run.config.get('target_fs'))
        if eeg is not None:
            shown[f'{name} EEG'] = viz.Image(eeg, unit='counts', probe=probe, sort_by='row')
            plots.append(f'{name} EEG')
        if look.has_result(run, 'sort', name):
            units = read_units(run, name, sync_map)
            if units is not None:
                shown[f'{name} units'] = viz.Raster(units, probe=probe, sort_by='row', color_by='shank' if probe and len(set(shanks)) > 1 else None)
                plots.append(f'{name} units')
        shown[f'{name} sync'] = pulses(sync_map)
    if has_step(look.ADC, 'join') and (adc := read_adc(run)) is not None:
        shown['ADC'] = viz.Traces(adc, unit='counts', scale='independent')
        plots.append('ADC')
    if not plots:
        raise ValueError('There is nothing to see yet. The EEG comes with the join, and the units with the sort')
    return shown, plots

def read_eeg(folder: Path, sync_map: np.ndarray, channels: int, target: float | None):
    import pynapple as nap
    from ..decimation import is_decimated
    file, about = folder / 'eeg.dat', folder / 'concat/binary.json'
    if not file.exists() or not about.exists() or not target or not channels:
        return None
    fs = json.loads(about.read_text(encoding='utf-8'))['kwargs']['sampling_frequency']
    raw = folder / 'concat/traces_cached_seg0.raw'
    if raw.exists() and not is_decimated(file, raw.stat().st_size // channels // 2, channels, fs, target):       # made for another rate
        return None
    samples = np.memmap(file, '<i2', 'r').reshape(-1, channels)
    made = json.loads(next((folder / 'concat').glob('probe*.json')).read_text(encoding='utf-8'))['probes'][0]
    xy = np.asarray(made['contact_positions'], float)
    shanks = np.array([int(k or 0) for k in made.get('shank_ids') or [0] * channels])
    row = np.empty(channels, int)
    row[np.lexsort((xy[:, 0], -xy[:, 1], shanks))] = range(channels)      # one shank after the other, each from its top down
    return nap.TsdFrame(t=on_adc(sync_map, np.arange(len(samples)) * int(fs / target) / fs), d=samples, load_array=False,
                        metadata={'contact_id': np.arange(channels), 'row': row})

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

def pulses(sync_map: np.ndarray):
    import pynapple as nap
    return nap.Ts(np.unique(sync_map[1:-1, 1]))


# ── The figure in the browser ─────────────────────────────────

class Figure:
    """What the browser gets from this process: the pictures of viz, what it says, and a way to tell it something."""

    def __init__(self, viewer, shown: dict, port: int, light: bool):
        from rendercanvas.http import asgi
        self.page = PAGE.replace('BACKGROUND', '#ffffff' if light else '#0d0d0d').encode()
        self.bright, self.pale = ('#171717', '#d0d0d0') if light else ('#fee35b', '#454545')
        self.units = {name: one for name, one in shown.items() if name.endswith(' units')}
        self.viewer, self.pictures, self.hosts, self.listeners = viewer, asgi, [f'127.0.0.1:{port}'.encode(), f'localhost:{port}'.encode()], set()
        self.seen, self.marked = time.monotonic() + FIRST - ALONE, None
        viewer.on_change(self.tell)

    def tell(self, change: dict) -> None:
        said = {name: change[name] for name in ('time', 'playing', 'selection') if name in change}
        for listener in self.listeners if said else ():
            listener.put_nowait(said)

    def do(self, unit: list | None = None, time: float | None = None, span: float | None = None, sync: str | None = None) -> None:
        """unit: [name of the plot, number], with all others in gray, or [] for none. time: go there. sync: show the pulses of this probe"""
        if unit is not None:
            if self.marked:
                self.viewer.set_color(self.marked, by=self.units[self.marked].color_by)
            self.marked = None
            if unit and unit[1] in self.units[unit[0]].data.index:        # one that is not good is not in the plot
                self.viewer.set_color(unit[0], self.pale)
                self.viewer.set_color(unit[0], {unit[1]: self.bright})
                self.marked = unit[0]
        if sync is not None:
            self.viewer.show(f'{sync} sync')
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
    args = parser.parse_args()
    os.environ['RENDERCANVAS_BACKEND'] = 'http'         # before viz is there

    import uvicorn
    import viz
    from .. import runner
    from . import look

    shown, plots = session(look.look(args.config, runner.line()))
    viewer = viz.show(shown, theme=args.theme, layout=plots)
    figure = Figure(viewer, shown, args.port, args.theme == 'light')
    server = uvicorn.Server(uvicorn.Config(figure, host='127.0.0.1', port=args.port, log_level='warning'))

    async def serve():
        task = asyncio.create_task(server.serve())
        await asyncio.wait([task, asyncio.create_task(figure.until_alone())], return_when=asyncio.FIRST_COMPLETED)
        os._exit(0)         # nothing is open that has to be written
    asyncio.run(serve())


if __name__ == '__main__':
    main()
