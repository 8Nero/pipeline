"""The page of the pipeline. It shows how every run is, and starts and stops them through the runner.

    gui                 for the configs in this folder
    gui D:\\configs      for the configs in another one

It opens in the browser of this computer, and nobody can reach it from outside. The runs do not need it: they go on when
the page or this window is closed.

look.py finds out how a run is, board.py and panels.py draw it, and draw.py brings the drawing onto the screen.
"""
import argparse
import asyncio
import getpass
import os
import socket
import subprocess
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from fastapi import Response
from loguru import logger
from nicegui import app, background_tasks, core, ui
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import runner
from ..utils import probe_label, read_record, setup_logger, write_record
from . import board, configs, look, panels
from .draw import draw, tag

HERE = Path(__file__).parent
FULL = 30           # seconds until everything is compared again, also if no status file has changed
LOOKS = ThreadPoolExecutor(1)       # the board and the results are read apart from each other, and never two boards at once
RESULTS = ThreadPoolExecutor(2)


def notes() -> Path:
    """Where the page remembers the folder with the configs and the one with the recordings. In a folder of its own, because
    every .json file in the folder of the runner is a run."""
    return runner.file(0, 'json').parent / 'page' / 'folders.json'

def memory() -> dict:
    return read_record(notes())

def remember(**values) -> None:
    write_record(notes(), memory() | values)

async def aside(where: ThreadPoolExecutor, fn, *args):
    """Do something in a thread, so the page goes on."""
    return await asyncio.get_running_loop().run_in_executor(where, fn, *args)


class Page:
    """What one browser window shows, and what its buttons do."""

    def __init__(self, path: Path | None):
        self.path = path                # the config on the screen, None for a new session
        self.run, self.line, self.runs = None, [], []
        self.open = {'probe': None, 'moment': None, 'step': None}
        self.zoom, self.face = 4, None
        self.listing = self.adding = False
        self.asks = None                # what needs a second click
        self.busy = ''                  # what it is doing for you just now
        self.lock = asyncio.Lock()      # one after the other
        self.trouble = ''               # why the config cannot be read
        self.stumbled = 0               # how often in a row that was so
        self.message, self.wrong, self.timer = '', False, None
        self.known, self.wanted = {}, set()
        self.past, self.future = [], []         # texts of the config, for undo and redo
        self.seen, self.waited = None, FULL
        self.raw = memory().get('raw', '')      # the folder with the recordings
        self.fresh = None               # recordings that could be added
        self.first = {'local_output': '', 'remote_output': ''}      # for the very first config
        self.dragged = None
        self.root = ui.element('div')

    # ── Reading ──────────────────────────────────────────────

    async def tick(self) -> None:
        """Every second: read what may have changed, and draw it."""
        path = self.path
        self.waited += 1
        self.line = await aside(LOOKS, runner.line)
        if path:
            await self.read(path)
        if self.listing or not path:
            self.runs = await aside(RESULTS, lambda: [look.glance(file, self.line) for file in configs.find(Path.cwd())])
        if (self.adding or not path) and (self.fresh is None or self.waited % 10 == 0):
            self.fresh = await aside(RESULTS, self.others)
        for key in list(self.wanted):
            await self.fetch(key)
        self.paint()

    def others(self) -> list:
        """Recordings that could be added: to this session from the folders of its recordings, or to a new one."""
        if self.path and self.run:
            mine = [session.path for session in self.run.sessions]
            return look.new_recordings(list(dict.fromkeys(str(Path(path).parent) for path in mine)), set(mine))
        known = [path for file in configs.find(Path.cwd()) for path in configs.value_of(file, 'session_paths') or []]
        self.raw = self.raw or (str(Path(known[0]).parent) if known else '')
        return look.new_recordings([self.raw], set(known)) if self.raw else []

    async def read(self, path: Path) -> None:
        """How the run is. Compares everything only if a status file or the config has changed, or now and then."""
        try:
            now = await aside(LOOKS, look.signs, path, self.line)
            if now != self.seen or self.waited > FULL:
                run = await aside(LOOKS, look.look, path, self.line)
                self.seen, self.waited = now, 0
            else:
                run = self.run
                if run and run.stands == 'running':
                    await aside(LOOKS, look.set_times, run)
            trouble, self.stumbled = '', 0
        except Exception as exc:
            self.stumbled += 1
            if self.run and self.stumbled < 3:      # a file can vanish while it is being read, or be half written
                return
            run, trouble = None, str(exc)           # the config is not right, or a folder cannot be reached
            if not isinstance(exc, OSError | ValueError):
                logger.exception("The page cannot show this run")
                trouble = f"This run cannot be shown. {type(exc).__name__}: {exc}"
        if path == self.path:       # you may have opened another one by now
            self.run, self.trouble = run, trouble

    def know(self, what: str, *args, near: bool = False):
        """Something for the screen that takes a moment. The first time it is None, and comes a little later.
        near: until then, show what was there before."""
        key = what, *args
        self.wanted.add(key)
        if key not in self.known:
            self.soon(self.fetch(key, then_paint=True))
            self.known[key] = self.known.get(what) if near else None
        return self.known[key]

    @staticmethod
    def soon(work) -> None:
        background_tasks.create(work)

    async def fetch(self, key: tuple, then_paint: bool = False) -> None:
        what, *args = key
        run = self.run
        if run is None:
            return
        try:
            found = await aside(RESULTS, look.ASK[what], run, *args)
        except Exception as exc:
            logger.opt(exception=True).debug(f"{key}: {exc}")
            found = {'why': f'This cannot be shown. {type(exc).__name__}: {exc}'} if what in ('probe', 'moment', 'inputs', 'disk') else None
        if run.path == self.path:
            self.known[key] = self.known[what] = found
            if then_paint:
                self.paint()

    def paint(self) -> None:
        """Bring everything onto the screen."""
        if self.root.is_deleted:
            return
        self.wanted.clear()
        if self.run:
            below = [board.board(self), panels.tray(self)]
        elif self.path:
            below = [tag('section.board', tag('div.start', tag('p.wrong', self.trouble) if self.trouble else tag('p.note', 'Reading …')))]
        else:
            below = [board.new_session(self)]
        toast = tag(f'p.toast{".bad" if self.wrong else ""}', self.message, role='status', key='toast') if self.message else None
        content = [board.top(self), *below, toast]
        draw(self.root, [tag('main.busy' if self.run and panels.opened(self) else 'main', *content)])

    # ── Small steps ──────────────────────────────────────────

    def say(self, text: str, wrong: bool = False) -> None:
        self.message, self.wrong = text, wrong
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.get_running_loop().call_later(12 if wrong else 5, self.hush)
        self.paint()

    def hush(self) -> None:
        self.message = ''
        self.paint()

    async def do(self, words: str, fn, *args):
        """Do something that takes a moment or can fail, one after the other. Returns whether it worked. words: what the page
        says meanwhile."""
        async with self.lock:
            self.busy, self.message, worked = words, '', True
            self.paint()
            try:
                await aside(RESULTS, fn, *args)
            except (OSError, ValueError, RuntimeError, LookupError, argparse.ArgumentError) as exc:
                self.say(f'{exc.strerror}: {exc.filename}' if isinstance(exc, OSError) and exc.strerror else str(exc), wrong=True)
                worked = False
            self.busy, self.seen = '', None     # look at everything again
            await self.tick()
            return worked

    def escape(self, _) -> None:
        """The Escape key closes what you opened: first a question or a list, then the panels."""
        if self.asks or self.listing or self.adding:
            self.asks, self.listing, self.adding = None, False, False
        else:
            self.open = dict.fromkeys(self.open)
        self.paint()

    def show(self, path: Path | None) -> None:
        """Another session, or None for a new one."""
        self.path, self.run, self.seen, self.trouble = path, None, None, ''
        self.known, self.past, self.future, self.asks = {}, [], [], None
        self.listing = self.adding = False
        self.fresh, self.open = None, dict.fromkeys(self.open)
        ui.navigate.history.replace(f'/?run={path.name}' if path else '/')
        self.paint()
        self.soon(self.tick())

    def open_list(self, _=None) -> None:
        self.listing = not self.listing
        self.paint()
        self.soon(self.tick())

    def ask(self, what) -> None:
        self.asks = what
        self.paint()

    # ── Panels ───────────────────────────────────────────────

    def close(self, kind: str) -> None:
        self.open[kind] = None
        self.paint()

    def open_probe(self, probe: str) -> None:
        self.open['probe'] = None if self.open['probe'] == probe else probe
        self.paint()

    def open_moment(self, path: str, at: float) -> None:
        """at: seconds from the start of the recording"""
        self.open['moment'] = path, round(at, 6)
        self.paint()

    @property
    def moment(self) -> tuple[int, float] | None:
        """The number of the recording that is open, and the time in it."""
        path, at = self.open['moment'] or (None, 0)
        return next(((i, at) for i, session in enumerate(self.run.sessions) if session.path == path), None)

    def set_zoom(self, zoom: float) -> None:
        self.zoom = zoom
        self.paint()

    def open_step(self, step: str, probe: str | None = None) -> None:
        """The header of a step opens it for the probe that needs you most, a cell for its own probe."""
        there = self.open['step']
        if probe is None:
            if there and there[0] == step:
                return self.close('step')
            jobs = {name: job for (one, name), job in self.run.jobs.items() if one == step}
            order = ['running', 'failed', 'out of date', 'stopped', 'done']
            probe = min(jobs, key=lambda name: order.index(jobs[name].state) if jobs[name].state in order else 9, default='')
        if not there or there[0] != step:
            self.face = None
        self.open['step'], self.asks = (step, probe), None
        self.paint()

    def set_face(self, face: str) -> None:
        self.face = face
        self.paint()

    def face_of(self, step: str, job) -> str:
        """Which side of a step shows: the one you chose, or else what fits: the settings before it runs, the log of a failure."""
        began = bool(job and job.state)
        if self.face == 'settings' and step in panels.SETTINGS or self.face in ('result', 'log') and began:
            return self.face
        if not began:
            return 'settings' if step in panels.SETTINGS else 'result'
        return 'log' if job.state == 'failed' else 'result'

    def next_problem(self, _) -> None:
        cells = [(step, probe) for step, probe, _ in self.run.problems]
        here = cells.index(self.open['step']) + 1 if self.open['step'] in cells else 0
        self.face = None
        self.open_step(*cells[here % len(cells)])

    def open_path(self, path: Path) -> None:
        """Show a file or folder in the file manager. If it is not there yet, the folder around it."""
        path = next(place for place in (path, *path.parents) if place.exists())
        if os.name == 'nt':
            os.startfile(path)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)], stderr=subprocess.DEVNULL)

    # ── The config ───────────────────────────────────────────

    async def change(self, values) -> None:
        """Change the config. values: a function that gets the config as it is by then, and returns what is new in it."""
        def go():
            before = configs.read(self.path)
            after = configs.change(before, **values(configs.check(self.path)))
            if after != before:
                configs.write(self.path, after, before)
                self.past.append((before, after))
                self.future.clear()
        await self.do('', go)

    async def undo(self, _) -> None:
        await self.do('', self.step, self.past, self.future, 0)

    async def redo(self, _) -> None:
        await self.do('', self.step, self.future, self.past, 1)

    def step(self, source: list, target: list, which: int) -> None:
        """One change back or forth. Not if the file is different from how this page has left it."""
        if source:
            configs.write(self.path, source[-1][which], source[-1][1 - which])
            target.append(source.pop())

    async def set(self, name: str, value) -> None:
        """One setting from a panel."""
        if name.endswith('_output') and value and (why := configs.wrong_folder(value)):
            return self.say(why, wrong=True)
        more = {'copy_mode': 'newer'} if name == 'remote_output' and 'copy_mode' not in self.run.config else {}
        await self.change(lambda config: {name: value, **more})

    def folder_of(self, name: str) -> str:
        """A folder just as it is written in the config."""
        return configs.written(self.run.text).get(name) or ''

    async def move(self, path: str, to) -> None:
        """Put a recording in another place. to: the recording that is there now, or how many places farther."""
        def values(config):
            paths = list(config['session_paths'])
            place = paths.index(to) if isinstance(to, str) else paths.index(path) + to
            paths.remove(path)
            paths.insert(max(place, 0), path)
            return {'session_paths': paths}
        await self.change(values)

    async def leave_out(self, path: str) -> None:
        await self.change(lambda config: {'session_paths': [other for other in config['session_paths'] if other != path]})

    def drag(self, path: str) -> None:
        self.dragged = path

    async def drop(self, path: str) -> None:
        dragged, self.dragged = self.dragged, None
        if dragged and dragged != path:
            await self.move(dragged, path)

    def add_recording(self, _) -> None:
        self.adding, self.fresh = not self.adding, None
        self.paint()
        self.soon(self.tick())

    async def add(self, path: str) -> None:
        """A new recording goes where its time belongs, if the names say when."""
        def values(config):
            paths = [other for other in config['session_paths'] if other != path]
            later = [i for i, other in enumerate(paths) if configs.time_of(other) > configs.time_of(path)]
            paths.insert(later[0] if later else len(paths), path)
            return {'session_paths': paths}
        self.adding = False
        await self.change(values)

    async def switch(self, probe: str, on: bool) -> None:
        def values(config):
            off = [name for name in config.get('probe_filter') or [] if name != probe]
            return {'probe_filter': off + [probe] * (not on) or None}
        await self.change(values)

    async def rename(self, name: str) -> None:
        name = name.lower().replace(' ', '_')        # as in load_config
        if why := configs.wrong_name(name):
            return self.say(why, wrong=True)
        await self.change(lambda config: {'run_name': name})

    async def make(self, sessions: list[str]) -> None:
        """A new session, with the settings of the latest one."""
        like, made = next(iter(configs.find(Path.cwd())), None), []
        values = {} if like else {name: folder or None for name, folder in self.first.items()}
        if await self.do('Saving', lambda: made.append(configs.make(Path.cwd(), sessions, like, **values))):
            self.show(made[0])

    async def set_raw(self, folder: str) -> None:
        """Where the recordings are."""
        if why := configs.wrong_folder(folder):
            return self.say(why, wrong=True)
        remember(raw=folder)
        self.raw, self.fresh, self.message = folder, None, ''
        await self.tick()

    def set_first(self, name: str, folder: str) -> None:
        why = configs.wrong_folder(folder) if folder else ''
        self.first[name] = '' if why else folder
        self.say(why, wrong=bool(why))

    async def set_folder(self, folder: str) -> None:
        """Where the configs are."""
        if why := configs.wrong_folder(folder):
            return self.say(why, wrong=True)

        def go():
            os.chdir(folder)
            remember(folder=str(Path.cwd()))
        if await self.do('Opening', go):
            self.show(next(iter(configs.find(Path.cwd())), None))

    # ── The run ──────────────────────────────────────────────

    async def start(self, _=None, again: list | None = None) -> None:
        """Put the run in the line. A sort that does not fit the recordings any more needs a word from you."""
        if self.busy:
            return
        sorts = [[step, probe] for (step, probe), job in self.run.jobs.items() if step == 'sort' and job.state == 'out of date']
        if sorts and again is None:
            return self.ask(('replace', sorts))
        self.asks = None
        await self.do('Starting', self.launch, again)

    def launch(self, again: list | None, probes: list[str] | None = None) -> None:
        place = self.run.place
        same = place and place['state'] in ('stopped', 'failed', 'broken off') and not (place['only'] or place['probes'] or probes)
        if same and not again and runner.file(place['number'], 'yaml').read_bytes() == self.path.read_bytes():
            runner.start(place['number'])       # so it knows what it has done already
        else:
            runner.add(str(self.path), probes=probes, again=again)

    async def keep_both(self, _) -> None:
        """Leave the old results where they are, and go on under a new name."""
        name = configs.free_name(self.run.name, Path.cwd(), self.run.config['local_output'].parent)
        self.asks = None
        await self.change(lambda config: {'run_name': name})
        if self.run and self.run.name == name:
            await self.start()

    def other_run(self) -> dict | None:
        """Another run that has the computer now or before this one."""
        mine = self.run.place.get('number')
        return next((run for run in self.line if run['state'] in ('running', 'waiting') and run['number'] != mine), None)

    def open_other(self, _) -> None:
        """Its config, or the copy that the runner has if it is from another folder."""
        if other := self.other_run():
            self.show(next((path for path in configs.find(Path.cwd()) if configs.value_of(path, 'local_output') == Path(other['output'][0])),
                           runner.file(other['number'], 'yaml')))

    def open_folder(self, _) -> None:
        self.open_path(self.run.config['local_output'])

    async def stop(self, _) -> None:
        if not self.busy:
            await self.do('Stopping', runner.stop, self.run.place['number'])

    async def run_again(self, step: str, probe: str) -> None:
        """One job, and then what follows from it."""
        if self.busy:
            return
        self.asks = None
        if await self.do('Starting', self.launch, [[step, probe]], [probe]):
            self.say(f'{probe_label(probe)} {step} runs again')


# ── Start ─────────────────────────────────────────────────────

PORTS = range(8101, 8110)
ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="4" fill="#15201a"/>'
        '<path d="M2 9h3l2-5 2 8 2-3h3" fill="none" stroke="#fee35b" stroke-width="1.6"/></svg>')

async def index(run: str = ''):
    """A browser window opens the page. run: the file name of the config to show, from the address."""
    ui.add_head_html('<link rel="stylesheet" href="/look/style.css">')
    ui.add_body_html('<script type="module" src="/look/page.js"></script>')
    there = await aside(RESULTS, configs.find, Path.cwd())
    page = Page(next((path for path in there if path.name == run), there[0] if there else None))
    page.paint()
    ui.on('escape', page.escape)        # from page.js
    ui.timer(1, page.tick)

def spikes(name: str):
    return Response(look.PICTURES.get(name, b''), media_type='image/png', headers={'Cache-Control': 'max-age=86400'})

def whose() -> bytes:
    """Tells apart the pages on one computer. Another person who is signed in has a page of their own."""
    return f'{getpass.getuser()} {Path.cwd()}'.encode()

def find_port() -> tuple[int, bool]:
    """A port that is free, or the one where the page of this folder runs already."""
    for port in PORTS:
        try:
            socket.create_server(('127.0.0.1', port)).close()
            return port, False
        except OSError:
            pass        # taken, but by whom?
        asked = HTTPConnection('127.0.0.1', port, timeout=1)
        try:
            asked.request('GET', '/folder')
            if asked.getresponse().read() == whose():
                return port, True
        except (OSError, HTTPException):
            pass        # by another program
        finally:
            asked.close()
    raise RuntimeError(f"No free port from {PORTS[0]} to {PORTS[-1]}")

def only_this_computer(port: int) -> None:
    """Answer only our own page. Without this, a website in the same browser could press its buttons."""
    names = ['127.0.0.1', 'localhost']
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=names)
    core.sio.eio.cors_allowed_origins = [f'http://{name}:{port}' for name in names]

    @app.middleware('http')
    async def not_in_a_frame(request, call_next):
        response = await call_next(request)
        response.headers['X-Frame-Options'] = 'DENY'
        return response

def build() -> None:
    """All addresses of the page."""
    app.add_static_files('/look', HERE, max_cache_age=0)        # or an update would keep the old look for an hour
    app.add_api_route('/spikes/{name}.png', spikes)
    app.add_api_route('/folder', lambda: Response(whose()))
    ui.page('/')(index)

def main():
    parser = argparse.ArgumentParser(prog='gui', description="The page of the pipeline, in the browser of this computer.")
    parser.add_argument('folder', nargs='?', help="the folder with the config files. Without it: this one, or the last one you used")
    parser.add_argument('--no-browser', action='store_true', help="do not open the browser")
    args = parser.parse_args()
    setup_logger(debug=False)

    try:
        os.chdir(args.folder or ('.' if configs.find(Path.cwd()) else memory().get('folder', '.')))
    except OSError:
        parser.error(f"There is no folder {args.folder or memory().get('folder')}")
    remember(folder=str(Path.cwd()))
    port, running = find_port()
    address = f'http://127.0.0.1:{port}'
    if running:
        print(f"The page is open already: {address}")
        if not args.no_browser:
            webbrowser.open(address)
        return
    only_this_computer(port)
    build()
    app.on_startup(lambda: print(f"The page is at {address}. Ctrl+C ends it, the runs go on.", flush=True))
    try:
        ui.run(host='127.0.0.1', port=port, title='Pipeline', favicon=ICON, language='en-US', dark=None, show=not args.no_browser,
               reload=False, tailwind=False, reconnect_timeout=30, show_welcome_message=False)
    except KeyboardInterrupt:
        pass
    os._exit(0)     # at once, or it would wait for a thread that waits for the server
