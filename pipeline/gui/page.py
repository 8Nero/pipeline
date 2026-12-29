"""The page of the pipeline. It shows how every run is, and starts and stops them through the runner.

    gui                 set up sessions on the page. It keeps them itself, nobody has to write a config
    gui D:\\configs      show the runs of your own config files instead

It opens in the browser of this computer, and nobody can reach it from outside. The runs do not need it: they go on when
the page or this window is closed.

look.py finds out how a run is. tree.py, board.py and panels.py draw it, and draw.py brings the drawing onto the screen.
"""
import argparse
import asyncio
import getpass
import os
import socket
import subprocess
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import quote

from fastapi import Response
from loguru import logger
from nicegui import app, background_tasks, core, ui
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import runner
from ..status import ONLY_THERE
from ..utils import ADC, read_record, setup_logger, write_record
from . import board, configs, look, panels, tree
from .draw import draw, tag

HERE = Path(__file__).parent
FULL = 30           # seconds until everything is compared again, also if no status file has changed
PATIENCE = 5        # seconds until the page goes on without a server that does not answer
SEVERAL = 3         # seconds until the list of sessions is read again
SELDOM = ('copied', 'disk', 'moment', 'inputs')     # read from the server, so not again every second

# Threads of their own, so that a server that does not answer cannot stop the line, or the Stop button
LINE, LOOKS, RESULTS, SERVER, DEEDS = (ThreadPoolExecutor(many) for many in (1, 8, 8, 8, 2))


def notes() -> Path:
    """Where the page remembers the folder with the recordings. In a folder of its own, because every .json file in the folder
    of the runner is a run."""
    return runner.file(0, 'json').parent / 'page' / 'folders.json'

def home() -> Path:
    """Where the page keeps the sessions that were set up on it. The runner needs a config of each, but nobody has to see it."""
    return notes().with_name('sessions')

def memory() -> dict:
    return read_record(notes())

def remember(**values) -> None:
    write_record(notes(), memory() | values)

def in_words(exc: Exception) -> str:
    return f'{exc.strerror}: {exc.filename}' if isinstance(exc, OSError) and exc.strerror else str(exc)

def pick_folder(title: str, start: str) -> str:
    """Let the person choose a folder in a window of the system. A browser never tells where a folder is, but the page is always on
    the same computer. In a program of its own, because such a window has to be in the main thread. Nothing if they cancel."""
    start = next((str(place) for place in (Path(start), *Path(start).parents) if place.is_absolute() and place.is_dir()), str(Path.home()))
    command = ['osascript', '-e', PICK_MAC] if sys.platform == 'darwin' else [sys.executable, '-c', PICK]
    done = subprocess.run([*command, title, start], capture_output=True, stdin=subprocess.DEVNULL, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if done.returncode:
        logger.debug(done.stderr.decode('utf-8', 'replace'))
        raise RuntimeError("The window to choose a folder does not open here. Type or paste the folder instead")
    found = done.stdout.decode('utf-8').strip('\r\n')
    return str(Path(found)) if found else ''

PICK = """
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes('-topmost', True)       # or it would open behind the browser
print(filedialog.askdirectory(parent=root, title=sys.argv[1], initialdir=sys.argv[2], mustexist=True) or '')
"""
PICK_MAC = """
on run argv
    activate
    try
        return POSIX path of (choose folder with prompt (item 1 of argv) default location (POSIX file (item 2 of argv)))
    on error number -128
        return ""
    end try
end run
"""

def pattern() -> Path | None:
    """The latest config that can be read. A new session gets its settings."""
    return next((path for path in configs.find(Path.cwd()) if configs.value_of(path, 'run_name')), None)

async def aside(where: ThreadPoolExecutor, fn, *args):
    """Do something in a thread, so the page goes on."""
    def go():
        try:
            return fn(*args)
        except StopIteration as exc:        # nobody would ever hear of it, and this would wait for ever
            raise RuntimeError("Something is missing") from exc
    return await asyncio.get_running_loop().run_in_executor(where, go)


class Page:
    """What one browser window shows, and what its buttons do."""

    def __init__(self, path: Path | None):
        self.path = path                # the config on the screen, None for a new session
        self.run, self.line, self.runs = None, [], None     # runs: None until they are read
        self.open = {'probe': None, 'moment': None, 'step': None}
        self.zoom = 4
        self.view = 'run'               # the tab, as long as a session is open
        self.last = path                # the session to go back to from a new one
        self.folded = set()             # what is folded in the tree
        self.docked = memory().get('docked', True)     # whether the log below the plots is open
        self.only_wrong = False         # whether the tab with the logs shows only errors
        self.lying = memory().get('lying', False)     # whether a probe lies below the plots, or stands on the right
        self.adding = False             # whether the tree shows recordings that could be added
        self.listed, self.listing = 0, False       # when the list of sessions was read, and whether it is being read
        self.asks = None                # what needs a second click
        self.ripe = True                # whether a click can be meant for the question, and not for what was there before
        self.busy = ''                  # what it is doing for you just now
        self.making = False             # whether it is writing a new session
        self.typed = {}                 # {(config, setting): something} for a folder that you have typed and that has not answered yet
        self.refused = {}               # {(config, setting): (when, why)} for the last change of a setting, if it was not made
        self.starting = set()           # configs whose run starts as soon as their last change is there
        self.lock = asyncio.Lock()      # one after the other
        self.trouble = ''               # why the config cannot be read
        self.stumbled = 0               # how often in a row that was so
        self.message, self.wrong, self.said, self.timer = '', False, 0, None
        self.known, self.wanted = {}, set()
        self.past, self.future = [], []         # texts of the config, for undo and redo
        self.seen, self.waited = None, FULL
        self.turn = 0                   # what was read before the last change does not count any more
        self.going = {}                 # what is being read, and since when
        self.raw = memory().get('raw', '')      # the folder with the recordings
        self.fresh = None               # recordings that could be added
        self.away = ''                  # why their folder cannot be read
        self.own = Path.cwd() == home().resolve()     # whether the page keeps the sessions, or shows configs that someone wrote
        self.picked = set()             # paths of the recordings for a new session
        self.called = ''                # its name, if you have typed one
        self.usual = {}                 # the folders of the latest session, a new one gets the same
        self.places = {}                # those that you have typed instead
        self.unfit = {}                 # {setting: why this folder cannot be used}
        self.free = {}                  # {(name, folders): the name that a new session would get}
        self.picking = False            # whether the window to choose a folder is open
        self.dragged = None
        self.root = ui.element('div')

    # ── Reading ──────────────────────────────────────────────

    async def tick(self) -> None:
        """Every second: read what may have changed, and draw it."""
        self.waited += 1
        self.line = await aside(LINE, runner.line)
        if self.run:
            look.stand(self.run, self.line)
        work = {'run': self.read} if self.path else {}
        if self.runs is None or self.seen is None or time.monotonic() - self.listed > SEVERAL:
            self.soon(self.read_list())     # nobody waits for it, because one of them can be on a slow server
        if (self.adding or not self.path) and (self.fresh is None or self.waited % 10 == 0):
            work['fresh'] = self.read_fresh
        await self.together(work)
        wanted = [key for key in self.wanted if key[0] not in SELDOM or not self.waited]
        self.soon(self.together({key: partial(self.fetch, key, then_paint=True) for key in wanted if key[0] == 'copied'}))     # can take long
        await self.together({key: partial(self.fetch, key) for key in wanted if key[0] != 'copied'})
        self.paint()

    async def together(self, work: dict) -> None:
        """Read these side by side, but nothing twice at a time. What takes too long goes on in the background: if a server is
        switched off, it can take minutes until Windows says so."""
        keys = [(self.turn, key) for key in work]
        for key, fn in zip(keys, work.values()):
            if key not in self.going:
                self.going[key] = background_tasks.create(fn()), time.monotonic()
                self.going[key][0].add_done_callback(lambda _, key=key: self.going.pop(key))
        if keys:
            await asyncio.wait([self.going[key][0] for key in keys], timeout=PATIENCE)

    @property
    def late(self) -> bool:
        """Whether something for the screen takes too long. The size of a copy is read again now and then, and nobody waits for that."""
        return any(turn == self.turn and time.monotonic() - since > PATIENCE - .1
                   and (key[0] != 'copied' or key in self.wanted and self.known.get(key) is None)
                   for (turn, key), (_, since) in self.going.items())

    async def read_list(self) -> None:
        """All sessions for the tree. The new ones come first, and the others stay where they are, also if their config changes."""
        if self.listing:
            return
        self.listing, before = True, [run.path for run in self.runs or []]
        try:
            found = await aside(RESULTS, lambda: [look.glance(file, self.line) for file in configs.find(Path.cwd())])
        finally:
            self.listing = False
        first, self.listed = self.runs is None, time.monotonic()
        self.runs = sorted(found, key=lambda run: before.index(run.path) if run.path in before else -1)
        if first:       # later the next second brings it, or it could show a run that has ended with jobs that still run
            self.paint()

    async def read_fresh(self) -> None:
        turn, found = self.turn, await aside(RESULTS, self.others, self.run if self.path else None, self.raw)
        if turn == self.turn:
            self.fresh, self.raw, self.away, self.usual = found

    @staticmethod
    def others(run: look.Run | None, raw: str) -> tuple[list, str, str, dict]:
        """Recordings that could be added: to this session from the folders of its recordings, or to a new one from the folder raw.
        Also this folder, why it cannot be read, and the folders that the latest session writes to."""
        if run:
            mine = [session.path for session in run.sessions]
            return look.new_recordings(list(dict.fromkeys(str(Path(path).parent) for path in mine)), set(mine)), raw, '', {}
        known = [path for file in configs.find(Path.cwd()) for path in configs.value_of(file, 'session_paths') or []]
        raw = raw or (str(Path(known[0]).parent) if known else '')
        away = configs.wrong_folder(raw) if raw else ''
        like = pattern()
        usual = configs.written(configs.read(like)) if like else {}
        return look.new_recordings([raw], set(known)) if raw and not away else [], raw, away, \
            {name: usual.get(name) or '' for name in ('local_output', 'remote_output')}

    async def read(self) -> None:
        """How the run is. Compares everything only if a status file or the config has changed, or now and then."""
        turn, path, run, trouble = self.turn, self.path, self.run, ''
        try:
            now = await aside(LOOKS, look.signs, path, self.line)
            again = run is None or now != self.seen or self.waited > FULL
            if again:
                run = await aside(LOOKS, look.look, path, self.line)
            elif run.stands == 'running':
                await aside(LOOKS, look.set_times, run)
            if turn != self.turn:       # you have changed something meanwhile, or opened another session
                return
            if again:
                self.seen, self.waited = now, 0
            self.stumbled = 0
        except Exception as exc:
            if turn != self.turn:
                return
            self.stumbled += 1
            if run and self.stumbled < 3:       # a file can vanish while it is being read, or be half written
                return
            run, trouble = None, str(exc)       # the config is not right, or a folder cannot be reached
            if not isinstance(exc, OSError | ValueError):
                logger.exception("The page cannot show this run")
                trouble = f"This run cannot be shown. {type(exc).__name__}: {exc}"
        if run and self.run:
            for job, before in self.run.jobs.items():       # there is a new copy, so the size of the old one does not count
                if job[0] == 'copy' and job in run.jobs and run.jobs[job].record.get('started') != before.record.get('started'):
                    self.known.pop(('copied', job[1]), None)
        self.run, self.trouble = run, trouble
        if run:
            look.stand(run, self.line)      # the line has moved on while the run was read
            there = self.open['step']
            mine = [name for name in run.probes if there and (there[0], name) in run.jobs]
            if mine and there not in run.jobs:      # the probe of the open step was left out, or the step was off
                probe = self.open['probe'] if self.open['probe'] in mine else mine[0]
                self.open |= {'step': (there[0], probe), 'probe': self.open['probe'] and probe}
            elif self.open['step'] and there not in run.jobs:       # it is off now
                self.open['step'] = None
        if self.asks and self.asks[0] == 'replace' and self.asks[1] != self.in_the_way(run):
            self.asks = None                # you have changed the config meanwhile, in another window or in an editor

    def know(self, what: str, *args, near: bool = False):
        """Something for the screen that takes a moment. The first time it is None, and comes a little later.
        near: until then, show what was there before."""
        key = what, *args
        self.wanted.add(key)
        if key not in self.known:
            self.soon(self.together({key: partial(self.fetch, key, then_paint=True)}))
            self.known[key] = self.known.get(what) if near else None
        return self.known[key]

    @staticmethod
    def soon(work) -> None:
        background_tasks.create(work)

    async def fetch(self, key: tuple, then_paint: bool = False) -> None:
        what, *args = key
        turn, run = self.turn, self.run
        if run is None:
            return
        try:
            found = await aside(SERVER if what in SELDOM else RESULTS, look.ASK[what], run, *args)
        except Exception as exc:
            logger.opt(exception=True).debug(f"{key}: {exc}")
            found = {'why': f'This cannot be shown. {type(exc).__name__}: {exc}'} if what in ('probe', 'moment', 'inputs', 'disk') else None
        if turn == self.turn:
            self.known[key] = self.known[what] = found
            if then_paint:
                self.paint()

    def paint(self) -> None:
        """Bring everything onto the screen."""
        if self.root.is_deleted:
            return
        self.wanted.clear()
        style, reading = '', tag('section.board', tag('div.start', tag('p.wrong', self.trouble) if self.trouble else tag('p.note', 'Reading …')))
        if self.tab == 'create':
            parts = [board.preview(self), tag('aside', board.session_panel(self))]
        elif not self.run:
            parts = [reading]
        elif self.tab == 'settings':
            parts = panels.settings_page(self)
        elif self.tab == 'logs':
            parts = panels.logs_page(self)
        else:
            parts = [tag('div.mid', board.board(self), *panels.below(self)), panels.beside(self)]
            style = f'--flat:{panels.flat(self)}px'
        says = self.message or ('Waiting for the server …' if self.late else '')
        toast = tag(f'p.toast{".bad" if self.wrong and self.message else ""}', says, role='status', key='toast') if says else None
        draw(self.root, [tag(f'main.page.{self.tab}', board.top(self), board.tabs(self), tree.tree(self), *parts, toast, style=style)])

    # ── Small steps ──────────────────────────────────────────

    def say(self, text: str, wrong: bool = False) -> None:
        self.message, self.wrong, self.said = text, wrong, time.monotonic()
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
        self.asks = None        # the question was about how things are now
        if words:
            self.busy = words
            self.paint()        # also if something else has to end first
        async with self.lock:
            worked = True
            if words or not self.wrong or time.monotonic() - self.said > 3:     # so you can read it if you go on with another setting
                self.message = ''
            try:
                self.paint()
                await aside(DEEDS, fn, *args)
            except Exception as exc:
                if not isinstance(exc, OSError | ValueError | RuntimeError | LookupError | argparse.ArgumentError):
                    logger.exception("This did not work")
                self.say(in_words(exc), wrong=True)
                worked = False
            finally:
                self.busy = '' if words else self.busy
                self.seen, self.turn = None, self.turn + 1      # look at everything again
            await self.tick()
            return worked

    def escape(self, _) -> None:
        """The Escape key closes what you opened: first a question or the recordings to add, then the panels."""
        if self.asks or self.adding:
            self.asks, self.adding = None, False
        else:
            self.open = dict.fromkeys(self.open)
        self.paint()

    def show(self, path: Path | None) -> None:
        """Another session, or None for a new one."""
        self.path, self.run, self.seen, self.trouble, self.turn = path, None, None, '', self.turn + 1
        self.known, self.past, self.future, self.asks = {}, [], [], None
        self.adding, self.last = False, path or self.last
        self.fresh, self.free, self.open = None, {}, dict.fromkeys(self.open)
        self.name_it()
        self.paint()
        self.soon(self.tick())

    def name_it(self) -> None:
        """The address says which session it is, so it stays the same when the browser loads the page again."""
        with self.root:     # the button that was pressed can be gone by now
            ui.navigate.history.replace(f'/?run={quote(self.path.name)}' if self.path else '/')

    # ── The tabs and the tree ────────────────────────────────

    @property
    def tab(self) -> str:
        return self.view if self.path else 'create'

    def go_to(self, tab: str) -> None:
        """Another tab. From a new session, back to the one that was open before."""
        if tab == 'create':
            return self.show(None) if self.path else None
        self.view = tab
        if self.path is None:
            if self.runs is not None and self.last not in (there := [run.path for run in self.runs]):
                self.last = next(iter(there), None)
            return self.show(self.last) if self.last else None
        self.paint()

    def fold(self, key: str) -> None:
        self.folded ^= {key}
        self.paint()

    def fold_log(self, _=None) -> None:
        self.docked = not self.docked
        remember(docked=self.docked)
        self.paint()

    def set_wrong(self, only: bool) -> None:
        self.only_wrong = only
        self.paint()

    def ask(self, what) -> None:
        self.asks, self.ripe = what, False
        self.paint()
        asyncio.get_running_loop().call_later(.5, self.ripen)

    def ripen(self) -> None:
        self.ripe = True
        self.paint()

    # ── Panels ───────────────────────────────────────────────

    def close(self, kind: str) -> None:
        self.open[kind] = None
        self.paint()

    def close_all(self) -> None:
        """Pick the session itself."""
        self.open, self.asks = dict.fromkeys(self.open), None
        self.paint()

    def open_probe(self, probe: str) -> None:
        self.view = 'run'
        self.open |= {'probe': probe, 'step': None}
        self.asks = None
        self.paint()

    def turn_probe(self, _=None) -> None:
        self.lying = not self.lying
        remember(lying=self.lying)
        self.paint()
        with self.root:         # the button is a new one now, so the keyboard would be back at the top of the page
            ui.run_javascript("requestAnimationFrame(() => document.querySelector('.turn')?.focus())")

    def open_moment(self, path: str, at: float) -> None:
        """at: seconds from the start of the recording"""
        self.view = 'run'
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

    def open_step(self, step: str, probe: str) -> None:
        """What a job has made, or its log if that is what you are looking at. A sort is about the units on the probe, so both show."""
        self.view = 'logs' if self.view == 'logs' else 'run'
        self.open |= {'step': (step, probe), 'probe': probe if step == 'sort' else None}
        self.folded -= {'root', str(self.path), f'probe {probe}'}
        self.asks = None
        self.paint()

    def next_problem(self, _) -> None:
        cells = [(step, probe) for step, probe, _ in self.run.problems]
        here = cells.index(self.open['step']) + 1 if self.open['step'] in cells else 0
        self.open_step(*cells[here % len(cells)])

    async def open_path(self, path: Path) -> None:
        """Show a file or folder in the file manager. If it is not there yet, the folder around it."""
        path = await aside(RESULTS, lambda: next((place for place in (path, *path.parents) if os.path.exists(place)), None))
        if path is None:
            return self.say("This folder cannot be reached", wrong=True)
        if os.name == 'nt':
            os.startfile(path)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)], stderr=subprocess.DEVNULL)

    # ── The config ───────────────────────────────────────────

    def active(self) -> list[str]:
        """The folders of the runs that are in the line now."""
        return [run['output'][0] for run in self.line if run['state'] in ('waiting', 'running')]

    async def change(self, values, of: tuple | None = None) -> None:
        """Change the config. values: a function that gets the config as it is by then, and returns what is new in it.
        of: the config and its texts for undo and redo, if you may have opened another one meanwhile."""
        path, past, future = of or (self.path, self.past, self.future)

        def go():
            try:
                before = configs.read(path)
                after = configs.change(before, **values(configs.check(path)))
                if why := configs.wrong_paths(configs.written(after)):
                    raise ValueError(why)
                renamed = configs.written(after).get('run_name') != configs.written(before).get('run_name')
                if why := configs.shared(path, before, after, self.active(), renamed):
                    raise ValueError(why)
                if after != before:
                    configs.write(path, after, before)
                    past.append((before, after))
                    future.clear()
            except Exception as exc:
                self.refused[path, ''] = time.monotonic(), in_words(exc)
                raise
        await self.do('', go)

    async def undo(self, _) -> None:
        await self.do('', self.step, self.path, self.past, self.future, 0)

    async def redo(self, _) -> None:
        await self.do('', self.step, self.path, self.future, self.past, 1)

    def step(self, path: Path, source: list, target: list, which: int) -> None:
        """One change back or forth. Not if the file is different from how this page has left it."""
        if source:
            if why := configs.shared(path, source[-1][1 - which], source[-1][which], self.active(), renamed=False):
                raise ValueError(why)
            configs.write(path, source[-1][which], source[-1][1 - which])
            target.append(source.pop())

    async def set(self, name: str, value) -> None:
        """One setting from a panel. A folder has to be there. A server can take a while to say so, and until then the Stop button
        must work. What you have typed last counts, also if it answers first."""
        def values(config):
            return {name: value} | ({'copy_mode': 'newer'} if name == 'remote_output' and 'copy_mode' not in config else {})
        this = self.path, self.past, self.future
        self.typed[self.path, name] = mine = object()
        self.refused.pop((self.path, name), None)
        why = await aside(RESULTS, configs.wrong_folder, value) if value and name.endswith('_output') else ''
        if self.typed.get((this[0], name)) is not mine:
            return
        del self.typed[this[0], name]
        if why:
            self.refused[this[0], name] = time.monotonic(), why
            return self.say(why, wrong=True)
        await self.change(values, this)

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
        self.refused.pop((self.path, 'run_name'), None)
        why = configs.wrong_name(name)
        if name != self.run.name and any(job.state in ('done', 'out of date') for job in self.run.jobs.values()):
            why = f"The results are in a folder called {self.run.name}, so this session keeps its name"
        if why:
            self.refused[self.path, 'run_name'] = time.monotonic(), why
            return self.say(why, wrong=True)
        await self.change(lambda config: {'run_name': name})

    # ── A new session ────────────────────────────────────────

    @property
    def chosen(self) -> list[look.Session]:
        """The recordings for a new session that are picked, in the order of their time."""
        found = [session for _, sessions in self.fresh or [] for session in sessions if session.path in self.picked and not session.missing]
        return sorted(found, key=lambda session: (configs.time_of(session.path), session.path))

    def pick(self, sessions: list[look.Session]) -> None:
        """Take these recordings, or leave them out if all of them are taken already."""
        paths = {session.path for session in sessions if not session.missing}
        self.picked = self.picked - paths if paths <= self.picked else self.picked | paths
        self.paint()

    def call(self, name: str) -> None:
        self.called = name.lower().replace(' ', '_')        # as in load_config
        why = configs.wrong_name(self.called) if self.called else ''
        self.unfit = {key: value for key, value in self.unfit.items() if key != 'run_name'} | ({'run_name': why} if why else {})
        self.paint()

    def free_name(self, name: str) -> str:
        """The name that the new session gets if you ask for this one: the same, or one with a number if it is taken. Empty until that is
        known, because the folder for the copy can be on a slow server. create() looks again."""
        key = name, self.place_for('local_output'), self.place_for('remote_output')
        if key not in self.free:
            self.free[key] = ''
            self.soon(self.find_free(key))
        return self.free[key]

    async def find_free(self, key: tuple) -> None:
        name, *places = key
        with suppress(OSError, ValueError):
            self.free[key] = await aside(SERVER, configs.free_name, name, Path.cwd(), *[Path(place) for place in places if place])
            self.paint()

    def place_for(self, name: str) -> str:
        """Where a new session writes to: the folder that you have typed, or that of the latest session."""
        return self.places.get(name, self.usual.get(name, ''))

    async def set_place(self, name: str, folder: str) -> None:
        """A wrong folder stays in its field, so you can correct it, and the reason stands below it."""
        self.places[name] = folder       # at once, the next click may need it. create() looks again whether it is there
        self.unfit.pop(name, None)
        self.paint()
        why = await aside(RESULTS, configs.wrong_folder, folder) if folder else ''
        if why and self.places.get(name) == folder:
            self.unfit[name] = why
        self.paint()

    async def set_raw(self, folder: str) -> None:
        """Where the recordings are. Also a wrong folder stays in its field, and others() says why it is wrong."""
        self.raw, self.fresh, self.message, self.turn = folder, None, '', self.turn + 1
        self.picked = set()
        self.soon(self.tick())
        if not await aside(RESULTS, configs.wrong_folder, folder):
            remember(raw=folder)

    async def browse(self, title: str, start: str, then) -> None:
        """Choose a folder in a window of the system. then: gets the folder."""
        if self.picking:
            return self.say("The window to choose a folder is open already, maybe behind this one")
        self.picking = True
        try:
            folder = await aside(RESULTS, pick_folder, title, start)
        except (OSError, RuntimeError) as exc:
            return self.say(in_words(exc), wrong=True)
        finally:
            self.picking = False
        if folder:
            await then(folder)

    async def create(self, _=None) -> None:
        """Make a session of the recordings that are picked. All other settings are those of the latest one."""
        if self.making or not self.chosen:
            return
        made, sessions = [], [session.path for session in self.chosen]
        typed = {name: folder or None for name, folder in self.places.items()}

        def go():
            for folder in filter(None, typed.values()):
                if why := configs.wrong_folder(folder):
                    raise ValueError(why)
            made.append(configs.make(Path.cwd(), sessions, pattern(), self.called, **typed))
        self.making = True
        worked = await self.do('Creating', go)
        self.making = False
        if worked:
            self.picked, self.called, self.places, self.unfit, self.free = set(), '', {}, {}, {}
            if self.path is None:       # or else you have opened another one meanwhile
                self.view = 'run'
                self.show(made[0])

    async def forget(self, path: Path) -> None:
        """Take a session off the list. Its results stay, and so does what was set up, in a folder next to the others."""
        def go():
            if look.in_line(configs.value_of(path, 'local_output'), runner.line()).get('state') in ('waiting', 'running'):
                raise ValueError("This session is in the line. Stop it first")
            away = path.parent / 'removed'
            away.mkdir(exist_ok=True)
            path.replace(away / f'{path.stem} {time.strftime("%Y-%m-%d %H-%M-%S")}.yaml')
        if await self.do('Removing', go) and self.path == path:
            self.show(next(iter(await aside(RESULTS, configs.find, Path.cwd())), None))

    # ── The run ──────────────────────────────────────────────

    @staticmethod
    def in_the_way(run: look.Run | None) -> list:
        """The sorts that a run would replace, as in runner.add()."""
        return [['sort', probe] for probe in run.old_sorts] if run else []

    async def start(self, _=None, again: list | None = None) -> None:
        """Put the run in the line. A sort that does not fit the recordings any more, or is only on the server, needs a word
        from you. again: the sorts that you have agreed to replace."""
        if not (run := await self.settled()):
            return
        sorts = self.in_the_way(run)
        if sorts != (again or []):
            return self.question(run)
        if run.stands == 'done':
            return self.paint()
        await self.do('Starting', self.launch, run, again or [])

    def question(self, run: look.Run) -> None:
        """Ask about the sorts that are in the way. You may have opened another session meanwhile."""
        if run.path != self.path:
            return self.say(f'{run.name} did not start, because a sort is in the way', wrong=True)
        sorts = self.in_the_way(run)
        self.ask(('replace', sorts) if sorts else None)

    async def settled(self) -> look.Run | None:
        """The run on the screen as it is after your last change, which can still be on its way to a slow server. None if that
        change was not made, or if the run is about to start already."""
        path, clicked = self.path, time.monotonic()
        if self.busy or not self.run or path in self.starting:
            return None
        name = self.run.name
        self.starting.add(path)
        try:
            self.paint()
            while any(config == path for config, _ in self.typed) or self.lock.locked() \
                    or self.path == path and self.seen is None and not self.trouble:
                await asyncio.sleep(.1)
            when, why = max([self.refused.pop(key) for key in [*self.refused] if key[0] == path], default=(0, ''))
            if when > clicked - 1:      # you click on Start to leave a field, so the change can be refused just before that
                return self.say(f'{name} did not start. {why}', wrong=True)
            return self.run if self.path == path else await aside(LOOKS, look.look, path, self.line)
        except (OSError, ValueError) as exc:
            return self.say(f'{name} did not start. {in_words(exc)}', wrong=True)
        finally:
            self.starting.discard(path)
            self.paint()

    def launch(self, run: look.Run, again: list, probes: list[str] | None = None) -> None:
        place = run.place
        same = place and place['state'] in ('stopped', 'failed', 'broken off') and not (place['only'] or place['probes'] or probes)
        if same and not again and runner.file(place['number'], 'yaml').read_bytes() == run.path.read_bytes():
            number = runner.start(place['number'], again=[])        # so it knows what it has done already
            if self.path == runner.file(place['number'], 'yaml'):       # the copy of the runner has a new number too
                self.path = runner.file(number, 'yaml')
        else:
            runner.add(str(run.path), probes=probes, again=again)

    async def keep_both(self, _) -> None:
        """Leave the old results where they are, and go on under a new name, with a config of its own. The old config gets back
        what it said when the old sort was made, so its session looks as before."""
        past, made = self.past, []
        if not (run := await self.settled()) or not run.old_sorts:
            return
        places = [run.config[place].parent for place in ('local_output', 'remote_output') if run.config.get(place)]
        records = [run.jobs['sort', probe].record for probe in run.old_sorts if ('sort', probe) in run.jobs]
        old = next(([name for name, _ in record['recordings']] for record in records if record.get('recordings')), [])
        mine = [runner.file(one['number'], 'yaml') for one in reversed(self.line) if one['output'][0] == str(run.config['local_output'])]

        def go():
            text, name = configs.read(run.path), configs.free_name(run.name, Path.cwd(), *places)
            ran = next((file for file in mine if [Path(path).name for path in configs.value_of(file, 'session_paths') or []] == old), None)
            before = configs.read(ran) if ran else past[0][0] if past else text
            made.append(configs.write_new(Path.cwd() / f'{name}.yaml', configs.change(text, run_name=name)))
            configs.write(run.path, before, text)
            runner.add(str(made[0]), again=[])
        await self.do('Starting', go)
        if made and self.path == run.path:      # or else you have opened another one meanwhile
            self.show(made[0])

    def other_run(self) -> dict | None:
        """Another run that has the computer now or before this one."""
        mine = self.run.place.get('number')
        return next((run for run in self.line if run['state'] in ('running', 'waiting') and run['number'] != mine), None)

    async def open_other(self, _) -> None:
        """Its config, or the copy that the runner has if it is from another folder."""
        if other := self.other_run():
            mine = lambda path: configs.value_of(path, 'local_output') == Path(other['output'][0])
            self.show(await aside(RESULTS, lambda: next(filter(mine, configs.find(Path.cwd())), runner.file(other['number'], 'yaml'))))

    async def open_folder(self, _) -> None:
        await self.open_path(self.run.config['local_output'])

    async def stop(self, _) -> None:
        if not self.busy and self.run:
            await self.do('Stopping', runner.stop, self.run.place['number'])

    async def run_again(self, step: str, probe: str, again: list) -> None:
        """One job, and then what follows from it. again: what is made anew. Empty: only what is missing."""
        if not (run := await self.settled()):
            return
        if step != 'sort' and (probe in run.old_sorts or probe == ADC and {*run.old_sorts.values()} - {ONLY_THERE}):
            return self.question(run)
        await self.do('Starting', self.launch, run, again, [probe])


# ── Start ─────────────────────────────────────────────────────

PORTS = range(8101, 8110)
ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect width="16" height="16" rx="4" fill="#171717"/>'
        '<path d="M2 9h3l2-5 2 8 2-3h3" fill="none" stroke="#fee35b" stroke-width="1.6"/></svg>')

async def index(run: str = ''):
    """A browser window opens the page. run: the file name of the config to show, from the address."""
    ui.add_head_html('<link rel="stylesheet" href="/look/style.css">')
    ui.add_body_html('<script type="module" src="/look/page.js"></script>')
    there = await aside(RESULTS, configs.find, Path.cwd())
    page = Page(next((path for path in there if path.name == run), there[0] if there else None))
    page.paint()
    page.name_it()
    ui.on('escape', page.escape)        # from page.js
    ui.timer(1, page.tick)

def spikes(name: str):
    return Response(look.PICTURES.get(name, b''), media_type='image/png', headers={'Cache-Control': 'max-age=86400'})

def whose() -> bytes:
    """Tells apart the pages on one computer. Another person who is signed in has a page of their own."""
    return f'{getpass.getuser()} {Path.cwd().resolve()}'.encode()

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
    parser.add_argument('folder', nargs='?', help="show the config files in this folder. Without it: the sessions that were set up on the page")
    parser.add_argument('--no-browser', action='store_true', help="do not open the browser")
    args = parser.parse_args()
    setup_logger(debug=False)
    logger.remove()
    logger.add(sys.stderr, level='WARNING', enqueue=True)       # in Windows, a click into this window stops everyone who prints

    home().mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(args.folder or home())
    except OSError:
        parser.error(f"There is no folder {args.folder}")
    while not (starting := runner.lock(notes().with_name('starting.lock'))):    # two at once would take the same port
        time.sleep(.1)
    port, running = find_port()
    address = f'http://127.0.0.1:{port}'
    if running:
        print(f"The page is open already: {address}")
        if not args.no_browser:
            webbrowser.open(address)
        return
    only_this_computer(port)
    build()

    async def ready() -> None:
        """Say so as soon as the page answers."""
        while True:
            try:
                (await asyncio.open_connection('127.0.0.1', port))[1].close()
                break
            except OSError:
                await asyncio.sleep(.05)
        starting.close()
        print(f"The page is at {address}. Ctrl+C ends it, the runs go on.", flush=True)
        if not args.no_browser:
            await asyncio.to_thread(webbrowser.open, address)

    app.on_startup(lambda: background_tasks.create(ready()))
    try:        # the usual loop of Windows stops to listen after one broken connection
        ui.run(host='127.0.0.1', port=port, title='Pipeline', favicon=ICON, language='en-US', dark=None, show=False, reload=False,
               tailwind=False, reconnect_timeout=30, show_welcome_message=False, loop='asyncio:SelectorEventLoop',
               timeout_graceful_shutdown=1)
    except KeyboardInterrupt:
        pass
    logger.remove()     # its queue has semaphores, and macOS warns about them if they are still there
    os._exit(0)     # at once, or it would wait for a thread that waits for the server
