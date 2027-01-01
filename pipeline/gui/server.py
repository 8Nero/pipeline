"""The server of the page: it tells how every session is, and does what the buttons say.

    gui                 the sessions that were set up on the page. It keeps them itself, nobody has to write a config
    gui D:\\configs      the runs of your own config files instead

It answers only the browser of this computer. The runs do not need it: they go on when the page or this window is closed.

The page asks for the list of sessions and for the open one every now and then, and draws what it gets. So it can be closed and opened
at any time, and nothing here knows which session is open. view.py makes the words, look.py finds out how a run is.
"""
import argparse
import getpass
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import suppress
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from loguru import logger

from .. import runner
from ..utils import read_record, setup_logger, write_record
from . import configs, look, progress, view

HERE = Path(__file__).parent
FULL = 30           # seconds until everything is compared again, also if no status file has changed
SELDOM = 60         # seconds until a session that is only on the server is read again for the list
PATIENCE = 4        # seconds that the page waits for an answer. After that it shows what was there before, and says so
FOLDERS = ('raw', 'local_output', 'remote_output')


# ── What the page remembers ───────────────────────────────────

def notes() -> Path:
    """Where the page remembers the folders. In a folder of its own, because every .json file in the folder of the runner is a run."""
    return runner.file(0, 'json').parent / 'page' / 'folders.json'

def home() -> Path:
    """Where the page keeps the sessions that were set up on it. The runner needs a config of each, but nobody has to see it."""
    return notes().with_name('sessions')

def memory() -> dict:
    """The folders for new sessions. Someone with config files of their own can have others for each folder with such files."""
    said = read_record(notes())
    return said if Path.cwd() == home().resolve() else said.get(str(Path.cwd()), {})

def remember(**values) -> None:
    said, mine = read_record(notes()), memory() | values
    write_record(notes(), said | mine if Path.cwd() == home().resolve() else said | {str(Path.cwd()): mine})

def pattern() -> Path | None:
    """The latest config that can be read. A new session gets its settings."""
    return next((path for path in configs.find(Path.cwd()) if configs.value_of(path, 'run_name')), None)

def folders() -> dict:
    """Where the recordings are, and where the results of a new session go. As long as nobody has said so, as in the latest session."""
    said, like = memory(), pattern()
    last = configs.written(configs.read(like)) if like else {}
    raw = str(Path(last['session_paths'][0]).parent) if last.get('session_paths') else ''
    return {'raw': said.get('raw') or raw} | {name: said[name] if name in said else last.get(name) or '' for name in FOLDERS[1:]}


# ── Reading, without waiting for ever ─────────────────────────

class Reader:
    """Reads things in the background, each at most once at a time. If a server is switched off, it can take minutes until Windows says
    so. Until then the page gets what was there before, and everything else goes on."""

    def __init__(self):
        self.lock, self.going, self.known, self.turn = threading.Lock(), {}, {}, 0

    def forget(self) -> None:
        """What is being read now is from before a change, so it does not count any more."""
        with self.lock:
            self.turn += 1

    def read(self, key, fn) -> tuple:
        """Returns what fn gives, and whether that is from before because it takes too long now. An error is raised again."""
        with self.lock:
            turn = self.turn
            if (key, turn) not in self.going:
                self.going[key, turn] = ready = threading.Event()
                threading.Thread(target=self._go, args=(key, turn, fn, ready), daemon=True).start()
            ready = self.going[key, turn]
        late = not ready.wait(PATIENCE)
        found, trouble = self.known.get(key, (None, None))
        if trouble and not late:
            raise trouble
        return found, late

    def _go(self, key, turn, fn, ready) -> None:
        try:
            found = fn(), None
        except Exception as exc:
            if not isinstance(exc, OSError | ValueError | LookupError):
                logger.exception("The page cannot show this")
            found = None, exc
        with self.lock:
            if turn == self.turn:
                self.known[key] = found
            del self.going[key, turn]
        ready.set()

READER = Reader()
LOCKS, RUNS, AWAY, DRAFTS = {}, {}, {}, {}      # {id: lock}, {path: (signs, when, run)}, {path: (when, run)}, {id: paths of its recordings}

def lock_of(path: Path) -> threading.Lock:
    """Changes of one session are made one after the other, so a start waits for the folder that you have typed just before."""
    return LOCKS.setdefault(path, threading.Lock())


# ── Which session ─────────────────────────────────────────────
# The page calls a session by the name of its config. A run that someone has started in another folder is line:4, by its number in
# the line. New recordings that are in no session yet are new:..., they get a config as soon as you change or start something.

def path_of(name: str) -> Path:
    kind, _, rest = name.partition(':')
    if kind == 'line' and rest.isdigit() and (path := runner.file(rest, 'yaml')).exists():
        return path
    if kind == 'new':
        return draft(name)
    found = next((path for path in configs.find(Path.cwd()) if path.name == name), None)
    if found is None:
        raise FileNotFoundError("This session is not in the list any more")
    return found

def id_of(path: Path) -> str:
    return f'line:{path.stem}' if path.parent == runner.file(0, 'yaml').parent else path.name

def draft(name: str) -> Path:
    """The config that new recordings would get, in a folder that the list does not look at."""
    if name not in DRAFTS:
        raise FileNotFoundError("These recordings are not new any more")
    said = folders()
    if not said['local_output']:
        raise ValueError("Choose a folder for the results")
    _, text = configs.compose(Path.cwd(), DRAFTS[name], pattern(), **{place: said[place] or None for place in FOLDERS[1:]})
    path = notes().with_name('drafts') / f'{hashlib.sha256(name.encode()).hexdigest()[:16]}.yaml'
    if not path.exists() or configs.read(path) != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode('utf-8'))
    return path

def settle(name: str) -> Path:
    """The config of a session that is about to be changed or started. New recordings become a session now."""
    path = path_of(name)
    if not name.startswith('new:'):
        return path
    made = configs.write_new(Path.cwd() / f"{configs.written(configs.read(path))['run_name']}.yaml", configs.read(path))
    path.unlink()
    DRAFTS.pop(name, None)
    return made


# ── What the page asks for ────────────────────────────────────

def sessions() -> dict:
    """The list: every session, every run in the line from elsewhere, and new recordings by animal and day. The latest first."""
    line, said = runner.line(), folders()
    files = configs.find(Path.cwd())
    runs = [(id_of(path), glance(path, line)) for path in files]
    mine = {str(run.config['local_output']) for _, run in runs if run.config}
    runs += [(f'line:{one["number"]}', glance(runner.file(one['number'], 'yaml'), line)) for one in line
             if one['state'] in ('waiting', 'running') and one['output'][0] not in mine]
    found = [{'id': name, **view.line_of(open_run(run, line)), 'day': day_of(run)} for name, run in runs]

    known = {path for _, run in runs for path in run.config.get('session_paths', [])}
    away = configs.wrong_folder(said['raw']) if said['raw'] else ''
    new = look.new_recordings([said['raw']], known) if said['raw'] and not away else []
    fresh = {f'new:{key}': paths for key, recordings in new if (paths := [one.path for one in recordings if not one.missing])}
    for name, paths in fresh.items():
        found.append({'id': name, 'name': configs.new_name(paths), 'tone': 'new', 'says': 'new', 'counts': [], 'day': configs.day_of(paths[0])})
    DRAFTS.update(fresh)
    for name in DRAFTS.keys() - fresh.keys():
        DRAFTS.pop(name, None)
    loose = [{'path': one.path, 'name': Path(one.path).name, 'missing': one.missing} for _, recordings in new for one in recordings]
    return {'sessions': sorted(found, key=lambda one: (one['day'], one['name']), reverse=True), 'loose': loose, 'folders': said, 'away': away,
            'ready': bool(said['local_output'])}

def glance(path: Path, line: list[dict]) -> look.Run:
    """What the list says about a session. One that is only on the server does not change every second, and there can be many."""
    when, run = AWAY.get(path, (0, None))
    if run and time.monotonic() - when < SELDOM and run.text == str(look.stamp(path)) and not look.in_line(run.config['local_output'], line):
        return run
    run = look.glance(path, line)
    if run.config and not run.config['local_output'].is_dir() and run.jobs:
        run.text = str(look.stamp(path))
        AWAY[path] = time.monotonic(), run
    return run

def open_run(run: look.Run, line: list[dict]) -> look.Run:
    """Only for the one that is running, the list also says how long it still takes."""
    return look_at(run.path, line) if run.stands == 'running' else run

def day_of(run: look.Run) -> str:
    """The day of its first recording, or else that of its config."""
    first = next(iter(run.config.get('session_paths') or []), '')
    return configs.day_of(first) or time.strftime('%Y-%m-%d', time.localtime(run.path.stat().st_mtime))

def look_at(path: Path, line: list[dict]) -> look.Run:
    """How a run is. Compares everything only if a status file or the config has changed, or now and then."""
    now = look.signs(path, line)
    signs, when, run = RUNS.get(path, (None, 0, None))
    if run is None or signs != now or time.monotonic() - when > FULL:
        try:
            run = look.look(path, line)
        except OSError:         # a file can vanish while it is being read, or be half written
            time.sleep(.2)
            run = look.look(path, line)
        RUNS[path] = now, time.monotonic(), run
    elif run.stands == 'running':
        look.set_times(run)
    look.stand(run, line)
    return run

def session(of: str) -> dict:
    """Everything about the open session, apart from the pictures of its probes."""
    line = runner.line()
    run = look_at(path_of(of), line)
    said = configs.written(run.text)
    keeps = [job.state for job in run.jobs.values() if job.state in ('done', 'out of date')]
    return {'id': of, 'fresh': of.startswith('new:'), **view.whole(run, line), 'settings': {
        'run_name': run.name, 'keeps_name': bool(keeps), 'local_output': said.get('local_output') or '', 'remote_output': said.get('remote_output') or '',
        'target_fs': said.get('target_fs'), 'per_shank': bool(said.get('per_shank')), 'copy_mode': said.get('copy_mode', 'newer'),
        'copy_joined': said.get('copy_joined', True)}}

def probe(of: str, probe: str) -> dict:
    return look.probe(look_at(path_of(of), runner.line()), probe)

def replay(of: str, probe: str) -> dict:
    return look.replay(look_at(path_of(of), runner.line()), probe)

def unit(of: str, probe: str, unit: str, folder: str) -> dict:
    return look.unit(look_at(path_of(of), runner.line()), probe, int(unit), int(folder))

def clock(of: str, probe: str) -> dict:
    """How the pulses of a probe land, and whether there is a plot over time."""
    run = look_at(path_of(of), runner.line())
    return {'recordings': look.clock(run, probe), 'plot': drift_plot(run, probe).exists()}

def drift_plot(run: look.Run, probe: str) -> Path:
    """The picture that the sync has made."""
    if probe not in run.probes:
        raise LookupError(f"There is no {probe}")
    return look.where(probe, run.config)['local_output'] / probe / 'sync_drift.png'

def space(of: str) -> list[str]:
    return view.space(look_at(path_of(of), runner.line()))

def log(of: str, probe: str = '') -> list[dict]:
    """The log of the last run, or everything about one probe with the lines of Kilosort."""
    config = look_at(path_of(of), runner.line()).config
    if not probe:
        return [{'step': '', 'lines': [[at, f'{who} {step}'.strip(), text, wrong] for at, who, step, text, wrong in progress.run_log(config)]}]
    return [{'step': step, 'lines': [[at, '', text, wrong] for at, text, wrong in lines]}
            for step in look.STEPS if look.has_step(probe, step) and (lines := progress.job_log(step, probe, config))]


# ── What the buttons do ───────────────────────────────────────

def active() -> list[str]:
    """The folders of the runs that are in the line now."""
    return [run['output'][0] for run in runner.line() if run['state'] in ('waiting', 'running')]

def change(path: Path, values) -> None:
    """Change a config. values: gets the config as it is now, and returns what is new in it."""
    if str(configs.value_of(path, 'local_output')) in active():
        raise ValueError("This session is in the line. Stop it first")
    before = configs.read(path)
    after = configs.change(before, **values(configs.check(path)))
    if why := configs.wrong_paths(configs.written(after)):
        raise ValueError(why)
    renamed = configs.written(after).get('run_name') != configs.written(before).get('run_name')
    if why := configs.shared(path, before, after, active(), renamed):
        raise ValueError(why)
    if after != before:
        configs.write(path, after, before)

def set_one(path: Path, name: str, value) -> None:
    """One setting. A folder has to be there, and a session with results keeps its name."""
    if name not in ('run_name', 'local_output', 'remote_output', 'target_fs', 'per_shank', 'copy_mode', 'copy_joined'):
        raise ValueError(f"There is no setting {name}")
    if name == 'run_name':
        value = value.lower().replace(' ', '_')        # as in load_config
        run = look.look(path, runner.line())
        if value != run.name and any(job.state in ('done', 'out of date') for job in run.jobs.values()):
            raise ValueError(f"The results are in a folder called {run.name}, so this session keeps its name")
        if why := configs.wrong_name(value):
            raise ValueError(why)
    if name.endswith('_output'):
        if why := configs.wrong_folder(value) if value else 'The results need a folder' if name == 'local_output' else '':
            raise ValueError(why)
        value = value or None
    change(path, lambda config: {name: value} | ({'copy_mode': 'newer'} if name == 'remote_output' and 'copy_mode' not in config else {}))

def take(path: Path, recording: str, to=None) -> None:
    """Leave out a recording, add one where its time belongs (to: 'time'), or put it in another place (to: a number)."""
    def values(config):
        paths = [other for other in config['session_paths'] if other != recording]
        if to is None:
            if not paths:
                raise ValueError("A session needs a recording. You can remove the session in its settings")
            return {'session_paths': paths}
        later = [i for i, other in enumerate(paths) if configs.time_of(other) > configs.time_of(recording)]
        paths.insert((later[0] if later else len(paths)) if to == 'time' else max(int(to), 0), recording)
        return {'session_paths': paths}
    change(path, values)

def switch(path: Path, probe: str, on: bool) -> None:
    """Leave out a probe, or take it along again."""
    def values(config):
        off = [name for name in config.get('probe_filter') or [] if name != probe]
        return {'probe_filter': off + [probe] * (not on) or None}
    change(path, values)

def start(path: Path, replace: list | None = None) -> dict:
    """Put a run in the line. A sort that does not fit the recordings any more, or is only on the server, needs a word from you.
    replace: the sorts that you have agreed to replace."""
    run = look.look(path, runner.line())
    if run.stands in ('waiting', 'running'):
        raise ValueError(f"{run.name} is in the line already")
    if bad := view.bad_recording(run):
        raise ValueError(f"{bad.name} cannot be used. {bad.missing}")
    sorts = [['sort', probe] for probe in run.old_sorts]
    if sorts != (replace or []):        # also if the answer was about others than those that are in the way now
        return {'question': view.question(run)} if sorts else {}
    return {} if run.stands == 'done' else {'id': id_of(launch(run, sorts))}

def sort_again(path: Path, probe: str, sure: bool = False) -> dict:
    """Sort one probe again, and what follows from it. The old sort goes, so this also needs a word from you."""
    run = look.look(path, runner.line())
    if run.stands in ('waiting', 'running'):
        raise ValueError(f"{run.name} is in the line already")
    if not sure:
        there = probe in run.elsewhere
        return {'question': {'title': f'Sort {view.probe_label(probe)} again?', 'text': 'This replaces its sort on the server. The server keeps it in the folder old_sorts.'
                             if there else 'This replaces its sort, with your work in phy.', 'again': probe}}
    return {'id': id_of(launch(run, [['sort', probe]], [probe]))}

def launch(run: look.Run, again: list, probes: list[str] | None = None) -> Path:
    """Start a run, or let one go on that was broken off, so it knows what it has done already. Returns its config: the copy of the
    runner has a new number."""
    place = run.place
    same = place and place['state'] in ('stopped', 'failed', 'broken off') and not (place['only'] or place['probes'] or probes)
    if same and not again and runner.file(place['number'], 'yaml').read_bytes() == run.path.read_bytes():
        number = runner.start(place['number'], again=[])
        return runner.file(number, 'yaml') if run.path == runner.file(place['number'], 'yaml') else run.path
    runner.add(str(run.path), probes=probes, again=again)
    return run.path

def keep_both(path: Path) -> dict:
    """Leave the old results where they are, and go on under a new name, with a config of its own. The old config gets back the
    recordings that the old sort was made from, so its session looks as before."""
    run = look.look(path, runner.line())
    if not run.old_sorts:
        return {}
    places = [run.config[place].parent for place in ('local_output', 'remote_output') if run.config.get(place)]
    text, name = configs.read(path), configs.free_name(run.name, Path.cwd(), *places)
    made = configs.write_new(Path.cwd() / f'{name}.yaml', configs.change(text, run_name=name))
    if old := before(run):
        configs.write(path, old, text)
    runner.add(str(made), again=[])
    return {'id': made.name}

def before(run: look.Run) -> str:
    """What the config of a run said when its old sort was made: as the runner has copied it, or else with the recordings that the sort
    names, if they are still there."""
    records = [run.jobs['sort', probe].record for probe in run.old_sorts if ('sort', probe) in run.jobs]
    old = next(([name for name, _ in record['recordings']] for record in records if record.get('recordings')), [])
    for one in reversed(runner.line()):
        file = runner.file(one['number'], 'yaml')
        if old and one['output'][0] == str(run.config['local_output']) and [Path(path).name for path in configs.value_of(file, 'session_paths') or []] == old:
            return configs.read(file)
    now = [Path(path) for path in run.config['session_paths']]
    places = {path.parent for path in now}
    there = [next((str(path) for path in [*now, *(place / name for place in places)] if path.name == name and path.is_dir()), None) for name in old]
    return configs.change(run.text, session_paths=there) if old and None not in there else ''

def stop(path: Path) -> None:
    place = look.in_line(configs.value_of(path, 'local_output'), runner.line())
    if place.get('state') not in ('waiting', 'running'):
        raise ValueError("This session is not in the line any more")
    runner.stop(place['number'])

def remove(path: Path) -> None:
    """Take a session off the list. Its results stay, and so does what was set up, in a folder next to the others."""
    if str(configs.value_of(path, 'local_output')) in active():
        raise ValueError("This session is in the line. Stop it first")
    away = path.parent / 'removed'
    away.mkdir(exist_ok=True)
    path.replace(away / f'{path.stem} {time.strftime("%Y-%m-%d %H-%M-%S")}.yaml')

def set_folders(**said) -> None:
    for name, folder in said.items():
        if name not in FOLDERS:
            raise ValueError(f"There is no folder {name}")
        if why := configs.wrong_folder(folder) if folder else 'The results need a folder' if name == 'local_output' else '':
            raise ValueError(why)
    remember(**said)

def open_folder(path: Path) -> None:
    """Show the results in the file manager. If they are not there yet, or only on the server, the nearest folder that is there."""
    config = configs.check(path)
    places = [config['local_output'], *([config['remote_output']] if config.get('remote_output') else []), *config['local_output'].parents]
    place = next((place for place in places if os.path.isdir(place)), None)
    if place is None:
        raise ValueError("This folder cannot be reached")
    if os.name == 'nt':
        os.startfile(place)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(place)], stderr=subprocess.DEVNULL)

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

CHANGES = {'set': set_one, 'recording': take, 'probe': switch, 'start': start, 'again': sort_again, 'both': keep_both, 'remove': remove}

def do(verb: str, of: str = '', **said) -> dict:
    """One click. of: the session that it is about. Returns {'id': ...} if the session has another name now, and {'question': ...} if it needs a word from you first."""
    if verb == 'folders':
        set_folders(**said)
    elif verb == 'browse':
        return {'folder': pick_folder(said['title'], said['start'])}
    elif verb == 'open':
        open_folder(path_of(of))
    elif verb == 'stop':        # does not wait for anything
        stop(path_of(of))
    elif verb in CHANGES:
        path = settle(of)
        with lock_of(path):
            try:
                found = CHANGES[verb](path, **said) or {}
            except (OSError, ValueError, RuntimeError, LookupError, argparse.ArgumentError) as exc:
                raise Refused(in_words(exc), id_of(path)) from exc       # it can be a session by now, although this did not work
            finally:
                RUNS.pop(path, None)
        return {'id': id_of(path)} | found
    else:
        raise ValueError(f"There is no {verb}")
    return {}

class Refused(ValueError):
    """Why something was not done, and the name of the session."""

def in_words(exc: BaseException) -> str:
    return f'{exc.strerror}: {exc.filename}' if isinstance(exc, OSError) and exc.strerror else str(exc.args[0] if isinstance(exc, KeyError) else exc)


# ── The server ────────────────────────────────────────────────

ASK = {'sessions': sessions, 'session': session, 'probe': probe, 'replay': replay, 'unit': unit, 'clock': clock, 'space': space, 'log': log}
KINDS = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.woff2': 'font/woff2',
         '.svg': 'image/svg+xml'}
FILES = {'/': 'page.html'} | {f'/{name}': name for name in ('page.js', 'draw.js', 'probe.js', 'plots.js', 'replay.js', 'style.css', 'archivo.woff2', 'icon.svg')}

class Answer(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'       # keeps the connection, so a question every second costs nothing

    def log_message(self, *args) -> None:
        pass

    def allowed(self) -> bool:
        """Answer only our own page. Without this, a website in the same browser could press its buttons."""
        port = self.server.server_address[1]
        names = [f'{name}:{port}' for name in ('127.0.0.1', 'localhost')]
        origin = self.headers.get('Origin')
        return self.headers.get('Host') in names and (origin is None or origin in [f'http://{name}' for name in names])

    def send(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        for name, value in {'Content-Type': kind, 'Content-Length': len(body), 'Cache-Control': 'no-cache', 'X-Frame-Options': 'DENY',
                            'X-Content-Type-Options': 'nosniff', 'Content-Security-Policy': "default-src 'self'"}.items():
            self.send_header(name, str(value))
        self.end_headers()
        with suppress(ConnectionError):     # the page was closed meanwhile
            self.wfile.write(body)

    def tell(self, status: int, found) -> None:
        self.send(status, 'application/json', json.dumps(found).encode())

    def do_GET(self) -> None:
        where = urlsplit(self.path)
        what, said = where.path[1:], {key: values[0] for key, values in parse_qs(where.query).items()}
        if not self.allowed():
            return self.tell(403, {'error': 'Only this computer'})
        if where.path in FILES:
            return self.send(200, KINDS[Path(FILES[where.path]).suffix], (HERE / FILES[where.path]).read_bytes())
        if what == 'folder':
            return self.send(200, 'text/plain', whose())
        if what == 'drift.png':
            return self.picture(said.get('of', ''), said.get('probe', ''))
        if what not in ASK:
            return self.tell(404, {'error': 'Not here'})
        try:
            found, late = READER.read((what, *said.values()), lambda: ASK[what](**said))
            self.tell(200, {'found': found, 'late': late})
        except Exception as exc:
            self.tell(200, {'error': in_words(exc), 'late': False})

    def picture(self, of: str, probe: str) -> None:
        try:
            self.send(200, 'image/png', drift_plot(look_at(path_of(of), runner.line()), probe).read_bytes())
        except (OSError, ValueError, LookupError) as exc:
            self.tell(404, {'error': in_words(exc)})

    def do_POST(self) -> None:
        size = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(size)
        if not self.allowed() or self.headers.get('Content-Type') != 'application/json':
            return self.tell(403, {'error': 'Only this computer'})
        try:
            found = do(self.path[1:], **json.loads(body))
        except Refused as exc:
            found = {'error': exc.args[0], 'id': exc.args[1]}
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            found = {'error': in_words(exc)}
        except Exception as exc:
            logger.exception("This did not work")
            found = {'error': f'{type(exc).__name__}: {exc}'}
        READER.forget()
        self.tell(200, found)


# ── Start ─────────────────────────────────────────────────────

PORTS = range(8101, 8110)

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

def serve(port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(('127.0.0.1', port), Answer)
    server.daemon_threads = True        # or it would wait for one that waits for a server
    return server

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
        print(f"The page is open already: {address}", flush=True)
    else:
        server = serve(port)        # from here on, whoever asks gets an answer
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"The page is at {address}. Ctrl+C ends it, the runs go on.", flush=True)
    starting.close()
    if not args.no_browser:
        webbrowser.open(address)
    with suppress(KeyboardInterrupt):
        while not running:
            time.sleep(3600)
    logger.remove()     # its queue has semaphores, and macOS warns about them if they are still there
    os._exit(0)         # at once, or it would wait for a thread that waits for the server
