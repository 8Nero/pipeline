"""The config files: find them, change one setting, and make the one of a new session.

A config belongs to the person who wrote it. So only the text of that one setting changes, and comments and order stay.
Afterwards the whole text is read again. If it does not say exactly what it should, nothing is written.
"""
import difflib
import locale
import os
import re
import shutil
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import yaml

from ..utils import load_config, patiently

NEW = """\
run_name: ''
session_paths:
  - ''
# Folder for the results on this computer
local_output: ''
# Folder on the server for a copy, or nothing
remote_output:
copy_mode: 'newer'      # copies only what is new
copy_joined: True       # False: the joined recordings of the probes stay on this computer
target_fs: 1250.0       # samples per second in eeg.dat
per_shank: False        # True: one sort for each shank
verbose: True
overwrite: False
job_kwargs:
  n_jobs: 4
  chunk_duration: '2s'
  progress_bar: True
  mp_context: 'spawn'
"""
SETTINGS = {*yaml.safe_load(NEW), 'probe_filter', 'openblas_threads'}
QUOTES = r"a path with \ in it needs single quotes, like 'D:\data'"
MISTAKE = "this line or one above it is not written right. Look at its quotes, its colon and the spaces in front"
BY_HAND = "This config is written in a way that can only be changed in an editor"
DAY = re.compile(r'(\d{4})-(\d\d)-(\d\d)(?:[_ T](\d\d)-(\d\d)-(\d\d))?')       # in the name that Open Ephys gives a session


# ── Read and write ────────────────────────────────────────────

def read(path: Path) -> str:
    """The text of a config, with its line ends as they are."""
    return patiently(path.read_bytes).decode('utf-8')

def write(path: Path, text: str, before: str) -> None:
    """Replace a config. Stops if someone else has changed it since it was read."""
    path = path.resolve()       # a link stays a link
    if read(path) != before:
        raise ValueError(f"{path.name} was changed in another program just now. Nothing was saved")
    part_file = path.with_name(path.name + '.part')
    try:
        part_file.write_bytes(text.encode('utf-8'))
        shutil.copymode(path, part_file)
        patiently(lambda: part_file.replace(path))
    except PermissionError:
        part_file.unlink(missing_ok=True)
        raise ValueError(f"{path.name} is open in another program, or it is read-only. Nothing was saved") from None

def write_new(path: Path, text: str) -> Path:
    """Write a config that is not there yet."""
    text = text.encode('utf-8')     # before the file is there, so a mistake leaves no empty one
    with open(path, 'xb') as file:
        file.write(text)
    return path

def change(text: str, **values) -> str:
    """The text of a config with other values: None, True, a number, a text or a list of texts."""
    wanted = written(text) | values
    for name, value in values.items():
        if value != written(text).get(name) or name not in written(text):
            text = put(text, name, value)
    if written(text) != wanted:
        raise ValueError(BY_HAND)
    return text

def put(text: str, name: str, value) -> str:
    root = yaml.compose(text)
    old = next((node for key, node in root.value if key.value == name), None) if root else None
    end = '\r\n' if '\r\n' in text else '\n'
    if old is None:         # not there yet
        return text.rstrip('\r\n') + f'{end}{name}: {word(value)}{end}'
    start, stop = old.start_mark.index, old.end_mark.index
    if not isinstance(old, yaml.SequenceNode) or old.flow_style:
        if '\n' in text[start:stop]:
            raise ValueError(BY_HAND)       # there can be comments in between
        space = ' ' * (text[start - 1] == ':')      # there was nothing after the colon
        return text[:start] + space + word(value) + text[stop:]
    if not isinstance(value, list | None):
        raise ValueError(BY_HAND)
    return put_list(text, old, value or [], end)

def put_list(text: str, old: yaml.SequenceNode, items: list[str], end: str) -> str:
    """A list with a line for each item. An item that stays keeps its line, and the comments between them stay where they are."""
    lines = text.splitlines(keepends=True)
    there = {item.value: item.start_mark.line for item in old.value}
    front = lines[old.value[0].start_mark.line][:old.value[0].start_mark.column]
    groups, found = [[]], False         # an item that stays, and the new ones behind it
    for item in items:
        if item in there and found:
            groups.append([])
        found = found or item in there
        groups[-1].append(lines[there[item]].rstrip('\r\n') + end if item in there else f'{front}{word(item)}{end}')
    places = sorted(there[item] for item in items if item in there) or [old.value[0].start_mark.line]
    for item in old.value:
        lines[item.start_mark.line] = ''
    for place, group in zip(places, groups):
        lines[place] = ''.join(group)
    return ''.join(lines)

def word(value) -> str:
    r"""A value as text. Paths of Windows stay readable: 'D:\data', not "D:\\data"."""
    if isinstance(value, list):
        return '[' + ', '.join(word(item) for item in value) + ']'
    if value is None:
        return ''
    return "'" + value.replace("'", "''") + "'" if isinstance(value, str) else str(value)


# ── Find ──────────────────────────────────────────────────────

def find(folder: Path) -> list[Path]:
    """The configs in a folder, the latest first. The template and other YAML files are left out."""
    found = []
    for path in folder.glob('*.y*ml'):
        try:
            if 'session_paths' in read(path) and path.name != 'config_template.yaml':
                found.append((path.stat().st_mtime, path))
        except (OSError, UnicodeDecodeError):
            pass
    return [path for _, path in sorted(found, reverse=True)]

def check(path: Path) -> dict:
    """The config of a run, as load_config() reads it. A ValueError says what is wrong with it."""
    return dict(_check(path, path.stat().st_mtime_ns))

@lru_cache(500)
def _check(path: Path, _changed: int) -> dict:
    try:
        config = load_config(path)
        config['session_paths'] = config['session_paths'] or []
        if why := wrong_paths(written(read(path))) or wrong(config):
            raise ValueError(f"{path.name}: {why}")
        return config
    except yaml.YAMLError as exc:
        where = f'line {exc.problem_mark.line + 1}: ' if getattr(exc, 'problem_mark', None) else ''
        raise ValueError(f"{path.name}, {where}{QUOTES if 'escape' in str(getattr(exc, 'problem', '')) else MISTAKE if where else exc}") from None
    except KeyError as exc:
        raise ValueError(f"{path.name} has no {exc.args[0]}") from None
    except (AttributeError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path.name} cannot be read: {exc}") from None


def wrong_paths(said: dict) -> str:
    """Why the folders in a config, as they are written there, cannot be right."""
    if not isinstance(said['session_paths'] or [], list):
        return "session_paths must be a list of folders"
    paths = [('session_paths', path) for path in said['session_paths'] or []] + [('local_output', said['local_output'])]
    if said.get('remote_output') is not None:
        paths.append(('remote_output', said['remote_output']))
    for name, path in paths:
        if isinstance(path, str) and re.search(r'[\x00-\x1f\x7f-\x9f\u2028\u2029]', path):      # what a \ has made of a letter
            return f"{name}: {QUOTES}"
        if not isinstance(path, str) or not is_whole(path):
            return f"{name} must be a whole path, and {path!r} is not one"
    if re.search('[{}]', said['local_output']):
        return "local_output cannot have { or } in it"
    return ''

def wrong(config: dict) -> str:
    """What would only fail later, some of it after hours. Quotes around True or None are easy to miss."""
    if missing := [name for name in ('verbose', 'overwrite', 'job_kwargs') if config.get(name) is None]:
        return f"{missing[0]} is missing"
    for name in ('verbose', 'overwrite', 'per_shank', 'copy_joined'):
        if not isinstance(config.get(name, True), bool):
            return f"{name} must be True or False, without quotes"
    if not isinstance(config['session_paths'], list) or not all(isinstance(path, str) for path in config['session_paths']):
        return "session_paths must be a list of folders"
    if len(set(map(Path, config['session_paths']))) < len(config['session_paths']):
        return "a session is in session_paths twice"
    rate, skipped = config.get('target_fs'), config.get('probe_filter')
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, int | float) or not rate > 0):
        return "target_fs must be a number above 0, or nothing"
    if skipped is not None and not (isinstance(skipped, list) and all(isinstance(name, str) for name in skipped)):
        return "probe_filter must be a list of probes"
    if not isinstance(config['job_kwargs'], dict):
        return "job_kwargs must have settings of its own below it, such as n_jobs: 4"
    for name in config:
        if name not in SETTINGS and (near := difflib.get_close_matches(str(name), SETTINGS - config.keys(), 1, .8)):
            return f"there is no setting {name}. Do you mean {near[0]}?"
    if config.get('remote_output') and config.get('copy_mode') not in ('newer', 'all', 'skip-all', 'prompt'):
        return "copy_mode must be 'newer', 'all', 'skip-all' or 'prompt'"
    return wrong_name(config['run_name'])

def written(text: str) -> dict:
    """What a config says, word for word."""
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"This config cannot be read: {exc}") from None

def value_of(path: Path, name: str):
    """One setting of a config. None if the config cannot be read."""
    try:
        return check(path).get(name)
    except (OSError, ValueError):
        return None

def is_whole(path: str) -> bool:
    r"""Whether a path does not depend on the folder one is in. In Windows D: does, but \data is fine."""
    return bool(Path(path).root)

def wrong_folder(folder: str) -> str:
    if not is_whole(folder):
        return f"This must be a whole path, and {folder} is not one"
    return '' if os.path.isdir(folder) else f"There is no folder {folder}"

def wrong_name(name: str) -> str:
    """Why a run cannot have this name. Its folder is named after it, also on Windows."""
    if not name.strip(' .'):
        return "A session needs a name"
    if bad := re.search(r'[<>:"/\\|?*{}\x00-\x1f]', name):
        return f"A name cannot have {bad[0]} in it"
    if name[-1] in ' .' or re.fullmatch(r'(con|prn|aux|nul|com\d|lpt\d)(\..*)?', name.lower()) or len(name) > 80:
        return "Windows cannot have a folder of this name"
    try:
        name.encode(locale.getpreferredencoding())
    except UnicodeEncodeError:
        return "Kilosort cannot write these letters on this computer"
    return ''


# ── A new session ─────────────────────────────────────────────

def sessions_in(folder: Path) -> list[Path]:
    """The Open Ephys sessions in a folder, by name. A session holds a Record Node."""
    try:
        return sorted(path for path in folder.iterdir() if path.is_dir() and any(path.glob('Record Node *')))
    except OSError:
        return []

def day_of(session: str | Path) -> str:
    """2026-11-18, or nothing if the name does not say it."""
    found = DAY.search(PureWindowsPath(session).name)
    return '-'.join(found.groups()[:3]) if found else ''

def time_of(session: str) -> str:
    """Date and time in the name of a session, to put them in order. Nothing if the name does not say it."""
    found = DAY.search(PureWindowsPath(session).name)
    return found[0] if found else ''

def words(session: str) -> list[str]:
    """The name of a session without the date, in pieces."""
    return [word for word in re.split('[_ ]+', DAY.sub(' ', PureWindowsPath(session).name).strip(' _-')) if word]

def common(sessions: list[str]) -> list[str]:
    """The words that are in the names of all of them."""
    return [word for word in words(sessions[0]) if all(word in words(session) for session in sessions)] if sessions else []

def short_names(sessions: list[str]) -> list[str]:
    """What a person would call these recordings: the words that make the difference, or else the time of day."""
    folders, same = [PureWindowsPath(path).name for path in sessions], common(sessions) if len(sessions) > 1 else []
    names = ['_'.join(word for word in words(session) if word not in same) for session in sessions]
    if all(names) and len(set(names)) == len(names):
        return names
    times = [f'{found[4]}:{found[5]}' if (found := DAY.search(folder)) and found[4] else folder for folder in folders]
    if len(set(times)) == len(times):
        return times
    return folders if len(set(folders)) == len(folders) else ['/'.join(PureWindowsPath(path).parts[-2:]) for path in sessions]

def new_name(sessions: list[str]) -> str:
    """What the names of all recordings have in common, and the day: mouse12_2026-11-18"""
    return re.sub(r'[^\w.-]', '', '_'.join([*common(sessions), day_of(sessions[0])]).lower())[:60].strip('_.-') or 'session'

def output(text: str) -> Path:
    """The folder for the results that a config names, as load_config() works it out."""
    said = written(text)
    return Path(said['local_output']).resolve() / said['run_name'].strip().lower().replace(' ', '_')

def shared(path: Path, before: str, after: str, active: list[str], renamed: bool) -> str:
    """Why a config cannot change like this: another session has the folder that its results would go to, and a run is known by
    this folder. active: such folders of the runs in the line. renamed: then it cannot take over results that are there either."""
    new = output(after)
    if new == output(before):
        return ''
    if str(new) in active or any(value_of(other, 'local_output') == new for other in find(path.parent) if other != path):
        return f"Another session is called {new.name} and has its results in {new.parent}"
    if renamed and new.is_dir() and any(new.iterdir()):
        return f"There are results called {new.name} in {new.parent} already"
    return ''

def free_name(name: str, folder: Path, *results: Path | None) -> str:
    """This name, with a number if there is a config or a folder with results of this name already, here or on the server."""
    first, number, called = re.sub(r'_run\d+$', '', name), 1, {value_of(path, 'run_name') for path in find(folder)}
    while name in called or (folder / f'{name}.yaml').exists() or any((place / name).exists() for place in results if place):
        number += 1
        name = f'{first}_run{number}'       # and not -2, because a date can end like that
    return name

def compose(folder: Path, sessions: list[str], like: Path | None = None, name: str = '', **values) -> tuple[str, str]:
    """The name and the text of a config for a new session, with the settings of another one. Without a name it gets one from its
    recordings."""
    text = read(like) if like else NEW
    old = written(text) | values
    results = [Path(old[place]) for place in ('local_output', 'remote_output') if old.get(place)]
    name = name or new_name(sessions)
    if why := wrong_name(name):     # first, because free_name() looks for a folder of this name
        raise ValueError(why)
    name = free_name(name, folder, *results)
    if old.get('remote_output') and 'copy_mode' not in old:
        values['copy_mode'] = 'newer'
    values |= {'run_name': name, 'session_paths': sessions, 'probe_filter': None, 'overwrite': False}
    text = change(text, **values)
    if why := wrong_paths(written(text)):
        raise ValueError(why)
    return name, text
