"""What the page needs to ask for a folder and to say whether it is a good one, and whether this computer can sort."""
import json
import os
import string
import subprocess
import sys
import time
from pathlib import Path

from . import configs, look, results

SHOWN = 30      # recordings, so that you see that it is the right folder
LOOKS = 2       # seconds to look for recordings one folder deeper. Near the top of a disk there can be thousands of folders


def roots() -> list[Path]:
    """Where one can begin: the home folder, and every disk."""
    if os.name == 'nt':
        disks = [Path(f'{letter}:\\') for letter in string.ascii_uppercase if os.path.exists(f'{letter}:\\')]
    else:
        disks = [path for place in ('/Volumes', '/mnt', '/media', f'/media/{Path.home().name}', f'/run/media/{Path.home().name}') if os.path.isdir(place)
                 for path in sorted(Path(place).iterdir()) if os.path.isdir(path) and path.name != Path.home().name] + [Path('/')]
    return [Path.home(), *disks]

def called(path: Path) -> str:
    return path.name or str(path)

def places(at: str, name: str) -> dict:
    """The folders in a folder, and what is to say about it. Without a folder that is there, where one can begin.
        at          this folder, or nothing
        up          the one around it
        inside      [{name, path}]
        recordings  the names of those that are in this folder itself, the latest first
        says        for name, one of raw, local_output and remote_output: how many recordings are in there, or how much is free
        good        whether it can be chosen"""
    here = Path(at) if at and configs.is_whole(at) else None
    if here is None or not os.path.isdir(here):
        return {'at': '', 'up': None, 'recordings': [], 'inside': [{'name': 'Home' if path == Path.home() else called(path), 'path': str(path)} for path in roots()],
                'says': configs.wrong_folder(at) if at else '', 'good': False}
    try:
        with os.scandir(here) as found:
            inside = sorted((one.name for one in found if not one.name.startswith(('.', '$')) and one.is_dir()), key=str.lower)
    except OSError:
        return {'at': str(here), 'up': str(here.parent), 'recordings': [], 'inside': [], 'says': 'This folder cannot be read', 'good': False}
    recordings = [path.name for path in configs.sessions_in(here)] if name == 'raw' else []
    return {'at': str(here), 'up': '' if here.parent == here else str(here.parent), 'says': fact(name, here), 'good': True,
            'recordings': sorted(recordings, key=configs.time_of, reverse=True)[:SHOWN],
            'inside': [{'name': one, 'path': str(here / one)} for one in inside if one not in set(recordings)]}

def fact(name: str, folder: Path) -> str:
    """One thing that tells whether it is the right folder."""
    if why := configs.wrong_folder(str(folder)):
        return why
    if name != 'raw':
        try:
            return f'{look.size(results.free(folder))} free'
        except OSError:
            return ''
    paths, end = configs.sessions_in(folder), time.monotonic() + LOOKS
    try:
        for deeper in folder.iterdir() if not paths else ():
            if time.monotonic() > end:
                break
            paths += configs.sessions_in(deeper) if deeper.is_dir() else []
    except OSError:
        pass
    days = [day for path in paths if (day := configs.day_of(path))]
    return f'{len(paths)} recording{"s" * (len(paths) != 1)}{f", the latest from {max(days)}" if days else ""}' if paths else 'No recordings of Open Ephys in here'

def make(at: str, name: str) -> str:
    """A new folder in a folder."""
    if why := configs.wrong_folder(at) or ('' if name.strip(' .') else 'The folder needs a name') or configs.wrong_name(name.strip()):
        raise ValueError(why)
    if (Path(at) / name.strip()).exists():
        raise ValueError(f'There is a {name.strip()} already')
    (Path(at) / name.strip()).mkdir()
    return str(Path(at) / name.strip())


ASKS = """
import json, torch
from importlib.metadata import version
card = torch.cuda.is_available()
print(json.dumps({'card': torch.cuda.get_device_name() if card else '', 'memory': torch.cuda.get_device_properties(0).total_memory if card else 0,
                  'kilosort': version('kilosort')}))
"""
KNOWN = {}

def computer() -> dict:
    """Whether this computer can sort. In a program of its own, because torch takes seconds and a lot of memory. It is asked only once."""
    if not KNOWN:
        done = subprocess.run([sys.executable, '-c', ASKS], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if done.returncode:
            return {'says': f'Kilosort does not work here. {done.stderr.strip().rpartition(chr(10))[2]}', 'good': False}
        said = json.loads(done.stdout.strip().rpartition('\n')[2])
        KNOWN.update({'says': f'Kilosort {said["kilosort"]} sorts on the {said["card"]} with {look.size(said["memory"])}', 'good': True} if said['card'] else
                     {'says': 'This computer has no graphics card that Kilosort can use, so a sort would fail. It needs one from NVIDIA with its driver', 'good': False})
    return dict(KNOWN)
