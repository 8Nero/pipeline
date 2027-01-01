"""What the tests share: two small sessions, a finished run of them, and the command `pipe`."""
import os
import shutil
import sys
from contextlib import suppress
from pathlib import Path

import pytest
import yaml

from fake_session import write_session
from pipeline import run_script, runner

HERE = Path(__file__).parent
os.environ['PYTHONPATH'] = os.pathsep.join([str(HERE / 'stand_in'), str(HERE.parent)])     # for the sort process


@pytest.fixture(scope='session')
def sessions(tmp_path_factory):
    """Two recordings of ProbeA, ProbeB and the ADC."""
    folder = tmp_path_factory.mktemp('raw')
    for i in range(2):
        write_session(folder / f'recording_{i}', seed=i)
    return [str(folder / 'recording_0'), str(folder / 'recording_1')]


@pytest.fixture(scope='session')
def full(tmp_path_factory, sessions):
    """The folder of one complete run."""
    folder = tmp_path_factory.mktemp('full')
    assert pipe(write_config(folder, sessions)) == 0
    return folder


@pytest.fixture
def finished(tmp_path, full, sessions):
    """A copy of the complete run, to go on with."""
    shutil.copytree(full, tmp_path / 'finished')
    write_config(tmp_path / 'finished', sessions)
    return tmp_path / 'finished'


@pytest.fixture
def own_line(tmp_path, monkeypatch):
    """Gives a test a line and a memory of its own, and leaves nothing running."""
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path / 'home'))
    here = Path.cwd()
    yield
    os.chdir(here)
    for run in reversed(runner.line()):
        if run['state'] in ('waiting', 'running'):
            with suppress(ValueError):      # it has ended just now
                runner.stop(run['number'])


def write_config(folder, sessions, **changes):
    config = {
        'run_name': 'Test', 'session_paths': sessions, 'target_fs': 1250.0, 'copy_mode': 'newer',
        'local_output': str(folder / 'local'), 'remote_output': str(folder / 'remote'),
        'verbose': False, 'overwrite': False, 'per_shank': False,
        'job_kwargs': {'n_jobs': 1, 'chunk_duration': '2s', 'progress_bar': False},
    }
    folder.mkdir(exist_ok=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump({**config, **changes}, allow_unicode=True), encoding='utf-8')
    return folder / 'config.yaml'


def pipe(config, *options):
    """The command `pipe config.yaml --options`. Returns its exit code."""
    sys.argv = ['pipe', str(config), *options]
    try:
        run_script.main()
    except SystemExit as stop:
        return stop.code
    return 0


def without_kilosort(folder, monkeypatch):
    """The sort process cannot import Kilosort, also if the real one is installed."""
    (folder / 'no_kilosort').mkdir()
    (folder / 'no_kilosort' / 'kilosort.py').write_text("raise ImportError('not installed')")
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(folder / 'no_kilosort'), os.environ['PYTHONPATH']]))


def results(folder):
    """Every result below the folder with its content."""
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob('*') if p.suffix in ('.npy', '.dat', '.raw', '.png')}
