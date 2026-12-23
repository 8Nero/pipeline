"""The page: what it shows, and what its buttons do to the config and the line. NiceGUI's own test user holds the page in
Python, so there is no browser, no look and no real mouse."""
import asyncio
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest
import yaml
from nicegui.events import GenericEventArguments, handle_event
from nicegui.testing import user_simulation

from conftest import write_config
from pipeline import runner
from pipeline.gui import page
from pipeline.utils import STEPS, load_config


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test has a line and a memory of its own, and leaves nothing running."""
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path / 'home'))
    here = Path.cwd()
    yield
    os.chdir(here)
    for run in reversed(runner.line()):
        if run['state'] in ('waiting', 'running'):
            runner.stop(run['number'])


class Window:
    """The browser window of the test. Everything is found by what is written on it."""

    def __init__(self, user):
        self.user = user

    @property
    def tags(self) -> list:
        with self.user.client:
            root = next(element for element in self.user.client.elements.values() if element.tag == 'main')
        found = [root]
        for element in found:
            found += element.default_slot.children
        return found

    def words(self, element) -> str:
        return ' '.join(filter(None, [element._text, *(self.words(child) for child in element.default_slot.children)]))

    def find(self, words: str = '', kind: str = '', **props) -> list:
        """The elements with this text or label, of this tag.class, and with these attributes."""
        name, *classes = kind.split('.')
        return [element for element in self.tags if name in ('', element.tag) and set(classes) <= set(element.classes)
                and (words in self.words(element) or words in str(element.props.get('aria-label', '')))
                and all(str(element.props.get(prop.replace('_', '-'))) == value for prop, value in props.items())]

    async def until(self, true, seconds=20):
        """Wait until something holds, because the page works in the background. Returns it."""
        end = time.monotonic() + seconds
        while True:
            try:
                if found := true():
                    return found
            except (IndexError, KeyError, StopIteration, OSError):
                pass
            assert time.monotonic() < end, f'waited too long. The page says: {self.words(self.tags[0])}'
            await asyncio.sleep(.02)

    async def see(self, words: str = '', kind: str = '', seconds=20, **props):
        return (await self.until(lambda: self.find(words, kind, **props), seconds))[-1]

    async def click(self, words: str = '', kind: str = 'button', seconds=20, **props):
        """Press a button, once it is there and can be pressed."""
        button = await self.until(lambda: [one for one in self.find(words, kind, **props) if not one.props.get('disabled')][-1], seconds)
        self.event(button, 'click', .5)

    async def type(self, label: str, text: str):
        """Type into the text field with this label."""
        fields = lambda: self.find(label, 'input') + [one for around in self.find(label, 'label') for one in around.default_slot.children if one.tag == 'input']
        self.event((await self.until(fields))[0], 'change', text)

    def event(self, element, name: str, value):
        for listener in list(element._event_listeners.values()):
            if listener.type == name:
                handle_event(listener.handler, GenericEventArguments(sender=element, client=self.user.client, args=value))

    def cell(self, probe: str, step: str) -> str:
        return self.words(self.find(f'{probe}, {step}:', 'button.cell')[0])


def on_page(folder, steps, address='/'):
    """Open the page for this folder and do the steps, an async function that gets the window. Nothing may go wrong unseen."""
    wrong = []
    log = logging.Handler(logging.ERROR)
    log.emit = lambda record: wrong.append(logging.Formatter().format(record))

    async def go():
        async with user_simulation(page.index) as user:
            await user.open(address)
            await steps(Window(user))
    os.chdir(folder)
    logging.getLogger('nicegui').addHandler(log)
    try:
        asyncio.run(go())
    finally:
        logging.getLogger('nicegui').removeHandler(log)
    assert not wrong, wrong[0]


def says(folder) -> dict:
    return yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))


# ── What it shows ─────────────────────────────────────────────

def test_a_finished_run(finished):
    async def steps(window):
        await window.see('All done')
        assert window.cell('ProbeA', 'sort') == '2 good' and window.cell('ProbeB', 'sync').endswith('µs')
        assert [window.words(one) for one in window.find('', 'button.rh')] == ['0 8 s', '1 8 s']
        await window.see('Spikes by depth')

        # Every panel, from every side
        await window.click('ProbeA', 'button.nm')
        await window.see('2 good of 4')         # one more is noise
        await window.click('ADC', 'button.nm')
        await window.see('12 inputs', 'section.mod.probe')
        await window.click('ProbeB during 1')
        assert [window.words(lane).split()[0] for lane in await window.until(lambda: window.find('', 'div.lane'))] == ['ProbeA', 'ProbeB', 'ADC']
        await window.click('Next pulse')
        await window.click('0.3 ms')
        await window.see('µs', 'div.lane')
        shows = {'sync': 'Off by up to', 'join': 'on disk', 'sort': 'good of 4 units', 'align': '500 spikes have their ADC time', 'copy': 'on the server'}
        for step in STEPS:
            await window.click(f'ProbeA, {step}: done')
            await window.see(shows[step], 'section.mod.step')
            await window.click('Log', 'button')
            await window.see('Done in', 'div.log')
            if step in ('join', 'sort', 'copy'):
                await window.click('Settings', 'button')
                await window.see('All probes')
            await window.click('Close', 'button', title='Close')
        assert not window.find('cannot be') and not window.find('unreadable')
    on_page(finished, steps)


def test_what_is_wrong_is_on_the_board(finished, sessions):
    """An unreadable file, one that was deleted, and a session that is not there."""
    run = finished / 'local' / 'test'
    (run / 'ProbeA' / 'kilosort' / 'spike_clusters.npy').write_bytes(b'')
    shutil.rmtree(run / 'ProbeB' / 'kilosort')

    async def steps(window):
        await window.see('Continue')
        assert window.cell('ProbeA', 'sort') == 'unreadable' and window.cell('ProbeB', 'sort') == 'deleted'
        write_config(finished, [sessions[0], '/not/here'])
        await window.see('not found', 'button.rh')
        (finished / 'config.yaml').write_text('run_name: "a', encoding='utf-8')
        await window.see('config.yaml, line 1', 'p.wrong')
        write_config(finished, sessions)
        await window.see('Continue')
    on_page(finished, steps)


def test_a_file_that_vanishes_while_it_is_read(finished, monkeypatch):
    """That can happen while another program copies or deletes. The board stays, and the next look is right again."""
    async def steps(window):
        await window.see('All done')
        real, seen = page.look.look, []

        def look(*args):
            seen.append(1)
            if len(seen) < 3:
                raise FileNotFoundError('gone')
            return real(*args)
        monkeypatch.setattr(page.look, 'look', look)
        monkeypatch.setattr(page, 'FULL', 0)
        while len(seen) < 4:
            assert window.find('All done')
            await asyncio.sleep(.05)
    on_page(finished, steps)


# ── Before a run ──────────────────────────────────────────────

def test_change_undo_and_redo(tmp_path, sessions):
    folder = tmp_path / 'new'
    first = write_config(folder, sessions).read_text(encoding='utf-8')

    async def steps(window):
        # The recordings
        shown = lambda: [one.props['title'] for one in window.find('', 'button.rh')]
        await window.click('', 'button.rh', title=sessions[0])
        await window.click('Move later')
        await window.until(lambda: says(folder)['session_paths'] == shown() == sessions[::-1])
        await window.click('Leave out')
        await window.until(lambda: says(folder)['session_paths'] == shown() == sessions[1:])
        await window.click('Add a recording')
        await window.click('recording_0')
        await window.until(lambda: says(folder)['session_paths'] == sessions[::-1])
        for _ in range(3):
            await window.click('Undo')
        await window.until(lambda: (folder / 'config.yaml').read_text(encoding='utf-8') == first)
        await window.click('Redo')
        await window.until(lambda: says(folder)['session_paths'] == sessions[::-1])

        # The settings
        await window.click('ProbeB', 'button.sw')
        await window.until(lambda: says(folder)['probe_filter'] == ['ProbeB'])
        await window.click('Join', 'button.sh')
        await window.click('2500')
        await window.until(lambda: says(folder)['target_fs'] == 2500)
        await window.type('Folder for the results', str(tmp_path / 'nowhere'))
        await window.see('There is no folder', 'p.toast')
        await window.type('Folder for the results', f'"{tmp_path}"')        # as "Copy as path" in Windows gives it
        await window.until(lambda: says(folder)['local_output'] == str(tmp_path))
        await window.click('Sort', 'button.sh')
        await window.click('Apart')
        await window.until(lambda: says(folder)['per_shank'] is True)
        await window.click('Copy', 'button.sh')
        await window.type('Folder for the copy', '')
        await window.until(lambda: says(folder)['remote_output'] is None)

        # Someone else has changed the file
        text = (folder / 'config.yaml').read_text(encoding='utf-8') + '# mine\n'
        (folder / 'config.yaml').write_text(text, encoding='utf-8')
        await window.click('Undo')
        await window.see('changed in another program', 'p.toast')
        assert (folder / 'config.yaml').read_text(encoding='utf-8') == text
    on_page(folder, steps)


def test_the_first_session(tmp_path, sessions):
    folder, results = tmp_path / 'configs', tmp_path / 'results'
    folder.mkdir()
    results.mkdir()

    async def steps(window):
        await window.type('Recordings', str(Path(sessions[0]).parent))
        await window.see('Give a folder for the results first')
        await window.type('Results', str(results))
        await window.click('recording_1', 'button.day')
        await window.see('Start')
        config, = folder.iterdir()
        assert load_config(config)['session_paths'] == [sessions[1]] and load_config(config)['local_output'].parent == results.resolve()
        await window.click('recording_1', aria_expanded='false')       # its name opens the list
        await window.type('Name', 'a/b')
        await window.see('A name cannot have / in it', 'p.toast')
        await window.type('Name', 'Mouse 12')
        await window.until(lambda: load_config(config)['run_name'] == 'mouse_12')
        await window.click('+ New session')
        await window.click('recording_0', 'button.day')     # now without a word about folders
        await window.until(lambda: len([*folder.iterdir()]) == 2)
    on_page(folder, steps)


# ── A run ─────────────────────────────────────────────────────

def test_start_stop_and_go_on(tmp_path, sessions, monkeypatch):
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    folder = tmp_path / 'new'
    write_config(folder, sessions, probe_filter=['ProbeB'])

    async def steps(window):
        await window.click('Start')
        await window.see('Sorting ProbeA', seconds=60)
        await window.click('ProbeA, sort: running')
        await window.see('Drift correction', 'li')
        for step, probe in (('sync', 'ProbeA'), ('join', 'ADC'), ('sort', 'ProbeA'), ('align', 'ProbeA'), ('copy', 'ADC')):
            await window.click(f'{probe}, {step}:')
            await window.see(step.capitalize(), 'section.mod.step')
        await window.click('ProbeA, sort: running')
        await window.click('Settings', 'button')
        await window.see('Locked, because this run has started')
        assert all(one.props.get('disabled') for one in window.find('', 'button', aria_pressed='false') if window.words(one) in ('Together', 'Apart'))
        await window.click('Stop')
        await window.see('Continue')
        assert window.cell('ProbeA', 'sort') == 'stopped'
        monkeypatch.delenv('KILOSORT_TAKES')
        await window.click('Continue')
        await window.see('All done', seconds=60)
        assert [run['state'] for run in runner.line()] == ['done']
    on_page(folder, steps)


def test_a_sort_that_fails_or_no_longer_fits(finished, sessions, monkeypatch):
    """The reason is one click away. A sort is replaced only after a second click, and all else stays as it is."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    sort = finished / 'local' / 'test' / 'ProbeB' / 'kilosort' / 'spike_times.npy'
    before = sort.stat().st_mtime_ns

    async def steps(window):
        await window.see('All done')
        await window.click('ProbeA, sort: done')
        await window.click('Run again')
        await window.see('This replaces the sort')
        assert runner.line() == []
        await window.click('Replace')
        await window.click('1 problem', seconds=60)
        await window.see('ValueError: No spikes detected', 'div.log')
        assert not window.find('cli.py', 'div.log') and sort.stat().st_mtime_ns == before

        # Other recordings: replace, or keep both
        monkeypatch.delenv('KILOSORT_FAILS_FOR')
        write_config(finished, sessions[:1])
        await window.until(lambda: window.cell('ProbeB', 'sort') and window.find('ProbeB, sort: out of date'))
        await window.click('Continue')
        await window.see('Replace the sort of ProbeB?')
        await window.click('Keep both')
        await window.see('All done', seconds=60)
        assert says(finished)['run_name'] == 'test-2' and sort.stat().st_mtime_ns == before
        assert (finished / 'local' / 'test-2' / 'ProbeB' / 'kilosort' / 'spike_times.npy').exists()
    on_page(finished, steps)


def test_the_command(finished):
    """It answers only its own page, and a second start does not make a second page."""
    command = [sys.executable, '-c', 'from pipeline.gui import main; main()', str(finished), '--no-browser']
    env = {name: value for name, value in os.environ.items() if not name.startswith(('PYTEST', 'NICEGUI'))}
    program = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parents[1], env=env)
    try:
        says = [program.stdout.readline(), program.stdout.readline()]
        port = int(re.search(r'127.0.0.1:(\d+)', says[1])[1])

        def ask(address, **headers):
            for attempt in range(100):      # it says so a moment before it answers
                try:
                    asked = HTTPConnection('127.0.0.1', port, timeout=20)
                    asked.request('GET', address, headers=headers)
                    answer = asked.getresponse()
                    return answer.status, answer.read(), answer.headers
                except ConnectionRefusedError:
                    time.sleep(.1)
        status, text, headers = ask('/')
        assert status == 200 and b'style.css' in text and headers['X-Frame-Options'] == 'DENY'
        assert ask('/look/style.css')[0] == ask('/look/archivo.woff2')[0] == 200
        assert ask('/', Host='a-website.com')[0] == 400
        again = subprocess.run(command, capture_output=True, text=True, timeout=60, cwd=Path(__file__).parents[1], env=env)
        assert f'open already: http://127.0.0.1:{port}' in again.stdout
    finally:
        program.kill()
        program.wait()


# ── The address ───────────────────────────────────────────────

def test_a_port_that_is_taken(monkeypatch, tmp_path):
    with socket.create_server(('127.0.0.1', 0)) as taken, socket.create_server(('127.0.0.1', 0)) as free:
        ports = [taken.getsockname()[1], free.getsockname()[1]]
        monkeypatch.setattr(page, 'PORTS', ports)
        free.close()
        assert page.find_port() == (ports[1], False)
