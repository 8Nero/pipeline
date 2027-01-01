"""The page: what it shows, and what its buttons do to the config and the line. NiceGUI's own test user holds the page in
Python, so there is no browser, no look and no real mouse."""
import asyncio
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
import yaml
from nicegui.events import GenericEventArguments, handle_event
from nicegui.testing import user_simulation

from conftest import write_config
from fake_session import write_session
from pipeline import runner
from pipeline.gui import page
from pipeline.utils import STEPS, load_config, write_record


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
            with suppress(ValueError):      # it has ended just now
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

    async def until(self, true, seconds=60):
        """Wait until something holds, because the page works in the background. Returns it."""
        end = time.monotonic() + seconds
        while True:
            try:
                if found := true():
                    return found
            except (IndexError, KeyError, StopIteration, OSError, TypeError):      # TypeError: a config that is still empty
                pass
            assert time.monotonic() < end, f'waited too long. The page says: {self.words(self.tags[0])}'
            await asyncio.sleep(.02)

    async def see(self, words: str = '', kind: str = '', seconds=60, **props):
        return (await self.until(lambda: self.find(words, kind, **props), seconds))[-1]

    async def click(self, words: str = '', kind: str = 'button', seconds=60, **props):
        """Press a button, once it is there and can be pressed."""
        button = await self.until(lambda: [one for one in self.find(words, kind, **props) if not one.props.get('disabled')][-1], seconds)
        self.event(button, 'click', .5)
        await asyncio.sleep(.01)        # no hand is faster, and what it starts knows which session is open

    async def type(self, label: str, text: str):
        """Type into the text field with this label."""
        fields = lambda: self.find(label, 'input') + [one for around in self.find(label, 'label') for one in around.default_slot.children if one.tag == 'input']
        self.event((await self.until(fields))[0], 'change', text)
        await asyncio.sleep(.01)

    def event(self, element, name: str, value):
        for listener in list(element._event_listeners.values()):
            if listener.type == name:
                handle_event(listener.handler, GenericEventArguments(sender=element, client=self.user.client, args=value))

    def cell(self, probe: str, step: str) -> str:
        return ' '.join(self.words(part) for part in self.find(f'{probe}, {step}:', 'button.cell')[0].default_slot.children if 'says' in part.classes)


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
        assert not any(window.cell(probe, step) for probe, step in (('ProbeA', 'join'), ('ProbeA', 'align'), ('ProbeA', 'copy'), ('ADC', 'sync')))
        assert [window.words(one) for one in window.find('', 'button.rh')] == ['0 8 s', '1 8 s']
        await window.see('Spikes')
        await window.see('Results', 'section.mod.session')
        await window.see('All jobs done', 'div.log')         # nothing is picked, so it is that of the whole run

        # Every panel, from every side
        await window.click('ProbeA', 'button.nm')
        drawn = json.loads((await window.see('2 good of 4', 'probe-map')).props['data-map'])        # one more is noise
        assert 'of 4' not in window.words(window.find('', 'section.mod.probe')[0])
        assert drawn['sorted'] and sum(contact[4] for contact in drawn['contacts']) == 4
        await window.click('ADC', 'button.nm')
        await window.see('4 s at 0:00:02', 'section.mod.probe')
        assert len(window.find('', 'div.in')) == 12
        await window.click('ProbeB during 1')
        assert [window.words(lane).split()[0] for lane in await window.until(lambda: window.find('', 'div.lane'))] == ['ProbeA', 'ProbeB', 'ADC']
        await window.click('Next pulse')
        await window.click('0.3 ms')
        await window.see('µs', 'div.lane')
        shows = {'sync': 'pulses in every probe', 'join': 'eeg.dat', 'sort': 'Moved by up to', 'align': '500 spikes', 'copy': 'on the server'}
        for step in STEPS:
            await window.click(f'ProbeA, {step}: done')
            await window.see(shows[step], 'section.mod.step')
            await window.see(f'ProbeA {step}', 'section.mod.dock')
            await window.see('Done in', 'div.log')
            await window.click('Close', 'button', title='Close')
        assert not window.find('cannot be') and not window.find('unreadable')

        # A sort is about the units on its probe, so both show. All else is about one thing
        titles = lambda: [one.props['aria-label'] for one in window.find('', 'section.mod')]
        await window.click('test', aria_current='true')         # the session itself, so everything else closes
        await window.until(lambda: titles() == ['Log', 'Session'])
        await window.click('ProbeA, sort: done')
        await window.until(lambda: titles() == ['Log', 'ProbeA sort', 'ProbeA'])
        await window.click('ProbeB', 'button.nm')
        await window.until(lambda: titles() == ['Log', 'ProbeB'])
        await window.click('ProbeB, align: done')
        await window.until(lambda: titles() == ['Log', 'ProbeB align'])
    on_page(finished, steps)


def test_what_is_wrong_is_on_the_board(finished, sessions):
    """An unreadable file, one that was deleted, and a session that is not there."""
    run = finished / 'local' / 'test'
    (run / 'ProbeA' / 'kilosort' / 'spike_clusters.npy').write_bytes(b'')
    shutil.rmtree(run / 'ProbeB' / 'kilosort')

    async def steps(window):
        await window.see('Continue')
        assert window.cell('ProbeA', 'sort') == 'unreadable' and window.cell('ProbeB', 'sort') == 'deleted'
        assert window.find('ProbeA, sort:', 'button.cell.bad')
        await window.click('1 problem')
        await window.see('The results cannot be read', 'p.wrong')
        await window.click('Close', 'button', title='Close')
        write_config(finished, [sessions[0], '/not/here'])
        await window.see('not found', 'button.rh')
        (finished / 'config.yaml').write_text('run_name: "a', encoding='utf-8')
        await window.see('config.yaml, line 1', 'p.wrong')
        write_config(finished, sessions)
        await window.see('Continue')
    on_page(finished, steps)


def test_a_sync_that_cannot_be_right(finished, monkeypatch):
    """The panel of the sync is about all probes, so it says which one it is."""
    file = finished / 'local' / 'test' / 'ProbeA' / 'sync_map.npy'
    good = np.load(file)
    lost = good.copy()
    lost[20:, 0] = np.r_[good[21:, 0], good[-1, 0] + .3]
    np.save(file, lost)
    monkeypatch.setattr(page, 'FULL', 1)

    async def steps(window):
        await window.click('1 problem')
        await window.see('ProbeA: Some pulses land', 'p.wrong')
        assert not window.find('pulses in every probe')
        np.save(file, good)
        await window.see('pulses in every probe')

        # The pulses of a sync that has failed are not known
        record = finished / 'local' / 'test' / 'ProbeB' / 'status' / 'sync.json'
        done = json.loads(record.read_text(encoding='utf-8'))
        write_record(record, done | {'state': 'failed', 'error': 'ValueError: no sync pulses on this probe'})
        await window.see('ProbeB: no sync pulses on this probe', 'p.wrong')
        await window.until(lambda: not window.find('pulses in every probe') and window.find('ProbeA', 'div.tally'))
        write_record(record, done)
        await window.see('pulses in every probe')

        monkeypatch.setitem(page.look.ASK, 'sync', lambda _: {'pulses': {'ProbeA': 40, 'ProbeB': 1038}, 'notes': []})
        await window.see('ProbeA 40 pulses ProbeB 1,038 pulses', 'div.tally')
    on_page(finished, steps)


def test_a_finished_run_with_a_problem_is_not_all_done(finished, monkeypatch):
    monkeypatch.setattr(page.look, 'LARGE', 1)

    async def steps(window):
        await window.see('2 problems')
        assert window.find('Open folder') and not window.find('All done')
        monkeypatch.setitem(page.look.ASK, 'sorted_units', lambda *_: {'drift': [], 'moved': 0, 'cuts': ''})
        await window.click('ProbeA, sort: done')
        await window.see('No drift was measured', 'section.mod.step')
    on_page(finished, steps)


def test_a_probe_that_lies_on_its_side(finished):
    """Below the board there is room for its long side. The page remembers how you want it."""
    below = lambda window: [one.props['aria-label'] for one in window.find('', 'div.mid')[0].default_slot.children if 'mod' in one.classes]

    async def lay_it_down(window):
        await window.click('ProbeA', 'button.nm')
        await window.see('2 good of 4', 'probe-map')
        assert below(window) == ['Log']
        await window.click('Lay it down')
        await window.until(lambda: below(window) == ['ProbeA', 'Log'])
        await window.click('ProbeB during 1')
        await window.until(lambda: below(window) == ['1', 'ProbeA', 'Log'])
        await window.click('ADC', 'button.nm')      # its inputs have a time axis, so they stay as they are. The time is in the other panel
        await window.see('4 s', 'aside')
        assert not window.find('4 s at')
        assert below(window) == ['1', 'Log'] and not window.find('Lay it down') and not window.find('Put it on the right')

    async def put_it_back(window):
        await window.click('ProbeB', 'button.nm')
        await window.until(lambda: below(window) == ['ProbeB', 'Log'])
        await window.click('Put it on the right')
        await window.until(lambda: below(window) == ['Log'])
        await window.see('2 good of 4', 'probe-map')
    on_page(finished, lay_it_down)
    on_page(finished, put_it_back)


def test_the_tree_and_the_tabs(finished, sessions):
    """What is picked in the tree stays picked when you go to another tab, and every session keeps its place in the list."""
    write_config(finished, sessions, run_name='other', remote_output=None).rename(finished / 'other.yaml')
    write_config(finished, sessions)
    record = finished / 'local' / 'test' / 'ProbeB' / 'status' / 'sync.json'
    listed = lambda window: [window.words(one).split()[0] for one in window.find('', 'button.ses')]

    async def steps(window):
        tab = lambda: window.words(window.find('', 'button.tab', aria_current='page')[0])
        await window.until(lambda: sorted(listed(window)) == ['other', 'test'] and window.find('All done'))
        before = listed(window)

        # Folding
        assert len(window.find('', 'button.cell')) == 13
        await window.click('Contents of ProbeB', 'button.twist')
        assert len(window.find('', 'button.cell')) == 8 and window.find('ProbeB', 'button.nm')
        await window.click('Contents of test', 'button.twist')
        assert not window.find('', 'button.cell') and listed(window) == before

        # The log of the whole run, of a step, and only the errors. A problem unfolds the tree
        await window.click('Logs', 'button.tab')
        await window.see('All jobs done', 'div.log')
        await window.click('Errors')
        await window.see('No errors.', 'div.log')
        write_record(record, json.loads(record.read_text(encoding='utf-8')) | {'state': 'failed', 'error': 'ValueError: no pulses'})
        await window.click('1 problem')
        assert tab() == 'Logs' and window.find('ProbeB sync', 'h2') and window.find('ProbeB, sync: failed', 'button.cell', aria_pressed='true')
        await window.click('All')
        await window.see('Done in', 'div.log')
        await window.see('failed', 'small.wrong')       # the line knows nothing of it, because the run was started in a terminal
        await window.click('Run', 'button.tab')
        await window.see('no pulses', 'p.wrong')
        await window.click('Fold the log')
        assert not window.find('', 'div.log')

        # To another session, a new one and back. In the list, the failed one says so as well. A copy that is off leads to its setting
        await window.click('test', 'button.ses')
        await window.see('State failed', 'section.session')
        await window.click('other', aria_current='false')
        await window.see('test failed', 'button.ses', aria_current='false')
        await window.click('ProbeA', 'button.nm')
        await window.click('copy off', 'button.cell')
        assert tab() == 'Settings' and window.find('Folder for the copy', 'input')
        await window.click('2500')
        await window.until(lambda: load_config(finished / 'other.yaml')['target_fs'] == 2500)
        await asyncio.sleep(page.SEVERAL + 2)
        assert listed(window) == before
        await window.click('Create', 'button.tab')
        await window.see('New session', 'h1')
        await window.click('Run', 'button.tab')
        await window.see('other', 'h1')
        assert tab() == 'Run' and not window.find('', 'div.log')
        await window.click('Show the log')
        await window.see('Nothing has run yet', 'div.log')
    on_page(finished, steps, '/?run=config.yaml')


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
        await window.click('Settings', 'button.tab')
        await window.click('2500')
        await window.until(lambda: says(folder)['target_fs'] == 2500)
        await window.type('Folder for the results', str(tmp_path / 'nowhere'))
        await window.see('There is no folder', 'p.toast')
        await window.type('Folder for the results', f'"{tmp_path}"')        # as "Copy as path" in Windows gives it
        await window.until(lambda: says(folder)['local_output'] == str(tmp_path))
        await window.click('Settings', 'button.tab')
        await window.click('Apart')
        await window.until(lambda: says(folder)['per_shank'] is True)
        await window.click('Settings', 'button.tab')
        await window.type('Folder for the copy', '')
        await window.until(lambda: says(folder)['remote_output'] is None)
        await window.see('off', 'button.cell.none')
        await window.type('Folder for the copy', str(tmp_path))
        await window.see('ADC, copy:', 'button.cell')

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
        await window.see('Choose the folder with your recordings')
        await window.type('Recordings folder', str(Path(sessions[0]).parent))
        await window.see('Choose your recordings')
        await window.see('Example', 'div.rh')
        await window.click('recording_1', 'button.take')
        await window.see('Choose a folder for the results')
        assert [window.words(one) for one in window.find('', 'div.rh')] == ['recording_1 8 s']      # the board as it will be
        assert [window.words(one) for one in window.find('', 'div.chip')] == ['ProbeA', 'ProbeB', 'ADC']
        assert (await window.see('Create session', 'button')).props['disabled']
        await window.type('Results folder', str(results))
        await window.click('Create session')
        await window.see('Start', 'button.first-choice')
        config, = folder.iterdir()
        assert load_config(config)['session_paths'] == [sessions[1]] and load_config(config)['local_output'].parent == results.resolve()
        await window.click('Settings', 'button.tab')
        await window.type('Name', 'a/b')
        await window.see('A name cannot have / in it', 'p.toast')
        await window.type('Name', 'Mouse 12')
        await window.until(lambda: load_config(config)['run_name'] == 'mouse_12')
        await window.click('Create', 'button.tab')
        await window.click('recording_0', 'button.take')
        await window.type('Name', 'Mouse 12')
        await window.see('There is a mouse_12 already, so this one will be mouse_12_run2.', 'p.note')
        await window.type('Name', 'Mouse 13')
        await window.until(lambda: not window.find('already', 'p.note'))
        await window.type('Name', 'Mouse 12')
        await window.click('Create session')        # now without a word about folders
        await window.until(lambda: load_config(folder / 'mouse_12_run2.yaml'))
        await window.until(lambda: len([*folder.iterdir()]) == 2)
    on_page(folder, steps)


def test_nobody_has_to_see_a_config(tmp_path, sessions, monkeypatch):
    """The sessions that the page keeps itself: pick recordings and folders, name it, start it, and take it off the list."""
    results, chosen = tmp_path / 'results', []
    results.mkdir()
    page.home().mkdir(parents=True)
    monkeypatch.setattr(page, 'pick_folder', lambda title, start: chosen.append(title) or str(results if 'Results' in title else Path(sessions[0]).parent))

    async def steps(window):
        await window.click('Browse: Recordings folder')
        await window.click('recording_1', 'button.take')
        await window.click('recording_0', 'button.take')
        await window.until(lambda: len(window.find('', 'div.rh')) == 2)
        await window.click('recording_1', 'button.take')        # and out again
        await window.until(lambda: [window.words(one) for one in window.find('', 'div.rh')] == ['recording_0 8 s'])
        await window.click('Browse: Results folder')
        await window.type('Name', 'a/b')
        await window.see('A name cannot have / in it', 'p.wrong')
        assert window.find('Create session', 'button')[0].props['disabled']
        await window.type('Name', 'Mouse 12')
        await window.click('Create session')
        await window.see('Start', 'button.first-choice')
        config = page.home() / 'mouse_12.yaml'
        assert load_config(config)['session_paths'] == sessions[:1] and load_config(config)['local_output'].parent == results.resolve()

        await window.click('Settings', 'button.tab')
        await window.see('Remove from the list')
        assert not window.find('.yaml') and not window.find('onfig')
        await window.click('Start', 'button.first-choice')
        await window.see('All done')
        await window.click('Remove from the list')
        await window.click('Remove', 'button.little')
        await window.see('New session', 'h1')
        assert not config.exists() and len([*(page.home() / 'removed').iterdir()]) == 1 and (results / 'mouse_12' / 'ProbeA').is_dir()
        await window.see('recording_0', 'button.take')      # it can be used again
    on_page(page.home(), steps)
    assert chosen == ['Recordings folder', 'Results folder']


def test_a_new_session_beside_a_broken_config(tmp_path, sessions, monkeypatch):
    """A wrong folder stays in its field, so you can correct it."""
    folder, raw, real, answer = tmp_path / 'configs', Path(sessions[0]).parent, page.configs.wrong_folder, threading.Event()
    write_config(folder, sessions[:1]).rename(folder / 'good.yaml')
    os.utime(folder / 'good.yaml', (1, 1))
    broken = '"D:\\data"'
    (folder / 'broken.yaml').write_text(f'run_name: x\nsession_paths: []\nlocal_output: {broken}\n', encoding='utf-8')

    async def steps(window):
        await window.see('needs single quotes', 'p.wrong')
        await window.click('Create', 'button.tab')
        monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: 'away' in path and answer.wait(60) and 'no answer' or real(path))
        await window.type('Recordings folder', str(tmp_path / 'away'))
        await asyncio.sleep(.2)
        await window.type('Recordings folder', str(tmp_path / 'nowhere'))
        await window.see('There is no folder', 'p.wrong')
        answer.set()
        assert window.find('Recordings folder', 'input')[0].props['^value'] == str(tmp_path / 'nowhere')
        await window.type('Recordings folder', str(raw))
        await window.click('recording_1', 'button.take')
        await window.click('Create session')
        await window.see('Start', 'button.first-choice')
        new, = {*folder.iterdir()} - {folder / 'good.yaml', folder / 'broken.yaml'}
        assert load_config(new)['local_output'].parent == folder / 'local'

        # Only the broken one is left, so it asks for the folders
        for file in (new, folder / 'good.yaml'):
            file.unlink()
        await window.click('Create', 'button.tab')
        await window.type('Results folder', str(tmp_path / 'nowhere'))
        await window.click('recording_0', 'button.take')
        await window.see('There is no folder', 'p.wrong')
        await window.see('Correct the folder for the results')
        assert window.find('Create session', 'button')[0].props['disabled']
        assert window.find('Results folder', 'input')[0].props['^value'] == str(tmp_path / 'nowhere')
        assert [file.name for file in folder.glob('*.yaml')] == ['broken.yaml']
    on_page(folder, steps)


def test_two_sessions_never_share_their_results(tmp_path, sessions):
    """A run is known by its folder. With the same one, a session would show the other run, stop it and replace its files."""
    folder = tmp_path / 'new'
    for i, name in enumerate(('one', 'two')):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
        os.utime(folder / f'{name}.yaml', (i + 1, i + 1))
    (folder / 'local' / 'old' / 'ProbeA').mkdir(parents=True)       # results of a session that is not on the list any more
    before = (folder / 'two.yaml').read_bytes()

    async def steps(window):
        await window.click('Settings', 'button.tab')
        for name, why in (('One', 'Another session is called one'), ('old', 'There are results called old')):
            await window.type('Name', name)
            await window.see(why, 'p.toast')
        assert (folder / 'two.yaml').read_bytes() == before
        await window.type('Name', 'three')
        await window.until(lambda: load_config(folder / 'two.yaml')['run_name'] == 'three')
    on_page(folder, steps)


def test_not_enough_space_is_said_before_the_start(tmp_path, sessions, monkeypatch):
    folder, room = tmp_path / 'new', [10**15]
    write_config(folder, sessions, remote_output=None)
    monkeypatch.setattr(page.look.plots, 'free', lambda place: room[0])
    monkeypatch.setattr(page, 'FULL', 1)

    async def steps(window):
        await window.see('Start', 'button.first-choice')
        await asyncio.sleep(1)
        assert not window.find('Not enough space')
        room[0] = 1000
        await window.click('Not enough space for the results', 'button.need')
        await window.see('Not enough space', 'b.wrong')
        room[0] = 10**15
        await window.until(lambda: not window.find('Not enough space'))
    on_page(folder, steps)


# ── A run ─────────────────────────────────────────────────────

def test_start_stop_and_go_on(tmp_path, sessions, monkeypatch):
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    folder = tmp_path / 'new'
    write_config(folder, sessions, probe_filter=['ProbeB'])

    async def steps(window):
        await window.click('Start')
        await window.see('ProbeA, sort: running', seconds=60)
        await window.see('Running since', 'p.news')
        await window.click('ProbeA, sort: running')
        await window.see('Drift correction', 'li')
        await window.see('Computing drift correction', 'div.log')
        assert [window.cell('ProbeA', step) for step in ('align', 'copy')] == ['', ''] and window.find('waiting, after sort', 'button.cell.wait')
        for step, probe in (('sync', 'ProbeA'), ('join', 'ADC'), ('sort', 'ProbeA'), ('align', 'ProbeA'), ('copy', 'ADC')):
            await window.click(f'{probe}, {step}:')
            await window.see(step, 'section.mod.step')
        await window.click('ProbeA, sort: running')
        await window.click('Settings', 'button.tab')
        await window.see('Locked while it runs')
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
        assert (await window.see('Replace', 'button')).props['disabled']        # for a moment, or a double click would do it
        assert runner.line() == []
        await window.click('Replace')
        await window.click('1 problem', seconds=60)
        await window.see('ValueError: No spikes detected', 'div.log')
        assert not window.find('cli.py', 'div.log') and sort.stat().st_mtime_ns == before

        # Other recordings: replace, or keep both
        monkeypatch.delenv('KILOSORT_FAILS_FOR')
        write_config(finished, sessions[:1])
        await window.until(lambda: window.cell('ProbeB', 'sort') and window.find('ProbeB, sort: out of date'))
        assert window.cell('ProbeB', 'sort') == 'out of date'
        await window.click('Continue')
        await window.see('Replace the sort of ProbeB?')
        await window.click('Keep both')
        await window.see('All done', seconds=60)
        new = load_config(finished / 'test_run2.yaml')
        assert new['run_name'] == 'test_run2' and new['session_paths'] == sessions[:1] and sort.stat().st_mtime_ns == before
        assert (finished / 'local' / 'test_run2' / 'ProbeB' / 'kilosort' / 'spike_times.npy').exists()
        assert says(finished)['run_name'] == 'Test' and says(finished)['session_paths'] == sessions      # as it was when it ran
    on_page(finished, steps)


def test_an_answer_counts_only_for_what_was_asked(finished, sessions, monkeypatch):
    monkeypatch.setattr(page, 'FULL', 1)

    async def steps(window):
        await window.click('', 'button.rh', title=sessions[0])
        await window.click('Leave out')
        await window.click('Continue')
        await window.see('Replace the sort of ProbeA, ProbeB?')
        await window.click('Undo')
        await window.see('All done')
        assert not window.find('Replace the sort')
        await window.click('Settings', 'button.tab')
        await window.see('Name', 'section.part')
        assert not window.find('Name', 'input')      # there are results in a folder with this name, so it stays
        shutil.rmtree(finished / 'local' / 'test')
        await asyncio.sleep(3)
        assert not window.find('Name', 'input')      # also if they are only on the server

        shutil.move(finished / 'remote' / 'test', finished / 'moved')
        field = await window.see('Name', 'input')
        shutil.move(finished / 'moved', finished / 'remote' / 'test')
        await window.until(lambda: not window.find('Name', 'input'))
        await field.shown.on['change']('another')       # typed just before the page knew
        await window.see('so this session keeps its name')
        assert says(finished)['run_name'] == 'Test' and runner.line() == []
    on_page(finished, steps)


def test_the_question_goes_when_it_is_no_longer_true(finished, sessions):
    """The config can also be changed in another window, or in an editor."""
    async def steps(window):
        await window.see('All done')
        write_config(finished, sessions[:1])
        await window.see('ProbeB, sort: out of date', 'button.cell')
        await window.click('Continue')
        await window.see('Replace the sort of ProbeA, ProbeB?')
        write_config(finished, sessions)
        await window.see('All done')
        assert not window.find('Replace the sort') and runner.line() == []
    on_page(finished, steps)


def test_what_is_only_on_the_server_stays_as_it_is(finished, sessions, monkeypatch):
    """ProbeA was sorted on another workstation, and someone has worked on it in phy."""
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA')
    mine = finished / 'remote' / 'test' / 'ProbeA' / 'kilosort' / 'cluster_group.tsv'
    mine.write_text(mine.read_text() + '99\tgood\n')
    here = finished / 'local' / 'test' / 'ProbeB' / 'kilosort' / 'cluster_group.tsv'
    os.utime(here, (time.time() + 60,) * 2)     # changed in phy since the copy
    monkeypatch.setattr(page, 'FULL', 1)

    async def steps(window):
        await window.click('Continue')
        await window.see('All done', seconds=60)
        assert not (finished / 'local' / 'test' / 'ProbeA').exists()
        await window.click('ProbeA, copy: done')
        await window.see('on the server', 'section.mod.step')
        assert not window.find('Run again')
        await window.click('ProbeA, sort: done')
        await window.click('Run again')
        await window.see('This replaces the sort on the server')
        await window.click('Keep it')
        assert len(runner.line()) == 1 and '99\tgood' in mine.read_text()

        shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
        await window.click('Continue')
        await window.see('Replace the sort of ProbeB? It is only on the server')
        await window.click('Cancel')
        await window.click('ADC, copy: done')       # this does not touch it
        await window.click('Run again')
        await window.until(lambda: [run['state'] for run in runner.line()] == ['done'] * 2, 60)

        shutil.copytree(finished / 'remote' / 'test' / 'ProbeB' / 'kilosort', finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
        write_config(finished, sessions[:1])
        await window.see('ProbeB, sort: out of date', 'button.cell')
        await window.click('Continue')
        await window.see('Replace the sort of ProbeA, ProbeB? The one of ProbeA is only on the server, maybe from another computer')
        await window.click('Cancel')

        shutil.rmtree(finished / 'local' / 'test')
        write_config(finished, sessions, target_fs=2500.0)
        await window.see('ProbeA, ProbeB are on the server')

        file = finished / 'remote' / 'test' / 'ProbeA' / 'sync_map.npy'      # as an older version made it
        np.save(file, np.load(file)[1:])
        await window.see('on the server with times from an older version, see the README')
    on_page(finished, steps)


def test_a_run_that_does_not_get_to_its_first_step(tmp_path, sessions):
    folder, raw = tmp_path / 'new', tmp_path / 'raw'
    shutil.copytree(sessions[0], raw / 'one')
    config = write_config(folder, [str(raw / 'one')])

    async def steps(window):
        await window.see('Start')
        number = runner.add(str(config), again=[])
        runner.stop(number)
        raw.rename(tmp_path / 'away')
        runner.start(number)
        await window.until(lambda: runner.line()[0]['state'] == 'failed', 60)
        (tmp_path / 'away').rename(raw)
        await window.see('The last run failed Sessions not found')
        await window.see('failed', 'button.ses')
    on_page(folder, steps)


def test_only_what_is_missing_is_done_again(tmp_path, sessions, monkeypatch):
    """Your work in phy stays in every shank that was sorted, also if the config says overwrite: True."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'shank_1')
    folder = tmp_path / 'new'
    write_config(folder, sessions, probe_filter=['ProbeB'], per_shank=True, overwrite=True)
    mine = folder / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'shank_0' / 'cluster_group.tsv'

    async def steps(window):
        await window.click('Start')
        await window.see('1 problem', seconds=60)
        assert [window.cell('ProbeA', step) for step in ('sort', 'align', 'copy')] == ['failed', '', '']
        assert all(window.find(f'ProbeA, {step}: to do, needs sort', 'button.cell') for step in ('align', 'copy'))
        mine.write_text(mine.read_text() + '99\tgood\n')
        monkeypatch.delenv('KILOSORT_FAILS_FOR')
        await window.click('ProbeA, sort: failed')
        await window.click('Run again')
        await window.see('All done', seconds=60)
        await window.click('ProbeA, copy: done')
        await window.click('Run again')
        await window.until(lambda: [run['again'] for run in runner.line() if run['state'] == 'done'][-1:] == [[['copy', 'ProbeA']]], 60)
        assert '99\tgood' in mine.read_text()
    on_page(folder, steps)


# ── A slow server ─────────────────────────────────────────────

def test_a_click_belongs_to_the_session_where_it_was_made(tmp_path, sessions, monkeypatch):
    """The page can still be busy with one session when you go on to the next."""
    folder = tmp_path / 'new'
    texts = [write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml').read_text(encoding='utf-8') for name in ('second', 'first')]
    os.utime(folder / 'second.yaml', (1, 1))
    slow = page.look.look
    monkeypatch.setattr(page.look, 'look', lambda *args: time.sleep(.5) or slow(*args))

    async def steps(window):
        await window.click('Settings', 'button.tab')
        await window.click('2500')
        await window.click('ProbeB', 'button.sw')
        await window.click('Start')
        await window.click('second', aria_current='false')
        await window.until(lambda: runner.line())
        await window.see('second', 'h1')
        first = load_config(folder / 'first.yaml')
        assert first['target_fs'] == 2500 and first['probe_filter'] == ['ProbeB'] and [run['name'] for run in runner.line()] == ['first']
        assert (folder / 'second.yaml').read_text(encoding='utf-8') == texts[0]
        await window.see('Start')
        await window.until(lambda: runner.line()[0]['state'] == 'done', 60)
    on_page(folder, steps, '/?run=first.yaml')


def test_a_folder_that_takes_a_moment_to_answer(tmp_path, sessions, monkeypatch):
    """It belongs to the session where you typed it, and to the run that you start next. A wrong one stops this run."""
    folder, real = tmp_path / 'new', page.configs.wrong_folder
    for name in ('second', 'first'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    for name in ('one', 'two'):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: time.sleep(.5) or real(path))
    to = lambda name: load_config(folder / f'{name}.yaml')['remote_output'].parent.name

    async def steps(window):
        await window.click('Settings', 'button.tab')
        await window.type('Folder for the copy', str(tmp_path / 'one'))
        await window.click('second', aria_current='false')
        await window.until(lambda: to('first') == 'one')
        await window.click('Settings', 'button.tab')
        await window.type('Folder for the copy', str(tmp_path / 'nowhere'))
        await window.click('Start')
        await window.see('There is no folder', 'p.toast')
        await asyncio.sleep(.5)
        assert to('second') == 'remote' and window.find('Start') and runner.line() == []
        await asyncio.sleep(1)
        await window.type('Folder for the copy', str(tmp_path / 'two'))
        await window.click('Start')
        await window.until(lambda: runner.line())
        assert to('second') == 'two' and runner.line()[0]['output'][1] == str(tmp_path / 'two' / 'second')
    on_page(folder, steps, '/?run=first.yaml')


def test_every_session_waits_only_for_its_own_folder(tmp_path, sessions, monkeypatch):
    """You type a folder on a server that is switched off and press Start. Meanwhile, another session starts and stops."""
    monkeypatch.setenv('KILOSORT_TAKES', '60')
    folder, answer, real = tmp_path / 'new', threading.Event(), page.configs.wrong_folder
    for name in ('second', 'first'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: 'away' in path and answer.wait(60) and 'There is no folder' or real(path))

    async def steps(window):
        try:
            await window.click('Settings', 'button.tab')
            await window.type('Folder for the copy', str(tmp_path / 'away'))
            await window.click('Start')
            await window.see('Starting', 'p.news')
            await window.click('second', aria_current='false')
            await window.click('Start')
            await window.see('Running since', 'p.news')
            await window.click('Stop')
            await window.see('Continue')
        finally:
            answer.set()
        await window.see('first did not start. There is no folder', 'p.toast')
        assert [run['name'] for run in runner.line()] == ['second']
    on_page(folder, steps, '/?run=first.yaml')


def test_no_start_without_your_last_change(tmp_path, sessions, monkeypatch):
    folder, real, slow = tmp_path / 'new', page.configs.wrong_folder, page.look.look
    config = write_config(folder, sessions)
    for name in ('one', 'two'):
        (tmp_path / name).mkdir()
    copies_to = lambda: load_config(config)['remote_output'].parent.name

    async def steps(window):
        await window.click('Settings', 'button.tab')
        await window.type('Folder for the results', '')
        await window.click('Start')
        await window.see('test did not start. local_output must be a whole path', 'p.toast')

        # The folder is refused at once, but the board needs longer
        await window.click('Settings', 'button.tab')
        monkeypatch.setattr(page.look, 'look', lambda *args: time.sleep(2) or slow(*args))
        await window.click('Leave out')
        await window.type('Folder for the copy', str(tmp_path / 'nowhere'))
        await window.click('Start')
        await window.see('test did not start. There is no folder', 'p.toast')
        monkeypatch.setattr(page.look, 'look', slow)
        assert runner.line() == [] and copies_to() == 'remote'

        # Also if another folder was right, and for a name
        monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: 'one' in path and time.sleep(1.5) or real(path))
        await window.type('Folder for the copy', str(tmp_path / 'one'))
        await window.click('Settings', 'button.tab')
        await window.type('Folder for the results', str(tmp_path / 'nowhere'))
        await window.click('Start')
        await window.until(lambda: copies_to() == 'one')
        await window.see('test did not start. There is no folder', 'p.toast')
        says = lambda: window.words(window.find('', 'p.toast')[-1])
        await window.type('Folder for the results', str(tmp_path / 'nowhere'))
        await window.until(lambda: says().startswith('There is no folder'))
        await window.click('1250')      # you leave the field with a click on another setting
        await asyncio.sleep(.5)
        assert says().startswith('There is no folder')
        await window.type('Name', 'mouse12: day 3')
        await window.click('Start')
        await window.see('test did not start. A name cannot have : in it', 'p.toast')
        await window.click('Settings', 'button.tab')
        assert runner.line() == []

        # What you have typed last counts, also if it answers first
        monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: 'one' in path and time.sleep(1.5) or real(path))
        await window.type('Folder for the copy', str(tmp_path / 'one'))
        await window.type('Folder for the copy', str(tmp_path / 'two'))
        await window.until(lambda: copies_to() == 'two')
        await asyncio.sleep(2)
        assert copies_to() == 'two'

        # A wrong one that you have corrected does not stop the run
        monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: time.sleep(.5) or real(path))
        await window.type('Folder for the copy', str(tmp_path / 'nowhere'))
        await asyncio.sleep(.1)
        await window.type('Folder for the copy', str(tmp_path / 'one'))
        await window.click('Start')
        await window.until(lambda: runner.line())
        assert runner.line()[0]['output'][1] == str(tmp_path / 'one' / 'test')
        assert not window.find('did not start', 'p.toast')
    on_page(folder, steps)


def test_you_open_another_session_before_the_first_has_started(finished, sessions, monkeypatch):
    """What you have clicked is about the first one, and about how it is after your last change."""
    write_config(finished, sessions).rename(finished / 'a.yaml')
    write_config(finished, sessions[1:], run_name='other').rename(finished / 'b.yaml')
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'concat')
    slow = page.look.look

    async def click_and_go_on(window, button):
        """The list is open already. It is about the first session, and then you open the other one."""
        await window.click(button)
        await asyncio.sleep(.1)        # no hand is faster
        await window.click('other', aria_current='false')
        await window.see('Start')

    async def steps(window):
        await window.see('Continue')
        await window.click('', 'button.rh', title=sessions[0])
        await window.click('Leave out')
        await window.click('ProbeA, align: ')
        await window.see('ProbeA, sort: out of date', 'button.cell')
        await window.see('other', aria_current='false')
        monkeypatch.setattr(page.look, 'look', lambda path, line: path.stem == 'a' and time.sleep(1.5) or slow(path, line))
        await window.click('ProbeB', 'button.sw')
        await click_and_go_on(window, 'Run again')
        await window.see('test did not start, because a sort is in the way', 'p.toast')
        assert runner.line() == []

        await window.click('test', aria_current='false')
        write_config(finished, sessions).replace(finished / 'a.yaml')
        await window.see('ProbeA, sort: done', 'button.cell')
        await window.click('', 'button.rh', title=sessions[0])
        await window.click('Leave out')
        await window.see('ProbeA, sort: out of date', 'button.cell')
        await window.see('other', aria_current='false')
        await window.click('Undo')
        await click_and_go_on(window, 'Continue')
        await window.until(lambda: runner.line())
        assert [(run['name'], run['again']) for run in runner.line()] == [('test', [])]
        await window.see('other', 'h1')
    on_page(finished, steps, '/?run=a.yaml')


def test_another_workstation_copies_its_probe(finished, monkeypatch):
    """Its joined file takes long. Until its sort is there, the time that is left cannot be known."""
    there = finished / 'remote' / 'test' / 'ProbeB'
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB')
    for folder in ('kilosort', 'status'):
        shutil.rmtree(there / folder)
    record = {'state': 'running', 'started': '2026-01-01 10:00:00+01:00', 'computer': 'RIG-2', 'settings': {}}
    write_record(there / 'status' / 'copy.json', record)
    monkeypatch.setattr(page, 'FULL', 1)

    async def steps(window):
        await window.see('ProbeA, sort: done', 'button.cell')
        await window.see('Continue')
        write_record(there / 'status' / 'copy.json', record | {'state': 'stopped'})
        for folder in ('kilosort', 'status'):
            shutil.copytree(finished / 'remote' / 'test' / 'ProbeA' / folder, there / folder, dirs_exist_ok=True, ignore=lambda *_: ['copy.json'])
        await window.see('The copy of ProbeB is not finished')
    on_page(finished, steps)


def test_a_click_before_the_plots_are_there(finished, sessions, monkeypatch):
    """You take back a change, so the board has a recording that has no plot yet."""
    slow = page.look.ASK['strips']

    async def steps(window):
        await window.see('All done')
        await window.click('', 'button.rh', title=sessions[0])
        await window.click('Leave out')
        await window.see('Continue')
        await asyncio.sleep(.5)
        monkeypatch.setitem(page.look.ASK, 'strips', lambda *args: time.sleep(1) or slow(*args))
        shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'concat')
        await window.click('Undo')
        await window.see('ProbeA, sort: done', 'button.cell')
        await window.click('Continue')
        await window.until(lambda: [run['state'] for run in runner.line()] == ['done'])
    on_page(finished, steps)


@pytest.mark.parametrize('step', ['sort', None])
def test_you_leave_out_the_probe_that_is_open(finished, sessions, monkeypatch, step):
    """The panels go on to the next probe if a step is open. Until the probe is read, the page still does what you click."""
    real, answer = page.look.ASK['probe'], threading.Event()

    async def steps(window):
        await window.click('ProbeB', 'button.nm')
        await window.see('2 good of 4', 'probe-map')
        if step:
            await window.click(f'ProbeB, {step}: done')
        monkeypatch.setitem(page.look.ASK, 'probe', lambda *args: answer.wait(60) and real(*args))
        await window.click('ProbeB', 'button.sw')
        await window.see('left out', 'button.nm')
        await window.click('', 'button.rh', title=sessions[0])
        await window.see('Next pulse', 'button')
        titles = ['ProbeA sort', 'ProbeA'] if step else ['ProbeB']
        await window.until(lambda: [one.props['aria-label'] for one in window.find('', 'section.mod')][2:] == titles)
        answer.set()
        await window.see('2 good of 4' if step else '8 contacts', 'probe-map')
    on_page(finished, steps)


def test_the_size_of_a_copy(finished, sessions, monkeypatch):
    """To add up a copy on a slow server takes much longer than to look whether it is there, so only its panel does it."""
    real, answer, asked = page.look.ASK['copied'], threading.Event(), []
    monkeypatch.setitem(page.look.ASK, 'copied', lambda run, name: asked.append(name) or answer.wait(60) and real(run, name))

    async def steps(window):
        await window.see('All done')
        await asyncio.sleep(2)
        assert not asked and window.find('ProbeA, copy: done', 'button.cell')
        await window.click('ProbeA, copy: done')
        await window.see('Waiting for the server', 'p.toast')

        # The board does not wait for it
        write_config(finished, sessions[:1])
        await window.see('ProbeB, sort: out of date', 'button.cell', seconds=page.PATIENCE - 1)
        await window.click('ProbeA, sort:', 'button.cell')
        assert not window.find('Waiting for the server', 'p.toast')
        await window.click('ProbeA, copy:', 'button.cell')
        answer.set()
        await window.see('MB on the server', 'p.much')

        # After a new copy it is added up again
        monkeypatch.setitem(page.look.ASK, 'copied', lambda *_: 5 * 1024 ** 2)
        record = finished / 'local' / 'test' / 'ProbeA' / 'status' / 'copy.json'
        write_record(record, json.loads(record.read_text(encoding='utf-8')) | {'started': '2030-01-01 10:00:00+01:00'})
        await window.see('5 MB on the server', 'p.much', seconds=page.FULL / 2)

        # Also if its panel was closed meanwhile
        await window.click('ProbeA, sort:', 'button.cell')
        monkeypatch.setitem(page.look.ASK, 'copied', lambda *_: 7 * 1024 ** 2)
        write_record(record, json.loads(record.read_text(encoding='utf-8')) | {'started': '2030-01-02 10:00:00+01:00'})
        await asyncio.sleep(3)
        await window.click('ProbeA, copy:', 'button.cell')
        await window.see('7 MB on the server', 'p.much', seconds=page.FULL / 2)

        # From time to time it is added up again, and meanwhile the size from before is enough
        answer.clear()
        asked.clear()
        monkeypatch.setitem(page.look.ASK, 'copied', lambda run, name: asked.append(name) or answer.wait(60) and real(run, name))
        monkeypatch.setattr(page, 'FULL', 1)
        monkeypatch.setattr(page, 'PATIENCE', 1)
        while not asked:
            await asyncio.sleep(.2)
        await asyncio.sleep(3)
        assert window.find('7 MB on the server', 'p.much') and not window.find('Waiting for the server', 'p.toast')
        answer.set()
    on_page(finished, steps)


def test_keep_both_waits_for_your_last_change(finished, sessions, monkeypatch):
    real = page.configs.wrong_folder
    (finished / 'new_server').mkdir()

    async def steps(window):
        await window.see('All done')
        write_config(finished, sessions[:1])
        await window.see('ProbeB, sort: out of date', 'button.cell')
        await window.click('Settings', 'button.tab')
        await window.click('Continue')
        await window.until(lambda: not window.find('Keep both', 'button')[0].props.get('disabled'))
        monkeypatch.setattr(page.configs, 'wrong_folder', lambda path: time.sleep(1) or real(path))
        await window.type('Folder for the copy', str(finished / 'new_server'))
        await window.click('Keep both')
        await window.see('test_run2', 'h1')
        assert runner.line()[0]['output'][1] == str(finished / 'new_server' / 'test_run2')
        assert load_config(finished / 'config.yaml')['remote_output'] == finished / 'remote' / 'test'
    on_page(finished, steps)


def test_an_old_yes_does_not_count_for_ever(finished, monkeypatch):
    """You let a sort be replaced, change your mind, stop, and copy the old one back from the server."""
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    here, there = finished / 'local' / 'test' / 'ProbeB', finished / 'remote' / 'test' / 'ProbeB'
    shutil.rmtree(here / 'kilosort')

    async def steps(window):
        await window.click('Continue')
        await window.click('Replace')
        await window.see('ProbeB, sort: running', 'button.cell')
        await window.click('Stop')
        await window.see('ProbeB, sort: stopped', 'button.cell')
        shutil.copytree(there / 'kilosort', here / 'kilosort', dirs_exist_ok=True)
        shutil.copy2(there / 'status' / 'sort.json', here / 'status' / 'sort.json')
        (here / 'kilosort' / 'cluster_group.tsv').write_text('cluster_id\tgroup\n77\tgood\n')
        await window.see('ProbeB, sort: done', 'button.cell')
        await window.click('Continue')
        await window.see('All done')
        assert all('77' in (place / 'kilosort' / 'cluster_group.tsv').read_text() for place in (here, there))
    on_page(finished, steps)


def test_a_new_session_on_a_slow_server(finished, sessions, monkeypatch):
    """Keep both starts the new run although its board takes long, and a day is taken although the page is busy."""
    slow = page.look.look
    monkeypatch.setattr(page, 'PATIENCE', .1)

    async def steps(window):
        await window.see('All done')
        write_config(finished, sessions[:1])
        await window.see('ProbeB, sort: out of date', 'button.cell')
        monkeypatch.setattr(page.look, 'look', lambda *args: time.sleep(1.5) or slow(*args))
        await window.click('Continue')
        await window.click('Keep both')
        await window.until(lambda: [run['name'] for run in runner.line()] == ['test_run2'])
        await window.click('ProbeB', 'button.sw', seconds=60)
        await window.click('Create', 'button.tab')
        await window.click('recording_1', 'button.take', seconds=60)
        await window.click('Create session', seconds=60)
        await window.until(lambda: len([*finished.glob('*.yaml')]) == 3)
    on_page(finished, steps)


def test_a_server_that_does_not_answer(tmp_path, sessions, monkeypatch):
    """It stops one session, and not the page."""
    folder, answer, real = tmp_path / 'new', threading.Event(), page.look.look
    for name in ('good', 'bad'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    monkeypatch.setattr(page, 'PATIENCE', .3)
    monkeypatch.setattr(page.look, 'look', lambda path, line: path.stem == 'bad' and answer.wait(60) or real(path, line))

    async def steps(window):
        try:
            await window.see('Waiting for the server', 'p.toast')
            await window.click('good', aria_current='false')
            await window.click('Start')
            await window.see('Stop')
            await window.click('Stop')
            await window.until(lambda: [run['state'] for run in runner.line()] == ['stopped'], 60)
        finally:
            answer.set()
        await asyncio.sleep(.5)
        assert window.find('good', 'h1')
    on_page(folder, steps, '/?run=bad.yaml')


def test_many_clicks_while_the_server_does_not_answer(finished, monkeypatch):
    """What is on this computer still shows."""
    answer = threading.Event()
    monkeypatch.setitem(page.look.ASK, 'moment', lambda *args: answer.wait(60) and {})
    monkeypatch.setattr(page, 'PATIENCE', .1)

    async def steps(window):
        try:
            await window.see('All done')
            plot = await window.see('ProbeB during 1', 'button.st')
            for i in range(12):
                window.event(plot, 'click', i / 20)
                await asyncio.sleep(.02)
            await window.see('Waiting for the server', 'p.toast')
            await window.click('ProbeA, sort: done')
            await window.see('Moved by up to')
        finally:
            answer.set()
    on_page(finished, steps)


def test_a_probe_that_is_gone_while_its_panel_is_open(tmp_path, sessions):
    write_session(tmp_path / 'other', probes=['ProbeA', 'Probe7'])
    write_config(tmp_path / 'new', [sessions[0], str(tmp_path / 'other')])

    async def steps(window):
        await window.click('Probe7', 'button.nm')
        await window.see('8 contacts')
        await window.click('', 'button.rh', title=str(tmp_path / 'other'))
        await window.click('Leave out')
        await window.until(lambda: len(window.find('', 'button.rh')) == 1)
        await window.see('This probe is in none of the recordings')
        await window.click('Undo')
        await window.see('8 contacts')
    on_page(tmp_path / 'new', steps)


def test_nothing_waits_for_ever():
    """Python loses this one error between a thread and the page."""
    with pytest.raises(RuntimeError, match='missing'):
        asyncio.run(page.aside(page.DEEDS, lambda: next(iter(()))))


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
        for file in ('style.css', 'archivo.woff2', 'page.js', 'probe.js'):
            assert ask(f'/look/{file}')[0] == 200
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
