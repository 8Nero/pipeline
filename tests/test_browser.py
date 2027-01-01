"""The page itself, in a browser without a window: what you see, and that your clicks reach the server in the right order. It needs
Chrome, Edge or the Chromium of Playwright, and is skipped without one."""
import os
import shutil
import time
from pathlib import Path

import pytest
from playwright.sync_api import Error, expect, sync_playwright

from conftest import write_config
from pipeline import runner
from pipeline.gui import server, when
from pipeline.utils import load_config
from test_page import opened, says      # noqa: F401, opened is a fixture

pytestmark = pytest.mark.usefixtures('own_line')
expect.set_options(timeout=30_000)


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as playwright:
        for how in ({}, {'channel': 'chrome'}, {'channel': 'msedge'}, {'executable_path': '/opt/pw-browsers/chromium'}):
            try:
                found = playwright.chromium.launch(**how)
            except Error:
                continue
            yield found
            found.close()
            return
        if os.environ.get('CI'):
            raise RuntimeError('There is no browser for these tests')
        pytest.skip('There is no browser')


@pytest.fixture
def window(browser, opened):        # noqa: F811
    """Opens the page of a folder in the browser. Nothing may go wrong unseen."""
    wrong, tabs = [], []

    def go(folder, which=''):
        page = opened(folder)
        tab = browser.new_page(viewport={'width': 1440, 'height': 900})
        tab.on('pageerror', lambda error: wrong.append(str(error)))
        tab.on('console', lambda said: said.type == 'error' and wrong.append(said.text))
        tab.goto(f'http://127.0.0.1:{page.port}/{which and "#" + which}')
        tabs.append(tab)
        return tab
    yield go
    for tab in tabs:
        tab.close()
    assert not wrong, wrong[0]


def button(tab, name, **more):
    return tab.get_by_role('button', name=name, exact=True, **more)


def test_you_see_the_units_where_they_are(finished, window):
    tab = window(finished)
    probe = tab.get_by_role('region', name='ProbeA')
    expect(probe).to_contain_text('2good units of 4')
    expect(probe.locator('.shank')).to_have_count(4)
    expect(probe.locator('.units circle')).to_have_count(4)
    expect(probe.locator('.units .good')).to_have_count(2)
    expect(tab.get_by_role('navigation')).to_contain_text('test22')
    probe.locator('.units .good').first.hover()
    expect(probe).to_contain_text('Unit 0, good')
    expect(probe).to_contain_text('100 spikes')
    tab.mouse.move(5, 500)
    expect(probe).to_contain_text('good units of 4')

    button(tab, 'Log').click()
    expect(tab.get_by_role('complementary')).to_contain_text('All jobs done')
    tab.get_by_role('complementary').get_by_role('button', name='ProbeB').click()
    expect(tab.get_by_role('complementary')).to_contain_text('Sorting finished.')
    tab.keyboard.press('Escape')
    expect(tab.get_by_role('complementary')).to_have_count(0)


def test_a_closer_look(finished, sessions, window):
    """A unit, the clock, another session over this one, and the replay."""
    shutil.copytree(finished / 'local/test', finished / 'local/other')
    (finished / 'config.yaml').rename(finished / 'test.yaml')
    write_config(finished, sessions, run_name='other').rename(finished / 'other.yaml')
    tab = window(finished, 'test.yaml')
    probe, side = tab.get_by_role('region', name='ProbeA'), tab.get_by_role('complementary')
    probe.locator('.units .good').first.click()
    expect(side).to_contain_text('Unit 0, good')
    expect(side.locator('.waves .best')).to_have_count(1)
    expect(probe.locator('.print .chosen')).to_have_count(1)
    assert 1 <= probe.locator('.print circle:not(.chosen)').count() <= 4         # of 8 contacts
    probe.get_by_role('group').focus()
    tab.keyboard.press('Escape')
    expect(side).to_have_count(0)
    expect(probe.locator('.print circle')).to_have_count(0)
    tab.keyboard.press('Enter')
    expect(side).to_contain_text(', good')

    probe.get_by_role('button', name='µs').click()
    expect(side).to_contain_text('Clock of ProbeA')
    expect(side.locator('.bars')).to_have_count(2)
    expect(side.get_by_role('link', name='Drift over time')).to_be_visible()
    tab.keyboard.press('Escape')

    tab.get_by_role('navigation').get_by_role('button', name='other').hover()
    expect(probe).to_contain_text('2 in other, the rings')
    expect(probe.locator('.other circle')).to_have_count(2)
    tab.mouse.move(700, 5)
    expect(probe.locator('.other circle')).to_have_count(0)

    dot, chips = probe.locator('.units circle').first, tab.get_by_role('list', name='Recordings').get_by_role('listitem')
    assert dot.evaluate('dot => dot.style.opacity') == ''
    button(tab, 'Play').click()
    expect(chips.first).to_contain_text(' of 8 s')
    expect(probe).to_contain_text('Tissue')
    button(tab, 'Pause').click()
    assert dot.evaluate('dot => dot.style.opacity') != ''
    chips.nth(1).click()
    expect(chips.nth(1)).to_contain_text('0:00 of 8 s')
    button(tab, 'Go on').click()
    button(tab, 'End').click()
    expect(chips.nth(1)).not_to_contain_text(' of ')
    assert dot.evaluate('dot => dot.style.opacity + dot.style.translate + dot.style.scale') == ''


def test_from_the_first_folder_to_the_last_result(tmp_path, sessions, window):
    raw, results = tmp_path / 'raw', tmp_path / 'results'
    results.mkdir()
    for path, name in zip(sessions, ('m12_2026-12-15_10-12-00', 'm12_2026-12-15_13-40-00')):
        shutil.copytree(path, raw / name)
    server.home().mkdir(parents=True)
    tab = window(server.home())

    # One folder after the other. The list shows at once what is in the first one
    expect(tab.get_by_role('heading', name='Where are your recordings?')).to_be_visible()
    tab.get_by_label('Folder', exact=True).fill(str(tmp_path))
    tab.keyboard.press('Tab')
    button(tab, 'raw').click()
    expect(tab.locator('.take')).to_contain_text('2 recordings, the latest from 2026-12-15')
    button(tab, 'Use this folder').click()
    expect(tab.get_by_role('heading', name='Where should the results go?')).to_be_visible()
    expect(tab.get_by_role('navigation')).to_contain_text('m12_2026-12-15')
    tab.get_by_label('Folder', exact=True).fill(str(results))
    tab.keyboard.press('Tab')
    button(tab, 'New folder').click()
    tab.get_by_label('Name of the new folder').fill('sorted')
    button(tab, 'Create').click()
    expect(tab.get_by_label('Folder', exact=True)).to_have_value(str(results / 'sorted'))
    button(tab, 'Use this folder').click()
    button(tab, 'No copy').click()
    chips = tab.get_by_role('list', name='Recordings').get_by_role('listitem')
    expect(chips).to_have_count(2)

    # The second recording comes first now. This makes it a session, and the page goes on with it
    chips.nth(1).focus()
    tab.keyboard.press('ArrowLeft')
    expect(chips.first).to_have_attribute('title', str(raw / 'm12_2026-12-15_13-40-00'))
    config, = server.home().glob('*.yaml')
    assert load_config(config)['session_paths'][0].endswith('13-40-00')
    chips.first.hover()
    chips.first.get_by_role('button', name='Leave out').click()
    expect(chips.filter(has_not_text='Add')).to_have_count(1)
    button(tab, 'Add').click()
    tab.get_by_role('button', name='m12_2026-12-15_13-40-00').click()
    expect(chips.filter(has_not_text='Add')).to_have_count(2)

    tab.get_by_role('region', name='ProbeB').hover()
    tab.get_by_role('region', name='ProbeB').get_by_role('button', name='Leave out').click()
    expect(tab.get_by_role('region', name='ProbeB')).to_contain_text('Left out')
    button(tab, 'Sort').click()
    expect(tab.get_by_role('region', name='ProbeA').get_by_role('img', name='Sort: ')).to_be_visible()         # the squares
    expect(tab.get_by_role('region', name='ProbeA')).to_contain_text('2good units of 4')
    expect(button(tab, 'Open folder')).to_be_visible()
    expect(tab.locator('.row')).to_have_count(0)
    assert (results / 'sorted' / 'm12_2026-12-15').is_dir()
    assert load_config(config)['probe_filter'] == ['ProbeB'] and load_config(config)['session_paths'][1].endswith('13-40-00')


def test_no_setup_with_sessions_of_your_own(finished, window, monkeypatch):
    """Also if nobody has said where new recordings are."""
    monkeypatch.setattr(server, 'folders', lambda: {'raw': '', 'local_output': '', 'remote_output': ''})
    tab = window(finished)
    expect(tab.get_by_role('region', name='ProbeA')).to_contain_text('good units')
    expect(tab.get_by_role('heading', name='Set up the pipeline')).to_have_count(0)


def test_a_question_needs_an_answer(finished, sessions, window):
    """An accidental double click on the button that asks must not answer as well."""
    write_config(finished, sessions[:1])
    tab, asked = window(finished), lambda: tab.get_by_role('alertdialog')
    button(tab, 'Continue').click()
    expect(asked()).to_contain_text('Replace the sort of ProbeA and ProbeB?')
    tab.keyboard.press('Escape')
    expect(asked()).to_have_count(0)
    button(tab, 'Continue').dblclick()
    expect(asked()).to_be_visible()
    time.sleep(1)
    assert runner.line() == []
    button(tab, 'Keep both').click()
    expect(tab.get_by_role('heading', name='test_run2')).to_be_visible()
    expect(button(tab, 'Open folder')).to_be_visible()
    assert [run['name'] for run in runner.line()] == ['test_run2'] and says(finished)['session_paths'] == sessions


def test_no_start_without_your_last_change(tmp_path, sessions, monkeypatch, window):
    """You type a folder and press Sort at once. The start comes after the folder, and not at all if that was refused."""
    folder, real = tmp_path / 'new', server.configs.wrong_folder
    config = write_config(folder, sessions)
    (tmp_path / 'right').mkdir()
    monkeypatch.setattr(server.configs, 'wrong_folder', lambda path: time.sleep(1) or real(path))
    tab = window(folder)
    button(tab, 'Settings').click()
    tab.get_by_label('Copy to').fill(str(tmp_path / 'nowhere'))
    button(tab, 'Sort').click()
    expect(tab.get_by_role('status')).to_contain_text('There is no folder')
    time.sleep(1)
    assert runner.line() == [] and load_config(config)['remote_output'].parent.name == 'remote'
    tab.get_by_label('Copy to').fill(str(tmp_path / 'right'))
    button(tab, 'Sort').click()
    expect(button(tab, 'Open folder')).to_be_visible()
    assert runner.line()[0]['output'][1] == str(tmp_path / 'right' / 'test')


def test_a_click_belongs_to_the_session_where_it_was_made(tmp_path, sessions, monkeypatch, window):
    """The page can still be busy with one session when you go on to the next."""
    folder, slow = tmp_path / 'new', server.look.look
    for name in ('second', 'first'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    before = (folder / 'second.yaml').read_bytes()
    tab = window(folder, 'first.yaml')
    button(tab, 'Settings').click()
    expect(tab.get_by_label('Name')).to_have_value('first')
    monkeypatch.setattr(server.look, 'look', lambda *args: time.sleep(.5) or slow(*args))
    button(tab, 'Sort each').click()
    button(tab, 'Sort').click()
    tab.get_by_role('navigation').get_by_role('button', name='second').click()
    expect(tab.get_by_role('heading', name='second')).to_be_visible()
    expect(tab.get_by_role('navigation').get_by_role('button', name='first')).to_contain_text('44')       # two good units on each of two shanks
    expect(tab.get_by_role('heading', name='second')).to_be_visible()
    assert [run['name'] for run in runner.line()] == ['first'] and load_config(folder / 'first.yaml')['per_shank']
    assert (folder / 'second.yaml').read_bytes() == before


def test_what_you_type_stays_while_the_page_goes_on(tmp_path, sessions, window):
    """It is drawn anew every second."""
    write_config(tmp_path / 'new', sessions)
    tab = window(tmp_path / 'new')
    button(tab, 'Settings').click()
    tab.get_by_label('Name').fill('mou')
    time.sleep(2.5)
    tab.keyboard.type('se_12')
    expect(tab.get_by_label('Name')).to_have_value('mouse_12')
    tab.keyboard.press('Tab')
    expect(tab.get_by_role('heading', name='mouse_12')).to_be_visible()
    assert Path(tmp_path / 'new' / 'config.yaml').exists() and load_config(tmp_path / 'new' / 'config.yaml')['run_name'] == 'mouse_12'


def test_a_narrow_window(finished, window):
    """Nothing is cut off at the side."""
    tab = window(finished)
    for width in (1000, 420):
        tab.set_viewport_size({'width': width, 'height': 800})
        expect(tab.get_by_role('region', name='ProbeB').locator('.units circle')).to_have_count(4)
        assert tab.evaluate('document.documentElement.scrollWidth') <= width


def test_viz_beside_the_probes(finished, window):
    """The real viz, where it is installed and can draw: what you choose on one side shows on the other, and it ends with the page."""
    pytest.importorskip('viz')
    pytest.importorskip('uvicorn')
    tab = window(finished)
    button(tab, 'viz').click()
    expect(tab.locator('iframe')).to_be_visible(timeout=90_000)
    expect(tab.locator('.time .note')).to_have_count(0, timeout=90_000)
    (process, *_), = when.SHOWN.values()
    figure = tab.frame_locator('iframe')
    expect(figure.locator('canvas, img').first).to_be_visible()
    told = []
    tab.on('requestfinished', lambda asked: asked.url.endswith('/do') and told.append((asked.post_data_json, asked.response().status)))

    good = server.look_at(finished / 'config.yaml', runner.line())
    numbers = [one[4] for one in server.look.probe(good, 'ProbeA')['units'] if one[3]]
    tab.get_by_role('region', name='ProbeA').get_by_role('group').focus()
    tab.keyboard.press('ArrowUp')
    expect(tab.locator('aside.unit')).to_be_visible()
    tab.get_by_role('list', name='Recordings').get_by_role('listitem').nth(1).click()
    for _ in range(100):
        if len(told) >= 2:
            break
        tab.wait_for_timeout(100)
    (said, one), (then, two) = told[:2]
    assert said['unit'][0] == 'ProbeA units' and said['unit'][1] in numbers and one == two == 200
    assert then['time'] > 0

    button(tab, 'viz').click()
    expect(tab.locator('iframe')).to_have_count(0)
    button(tab, 'viz').click()          # it was still there
    expect(tab.locator('iframe.ready')).to_be_visible(timeout=10_000)
    assert [one[0] for one in when.SHOWN.values()] == [process]

    # Anything that changes the session ends it, and it comes back at the same moment
    tab.get_by_role('list', name='Recordings').get_by_role('listitem').nth(1).click()
    tab.wait_for_timeout(1000)
    tab.get_by_role('list', name='Recordings').get_by_role('listitem').first.press('Delete')
    expect(tab.locator('iframe')).to_have_count(0)
    expect(tab.locator('iframe.ready')).to_be_visible(timeout=90_000)
    assert process.poll() is not None
    (again, *_), = when.SHOWN.values()
    button(tab, 'viz').click()
    expect(tab.locator('iframe')).to_have_count(0)
    when.close()
    assert again.poll() is not None and not when.SHOWN and not when.SPARE
