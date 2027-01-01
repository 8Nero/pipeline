"""The config files as the page writes them: only the wanted value changes, and nobody else loses anything."""
import os
import random
from pathlib import Path

import pytest
import yaml

from pipeline.gui import configs
from pipeline.gui.configs import change, check, find, compose, free_name, read, short_names, new_name, write, write_new, wrong_folder, wrong_name

TEMPLATE = Path(__file__).parent.parent / 'config_template.yaml'
GOOD = """# Mouse 12, Мышь
run_name: 'x'       # a name
session_paths:   # all of them
  # the first day
  - '/a'     # short
  - "/b"

  # - '/c'   # loose cable
  - /d
  # - '/e'
local_output: '/results'
remote_output:
verbose: True
overwrite: False
job_kwargs: {progress_bar: False}
"""


# ── Change ────────────────────────────────────────────────────

def make(folder, *about, **values):
    """Write the config of a new session, as the page does when you start it."""
    name, text = compose(folder, *about, **values)
    return write_new(folder / f'{name}.yaml', text)


@pytest.mark.parametrize('name, value, old, now', [
    ('run_name', 'Monday 3', '"my_session"', "'Monday 3'"),
    ('copy_joined', False, 'copy_joined: True', 'copy_joined: False'),
    ('target_fs', None, 'target_fs: 1250.0', 'target_fs: '),
    ('target_fs', 2500.0, 'target_fs: 1250.0', 'target_fs: 2500.0'),
    ('local_output', r'D:\new data', '"/local/disk"', r"'D:\new data'"),
    ('remote_output', r'\\server\share', '"/remote/storage"', r"'\\server\share'"),
    ('session_paths', ['/path/to/session2'], '  - "/path/to/session1"\n', ''),
    ('session_paths', ['/path/to/session1', r'D:\2', '/path/to/session2'], 'n1"\n', 'n1"\n  - \'D:\\2\'\n'),
])
@pytest.mark.parametrize('end', ['\n', '\r\n'])
def test_only_the_value_changes(name, value, old, now, end):
    text = TEMPLATE.read_text(encoding='utf-8')
    assert text.count(old) == 1 and change(text) == text
    lines = lambda text: text.replace('\n', end)
    assert change(lines(text), **{name: value}) == lines(text).replace(lines(old), lines(now), 1)


def test_items_of_a_list_keep_their_lines_and_comments():
    assert change(GOOD, session_paths=['/a', '/d']) == GOOD.replace('  - "/b"\n', '')
    assert change(GOOD, session_paths=['/b', '/d', '/a']).splitlines()[2:10] == [
        'session_paths:   # all of them', '  # the first day', '  - "/b"', '  - /d', '', "  # - '/c'   # loose cable", "  - '/a'     # short", "  # - '/e'"]
    assert yaml.safe_load(change(GOOD, probe_filter=['ProbeA']))['probe_filter'] == ['ProbeA']


def test_random_changes():
    """The value is right, everything else says the same, and no comment is lost except behind an item that goes."""
    dice, names = random.Random(1), ['/a', '/b', '/d', r'D:\data\x', '\\\\server\\share', "it's", 'a # b', 'a: b', 'yes', '12', 'Мышь 鼠', 'say "a"']
    for _ in range(500):
        text = GOOD if dice.random() < .5 else GOOD.replace('\n', '\r\n')
        for _ in range(dice.randint(1, 4)):
            before = yaml.safe_load(text)
            name = dice.choice(['run_name', 'session_paths', 'session_paths', 'probe_filter', 'target_fs', 'per_shank'])
            value = {'run_name': dice.choice(names), 'target_fs': dice.choice([None, 1000.0]), 'per_shank': dice.random() < .5}.get(
                name, dice.sample(names, dice.randint(1, 5)))
            text = change(text, **{name: value})
            assert yaml.safe_load(text) == before | {name: value}
        for comment in ('# Mouse 12, Мышь', '# a name', '# all of them', '# the first day', "# - '/c'   # loose cable", "# - '/e'"):
            assert text.count(comment) == 1


def test_what_would_lose_a_comment_is_refused():
    for text, values in [("probe_filter: ['A',  # one\n  'B']\n", {'probe_filter': ['A']}), ('a: &x 1\nb: *x\n', {'a': 2}),
                         ('a: 1\nb: 2\t# x\n', {'a': 2}), ('a: |\n  x\n', {'a': 'y'})]:
        with pytest.raises(ValueError, match='editor|cannot be read'):
            change(text, **values)


# ── Read and write ────────────────────────────────────────────

def test_nobody_else_loses_anything(tmp_path):
    file = tmp_path / 'a.yaml'
    file.write_bytes(GOOD.replace('\n', '\r\n').encode())
    before = read(file)
    write(file, change(before, run_name='y'), before)
    assert file.read_bytes() == GOOD.replace("'x'", "'y'").replace('\n', '\r\n').encode()
    with pytest.raises(ValueError, match='a.yaml was changed in another program'):
        write(file, 'mine', before)
    assert read(file) == before.replace("'x'", "'y'") and [*tmp_path.iterdir()] == [file]


@pytest.mark.skipif(os.name == 'nt', reason='links need more rights on Windows')
def test_a_link_stays_a_link(tmp_path):
    (tmp_path / 'a.yaml').write_text(GOOD, encoding='utf-8')
    (tmp_path / 'b.yaml').symlink_to(tmp_path / 'a.yaml')
    (tmp_path / 'a.yaml').chmod(0o640)
    write(tmp_path / 'b.yaml', 'new', GOOD)
    assert (tmp_path / 'b.yaml').is_symlink() and read(tmp_path / 'a.yaml') == 'new'
    assert (tmp_path / 'a.yaml').stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(os.name != 'nt', reason='only Windows locks open files')
def test_a_file_that_is_open_in_another_program(tmp_path):
    file = tmp_path / 'a.yaml'
    file.write_bytes(GOOD.encode())
    with open(file), pytest.raises(ValueError, match='open in another program'):
        write(file, 'mine', GOOD)
    assert read(file) == GOOD and [*tmp_path.iterdir()] == [file]


def test_which_files_are_configs(tmp_path):
    files = {'one.yaml': GOOD, 'two.yml': GOOD, 'config_template.yaml': TEMPLATE.read_text(encoding='utf-8'), 'environment.yaml': 'name: x\n',
             'notes.txt': GOOD, 'one.yaml.part': GOOD}
    for i, (name, text) in enumerate(files.items()):
        (tmp_path / name).write_text(text, encoding='utf-8')
        os.utime(tmp_path / name, (i, i))
    (tmp_path / 'old.yaml').write_bytes(GOOD.encode('cp1251'))
    assert [path.name for path in find(tmp_path)] == ['two.yml', 'one.yaml']


@pytest.mark.parametrize('old, now, why', [
    ("'x'", '"D:\\data"', 'line 2'), ("  - '/a'", "\t- '/a'", 'line 5'), ("'/results'", "'/results", 'line'),
    ('verbose: True\n', '', 'verbose is missing'), ('overwrite: False', "overwrite: 'False'", 'without quotes'),
    ("  - \"/b\"", "  - '/a'", 'twice'), ("'/results'\n", "'/results'\ntarget_fs: None\n", 'target_fs must be a number'),
    ('remote_output:\n', "remote_output: '/x'\ncopy_mode: newest\n", 'copy_mode must be'), ("'x'", "'a{b}'", 'cannot have {'),
    ("local_output: '/results'\n", '', 'has no local_output'), ("'x'", '2026-11-18', 'cannot be read'),
    ("'/results'", '"D:\\results"', 'single quotes'), ("'/results'", '"D:\\new"', 'single quotes'), ("'/results'", "'results'", 'whole path'),
    ("'/results'", "'~/results'", 'whole path'), ('remote_output:\n', 'remote_output: None\n', 'whole path'), ("'/results'", "'/a{b}'", 'cannot have {'),
    ("'/results'\n", "'/results'\ntarget_fs: True\n", 'target_fs must be a number'), ("'/results'\n", "'/results'\nprobe_filter: ProbeA\n", 'list of probes'),
    ('  - /d', '   - /d', 'this line or one above it'), ('verbose: True', 'verbose True', 'this line or one above it'),
    ("'/results'\n", "'/results'\nper_shanks: True\n", 'Do you mean per_shank'), ('{progress_bar: False}', '4', 'job_kwargs must have'),
])
def test_what_is_wrong_is_said_in_one_line(tmp_path, old, now, why):
    assert GOOD.count(old) == 1
    file = tmp_path / 'a.yaml'
    file.write_text(GOOD, encoding='utf-8')
    assert check(file)['session_paths'] == ['/a', '/b', '/d']
    file.write_text(GOOD.replace(old, now) + '\n', encoding='utf-8')
    file = file.rename(tmp_path / 'an_escape_task.yaml')        # the name of a file is no reason
    with pytest.raises(ValueError, match=why) as wrong:
        check(file)
    assert '\n' not in str(wrong.value) and 'an_escape_task.yaml' in str(wrong.value)


@pytest.mark.parametrize('folder', ['/no\u00a0break', '/\u5b9f\u9a13\u3000\u30c7\u30fc\u30bf', '/caf\u00e9', '/a b'])
def test_folders_with_other_letters(tmp_path, folder):
    (tmp_path / 'a.yaml').write_text(GOOD.replace("'/results'", f"'{folder}'"), encoding='utf-8')
    assert check(tmp_path / 'a.yaml')['local_output'].parent.name == folder[1:]


def test_which_folders_can_be_typed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'results').mkdir()
    assert wrong_folder(str(tmp_path / 'results')) == '' and 'no folder' in wrong_folder(str(tmp_path / 'other'))
    assert 'whole path' in wrong_folder('results')


# ── A new session ─────────────────────────────────────────────

MORNING, NOON = '/raw/mouse12_2026-11-18_10-02-11', '/raw/mouse12_2026-11-18_12-30-00'

def test_names():
    assert new_name([MORNING, NOON]) == 'mouse12_2026-11-18'
    assert new_name([r'D:\raw\2026-11-18_10-02-11']) == '2026-11-18'
    assert short_names([MORNING, NOON]) == ['10:02', '12:30']
    assert short_names(['/raw/monday/sleep', r'D:\raw\tuesday\sleep']) == ['monday/sleep', 'tuesday/sleep']
    assert not wrong_name(new_name(['/raw/' + 'mouse_' * 30]))
    assert short_names(['/raw/m1_sleep_2026-11-18_10-02-11', '/raw/m1_maze_2026-11-18_11-02-11']) == ['sleep', 'maze']
    assert not wrong_name('mouse12_2026-11-18')
    for name in ('', ' ', 'a:b', 'a/b', '..', 'a.', 'nul', 'COM1.x', 'x' * 81, 'a\tb', 'a{b}'):
        assert wrong_name(name), name


def test_a_new_session_has_the_settings_of_the_last_one(tmp_path):
    results = tmp_path / 'results'
    first = make(tmp_path, [MORNING, NOON], local_output=str(results))
    assert first.name == 'mouse12_2026-11-18.yaml' and check(first)['session_paths'] == [MORNING, NOON]
    write(first, change(read(first), target_fs=2500.0, probe_filter=['ProbeB'], overwrite=True), read(first))

    second = make(tmp_path, [NOON], first)
    config = check(second)
    assert second.name == 'mouse12_2026-11-18_run2.yaml' and config['local_output'] == results.resolve() / 'mouse12_2026-11-18_run2'
    assert (config['target_fs'], config['probe_filter'], config['overwrite']) == (2500.0, None, False)
    (results / 'mouse12_2026-11-18_run3').mkdir(parents=True)        # results of a run whose config is gone
    (tmp_path / 'server' / 'mouse12_2026-11-18_run4').mkdir(parents=True)
    fifth = make(tmp_path, [NOON], second, remote_output=str(tmp_path / 'server'))
    assert fifth.name == 'mouse12_2026-11-18_run5.yaml'

    # A config that cannot be used as a pattern leaves no empty file behind
    fifth.write_text(read(fifth).replace("probe_filter: ", "probe_filter: ['A',  # one\n  'B']"), encoding='utf-8')
    before = {*tmp_path.iterdir()}
    with pytest.raises(ValueError, match='editor'):
        make(tmp_path, [MORNING], fifth)
    with pytest.raises(ValueError, match='cannot have {'):
        make(tmp_path, [MORNING], local_output=str(tmp_path / 'a{b}'))
    assert {*tmp_path.iterdir()} == before


def test_no_two_sessions_with_the_same_folder(tmp_path):
    for name in ('a', 'b'):
        make(tmp_path, [NOON], name=name, local_output=str(tmp_path / name))
    path, text = tmp_path / 'b.yaml', read(tmp_path / 'b.yaml')
    as_a, elsewhere = change(text, run_name='A', local_output=str(tmp_path / 'a')), change(text, run_name='c')
    assert 'Another session is called a' in configs.shared(path, text, as_a, [], False)
    assert configs.shared(path, text, elsewhere, [], True) == '' == configs.shared(path, text, change(text, target_fs=5.0), [], False)
    assert 'Another session' in configs.shared(path, text, elsewhere, [str((tmp_path / 'b' / 'c').resolve())], True)     # in the line, from anywhere
    (tmp_path / 'b' / 'c' / 'logs').mkdir(parents=True)
    assert 'There are results called c' in configs.shared(path, text, elsewhere, [], True)
    assert configs.shared(path, text, elsewhere, [], False) == ''       # you have moved them there, or this is an undo

    write(path, change(text, run_name='d'), text)       # nothing has the name of its file
    assert free_name('d', tmp_path) == 'd_run2'
