# Pipeline

Automated spike-sorting pipeline for Open Ephys sessions using [Kilosort4](https://github.com/MouseLand/Kilosort) and [SpikeInterface](https://github.com/SpikeInterface/spikeinterface).

The pipeline runs these steps for each probe:

| Step | What it does | Needs |
| --- | --- | --- |
| `sync` | map the probe's clock to the ADC's clock | |
| `join` | concatenate the recordings, and decimate them for EEG (optional) | |
| `sort` | run Kilosort4 | `join` |
| `align` | convert the spike times to ADC time | `sync`, `sort` |
| `copy` | copy the outputs to remote storage (optional) | all of the above |

`sync` comes first: it takes seconds, so a loose cable shows up before hours of sorting. If a step fails for one probe, everything that does not need it still runs, and a list at the end says what is missing. Run the same command again to do only the rest: finished joins and sorts are kept.

## Installation

<details>
<summary>Install uv</summary>

**Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

*Exit and reopen your terminal after installation.*

</details>

Use `uv tool` to install the pipeline as a globally available command:

```bash
uv tool install "pipeline@git+https://github.com/8Nero/pipeline.git"
```

With [viz](https://github.com/8Nero/viz), the page also shows the recordings, and later the EEG and the spikes, over time:

```bash
uv tool install "pipeline[viz]@git+https://github.com/8Nero/pipeline.git"
```

Then start `gui`. It asks for your folders and says whether this computer has a graphics card for Kilosort.

To update to the latest version, while nothing runs or waits and the page is closed:

```bash
uv tool upgrade pipeline
```

## Usage

### In the Browser

```bash
gui
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/page_dark.png">
  <img alt="The page: a list of sessions on the left. On the right two probes, with a dot for every unit beside the place where it was found (made-up data)" src="docs/page_light.png">
</picture>

`viz` shows when something happened, and this page shows where: each probe stands upright, and every dot is a unit at the height where the sort has found it. Strong dots are good units, pale ones are not. Point at a dot to see its number and its spikes.

To look closer:

- **Play** shows the whole session in 20 seconds: every unit lights up when it fires, and moves with the tissue. Click on a recording to go there. The space bar stops and goes on, the arrow keys go back and forth, and Escape ends it.
- **Click on a dot** to see the mean spike of this unit on the contacts around it, how often it fires, and how often it fires again too early to be one neuron. The contacts that hear it light up on the probe. The arrow keys go to the next good unit above or below.
- **Click on the clock** to see how early or late every sync pulse lands, and when the worst one was.
- **Point at another session in the list** to see its good units as rings over these. More rings than strong dots at a height means that there were more good units there. It does not say which of them are the same neuron.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/play_dark.png">
  <img alt="The same page while it plays: most dots are faint, and those of the units that fire at this moment are large and strong (made-up data)" src="docs/play_light.png">
</picture>

**viz** opens beside the probes, if it is installed (see above). Before the sort it shows the recordings themselves, to see whether the channels and the sync are fine:

- The probes as recorded, without the level that each channel rests at. They are read from the disk as you look at them, so a long session opens as fast as a short one. Zoom in to 20 s or less to see them.
- All channels of the ADC.
- The sync line of each probe and of the ADC. The same pulses stand below each other. A line is red if there are no pulses at all.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/raw_dark.png">
  <img alt="A session that is not sorted yet: the probes, and beside them viz with the recording of each probe, the channels of the ADC and the sync lines below each other (made-up data)" src="docs/raw_light.png">
</picture>

It closes when you click on **Sort**, because the sort needs the graphics card and the files, and comes back to the same moment when the sort is done. Then it shows the EEG and the good units in place of the recordings:

- Click on a dot, and its spikes stand out in viz. Click on a unit in viz, and its dot is marked and its mean spike shows up.
- While viz plays, the dots light up with it. Click on a recording to go to its start.
- The times are the same before and after the sort: those of the ADC, with one recording after the other.
- Click on the clock and then on **See it in viz** to go to the sync pulse that is farthest off.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/viz_dark.png">
  <img alt="The probes, and beside them viz with the EEG and the units of each probe, the ADC and the sync lines over time (made-up data)" src="docs/viz_light.png">
</picture>

The first time, the page asks for three folders, one after the other: where your recordings are, where the results go, and where to copy them. It says how many recordings are in a folder, and how much space is free. Click on the folder at the bottom left to change them. After that there is only one thing to do:

1. New recordings show up in the list by themselves. Those of one animal on one day are one session.
2. Press **Sort**. It goes on when you close the page or its terminal, in the line of `runner`, see below.
3. When it is done, the list shows the good units of every probe. **Open folder** leads to the results.

Each probe has one large number, and two lines below it:

| | What it says |
|---|---|
| large number | the good units. While the recordings are joined or sorted, how far that is, and the probe fills from its tip |
| Clock | how far the sync pulses still land from those of the ADC after `sync`. Click on it for more |
| Server | whether the results are copied |

Until everything is done, each probe has a row of squares, with a group for each step: sync, join, sort, align and copy. Those in the colour of the probe are done, the yellow one is now, and a red one has failed. The list has one row for the whole run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/run_dark.png">
  <img alt="A run: ProbeA is done, and ProbeB is at 37 percent of its sort. A row of squares above each probe shows the same (made-up data)" src="docs/run_light.png">
</picture>

If something fails, it is red and says why. **Continue** does again only what is missing.

- **Before you sort**, you can drag the recordings into another order, leave one out or add one. Point at a probe to leave it out. Everything else is in **Settings**. With the keyboard, the arrow keys move a recording and Delete leaves it out.
- **New sessions** get the settings of the latest one.
- **A sort is only replaced after you say so**, here and on the server. The server keeps the old one in `old_sorts`. With *Keep both*, the new run becomes a session of its own, such as `monday_run2`.
- **Remove from the list**, in the settings, only takes a session off the page. Its results stay in their folder.
- Only the computer itself can open the page. For a workstation, use remote desktop.
- **Runs of your own config files:** `gui /path/to/configs` shows them on the same page. Changes go into the files, and your comments stay. The page does not look at `overwrite`.

### In the Terminal

```bash
# Run pipeline
pipe /path/to/config.yaml
pipe /path/to/config.yaml --debug

# Run only some steps, or only some probes
pipe /path/to/config.yaml --only sync
pipe /path/to/config.yaml --only sort align --probes ProbeA
```

### In the Background

`runner` is a waiting line for runs. They go on when you close the terminal or disconnect the remote desktop.

```bash
runner add /path/to/config.yaml     # put a run in the line, --only and --probes work here too
runner                              # show the line
runner stop 2                       # stop a run, or take it out of the line
runner start 2                      # start it again, it goes on where it was
```

```text
1  monday     done     2026-12-22 18:40
2  tuesday    running  2026-12-23 14:05  ProbeA sort, ProbeB join
3  wednesday  waiting  2026-12-23 14:20
```

One run at a time has the computer. Inside a run, a join, a sort and a copy go on side by side, so it takes less time than `pipe`.

- The config is copied when you add a run, so you can change the file right away for the next session.
- `runner show 2` shows how far run 2 is.
- Do not sign out of Windows, because that ends the runs. After that, a restart or a power cut, `runner start` goes on with everything that was broken off.
- `copy_mode: 'prompt'` does not work here, because nobody is there to answer.
- Every user account of a computer has a line of its own, and `pipe` does not wait for it.

### How Far a Run Is

```bash
pipe /path/to/config.yaml --status
```

```text
my_session

        sync  join  sort     align  copy
ADC     done  done                  done
ProbeA  done  done  done     done   out of date
ProbeB  done  done  running  -      -

ProbeA copy  out of date: kilosort/cluster_group.tsv is not on the server
ProbeB sort  running: started on RIG-1, 2026-12-23 14:05
```

This only looks, so it also works while the pipeline runs.

| Word | Meaning |
| --- | --- |
| `done` | the results are there and fit the config |
| `out of date` | the recordings, a setting or a file has changed since then, or an older version made it |
| `failed` | the reason is below the table |
| `stopped` | by Ctrl+C, a crash or a power cut |
| `removed` | it was done, but the files are gone |
| `done*` | made before there were status files, so its settings are unknown |
| `-` | not done yet |

### When Something Changes

Change the config and run it again. With the same `run_name`:

| Change | The next run |
| --- | --- |
| recordings added, removed or in another order | makes everything again. If there is a sort already, it stops and changes nothing, because your work in phy may be in it. To keep that sort, change `run_name`. To replace it, set `overwrite: True` for one run |
| `target_fs` | makes only the EEG again |
| `per_shank` | sorts again and keeps the other sort next to it |

If the sort that should replace an old one fails early, the old one is still there. Rename both of these back: `kilosort/params.old` to `params.py`, and `status/sort.old` to `sort.json`. With `per_shank`, rename `params.old` in every `kilosort/shank_<id>/`, and `status/sort_per_shank.old` to `sort_per_shank.json`.

### On Several Workstations

Give each workstation its own probes. They use the same `run_name` and the same `remote_output`, and one of them also does the ADC:

```bash
pipe /path/to/config.yaml --probes ProbeA ADC     # workstation 1
pipe /path/to/config.yaml --probes ProbeB         # workstation 2
```

`--status` looks on the server for probes that are not on this computer, so every workstation shows what the others have copied. On the page, leave out the probes that another workstation does.

A probe that is finished on the server is left alone, also if you delete it on this computer. To do it again here, use `--probes` and `overwrite: True`. If two workstations have sorted the same probe, the second copy stops and says so.

A sort on the server is never lost: if a new one takes its place, the old one goes to `<probe>/old_sorts/` there, with your work in phy. Delete it when you do not need it any more. Only `copy_mode: 'prompt'` does not do this, because it asks you about each file.

### Results From Before December 2026

Earlier versions gave wrong `adc_spike_times.npy` in three cases:

- With the ADC as main clock in Open Ephys, the times were too early, by about 0.3 s per hour. With a probe as main clock, those of the other probes could be off by up to about 0.05 s per hour. This added up over the recordings.
- After a lost sync pulse, they could be wrong by seconds until the end of the recording.
- If a probe stopped before the ADC, the spikes next to the border to the next recording could be wrong by up to as long as the probe was missing.

The spikes themselves are right, so no new sort is needed. `--status` and the page show all old results as `out of date`. First update every workstation, because an older version would copy the old times again. Then run them again:

```bash
pipe /path/to/config.yaml --only sync align copy
```

This needs the recordings, so a probe that was deleted from them stays `out of date`. The log says how far the spikes have moved. Results that are only on the server are left alone. To repair them there, set `local_output` to the same folder as `remote_output` for this one run, and leave out `copy`:

```bash
pipe /path/to/config.yaml --only sync align
```

The `sync_map.npy` of the ADC is new as well, so convert camera pulses and other signals again. With `copy_mode: 'skip-all'`, the old files stay on the server.

They also made `eeg.dat` without a low-pass filter. Everything above half its rate, such as spikes and noise above 625 Hz, came back as slower waves in the EEG. `--status` does not notice this, because the file has the right size. So delete the `eeg.dat` of each probe in `local_output` once and run the pipeline again. It makes only the EEG again and copies it, and leaves your sort alone.

### Configuration

The pipeline accepts the path to a `.yaml` configuration file:

```yaml
run_name: "my_session"
session_paths:                      # Open Ephys session directories containing a `Record Node` subdirectory
  - '\path\to\session1'
  - "/path/to/session2"
# probe_filter:                       # Optional; probe names to skip
#   - "ProbeA"
local_output: "/local/disk"         # Local output directory
remote_output: "/remote/storage"    # Optional; local or mounted filesystem destination, see below
copy_mode: 'newer'                  # 'newer', 'prompt', 'all', 'skip-all'
copy_joined: True                   # False: the concatenated recordings of the probes stay on this computer
target_fs: 1250.0                   # Target EEG sampling frequency (Hz)
verbose: True
overwrite: False                    # True: make everything again, also a sort with your work in phy
# SpikeInterface concatenation arguments
job_kwargs:
  n_jobs: 4
  chunk_duration: '2s'
  progress_bar: True                # Also controls EEG downsampling progress
  mp_context: 'spawn'               # For Windows; use 'fork' for macOS
# Kilosort4 arguments
per_shank: False
# openblas_threads: 24
```

If `remote_output` is on a server, give a folder on it, such as `/mnt/server/lab`, and not the place where it is mounted. Then the copy stops if the server is not connected. With only `/mnt/server`, it cannot see the difference between that and a new, empty folder.

## Output Structure

The following tree shows the main outputs from a typical run; SpikeInterface and Kilosort4 may create additional files.

```text
{local_output}/{run_name}/
├── logs/
│   ├── {run_name}_{timestamp}.log
│   └── kilosort_{probe}.log
├── ProbeA/
│   ├── concat/
│   │   ├── traces_cached_seg0.raw  # Concatenated binary data
│   │   └── si_folder.json          # SpikeInterface metadata
│   ├── eeg.dat                     # Decimated EEG (if target_fs is set)
│   ├── probe_geometry.png          # Probe geometry plot
│   ├── sync_map.npy                # [N × 2] array of [probe_time_s, adc_time_s] pairs, see below
│   ├── sync_drift.png              # Clock drift visualization
│   ├── adc_spike_times.npy         # Spike times interpolated to the ADC time base
│   ├── kilosort/                   # Kilosort4 outputs
│   └── status/                     # One file per step: how it went, recordings, settings, versions
├── ProbeB/
│   └── ...
└── OneBox-ADC/
    ├── concat/
    │   ├── traces_cached_seg0.raw  # Concatenated ADC binary data
    │   └── si_folder.json          # SpikeInterface metadata
    ├── sync_map.npy                # [N × 2] array of [adc_sample, adc_time_s] pairs, see below
    ├── periods_samples.npy         # Global session start/end sample indices
    └── periods_timestamps.npy      # Global session start/end timestamps (s)
```

With `per_shank: True`, each shank is sorted on its own. Kilosort4 results are stored in `kilosort/shank_<id>/`, and interpolated spike times are written to `adc_spike_times_<id>.npy`. If one shank cannot be sorted, the others are kept. To go on without it, run `pipe /path/to/config.yaml --only align copy`.

### Times

All times are seconds since the ADC started in the first recording, with all recordings joined. They follow the main clock of Open Ephys. Between two rows of a `sync_map.npy`, time is a straight line. So this gives the time of any sample of the ADC, for example of a camera pulse:

```python
samples, times = np.load('OneBox-ADC/sync_map.npy').T
camera_times = np.interp(camera_samples, samples, times)       # samples of the joined ADC, not those of Open Ephys
```

- `sync` counts samples. It does not use the timestamps of Open Ephys for single pulses, because they jump by up to some milliseconds. So spikes and ADC fit together, whichever stream is the main clock.
- It finds out which pulse of the probe is which one of the ADC. A pulse that only one of them has heard is left out, and changes nothing for the others. If the pulses do not fit together, `sync` stops and says so.
- If a probe stops before the ADC or the other way round, the next recording still starts at the right time. Spikes from a time when the ADC did not record get the time of its nearest sample. Only before the first and after the last recording, their time goes on.

## Running on Quest

To run the pipeline on Quest compute nodes using Slurm, see the [Quest guide](slurm_guide.md).

## How the Pipeline Works

See the [tutorial notebook](tutorial.ipynb) for a detailed walkthrough.

## Tests

The tests run the pipeline on small fake sessions in a few minutes. They need no GPU, because a stand-in takes the place of Kilosort4. Those of the page use the Chrome or Edge of your computer, and are skipped without one.

```bash
uv run pytest
```

GitHub runs them after every push.
