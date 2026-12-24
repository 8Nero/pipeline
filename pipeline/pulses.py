"""Which sync pulse of a probe is which one of the ADC, in one recording.

Only the samples count here. Open Ephys corrects the clocks as well, but its timestamps jump by up to some ms in a long
recording. They only say about where to look.
"""
import numpy as np
from scipy.ndimage import median_filter

STRETCH = 60        # seconds that are compared at a time
ENOUGH = 10         # edges. Fewer can be noise of a loose cable, unless the recording is as short as so many seconds
NEAR = .01          # seconds. Two edges that land so near to each other can be the same one. Once the place is known, a fifth of it
EXACT = 5e-4        # seconds. A pair that lands farther than this from where the pairs around it say is left out
SURE = .1           # seconds. So near to the expected place the pulses are looked for. Farther after a long time without any


def pair(probe: np.ndarray, adc: np.ndarray, probe_up: np.ndarray, adc_up: np.ndarray, apart: float = 0,
         speed: float | None = None, seconds: float = np.inf) -> np.ndarray:
    """The edges that both have heard, as rows of two numbers: which one of the probe, and which one of the ADC. An edge that
    only one of them has heard is left out, and changes nothing for the others.
        probe, adc          seconds since the start of the recording, each by its own clock
        probe_up, adc_up    whether the line goes up there
        apart               about how much later the probe started
        speed               about how fast the clock of the ADC runs against the one of the probe, if anybody has compared them
        seconds             how long the recording is"""
    line, both, pairs = (0, apart, speed or 1.0), 0, [np.empty((0, 2), int)]        # see at()
    for mine in np.split(np.arange(len(probe)), np.searchsorted(probe, np.arange(probe[0], probe[-1], STRETCH))):
        if len(mine) < 2:
            continue
        ours, up = probe[mine], probe_up[mine]
        found = nearest(ours, adc, up, adc_up, line)
        possible = min(len(mine), np.ptp(np.searchsorted(adc, at(ours[[0, -1]], line) + (-SURE, SURE))))
        both += possible
        if len(pairs) == 1 or (found >= 0).sum() < possible / 2:        # at the start, or after a long time without pulses
            known = speed or len(pairs) > 1
            far = max(SURE, (ours[-1] - line[0]) * (1e-5 if known else 2e-4))       # the clocks have run apart since then
            better = find_line(ours, adc, up, adc_up, line, far) if possible >= min(ENOUGH, seconds) else None
            if better is None:
                continue
            line = better
            found = nearest(ours, adc, up, adc_up, line)
        if (found >= 0).sum() > 1:
            pairs.append(np.column_stack([mine, found])[found >= 0])
            recent = np.concatenate(pairs[-5:])
            line = fit(probe[recent[:, 0]], adc[recent[:, 1]], line)
    pairs = np.concatenate(pairs)
    pairs = pairs[in_line(probe[pairs[:, 0]], adc[pairs[:, 1]])]
    if len(pairs) < max(2, both / 2):
        raise ValueError(f"only {len(pairs)} of {both} fit together")
    return pairs

def at(moments: np.ndarray, line: tuple) -> np.ndarray:
    """Moments of the probe on the clock of the ADC. line: one moment on both clocks, and how fast the ADC runs."""
    return line[1] + (moments - line[0]) * line[2]

def find_line(probe, adc, probe_up, adc_up, line, far) -> tuple | None:
    """Shift the line so that most edges come together, but not farther than far. Evenly spaced pulses fit in many places. Of
    these the one nearest to the old line is right, as long as the clocks cannot have run apart by more than SURE."""
    expected = at(probe, line)
    first, last = np.searchsorted(adc, (expected - far, expected + far))
    each = zip(first, last, expected, probe_up)
    shifts = np.sort(np.concatenate([(adc[i:j] - moment)[adc_up[i:j] == up] for i, j, moment, up in each]))
    adc, adc_up = adc[first[0]:last[-1]], adc_up[first[0]:last[-1]]
    if not len(shifts):
        return None
    count = np.searchsorted(shifts, shifts + 2 * NEAR, 'right') - np.arange(len(shifts))
    good = np.flatnonzero(count >= .8 * count.max())
    places = shifts[good + count[good] // 2]
    best = np.abs(places).argmin()
    if count[good[best]] < min(len(probe), len(adc)) / 2:
        return None
    if far > SURE and np.ptp(places) > 4 * NEAR:
        raise ValueError("they fit in several places")
    line = line[0], line[1] + places[best], line[2]
    for near in (NEAR, NEAR / 5):       # first with some that do not belong together
        found = nearest(probe, adc, probe_up, adc_up, line, near)
        if (found >= 0).sum() < min(len(probe), len(adc)) / 2:      # only a few, next to a burst of noise
            return None
        line = fit(probe[found >= 0], adc[found[found >= 0]], line)
    return line

def nearest(probe, adc, probe_up, adc_up, line, near=NEAR / 5) -> np.ndarray:
    """For each edge of the probe the nearest one of the ADC that goes the same way, or -1. None of the ADC comes twice."""
    found, expected = np.full(len(probe), -1), at(probe, line)
    for up in (False, True):
        ours, theirs = np.flatnonzero(probe_up == up), np.flatnonzero(adc_up == up)
        if not len(ours) or not len(theirs):
            continue
        right = np.searchsorted(adc[theirs], expected[ours]).clip(0, len(theirs) - 1)
        left = (right - 1).clip(0)
        off = np.abs(adc[theirs[[left, right]]] - expected[ours])
        pick, off = np.where(off[0] <= off[1], left, right), off.min(axis=0)
        order = np.lexsort((off, pick))
        best = order[np.flatnonzero(np.diff(pick[order], prepend=-1))]
        best = best[off[best] <= near]
        found[ours[best]] = theirs[pick[best]]
    return found

def fit(probe, adc, line=(0, 0, 1.0)) -> tuple:
    """The line through pairs of moments. If they are too close together, it is as steep as the old one."""
    speed = np.polyfit(probe - probe[0], adc - adc[0], 1)[0] if np.ptp(probe) > 2 else line[2]
    return probe[-1], np.median(adc - speed * (probe - probe[-1])), speed

def in_line(probe, adc) -> np.ndarray:
    """Which pairs land where the pairs around them say. A short glitch next to a lost edge can be taken for this edge."""
    if len(probe) < 3:
        return np.ones(len(probe), bool)
    off = adc - at(probe, fit(probe, adc))
    return np.abs(off - median_filter(off, 21, mode='mirror')) < EXACT


def whole(pairs: np.ndarray, lengths: tuple[int, int], fs: float) -> np.ndarray:
    """Pairs of samples from the first to the last sample of the probe, so that a straight line from one to the next is right
    everywhere. Before the first pulse and after the last one, the clocks run on as in the ten minutes next to it.
        pairs       samples of the probe and of the ADC at the same pulse
        lengths     how many samples both have
        fs          of the probe"""
    probe, adc = pairs.T.astype(float)
    near = probe[0] + 600 * fs, probe[-1] - 600 * fs
    after = min(np.searchsorted(probe, near[0]), len(probe) - 1)
    before = max(np.searchsorted(probe, near[1], 'right') - 1, 0)
    far = 1e11          # samples. Longer than any recording
    speeds = (adc[after] - adc[0]) / (probe[after] - probe[0]), (adc[-1] - adc[before]) / (probe[-1] - probe[before])
    probe = np.array([probe[0] - far, *probe, probe[-1] + far])
    adc = np.array([adc[0] - far * speeds[0], *adc, adc[-1] + far * speeds[1]])
    ends = np.interp([0, lengths[1] - 1], adc, probe).round(3)          # where the ADC starts and ends
    rows = np.unique(np.array([0, lengths[0] - 1, *ends, *probe]))
    rows = rows[(rows >= 0) & (rows < lengths[0])]
    return np.column_stack([rows, np.interp(rows, probe, adc)])
