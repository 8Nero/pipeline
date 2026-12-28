from pathlib import Path

import numpy as np
from scipy.signal import firwin
from spikeinterface.core import BaseRecording, BaseRecordingSegment

REACH = 10      # samples of the EEG that the low-pass sees on each side. For 1250 Hz it is flat to 400 Hz, and gone at 625 Hz


class DecimatedRecordingSegment(BaseRecordingSegment):
    
    def __init__(self, parent_segment, factor):
        self._parent = parent_segment
        self._factor = factor
        self._taps = firwin(2 * REACH * factor + 1, .8 / factor).astype('float32')
        BaseRecordingSegment.__init__(self, **parent_segment.get_times_kwargs())
    
    def get_num_samples(self):
        return self._parent.get_num_samples() // self._factor
    
    def get_traces(self, start_frame, end_frame, channel_indices):
        """Each sample is the mean of its neighbours, weighted by the low-pass. Beyond the ends, the first and the last sample go on."""
        factor, samples = self._factor, self._parent.get_num_samples()
        first, last = (start_frame - REACH) * factor, (end_frame - 1 + REACH) * factor + 1
        traces = self._parent.get_traces(max(first, 0), min(last, samples), channel_indices)
        dtype = traces.dtype
        traces = np.pad(traces, ((max(-first, 0), max(last - samples, 0)), (0, 0)), 'edge').astype('float32')
        small = np.empty((end_frame - start_frame, traces.shape[1]), 'float32')
        for i in range(len(small)):
            small[i] = self._taps @ traces[i * factor:i * factor + len(self._taps)]
        if np.issubdtype(dtype, np.integer):
            small = np.rint(small).clip(np.iinfo(dtype).min, np.iinfo(dtype).max)
        return small.astype(dtype)


class DecimatedRecording(BaseRecording):
    """
    Recording wrapper that decimates by selecting every k-th sample, after a low-pass against aliasing.
    Preserves channel IDs, dtype, not metadata.
    """
    
    def __init__(self, parent_recording, decimation_factor):
        self._parent = parent_recording
        self._factor = int(decimation_factor)
        
        BaseRecording.__init__(
            self,
            sampling_frequency=parent_recording.get_sampling_frequency() / self._factor,
            channel_ids=parent_recording.get_channel_ids(),
            dtype=parent_recording.get_dtype()
        )
        
        for segment in parent_recording._recording_segments:
            self.add_recording_segment(DecimatedRecordingSegment(segment, self._factor))

        self._kwargs = {
            "parent_recording": parent_recording,
            "decimation_factor": decimation_factor,
        }
    
    def __repr__(self):
        return f"DecimatedRecording({self._parent}, factor={self._factor})"


def decimate(rec: BaseRecording, target_fs: float) -> DecimatedRecording:
    """Bring a recording down to about target_fs, or a little more."""
    return DecimatedRecording(rec, int(rec.get_sampling_frequency() / target_fs))

def is_decimated(file: Path, samples: int, channels: int, fs: float, target_fs: float) -> bool:
    """Whether a file holds a recording of this length at the lower rate. With another rate it has another size."""
    return file.exists() and file.stat().st_size == samples // int(fs / target_fs) * channels * 2
