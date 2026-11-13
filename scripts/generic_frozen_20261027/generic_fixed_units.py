"""A frequency-topology control for the original mid-block harmonic model."""
from generic_aligned_units import AlignedContextLite
from generic_relation_units import frequency_permutation

PARAMETERS = 118146
ARCHITECTURES = {"phase_fixed_shuffled": "fixed_shuffled"}


class FixedShuffledContextLite(AlignedContextLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024):
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                         context="harmonic", injection="mid")
        # The same permuted template is used for extraction and spatial projection.
        self.pitch_mask = self.pitch_mask[:, frequency_permutation(self.pitch_mask)]
        self.context_mode = "fixed_shuffled"


def build_fixed(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    if arch not in ARCHITECTURES:
        raise ValueError("Unknown fixed control")
    return FixedShuffledContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
