"""Keep the existing signal path, adding only one fixed control factory."""
import generic_training as previous
from generic_fixed_units import ARCHITECTURES, build_fixed


def factory(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    builder = build_fixed if arch in ARCHITECTURES else previous.factory
    return builder(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)


previous.base.factory = factory
previous.base.legacy.build_unit = factory

if __name__ == "__main__":
    previous.base.main()
