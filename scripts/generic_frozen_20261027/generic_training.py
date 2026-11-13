"""Use the verified training signal path with separately versioned variants."""
import generic_train as base
from generic_variant_units import ARCHITECTURES, build_variant
from generic_aligned_units import ARCHITECTURES as ALIGNED, build_aligned
from generic_attribution_units import ARCHITECTURES as ATTRIBUTED, build_attributed
from generic_refinement_units import ARCHITECTURES as REFINED, build_refined
from generic_relation_units import ARCHITECTURES as RELATED, build_relation
from generic_coincidence_units import ARCHITECTURES as COINCIDENT, build_coincidence


previous_factory = base.factory


def factory(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    if arch in COINCIDENT:
        return build_coincidence(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch in RELATED:
        return build_relation(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch in REFINED:
        return build_refined(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch in ATTRIBUTED:
        return build_attributed(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch in ALIGNED:
        return build_aligned(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch in ARCHITECTURES:
        return build_variant(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    return previous_factory(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)


base.factory = factory
base.legacy.build_unit = factory


if __name__ == "__main__":
    base.main()
