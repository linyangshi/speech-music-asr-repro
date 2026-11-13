# Speech enhancement for ASR with background music

Research code for a lightweight magnitude/phase frontend with harmonic conditioning
and an independent target-speech condition estimator. Sym and Asym use the same
estimator architecture; Asym applies a larger training penalty to underestimated
active template units. The training and evaluation archive includes matched
ordinary-band and shuffled-harmonic controls.

## Local waveform inference

Use Python 3.10 or newer and install the dependencies in a virtual environment.
The versions in `requirements.txt` are for the local inference and test path,
not a replacement for the recorded CUDA training environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Set `CHECKPOINTS` to the private backup's `verified/checkpoints` directory.
Use a 16 kHz mono input and choose a new output path:

```sh
python enhance.py --input mixture.wav --output enhanced.wav \
  --frontend "$CHECKPOINTS/frontend_harmonic_fc_seed3407_step12000.pt" \
  --estimator "$CHECKPOINTS/estimator_asym_seed3407_step20000.pt"
```

Omit `--estimator` for the original frontend, or pass a matching Sym
checkpoint for the symmetric estimator. The local entry point supports Sym and
Asym only; Corr requires a separate first-pass enhancement. It outputs audio
and does not run an ASR decoder or report WER.

## Experiment source

| Location | Purpose |
| --- | --- |
| `scripts/generic_frozen_20261027/` | Frozen frontend, model variants, training and architecture tests |
| `scripts/generic_supplement_20261101/` | Dataset and split preparation, external baselines, decoding and statistics |
| `experiments/revision_source_r1/` | Independent estimator training and original protocol evaluation |
| `experiments/continuation/` | Matched-seed, same-runtime Test, cross-backend and coordinate-control experiment scripts |
| `experiments/continuation/helpers/` | Shared condition diagnostics and repair utilities |

The experiment scripts retain historical paths and content-hash checks so
existing receipts remain meaningful. The single-file inference path above does
not depend on those host paths. Full corpus replay also requires the original
LibriSpeech/MUSAN split manifests, data and reference receipts, pinned recognizer
artifacts, final checkpoints, and the corresponding runtime; these are not
distributed in this repository. Use the entry points' `--help` and match the
private training and evaluation receipts before running a corpus comparison.
