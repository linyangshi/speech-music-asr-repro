"""Exclusive, sequential CUDA/FP32 evaluation with verified local model artifacts.

Prepare weights separately on CPU with --prepare-backends base large hubert hdemucs.
Evaluation never downloads weights. A positive --limit requires a smoke-named
output directory and produces explicitly non-publication smoke evidence.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from unittest.mock import patch

BACKENDS = {"base": "WAV2VEC2_ASR_BASE_960H", "large": "WAV2VEC2_ASR_LARGE_960H",
            "hubert": "HUBERT_ASR_LARGE", "hdemucs": "HDEMUCS_HIGH_MUSDB_PLUS"}
BASE_SHA = "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d"
COUNTS = ("errors", "words", "substitutions", "deletions", "insertions")
RATE = 16000


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def claim_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def normalize_text(text):
    # This is the frozen evaluator's normalization, including apostrophe splitting.
    return " ".join(re.sub(r"[^A-Z ]+", " ", str(text).upper()).split())


def alignment(reference, hypothesis):
    reference, hypothesis = reference.split(), hypothesis.split()
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, word in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, predicted in enumerate(hypothesis, 1):
            cost, s, d, ins = previous[j - 1]
            choices = [(cost + (word != predicted), s + (word != predicted), d, ins)]
            cost, s, d, ins = previous[j]
            choices.append((cost + 1, s, d + 1, ins))
            cost, s, d, ins = current[-1]
            choices.append((cost + 1, s, d, ins + 1))
            current.append(min(choices))
        previous = current
    errors, s, d, ins = previous[-1]
    return dict(errors=errors, words=len(reference), substitutions=s, deletions=d, insertions=ins)


def snr_key(value):
    if value is None or value == "clean":
        return "clean"
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite SNR")
    return format(value, "g")


def read_manifest(path, keep_snrs="-5,0,5,10", limit=0):
    keep = None if keep_snrs == "all" else {float(s) for s in keep_snrs.split(",")}
    rows, seen = [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            item = json.loads(line)
            if not isinstance(item.get("id"), str) or item["id"] in seen:
                raise ValueError("Missing/string-ambiguous/duplicate manifest ID")
            seen.add(item["id"])
            if not item.get("speech_audio") or not normalize_text(item.get("text", "")):
                raise ValueError("Speech path and nonempty normalized reference are required")
            clean = bool(item.get("clean")) or not item.get("music_audio")
            if not clean and "snr_db" not in item:
                raise ValueError("Mixed item lacks SNR")
            key = snr_key(None if clean else item["snr_db"])
            if not clean and keep is not None and float(key) not in keep:
                continue
            rows.append((index, item, key))
    if not rows:
        raise ValueError("Manifest has no eligible items")
    if len({key == "clean" for _, _, key in rows}) != 1:
        raise ValueError("Use separate clean and mixed manifests")
    return rows[:limit] if limit else rows


def aggregate(rows):
    def collect(group):
        totals = {key: sum(int(row[key]) for row in group) for key in COUNTS}
        if totals["words"] <= 0:
            raise ValueError("Corpus WER requires reference words")
        if totals["errors"] != sum(totals[k] for k in COUNTS[2:]):
            raise ValueError("S/I/D disagree with error counts")
        quality = [float(row["si_snr_improvement"]) for row in group
                   if row.get("si_snr_improvement") not in (None, "")]
        if not all(math.isfinite(v) for v in quality):
            raise ValueError("Nonfinite SI-SNRi")
        if quality and len(quality) != len(group):
            raise ValueError("Partial SI-SNRi coverage")
        return {**totals, "num_items": len(group), "wer": totals["errors"] / totals["words"],
                "wer_pct": 100 * totals["errors"] / totals["words"],
                "si_snri": sum(quality) / len(quality) if quality else None}
    if not rows:
        raise ValueError("No evaluation rows")
    groups = {}
    for row in rows:
        groups.setdefault(snr_key(row["snr_db"]), []).append(row)
    return {"overall": collect(rows), "by_snr": {key: collect(group) for key, group in groups.items()}}


def pair_rows(rows, reference_rows):
    """Require identical order, references and generated input signals before pairing."""
    keys = ("id", "manifest_index", "snr_db", "ref", "speech_sha256", "mixture_sha256")
    identities = lambda values: [tuple(str(row[key]) for key in keys) for row in values]
    if (len({row["id"] for row in rows}) != len(rows)
            or len({row["id"] for row in reference_rows}) != len(reference_rows)
            or identities(rows) != identities(reference_rows)):
        raise ValueError("Paired evaluations differ in utterance order/reference/generated audio")
    current, reference = aggregate(rows), aggregate(reference_rows)
    def difference(a, b):
        return {"wer_difference_pp": a["wer_pct"] - b["wer_pct"],
                "relative_wer_reduction": (b["errors"] - a["errors"]) / b["errors"] if b["errors"] else None}
    return {"overall": difference(current["overall"], reference["overall"]),
            "by_snr": {key: difference(value, reference["by_snr"][key])
                       for key, value in current["by_snr"].items()}}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("base", "large", "hubert"), default="base")
    parser.add_argument("--front-end", choices=("mixed", "clean", "checkpoint", "hdemucs", "convtasnet"), default="mixed")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--keep-snrs", default="-5,0,5,10")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--profile", action="store_true", help="Frontend only; no dataset decoding")
    parser.add_argument("--prepare-backends", nargs="*", choices=tuple(BACKENDS), default=None,
                        help="CPU-only artifact preparation; flag alone prepares all four")
    parser.add_argument("--artifact-dir", type=Path, help="Default: TORCH_HOME/hub/generic_pinned_artifacts")
    parser.add_argument("--paired-with", type=Path, help="Completed evaluation output directory")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.frozen = (args.frozen or args.root / "scripts/generic_frozen_20261027").resolve()
    args.out_dir = args.out_dir.resolve()
    if args.limit < 0 or (args.limit and "smoke" not in args.out_dir.name.lower()):
        parser.error("Positive --limit is smoke-only and requires a smoke-named out-dir")
    if args.keep_snrs != "all":
        try:
            snrs = [float(value) for value in args.keep_snrs.split(",")]
            if not snrs or not all(math.isfinite(v) for v in snrs):
                raise ValueError()
        except ValueError:
            parser.error("Invalid --keep-snrs")
    if args.prepare_backends is not None:
        if args.profile or args.manifest or args.checkpoint or args.limit or args.paired_with:
            parser.error("Artifact preparation is a separate CPU-only invocation")
    else:
        if args.front_end in ("checkpoint", "convtasnet") and args.checkpoint is None:
            parser.error("Learned frontends require --checkpoint")
        if args.front_end not in ("checkpoint", "convtasnet") and args.checkpoint:
            parser.error("--checkpoint cannot be silently ignored")
        if not args.profile and args.manifest is None:
            parser.error("Evaluation requires --manifest")
        if args.profile and (args.limit or args.paired_with):
            parser.error("Profiling does not decode or pair dataset rows")
    return args


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def tensor_hash(wave):
    return state_hash({"waveform_16000_mono_fp32": wave})


def runtime(frozen):
    frozen = Path(frozen).resolve()
    for name in ("generic_training", "generic_train", "generic_fixed_training", "generic_units_legacy"):
        old = sys.modules.get(name)
        if old and Path(old.__file__).resolve().parent != frozen:
            raise RuntimeError("Refusing foreign frozen module: " + name)
    sys.path[:0] = [str(frozen), str(frozen / "src")]
    fixed = importlib.import_module("generic_fixed_training")
    base = importlib.import_module("generic_train")
    if base.factory is not fixed.factory or base.legacy.build_unit is not fixed.factory:
        raise RuntimeError("Frozen factory registration failed")
    return base


def artifact_spec(kind, torchaudio):
    bundle = getattr(torchaudio.pipelines, BACKENDS[kind])
    relative = bundle._model_path if kind == "hdemucs" else bundle._path
    url = ("https://download.pytorch.org/torchaudio/" + relative if kind == "hdemucs"
           else relative if relative.startswith("https://")
           else "https://download.pytorch.org/torchaudio/models/" + relative)
    if urllib.parse.urlparse(url).hostname != "download.pytorch.org":
        raise ValueError("Unexpected official weight host")
    return bundle, url, Path(urllib.parse.urlparse(url).path).name


def validate_pin(pin, path, url, kind):
    actual = sha_file(path)
    if (pin.get("url") != url or pin.get("kind") != kind or pin.get("sha256") != actual
            or pin.get("bytes") != path.stat().st_size
            or pin.get("verification") not in ("known_sha256", "fresh_official_https_sha256_pin")):
        raise RuntimeError("Artifact pin/checksum mismatch: " + str(path))
    if kind == "base" and actual != BASE_SHA:
        raise RuntimeError("Base weights differ from the frozen teacher/evaluator")
    return actual


def artifact(kind, directory, torch, torchaudio, prepare=False):
    bundle, url, name = artifact_spec(kind, torchaudio)
    directory.mkdir(parents=True, exist_ok=True)
    target, receipt = directory / name, directory / (name + ".pin.json")
    with (directory / (name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Artifact preparation already active: " + kind) from error
        if receipt.exists():
            pin = json.loads(receipt.read_text())
            validate_pin(pin, target, url, kind)
            return bundle, target, pin
        if target.exists():
            raise RuntimeError("Unpinned artifact exists; preserve it and choose a new artifact directory")
        cached = Path(torch.hub.get_dir()) / "checkpoints" / name
        temporary = directory / (name + ".partial")
        if temporary.exists():
            raise RuntimeError("Prior partial download preserved; inspect it or choose a new artifact directory")
        known_cache = kind == "base" and cached.is_file() and sha_file(cached) == BASE_SHA
        if not known_cache and not prepare:
            raise RuntimeError("Unverified/missing artifact; run --prepare-backends " + kind + " on CPU first")
        if known_cache:
            with temporary.open("xb") as stream, cached.open("rb") as source:
                shutil.copyfileobj(source, stream)
            verification = "known_sha256"
        else:
            # Never bless an arbitrary pre-existing large/HDemucs cache via TOFU.
            request = urllib.request.Request(url, headers={"User-Agent": "generic-evaluation/1"})
            with urllib.request.urlopen(request, timeout=120) as source, temporary.open("xb") as stream:
                final_url = source.geturl()
                parsed = urllib.parse.urlparse(final_url)
                if parsed.scheme != "https" or parsed.hostname != "download.pytorch.org":
                    raise RuntimeError("Unexpected official download redirect")
                expected_bytes = source.headers.get("Content-Length")
                shutil.copyfileobj(source, stream, length=1024 * 1024)
            if expected_bytes and temporary.stat().st_size != int(expected_bytes):
                raise RuntimeError("Truncated official artifact")
            verification = "fresh_official_https_sha256_pin"
        checksum = sha_file(temporary)
        if not temporary.stat().st_size or (kind == "base" and checksum != BASE_SHA):
            raise RuntimeError("Downloaded artifact failed checksum/size validation")
        os.link(temporary, target)
        temporary.unlink()
        pin = dict(kind=kind, bundle=BACKENDS[kind], url=url, sha256=checksum,
                   bytes=target.stat().st_size, verification=verification,
                   known_reference_checksum_available=kind == "base",
                   checksum_note="Base uses frozen project reference SHA; others use fresh official HTTPS then local SHA pin, not publisher-signed checksums",
                   prepared_utc=datetime.now(timezone.utc).isoformat())
        json_new(receipt, pin)
        return bundle, target, pin


def load_official(kind, directory, torch, torchaudio, prepare=False):
    bundle, path, pin = artifact(kind, directory, torch, torchaudio, prepare)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "hdemucs":
        model = bundle._model_factory_func()
        model.load_state_dict(raw, strict=True)
    else:
        # Keep official auxiliary-axis removal and HuBERT waveform normalization,
        # while preventing get_model from downloading or using another cache.
        from torchaudio.pipelines._wav2vec2 import utils
        def local_only(url, **kwargs):
            if url != pin["url"]:
                raise RuntimeError("Bundle requested an unexpected weight URL")
            return raw
        with patch.object(utils, "load_state_dict_from_url", local_only):
            model = bundle.get_model()
    model.float().eval().requires_grad_(False)
    if sha_file(path) != pin["sha256"]:
        raise RuntimeError("Artifact changed while loading")
    return model, bundle, {**pin, "artifact_path": str(path), "loaded_state_sha256": state_hash(model.state_dict())}


def validate_conv_checkpoint(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError("Conv-TasNet requires a structured scratch-training checkpoint")
    args, provenance = checkpoint.get("args", {}), checkpoint.get("provenance", {})
    if args.get("num_sources") != 2 or not isinstance(provenance, dict) or not provenance:
        raise ValueError("Conv-TasNet requires num_sources=2 and training provenance")
    serialized = json.dumps(provenance, sort_keys=True).lower()
    if ("libri2mix" in serialized or provenance.get("pretrained") is True
            or provenance.get("scratch") is False):
        raise ValueError("Pretrained/Libri2Mix checkpoint cannot be relabeled as scratch")


class Frontend:
    def __init__(self, args, base, torch, torchaudio, artifact_dir):
        self.kind, self.base, self.torch, self.audio = args.front_end, base, torch, torchaudio
        self.model, self.parameters, self.details = None, 0, {"kind": self.kind}
        if self.kind in ("checkpoint", "convtasnet"):
            checksum = sha_file(args.checkpoint)
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            ckargs = saved["args"]
            if int(ckargs.get("sample_rate", RATE)) != RATE:
                raise ValueError("Only 16 kHz trained checkpoints are supported")
            if self.kind == "convtasnet":
                validate_conv_checkpoint(saved)
                self.model = torchaudio.models.conv_tasnet_base(num_sources=2)
                self.details.update(source_index=0, oracle_selection=False,
                                    architecture="torchaudio.models.conv_tasnet_base(num_sources=2)")
            else:
                self.model = base.factory(ckargs["arch"], ckargs["channels"], ckargs["blocks"],
                                          sample_rate=RATE, n_fft=ckargs.get("n_fft", 1024))
                self.n_fft, self.hop = ckargs.get("n_fft", 1024), ckargs.get("hop_length", 256)
            self.model.load_state_dict(saved["model"], strict=True)
            loaded = state_hash(self.model.state_dict())
            if saved.get("model_sha256", loaded) != loaded or sha_file(args.checkpoint) != checksum:
                raise RuntimeError("Checkpoint state/file identity mismatch")
            self.details.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checksum,
                                loaded_state_sha256=loaded, args=ckargs, training_provenance=saved.get("provenance"))
        elif self.kind == "hdemucs":
            self.model, bundle, evidence = load_official("hdemucs", artifact_dir, torch, torchaudio)
            self.native_rate = int(bundle.sample_rate)
            if self.model.sources != ["drums", "bass", "other", "vocals"]:
                raise RuntimeError("Unexpected HDemucs sources")
            self.details.update(evidence, source="vocals", native_sample_rate=self.native_rate,
                                chunk_seconds=10, overlap_seconds=1, mono_to_stereo="duplicate",
                                normalization="global mono mean/std, undo after source extraction",
                                training_data="MUSDB-HQ train+test and 150 additional songs; pretrained external baseline")
        if self.model is not None:
            self.parameters = sum(p.numel() for p in self.model.parameters())
            self.model.float().eval().requires_grad_(False).to("cuda")
        self.details["parameters"] = self.parameters

    def __call__(self, wave):
        torch = self.torch
        if self.kind in ("mixed", "clean"):
            return wave
        if self.kind == "checkpoint":
            spec = self.base.legacy.complex_stft(wave, n_fft=self.n_fft, hop_length=self.hop)
            predicted = self.model(spec.unsqueeze(0)).separated_spec[0]
            return self.base.legacy.complex_istft(predicted, length=wave.numel(), n_fft=self.n_fft, hop_length=self.hop)
        if self.kind == "convtasnet":
            return self.model(wave[None, None])[0, 0]
        # Fixed overlap-add is reference-free and bounds HDemucs memory for long
        # utterances. Resampling/normalization/stitching count toward frontend RTF.
        stereo = self.audio.functional.resample(wave, RATE, self.native_rate).repeat(2, 1)
        mean, std = stereo.mean(), stereo[0].std().clamp_min(1e-8)
        normalized = (stereo - mean) / std
        length, size, overlap = stereo.shape[-1], 10 * self.native_rate, self.native_rate
        result, denominator = torch.zeros(length, device=wave.device), torch.zeros(length, device=wave.device)
        for start in range(0, length, size - overlap):
            count = min(size, length - start)
            segment = torch.nn.functional.pad(normalized[:, start:start + count], (0, size - count))
            vocals = self.model(segment[None])[0, 3].mean(0)[:count]
            weight = torch.ones(count, device=wave.device)
            if start:
                ramp = min(overlap, count)
                weight[:ramp] = torch.linspace(0, 1, ramp, device=wave.device)
            if start + count < length:
                ramp = min(overlap, count)
                weight[-ramp:] = torch.linspace(1, 0, ramp, device=wave.device)
            result[start:start + count] += vocals * weight
            denominator[start:start + count] += weight
            if start + count == length:
                break
        restored = result / denominator.clamp_min(1e-8) * std + mean
        output = self.audio.functional.resample(restored, self.native_rate, RATE)
        return torch.nn.functional.pad(output[:wave.numel()], (0, max(0, wave.numel() - output.numel())))


def source_provenance(args):
    sources = {str(p.relative_to(args.frozen)): sha_file(p) for p in sorted(args.frozen.rglob("*.py"))}
    if not sources:
        raise ValueError("Frozen Python sources are missing")
    return {"frozen_root": str(args.frozen), "frozen_sources": sources,
            "source_bundle_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
            "evaluator_sha256": sha_file(__file__)}


def profile_frontend(frontend, torch):
    measurements = []
    with torch.inference_mode():
        for seconds in (3, 10):
            generator = torch.Generator(device="cuda").manual_seed(3407 + seconds)
            wave = torch.randn(RATE * seconds, device="cuda", generator=generator) * .03
            for _ in range(5):
                frontend(wave)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            started = time.perf_counter()
            for _ in range(20):
                result = frontend(wave)
                torch.cuda.synchronize()
                del result
            elapsed = time.perf_counter() - started
            row = dict(seconds=seconds, batch_size=1, warmup_iterations=5, measured_iterations=20,
                       mean_seconds=elapsed / 20, rtf=elapsed / (20 * seconds),
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                       baseline_allocated_mib=baseline / 2**20)
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                       torch.profiler.ProfilerActivity.CUDA], with_flops=True, record_shapes=True) as trace:
                    frontend(wave)
                    torch.cuda.synchronize()
                events = trace.key_averages()
                flops = sum(event.flops or 0 for event in events)
                row.update(recognized_flops=flops, recognized_mac_equivalent_lower_bound=flops / 2,
                           macs_complete=False, macs_status="recognized-op lower bound, not total MACs",
                           recognized_ops=[event.key for event in events if event.flops],
                           uncounted_ops=[event.key for event in events if not event.flops])
            except (RuntimeError, AttributeError) as error:
                row.update(macs_complete=False, macs_status="unavailable", profiler_error=str(error))
            measurements.append(row)
    return dict(mode="frontend_profile", publication_metrics=False, backend_loaded=False,
                parameters=frontend.parameters, measurements=measurements,
                timing_scope="CUDA-resident 16 kHz mono input through complete frontend; no I/O or recognizer",
                caveat="Single process/device timing; concurrent training invalidates standalone efficiency claims")


def evaluate(args, out, base, frontend, recognizer, labels, torch):
    entries = read_manifest(args.manifest, args.keep_snrs, args.limit)
    rows, file_hashes = [], {}
    csv_path = out / "per_utterance.csv"
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with csv_path.open("x", newline="", encoding="utf-8") as stream, torch.inference_mode():
        writer = None
        for index, item, key in entries:
            clean_input = key == "clean"
            if clean_input:
                speech = base.legacy.load_audio_mono(item["speech_audio"], sample_rate=RATE).to("cuda")
                mixed = speech
            else:
                mixed, speech = base.legacy.load_eval_pair(item, RATE, index, torch.device("cuda"))
            wave = speech if args.front_end == "clean" else mixed
            enhanced = frontend(wave.float())
            if enhanced.shape != speech.shape or not bool(torch.isfinite(enhanced).all()):
                raise RuntimeError("Invalid frontend output at manifest row " + str(index))
            emissions, _ = recognizer(enhanced[None])
            hypothesis = normalize_text(base.legacy.greedy_decode(emissions[0].cpu(), labels))
            reference = normalize_text(item["text"])
            row = dict(id=item["id"], manifest_index=index, snr_db=key, ref=reference,
                       hyp=hypothesis, **alignment(reference, hypothesis),
                       num_samples=speech.numel(), speech_sha256=tensor_hash(speech),
                       mixture_sha256=tensor_hash(mixed), enhanced_sha256=tensor_hash(enhanced))
            for field in ("speech_audio", "music_audio"):
                path = item.get(field)
                if path and path not in file_hashes:
                    file_hashes[path] = sha_file(path)
                row[field + "_file_sha256"] = file_hashes.get(path, "")
            if clean_input:
                row.update(mixture_si_snr=None, estimated_si_snr=None, si_snr_improvement=None)
            else:
                quality = [float(base.legacy.si_snr(signal[None], speech[None])[0].cpu())
                           for signal in (mixed, enhanced)]
                if not all(math.isfinite(v) for v in quality):
                    raise RuntimeError("Nonfinite SI-SNR")
                row.update(mixture_si_snr=quality[0], estimated_si_snr=quality[1],
                           si_snr_improvement=quality[1] - quality[0])
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            print(json.dumps(dict(completed=len(rows), total=len(entries), manifest_index=index,
                                  elapsed_seconds=time.monotonic() - started)), flush=True)
    summary = dict(mode="evaluation", smoke=bool(args.limit), publication_metrics=not bool(args.limit),
                   num_items=len(rows), **aggregate(rows), elapsed_seconds=time.monotonic() - started,
                   clean_input=entries[0][2] == "clean", batch_size=1, dtype="float32",
                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   si_snri_note="Not reported for clean input: identity-reference SI-SNR is ill-conditioned",
                   per_utterance_sha256=sha_file(csv_path))
    if args.paired_with:
        prior = json.loads((args.paired_with / "provenance.json").read_text())
        prior_summary = json.loads((args.paired_with / "summary.json").read_text())
        if (prior["manifest_sha256"] != sha_file(args.manifest) or prior["backend"] != args.backend
                or prior["recognizer"]["loaded_state_sha256"] != state_hash(recognizer.state_dict())
                or prior_summary["smoke"] != bool(args.limit)):
            raise ValueError("Pairing requires same manifest/backend/state/evaluation mode")
        paired_csv = args.paired_with / "per_utterance.csv"
        if sha_file(paired_csv) != prior_summary["per_utterance_sha256"]:
            raise ValueError("Paired evidence changed")
        with paired_csv.open(newline="") as stream:
            summary["paired"] = pair_rows(rows, list(csv.DictReader(stream)))
        summary["paired_reference_summary_sha256"] = sha_file(args.paired_with / "summary.json")
    json_new(out / "input_audio_files.json", file_hashes)
    return summary


def main(argv=None):
    args = parse_args(argv)
    out = claim_output(args.out_dir)
    if args.prepare_backends is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    json_new(out / "claim.json", dict(args={k: str(v) if isinstance(v, Path) else v
                                          for k, v in vars(args).items()}, pid=os.getpid()))
    try:
        import torch
        import torchaudio
        directory = args.artifact_dir or Path(torch.hub.get_dir()) / "generic_pinned_artifacts"
        if args.prepare_backends is not None:
            records = {}
            for kind in args.prepare_backends or tuple(BACKENDS):
                model, _, records[kind] = load_official(kind, directory, torch, torchaudio, prepare=True)
                del model
                gc.collect()
                json_new(out / (kind + ".json"), records[kind])
            summary = dict(mode="artifact_preparation", cuda_used=False, artifacts=records,
                           torch=str(torch.__version__), torchaudio=str(torchaudio.__version__))
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required; refusing CPU evaluation fallback")
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
            sources = source_provenance(args)
            base = runtime(args.frozen)
            frontend = Frontend(args, base, torch, torchaudio, directory)
            provenance = dict(**sources, backend=args.backend, frontend=frontend.details, dtype="float32",
                              gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                              torchaudio=str(torchaudio.__version__), cuda=torch.version.cuda,
                              torch_home=os.environ.get("TORCH_HOME"), keep_snrs=args.keep_snrs,
                              manifest_sha256=sha_file(args.manifest) if args.manifest else None,
                              input_dtype="float32", batch_size=1,
                              normalization="uppercase; replace non A-Z/space runs by space; collapse whitespace")
            if args.profile:
                json_new(out / "provenance.json", provenance)
                summary = profile_frontend(frontend, torch)
            else:
                recognizer, bundle, evidence = load_official(args.backend, directory, torch, torchaudio)
                if int(bundle.sample_rate) != RATE:
                    raise RuntimeError("Unexpected backend sample rate")
                recognizer.to("cuda")
                provenance.update(recognizer=evidence, labels=list(bundle.get_labels()), decoder="greedy CTC")
                json_new(out / "provenance.json", provenance)
                summary = evaluate(args, out, base, frontend, recognizer, bundle.get_labels(), torch)
            if source_provenance(args) != sources or (args.manifest and sha_file(args.manifest) != provenance["manifest_sha256"]):
                raise RuntimeError("Sources/manifest changed during execution")
            if args.checkpoint and sha_file(args.checkpoint) != frontend.details["checkpoint_sha256"]:
                raise RuntimeError("Checkpoint changed during execution")
        json_new(out / "summary.json", summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
    except Exception as error:
        json_new(out / "failure.json", dict(type=type(error).__name__, message=str(error)))
        raise


if __name__ == "__main__":
    main()
