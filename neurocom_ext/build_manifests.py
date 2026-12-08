"""Generic deterministic manifest builder for cross-domain Neurocomputing evaluations.

Supports:
  Speech corpora:
    - librispeech (test-clean, test-other, dev-clean, train-clean-100)
    - vctk        (VCTK-Corpus / VCTK-0.92 wav/flac + txt layout)
  Interference pools:
    - musan_music (can reproduce the 462/99/99 source-stratified split or use a folder)
    - musan_noise (MUSAN noise subset)
    - musdb18     (accompaniment or mixture stems from MUSDB18-HQ test/train)
    - folder      (any folder of audio files, e.g. FMA-small mp3/wav)

Output JSONL schema matches `generic_evaluate.py` (`id`, `speech_audio`, `music_audio`,
`text`, `snr_db`, `music_offset_sec`, `clean`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
DEFAULT_SNRS = (-5.0, 0.0, 5.0, 10.0)


def _rng(seed_key: str) -> random.Random:
    digest = hashlib.sha256(seed_key.encode("utf-8")).hexdigest()
    return random.Random(int(digest, 16))


def scan_librispeech(split_dir: Path) -> list[dict]:
    """Scan a LibriSpeech split directory (e.g. .../LibriSpeech/test-other)."""
    rows: list[dict] = []
    trans_files = sorted(split_dir.rglob("*.trans.txt"))
    if not trans_files:
        raise FileNotFoundError(f"No *.trans.txt found under {split_dir}")
    for trans in trans_files:
        chapter_dir = trans.parent
        for line in trans.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            utt_id, text = parts
            audio = chapter_dir / f"{utt_id}.flac"
            if not audio.exists():
                audio = chapter_dir / f"{utt_id}.wav"
            if not audio.exists():
                continue
            rows.append({"id": utt_id, "speech_audio": str(audio.resolve()), "text": text.strip()})
    rows.sort(key=lambda r: r["id"])
    return rows


def scan_vctk(vctk_dir: Path, max_utterances: int = 2000, seed: int = 20261208) -> list[dict]:
    """Scan VCTK-Corpus / VCTK-0.92 layout (`txt/pXXX/*.txt` + `wav48*/pXXX/*.flac|wav`)."""
    txt_root = vctk_dir / "txt"
    if not txt_root.is_dir():
        raise FileNotFoundError(f"VCTK txt/ directory not found under {vctk_dir}")
    audio_roots = [
        vctk_dir / "wav48_silence_trimmed",
        vctk_dir / "wav48",
        vctk_dir / "wav16",
    ]
    audio_root = next((p for p in audio_roots if p.is_dir()), None)
    if audio_root is None:
        raise FileNotFoundError(f"VCTK audio directory (wav48*/wav16) not found under {vctk_dir}")

    rows: list[dict] = []
    for txt_path in sorted(txt_root.rglob("*.txt")):
        utt_id = txt_path.stem
        speaker = txt_path.parent.name
        text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not re.sub(r"[^A-Za-z]+", "", text):
            continue
        candidates = [
            audio_root / speaker / f"{utt_id}_mic1.flac",
            audio_root / speaker / f"{utt_id}.flac",
            audio_root / speaker / f"{utt_id}.wav",
        ]
        audio = next((c for c in candidates if c.exists()), None)
        if audio is None:
            continue
        rows.append({"id": f"vctk_{utt_id}", "speech_audio": str(audio.resolve()), "text": text})
    if not rows:
        raise RuntimeError(f"Found 0 matched VCTK utterances in {vctk_dir}")
    rng = _rng(f"vctk:{seed}")
    rng.shuffle(rows)
    if max_utterances > 0:
        rows = rows[:max_utterances]
    rows.sort(key=lambda r: r["id"])
    return rows


def scan_interference(
    noise_dir: Path,
    kind: str,
    musan_split: str = "test",
) -> list[Path]:
    """Scan interference audio files for a given pool type."""
    if kind == "musdb18_accompaniment":
        # MUSDB18-HQ song directories contain bass.wav, drums.wav, other.wav, vocals.wav, mixture.wav
        # Or pre-mixed accompaniment.wav
        files = sorted(noise_dir.rglob("accompaniment.wav"))
        if not files:
            # Fall back to `other.wav` or instruct user to pre-sum bass+drums+other
            files = sorted(noise_dir.rglob("mixture.wav"))
            if files:
                raise RuntimeError(
                    "Found MUSDB18 mixture.wav but no accompaniment.wav. "
                    "Use --interference-kind musdb18_mixture, or run with "
                    "--build-musdb-accompaniment to sum bass+drums+other first."
                )
        return files
    if kind == "musdb18_mixture":
        return sorted(noise_dir.rglob("mixture.wav"))
    if kind == "musan_music_test":
        # Reproduce the exact 462 / 99 / 99 source-stratified test split from generic_data.py
        all_wavs = sorted(p.resolve() for p in noise_dir.rglob("*.wav"))
        if len(all_wavs) != 660:
            return all_wavs
        grouped: dict[str, list[Path]] = defaultdict(list)
        for p in all_wavs:
            grouped[p.parent.name].append(p)
        counts = (462, 99, 99)

        def allocate(src_counts: dict[str, int], total: int) -> dict[str, int]:
            denom = sum(src_counts.values())
            quotas = {s: total * n // denom for s, n in src_counts.items()}
            ranked = sorted(src_counts, key=lambda s: (-(total * src_counts[s] % denom), s))
            for s in ranked[: total - sum(quotas.values())]:
                quotas[s] += 1
            return quotas

        remaining = {s: len(v) for s, v in grouped.items()}
        train_q = allocate(remaining, counts[0])
        remaining = {s: n - train_q[s] for s, n in remaining.items()}
        dev_q = allocate(remaining, counts[1])
        pools = {"train": [], "dev": [], "test": []}
        for s, paths in sorted(grouped.items()):
            shuffled = list(paths)
            _rng(f"20261101:split/{s}").shuffle(shuffled)
            t, d = train_q[s], dev_q[s]
            pools["train"].extend(shuffled[:t])
            pools["dev"].extend(shuffled[t : t + d])
            pools["test"].extend(shuffled[t + d :])
        return sorted(pools[musan_split])

    # Generic folder / FMA-small / MUSAN noise
    files = sorted(
        p.resolve() for p in noise_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    return files


def build_musdb_accompaniment(musdb_dir: Path) -> int:
    """Sum bass.wav + drums.wav + other.wav -> accompaniment.wav for each MUSDB18-HQ song."""
    import soundfile as sf

    created = 0
    for mix_path in sorted(musdb_dir.rglob("mixture.wav")):
        song_dir = mix_path.parent
        out_path = song_dir / "accompaniment.wav"
        if out_path.exists():
            continue
        stems = [song_dir / name for name in ("bass.wav", "drums.wav", "other.wav")]
        if not all(s.exists() for s in stems):
            continue
        acc = None
        sr = None
        for s in stems:
            data, rate = sf.read(s, dtype="float32")
            sr = rate
            acc = data if acc is None else acc + data
        sf.write(out_path, acc, sr, subtype="FLOAT")
        created += 1
    return created


def build_manifest(
    speech_rows: list[dict],
    interference_files: list[Path],
    out_path: Path,
    snrs: tuple[float, ...] = DEFAULT_SNRS,
    seed: int = 20261208,
    clean_only: bool = False,
) -> int:
    if not speech_rows:
        raise ValueError("Empty speech list")
    if not clean_only and not interference_files:
        raise ValueError("Empty interference file list")

    rng = _rng(f"manifest:{out_path.name}:{seed}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(speech_rows):
            if clean_only:
                item = {
                    "id": row["id"],
                    "speech_audio": row["speech_audio"],
                    "music_audio": "",
                    "text": row["text"],
                    "snr_db": None,
                    "music_offset_seed": idx,
                    "clean": True,
                }
            else:
                noise_path = interference_files[rng.randrange(len(interference_files))]
                snr = float(snrs[idx % len(snrs)])
                item = {
                    "id": row["id"],
                    "speech_audio": row["speech_audio"],
                    "music_audio": str(noise_path),
                    "text": row["text"],
                    "snr_db": snr,
                    "music_offset_seed": rng.randrange(0, 2**31 - 1),
                    "clean": False,
                }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(speech_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech-kind", choices=("librispeech", "vctk"), required=True)
    parser.add_argument("--speech-dir", type=Path, required=True)
    parser.add_argument(
        "--interference-kind",
        choices=("musan_music_test", "musdb18_accompaniment", "musdb18_mixture", "folder"),
        default="folder",
    )
    parser.add_argument("--interference-dir", type=Path)
    parser.add_argument("--musan-split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--build-musdb-accompaniment", action="store_true")
    parser.add_argument("--snrs", default="-5,0,5,10")
    parser.add_argument("--max-utterances", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.build_musdb_accompaniment:
        if not args.interference_dir:
            parser.error("--interference-dir is required with --build-musdb-accompaniment")
        n = build_musdb_accompaniment(args.interference_dir)
        print(f"Created {n} MUSDB18 accompaniment.wav files.")

    if args.speech_kind == "librispeech":
        speech_rows = scan_librispeech(args.speech_dir)
        if args.max_utterances > 0:
            speech_rows = speech_rows[: args.max_utterances]
    else:
        speech_rows = scan_vctk(args.speech_dir, max_utterances=args.max_utterances or 2000, seed=args.seed)

    interference: list[Path] = []
    if not args.clean_only:
        if not args.interference_dir:
            parser.error("--interference-dir is required unless --clean-only is set")
        interference = scan_interference(args.interference_dir, args.interference_kind, args.musan_split)
        if not interference:
            raise RuntimeError(f"No interference audio found in {args.interference_dir}")

    snrs = tuple(float(x) for x in args.snrs.split(","))
    count = build_manifest(
        speech_rows=speech_rows,
        interference_files=interference,
        out_path=args.out,
        snrs=snrs,
        seed=args.seed,
        clean_only=args.clean_only,
    )
    print(f"Wrote {count} items (from {len(interference)} interference files) -> {args.out}")


if __name__ == "__main__":
    main()
