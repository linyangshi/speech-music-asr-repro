"""One-command resumable dataset downloader, extractor, and manifest builder.

Designed for Colab / cloud GPU servers:
  - Downloads archives into `--cache-dir` (e.g. Google Drive) with HTTP Range resume.
  - Extracts archives to fast local SSD `--work-dir` (e.g. `/content/data`), skipping existing.
  - Automatically builds deterministic JSONL manifests in `--manifest-dir`.

Example (Colab):
  python -m neurocom_ext.prepare_data \
    --datasets test-clean,test-other,musan-music,fma-small \
    --cache-dir /content/drive/MyDrive/HEMP_Net_Datasets \
    --work-dir /content/data \
    --manifest-dir /content/manifests
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

from tqdm import tqdm

from neurocom_ext.build_manifests import (
    DEFAULT_SNRS,
    build_manifest,
    scan_interference,
    scan_librispeech,
    scan_vctk,
)

DATASET_URLS = {
    "train-clean-100": ("librispeech", "https://www.openslr.org/resources/12/train-clean-100.tar.gz"),
    "dev-clean": ("librispeech", "https://www.openslr.org/resources/12/dev-clean.tar.gz"),
    "test-clean": ("librispeech", "https://www.openslr.org/resources/12/test-clean.tar.gz"),
    "test-other": ("librispeech", "https://www.openslr.org/resources/12/test-other.tar.gz"),
    "musan": ("musan", "https://www.openslr.org/resources/17/musan.tar.gz"),
    "fma-small": ("ood_music", "https://os.unil.cloud.switch.ch/fma/fma_small.zip"),
    "vctk": ("vctk", "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"),
}

PRESETS = {
    "quick": ["test-clean", "test-other", "musan-music"],
    "phase1": ["test-clean", "test-other", "musan-music", "fma-small", "vctk"],
    "full": ["train-clean-100", "dev-clean", "test-clean", "test-other", "musan-music", "musan-noise", "fma-small", "vctk"],
}


def download_resumable(url: str, dest_dir: Path) -> Path:
    """Download `url` into `dest_dir` with HTTP Range resume and a tqdm bar."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("/")[-1]
    filepath = dest_dir / filename

    try:
        import requests
    except ImportError:
        if not filepath.exists():
            print(f"Downloading {filename} via urllib...")
            urllib.request.urlretrieve(url, filepath)
        return filepath

    downloaded = filepath.stat().st_size if filepath.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:
            print(f"[skip] {filename} already downloaded ({downloaded / 1e6:.1f} MB)")
            return filepath
        r.raise_for_status()
        is_resume = r.status_code == 206
        mode = "ab" if is_resume else "wb"
        if not is_resume:
            downloaded = 0
        content_len = int(r.headers.get("content-length", 0))
        total = (content_len + downloaded) if content_len > 0 else None
        with filepath.open(mode) as fh, tqdm(
            total=total,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=filename,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))
    return filepath


def extract_tar(archive: Path, dest_dir: Path, member_prefix: str | None = None) -> None:
    """Fast native tar extraction (10-30x faster than Python tarfile on Google Drive FUSE)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar")
    if tar_bin:
        # If archive lives on Google Drive FUSE, sequential copy to local /tmp first avoids
        # tiny-chunk FUSE stalls and speeds up 6GB archives from ~60 min to ~2 min.
        local_tmp = None
        src = archive
        if "/drive/" in str(archive):
            local_tmp = Path("/tmp") / archive.name
            print(f"[copy->ssd] {archive.name} -> {local_tmp}", flush=True)
            shutil.copyfile(archive, local_tmp)
            src = local_tmp
        try:
            cmd = [tar_bin, "-xf", str(src), "-C", str(dest_dir)]
            if member_prefix is not None:
                cmd.append(member_prefix)
            subprocess.run(cmd, check=True)
            return
        finally:
            if local_tmp is not None and local_tmp.exists():
                local_tmp.unlink()

    with tarfile.open(archive, "r:*") as tf:
        if member_prefix is None:
            tf.extractall(dest_dir)
        else:
            members = [m for m in tf.getmembers() if m.name.startswith(member_prefix)]
            tf.extractall(dest_dir, members=members)


def extract_zip(archive: Path, dest_dir: Path) -> None:
    """Fast native unzip extraction (avoids slow Python zipfile over Drive FUSE)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    unzip_bin = shutil.which("unzip")
    if unzip_bin:
        local_tmp = None
        src = archive
        if "/drive/" in str(archive):
            local_tmp = Path("/tmp") / archive.name
            print(f"[copy->ssd] {archive.name} -> {local_tmp}", flush=True)
            shutil.copyfile(archive, local_tmp)
            src = local_tmp
        try:
            subprocess.run([unzip_bin, "-q", "-o", str(src), "-d", str(dest_dir)], check=True)
            return
        finally:
            if local_tmp is not None and local_tmp.exists():
                local_tmp.unlink()

    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(dest_dir)


def ensure_librispeech(split: str, cache_dir: Path, work_dir: Path) -> Path:
    target = work_dir / "librispeech" / "LibriSpeech" / split
    if target.is_dir() and any(target.rglob("*.trans.txt")):
        print(f"[ready] LibriSpeech {split} -> {target}")
        return target
    sub, url = DATASET_URLS[split]
    archive = download_resumable(url, cache_dir / sub)
    print(f"[extract] {archive.name} -> {work_dir / 'librispeech'}")
    extract_tar(archive, work_dir / "librispeech")
    return target


def ensure_musan(subset: str, cache_dir: Path, work_dir: Path) -> Path:
    """subset is 'music' or 'noise'. Reuses pre-packed musan_{subset}.tar.gz if present."""
    target = work_dir / "musan" / "musan" / subset
    if target.is_dir() and any(target.rglob("*.wav")):
        print(f"[ready] MUSAN {subset} -> {target}")
        return target

    musan_cache = cache_dir / "musan"
    packed = musan_cache / f"musan_{subset}.tar.gz"
    if packed.exists():
        print(f"[extract] {packed.name} -> {work_dir / 'musan'}")
        extract_tar(packed, work_dir / "musan")
        return target

    full_archive = download_resumable(DATASET_URLS["musan"][1], musan_cache)
    print(f"[extract] musan/{subset} from {full_archive.name} -> {work_dir / 'musan'}")
    extract_tar(full_archive, work_dir / "musan", member_prefix=f"musan/{subset}")
    return target


def ensure_fma_small(cache_dir: Path, work_dir: Path) -> Path:
    target = work_dir / "fma" / "fma_small"
    if target.is_dir() and any(target.rglob("*.mp3")):
        print(f"[ready] FMA-small -> {target}")
        return target
    sub, url = DATASET_URLS["fma-small"]
    archive = download_resumable(url, cache_dir / sub)
    print(f"[extract] {archive.name} -> {work_dir / 'fma'}")
    extract_zip(archive, work_dir / "fma")
    return target


def ensure_vctk(cache_dir: Path, work_dir: Path) -> Path:
    target = work_dir / "vctk"
    if (target / "txt").is_dir():
        print(f"[ready] VCTK -> {target}")
        return target
    sub, url = DATASET_URLS["vctk"]
    archive = download_resumable(url, cache_dir / sub)
    print(f"[extract] {archive.name} -> {target}")
    extract_zip(archive, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        help="Shortcut dataset preset (quick / phase1 / full).",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="Comma-separated list: train-clean-100,dev-clean,test-clean,test-other,musan-music,musan-noise,fma-small,vctk",
    )
    parser.add_argument("--cache-dir", type=Path, required=True, help="Persistent archive cache (e.g. Google Drive).")
    parser.add_argument("--work-dir", type=Path, required=True, help="Fast local SSD directory for extracted audio.")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="Output directory for JSONL manifests.")
    parser.add_argument("--vctk-max", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    selected: list[str] = []
    if args.preset:
        selected.extend(PRESETS[args.preset])
    if args.datasets:
        selected.extend(x.strip() for x in args.datasets.split(",") if x.strip())
    if not selected:
        selected = list(PRESETS["quick"])
    selected = list(dict.fromkeys(selected))

    paths: dict[str, Path] = {}
    for ds in selected:
        if ds in ("train-clean-100", "dev-clean", "test-clean", "test-other"):
            paths[ds] = ensure_librispeech(ds, args.cache_dir, args.work_dir)
        elif ds == "musan-music":
            paths[ds] = ensure_musan("music", args.cache_dir, args.work_dir)
        elif ds == "musan-noise":
            paths[ds] = ensure_musan("noise", args.cache_dir, args.work_dir)
        elif ds == "fma-small":
            paths[ds] = ensure_fma_small(args.cache_dir, args.work_dir)
        elif ds == "vctk":
            paths[ds] = ensure_vctk(args.cache_dir, args.work_dir)
        else:
            raise ValueError(f"Unknown dataset: {ds}")

    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    musan_test = (
        scan_interference(paths["musan-music"], "musan_music_test", musan_split="test")
        if "musan-music" in paths
        else []
    )

    def _emit(name: str, speech_rows: list[dict], noise_files: list[Path]) -> None:
        out = args.manifest_dir / name
        n = build_manifest(speech_rows, noise_files, out, snrs=DEFAULT_SNRS, seed=args.seed)
        print(f"[manifest] {out} ({n} utts, {len(noise_files)} interference files)")

    if "test-clean" in paths and musan_test:
        clean_rows = scan_librispeech(paths["test-clean"])
        _emit("test_clean_musan.jsonl", clean_rows, musan_test)
        if "fma-small" in paths:
            fma_files = scan_interference(paths["fma-small"], "folder")
            _emit("test_clean_fma.jsonl", clean_rows, fma_files)
        if "musan-noise" in paths:
            noise_files = scan_interference(paths["musan-noise"], "folder")
            _emit("test_clean_musan_noise.jsonl", clean_rows, noise_files)

    if "test-other" in paths and musan_test:
        other_rows = scan_librispeech(paths["test-other"])
        _emit("test_other_musan.jsonl", other_rows, musan_test)

    if "vctk" in paths and musan_test:
        vctk_rows = scan_vctk(paths["vctk"], max_utterances=args.vctk_max, seed=args.seed)
        _emit("vctk_musan.jsonl", vctk_rows, musan_test)

    print("Data preparation complete.")


if __name__ == "__main__":
    main()
