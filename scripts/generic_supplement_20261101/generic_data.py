"""Build file/content-disjoint music manifests after a fresh full inventory check.

Only the Python standard library is needed. The CLI always checks the production
34,522-file inventory and 28,539/2,703/2,620 speech counts. Clean manifests retain
valid music/SNR fields for schema compatibility: evaluators MUST honor clean=true
and send the clean waveform, not the legacy loader's mixture, into the enhancer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import stat
import sys
import tempfile
import time


SEED = 20261101
TRAINING_SEEDS = (3407, 2026, 42, 1234, 5678)
SPLITS = ("train", "dev", "test")
SNRS = (-5, 0, 5, 10)
AUDIO_FIELDS = ("speech_audio", "music_audio")
EXPECTED_ROWS = (28539, 2703, 2620)
EXPECTED_MUSIC_COUNTS = (462, 99, 99)
EXPECTED_AUDIO_COUNT = 34522
OLD_MANIFESTS = (
    "data/manifests_train_clean_100_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
    "data/manifests_dev_clean_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
    "data/manifests_test_clean_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
)


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _parse(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_reject_constant)


def _fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                     allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _absolute(root, path):
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ValueError("Invalid input path")
    return os.path.abspath(os.path.join(root, path))


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_file(path, *, keep_bytes=False):
    """Hash every byte, rejecting special files and concurrent replacement/writes."""
    path = Path(path)
    normalized = str(path.resolve(strict=True))
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        digest, size, chunks = hashlib.sha256(), 0, []
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
            if keep_bytes:
                chunks.append(chunk)
        signature = _signature(before)
        if (size != before.st_size or signature != _signature(os.fstat(stream.fileno()))
                or signature != _signature(path.stat())
                or normalized != str(path.resolve(strict=True))):
            raise ValueError(f"Input changed while hashing: {path}")
    return {"path": str(path), "normalized_path": normalized,
            "sha256": digest.hexdigest(), "size_bytes": size,
            "signature": list(signature)}, b"".join(chunks) if keep_bytes else None


def _check_still_current(records):
    for record in records:
        path = Path(record["path"])
        if (str(path.resolve(strict=True)) != record["normalized_path"]
                or list(_signature(path.stat())) != record["signature"]):
            raise ValueError(f"Input changed since verification: {path}")


def _check_sha(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Invalid reference SHA-256")


def _validate_inventory(data, root, expected_audio_count, expected_rows):
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1 or data.get("mode") != "inventory"
            or data.get("passed") is not True or data.get("hash_algorithm") != "sha256"
            or data.get("root") != str(root) or not data.get("hostname")):
        raise ValueError("Reference must be the successful original inventory at the same root")
    manifests, files = data.get("manifests"), data.get("files")
    if (not isinstance(manifests, list) or len(manifests) != 3
            or not isinstance(files, list) or len(files) != expected_audio_count):
        raise ValueError(f"Reference must contain 3 manifests and {expected_audio_count} audio files")
    expected_paths = [str(root / name) for name in OLD_MANIFESTS]
    if [m.get("path") for m in manifests] != expected_paths:
        raise ValueError("Reference manifest paths/order differ from train/dev/test protocol")
    for record in manifests + files:
        path = record.get("path")
        if (record.get("status") != "ok" or not isinstance(path, str)
                or path != _absolute(str(root), path)
                or type(record.get("size_bytes")) is not int or record["size_bytes"] < 1):
            raise ValueError("Invalid reference file record")
        _check_sha(record.get("sha256"))
    paths = [f["path"] for f in files]
    if paths != sorted(set(paths)):
        raise ValueError("Reference audio paths must be sorted and unique")
    for record in files:
        roles = record.get("roles")
        if (not isinstance(roles, list) or not roles or roles != sorted(set(roles))
                or not set(roles) <= set(AUDIO_FIELDS)):
            raise ValueError("Invalid reference audio roles")
    for record, rows in zip(manifests, expected_rows):
        if (record.get("rows") != rows or record.get("expected_rows") != rows
                or record.get("references") != 2 * rows):
            raise ValueError("Reference speech row counts differ from the protocol")
        _check_sha(record.get("references_sha256"))
    counts = {"manifests": 3, "rows": sum(expected_rows), "references": 2 * sum(expected_rows),
              "unique_files": len(files), "files_hashed": len(files), "missing_files": 0,
              "failed_files": 0, "bytes_hashed": sum(f["size_bytes"] for f in files)}
    if data.get("counts") != counts:
        raise ValueError("Reference aggregate counts disagree")
    manifest_hash = _fingerprint([[m[k] for k in ("path", "sha256", "size_bytes", "rows",
                                                "references_sha256")] for m in manifests])
    file_hash = _fingerprint([[f[k] for k in ("path", "sha256", "size_bytes", "roles")]
                              for f in files])
    if (data.get("manifest_set_sha256") != manifest_hash
            or data.get("file_set_sha256") != file_hash):
        raise ValueError("Reference aggregate SHA-256 disagrees")


def _read_old_manifests(root, inventory, expected_rows):
    items, records, references, music = {}, [], defaultdict(set), {}
    for split, expected, count in zip(SPLITS, inventory["manifests"], expected_rows):
        record, raw = _read_file(expected["path"], keep_bytes=True)
        if any(record[k] != expected[k] for k in ("sha256", "size_bytes")):
            raise ValueError(f"Original manifest differs from inventory: {split}")
        rows = [_parse(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != count:
            raise ValueError(f"Incorrect speech count for {split}: {len(rows)}")
        local_references, speech_paths = defaultdict(set), set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"Invalid original row/id: {split}")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Missing speech transcript: {split}")
            for field in AUDIO_FIELDS:
                path = _absolute(str(root), row.get(field))
                references[path].add(field)
                local_references[path].add(field)
            speech_path = _absolute(str(root), row["speech_audio"])
            if speech_path in speech_paths:
                raise ValueError(f"More than one row per speech file: {speech_path}")
            speech_paths.add(speech_path)
            for field in ("speech_duration", "music_duration"):
                duration = row.get(field)
                if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                        or not math.isfinite(duration) or duration <= 0):
                    raise ValueError(f"Missing/invalid {field}: {row['id']}")
            music_path = _absolute(str(root), row["music_audio"])
            metadata = {k: v for k, v in row.items() if k.startswith("music_")}
            metadata["music_audio"] = music_path
            if music_path in music and music[music_path] != metadata:
                raise ValueError(f"Conflicting original music metadata: {music_path}")
            music[music_path] = metadata
        found_hash = _fingerprint([[p, sorted(r)] for p, r in sorted(local_references.items())])
        if (expected["references_sha256"] != found_hash
                or expected["unique_files"] != len(local_references)):
            raise ValueError(f"Original manifest reference set differs: {split}")
        items[split] = rows
        records.append(record)
    expected_references = {f["path"]: set(f["roles"]) for f in inventory["files"]}
    if dict(references) != expected_references:
        raise ValueError("Original manifest audio coverage/roles differ from the full inventory")
    return items, records, music


def _rng(domain):
    return random.Random(int(hashlib.sha256(f"{SEED}:{domain}".encode("utf-8")).hexdigest(), 16))


def _source(path):
    parts = Path(path).parts
    if "music" not in parts or parts.index("music") + 2 >= len(parts):
        raise ValueError(f"Music has no MUSAN source directory: {path}")
    return parts[parts.index("music") + 1]


def _allocate(source_counts, total):
    denominator = sum(source_counts.values())
    quotas = {s: total * n // denominator for s, n in source_counts.items()}
    ranked = sorted(source_counts, key=lambda s: (-(total * source_counts[s] % denominator), s))
    for source in ranked[:total - sum(quotas.values())]:
        quotas[source] += 1
    return quotas


def split_music(music, verified, counts=EXPECTED_MUSIC_COUNTS):
    """Proportional source stratification, with exact file counts; reject duplicates."""
    if len(music) != sum(counts) or len(counts) != 3 or min(counts) < 1:
        raise ValueError("Music pool/counts disagree")
    grouped = defaultdict(list)
    seen_paths, seen_sha = set(), set()
    for path in sorted(music):
        record = verified[path]
        if record["normalized_path"] in seen_paths or record["sha256"] in seen_sha:
            raise ValueError(f"Duplicate music normalized path or content SHA-256: {path}")
        seen_paths.add(record["normalized_path"])
        seen_sha.add(record["sha256"])
        grouped[_source(path)].append(path)
    remaining = {s: len(paths) for s, paths in grouped.items()}
    train_quotas = _allocate(remaining, counts[0])
    remaining = {s: n - train_quotas[s] for s, n in remaining.items()}
    dev_quotas = _allocate(remaining, counts[1])
    pools = {s: [] for s in SPLITS}
    for source, paths in sorted(grouped.items()):
        _rng("split/" + source).shuffle(paths)
        a, b = train_quotas[source], train_quotas[source] + dev_quotas[source]
        for split, subset in zip(SPLITS, (paths[:a], paths[a:b], paths[b:])):
            pools[split].extend(subset)
    return {s: sorted(paths) for s, paths in pools.items()}


def _balanced(values, count, domain):
    values = list(values)
    order = list(values)
    _rng(domain + "/remainder").shuffle(order)
    output = values * (count // len(values)) + order[:count % len(values)]
    _rng(domain).shuffle(output)
    return output


def assign_pairs(rows, split, pool, music):
    # Domain-separated RNGs prevent the old same-modulo music/SNR binding.
    assigned_music = _balanced(sorted(pool), len(rows), f"assignment/music/{split}")
    assigned_snrs = _balanced(SNRS, len(rows), f"assignment/snr/{split}")
    pairs = []
    for original, path, snr in zip(rows, assigned_music, assigned_snrs):
        row = {k: v for k, v in original.items() if not k.startswith("music_")}
        speech_id = str(original.get("speech_id", original["id"].split("__", 1)[0]))
        row.update(music[path])
        row.update(speech_id=speech_id, source_pair_id=original["id"],
                   id=f"{speech_id}__{Path(path).stem}__snr{snr:g}", snr_db=float(snr),
                   music_source=_source(path), clean=False)
        pairs.append(row)
    if len({row["id"] for row in pairs}) != len(pairs):
        raise ValueError(f"Generated pair identifiers are not unique: {split}")
    return pairs


def _disjointness(manifests, pools, verified, root):
    paths, hashes = {}, {}
    for split in SPLITS:
        used = set(pools[split]) | {_absolute(str(root), r["speech_audio"]) for r in manifests[split]}
        paths[split] = {verified[p]["normalized_path"] for p in used}
        hashes[split] = {verified[p]["sha256"] for p in used}
    results = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            overlap = {"normalized_path_overlap": sorted(paths[left] & paths[right]),
                       "content_sha256_overlap": sorted(hashes[left] & hashes[right])}
            results[f"{left}/{right}"] = overlap
            if any(overlap.values()):
                raise ValueError(f"Cross-split normalized path/content SHA-256 overlap: {left}/{right}: {overlap}")
    return results


def _publish(path, raw):
    """Atomic publication without replacement, including if another writer races."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()


def prepare_data(root, reference_inventory, out_dir, *, workers=8,
                 expected_audio_count=EXPECTED_AUDIO_COUNT, expected_rows=EXPECTED_ROWS,
                 music_counts=EXPECTED_MUSIC_COUNTS):
    """Prepare a fresh directory; fixture count overrides are NOT exposed by CLI."""
    root, out = Path(os.path.abspath(root)), Path(os.path.abspath(out_dir))
    reference_inventory = Path(os.path.abspath(reference_inventory))
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be between 1 and 64")
    if os.path.lexists(out):
        raise FileExistsError(f"Refusing existing output directory (even if empty): {out}")
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    evidence = {"schema_version": 1, "passed": False, "formal_training_allowed": False,
                "mode": "unseen_music_preparation", "hostname": socket.gethostname(),
                "root": str(root), "out_dir": str(out), "started_at": _timestamp(),
                "reference_inventory": str(reference_inventory), "seed": SEED,
                "training_seeds": list(TRAINING_SEEDS), "errors": []}
    try:
        reference_record, raw = _read_file(reference_inventory, keep_bytes=True)
        evidence["inventory_sha256"] = reference_record["sha256"]
        inventory = _parse(raw)
        _validate_inventory(inventory, root, expected_audio_count, expected_rows)
        items, manifest_records, music = _read_old_manifests(root, inventory, expected_rows)
        evidence["original_manifests"] = manifest_records
        evidence["source_hostname"] = inventory["hostname"]

        def verify(expected):
            try:
                record, _ = _read_file(expected["path"])
                record.update(roles=expected["roles"], expected_sha256=expected["sha256"],
                              expected_size_bytes=expected["size_bytes"])
                record["matches"] = all(record[k] == expected[k] for k in ("sha256", "size_bytes"))
                return record
            except (OSError, ValueError) as exc:
                return {"path": expected["path"], "matches": False, "error": str(exc)}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(verify, inventory["files"]))
        evidence["files"] = files
        evidence["counts"] = {"unique_files": len(files), "files_verified": sum(f["matches"] for f in files),
                              "files_failed": sum(not f["matches"] for f in files),
                              "bytes_hashed": sum(f.get("size_bytes", 0) for f in files)}
        failed = [f["path"] for f in files if not f["matches"]]
        if failed:
            raise ValueError(f"Full audio rehash failed for {len(failed)} files: {failed[:10]}")
        verified = {f["path"]: f for f in files}
        pools = split_music(music, verified, music_counts)
        manifests = {s: assign_pairs(items[s], s, pools[s], music) for s in SPLITS}
        for rows in manifests.values():
            for row in rows:
                row["speech_audio"] = _absolute(str(root), row["speech_audio"])
        overlaps = _disjointness(manifests, pools, verified, root)
        split_report = {"schema_version": 1, "seed": SEED, "snrs_db": list(SNRS),
                        "training_seeds": list(TRAINING_SEEDS),
                        "stratification": "MUSAN source; largest-remainder train quota, then dev quota",
                        "duplicate_music_policy": "Reject duplicate normalized paths or byte SHA-256; never ignore",
                        "snr_assignment": "Balanced shuffled multiset; RNG independent of music assignment",
                        "cross_split_checks": overlaps, "music": {}, "speech": {}}
        for split in SPLITS:
            split_report["music"][split] = {
                "count": len(pools[split]),
                "source_counts": dict(sorted(Counter(_source(p) for p in pools[split]).items())),
                "files": [{k: verified[p][k] for k in ("path", "normalized_path", "sha256", "size_bytes")}
                          for p in pools[split]]}
            split_report["speech"][split] = {
                "rows": len(manifests[split]), "unique_speech_files": len(manifests[split]),
                "snr_counts": dict(sorted(Counter(str(r["snr_db"]) for r in manifests[split]).items()))}
        for split in ("dev", "test"):
            manifests["clean_" + split] = [dict(row, clean=True, id=row["speech_id"] + "__clean",
                                                   paired_mixture_id=row["id"])
                                            for row in manifests[split]]
        _check_still_current([reference_record] + manifest_records + files)
        manifest_dir = out / "manifests"
        manifest_dir.mkdir()
        produced = {}
        for name, rows in manifests.items():
            raw = b"".join((json.dumps(r, sort_keys=True, ensure_ascii=True, allow_nan=False)
                            + "\n").encode() for r in rows)
            destination = manifest_dir / (name + ".jsonl")
            _publish(destination, raw)
            produced[name] = {"path": str(destination), "rows": len(rows),
                              "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
        raw = _json_bytes(split_report)
        _publish(out / "split.json", raw)
        evidence.update(split_sha256=hashlib.sha256(raw).hexdigest(), manifests=produced,
                        cross_split_checks=overlaps, music_counts={s: len(pools[s]) for s in SPLITS},
                        clean_requires_evaluator_support=True,
                        clean_semantics="clean=true: use speech waveform as enhancer input; ignore valid placeholder music/SNR")
        _check_still_current([reference_record] + manifest_records + files)
        evidence["formal_training_allowed"] = (expected_audio_count == EXPECTED_AUDIO_COUNT
            and tuple(expected_rows) == EXPECTED_ROWS and tuple(music_counts) == EXPECTED_MUSIC_COUNTS)
        evidence["passed"] = True
    except Exception as exc:
        evidence["errors"].append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        evidence.update(updated_at=_timestamp(), elapsed_seconds=time.monotonic() - started)
        _publish(out / "verification.json", _json_bytes(evidence))
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--reference-inventory", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        result = prepare_data(args.root, args.reference_inventory, args.out_dir, workers=args.workers)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"generic_data: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: result[k] for k in ("passed", "formal_training_allowed", "hostname", "counts",
                                           "music_counts", "out_dir", "elapsed_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
