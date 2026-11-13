"""Inventory and verify every audio file referenced by frozen JSONL manifests.

Build on the source host with --inventory PATH. Copy that inventory unchanged,
then use --verify PATH --out PATH on the destination host. The original absolute
project root and all absolute audio paths must be preserved. Inputs are opened
read-only; manifests are hashed verbatim, never regenerated or reordered.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import time


SCHEMA_VERSION = 1
REQUIRED_MANIFEST_COUNT = 3
CHUNK_SIZE = 1024 * 1024
AUDIO_FIELDS = ("speech_audio", "music_audio")
DEFAULT_MANIFESTS = (
    "data/manifests_train_clean_100_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
    "data/manifests_dev_clean_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
    "data/manifests_test_clean_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl",
)
# These are full frozen manifests, including 20 dB, not the four-SNR eval subset.
DEFAULT_ROWS = (28539, 2703, 2620)


def _absolute(root, path):
    path = os.fspath(path)
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(root, path))


def _timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _parse_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object,
                      parse_constant=_reject_constant)


def _fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _open_regular(path):
    # Nonblocking open also prevents a bad FIFO reference from hanging the gate.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _check_stable(path, stream, before, size):
    if (size != before.st_size or _signature(before) != _signature(os.fstat(stream.fileno()))
            or _signature(before) != _signature(os.stat(path))):
        raise ValueError("File changed while being read")


def hash_file(path):
    """Stream a regular file once; detect common in-place writes/replacements."""
    record = {"path": os.fspath(path), "status": "error", "sha256": None, "size_bytes": None}
    try:
        digest, size = hashlib.sha256(), 0
        with _open_regular(path) as stream:
            before = os.fstat(stream.fileno())
            for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                digest.update(chunk)
                size += len(chunk)
            _check_stable(path, stream, before, size)
        record.update(status="ok", sha256=digest.hexdigest(), size_bytes=size)
    except FileNotFoundError as exc:
        record.update(status="missing", error=str(exc))
    except (OSError, ValueError) as exc:
        record["error"] = str(exc)
    return record


def _reference_hash(references):
    return _fingerprint([[path, sorted(roles)] for path, roles in sorted(references.items())])


def _scan_manifest(root, path, expected_rows=None):
    record = {"path": path, "status": "error", "sha256": None, "size_bytes": None,
              "rows": 0, "references": 0, "unique_files": 0, "errors": []}
    references = {}
    digest, size = hashlib.sha256(), 0
    try:
        with _open_regular(path) as stream:
            before = os.fstat(stream.fileno())
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                size += len(raw)
                if not raw.strip():
                    continue
                record["rows"] += 1
                try:
                    row = _parse_json(raw)
                    if not isinstance(row, dict):
                        raise ValueError("Manifest row is not an object")
                    paths = []
                    for field in AUDIO_FIELDS:
                        value = row.get(field)
                        if not isinstance(value, str) or not value.strip() or "\x00" in value:
                            raise ValueError(f"Missing or invalid {field}")
                        paths.append((_absolute(root, value), field))
                    for audio_path, field in paths:
                        references.setdefault(audio_path, set()).add(field)
                        record["references"] += 1
                except (ValueError, TypeError, UnicodeError) as exc:
                    record["errors"].append(f"line {line_number}: {exc}")
            _check_stable(path, stream, before, size)
        record.update(sha256=digest.hexdigest(), size_bytes=size)
        if not record["rows"]:
            record["errors"].append("Manifest is empty")
        if expected_rows is not None and record["rows"] != expected_rows:
            record["errors"].append(f"Expected {expected_rows} rows, got {record['rows']}")
        if not record["errors"]:
            record["status"] = "ok"
    except FileNotFoundError as exc:
        record.update(status="missing")
        record["errors"].append(str(exc))
    except (OSError, ValueError) as exc:
        record["errors"].append(str(exc))
    record.update(expected_rows=expected_rows if expected_rows is not None else record["rows"],
                  unique_files=len(references), references_sha256=_reference_hash(references))
    return record, references


def _manifest_hash(manifests):
    return _fingerprint([[m["path"], m["sha256"], m["size_bytes"], m["rows"],
                          m["references_sha256"]] for m in manifests])


def _file_hash(files):
    return _fingerprint([[f["path"], f["sha256"], f["size_bytes"], f["roles"]] for f in files])


def _counts(manifests, files):
    return {"manifests": len(manifests), "rows": sum(m["rows"] for m in manifests),
            "references": sum(m["references"] for m in manifests), "unique_files": len(files),
            "files_hashed": sum(f["status"] == "ok" for f in files),
            "missing_files": sum(f["status"] == "missing" for f in files),
            "failed_files": sum(f["status"] != "ok" for f in files),
            "bytes_hashed": sum(f["size_bytes"] or 0 for f in files)}


def _hash_paths(references, workers):
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer between 1 and 64")
    paths = sorted(references)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(hash_file, paths))
    for record in records:
        record["roles"] = sorted(references[record["path"]])
    return records


def _recheck_manifests(manifests):
    # Manifests are small; ensure none changed during the much longer audio pass.
    for manifest in manifests:
        if manifest["status"] != "ok":
            continue
        current = hash_file(manifest["path"])
        if any(current[key] != manifest[key] for key in ("sha256", "size_bytes")):
            manifest["status"] = "error"
            manifest["errors"].append("Manifest changed/disappeared during audio hashing")


def _base(root, mode):
    return {"schema_version": SCHEMA_VERSION, "mode": mode, "passed": False,
            "hostname": socket.gethostname(), "root": _absolute(os.getcwd(), root),
            "updated_at": _timestamp(), "hash_algorithm": "sha256", "errors": [],
            "scope": "All referenced audio bytes; exact manifest bytes including row order; no regeneration"}


def build_inventory(root, manifests=None, *, workers=8):
    """Return a source inventory, including failures; do not write any inputs."""
    started = time.monotonic()
    result = _base(root, "inventory")
    root = result["root"]
    known = {_absolute(root, name): rows for name, rows in zip(DEFAULT_MANIFESTS, DEFAULT_ROWS)}
    paths = [_absolute(root, name) for name in (DEFAULT_MANIFESTS if manifests is None else manifests)]
    if len(paths) != REQUIRED_MANIFEST_COUNT or len(set(paths)) != len(paths):
        raise ValueError("Exactly three distinct frozen manifest paths are required")
    records, references = [], {}
    for path in paths:
        record, found = _scan_manifest(root, path, known.get(path))
        records.append(record)
        for audio_path, roles in found.items():
            references.setdefault(audio_path, set()).update(roles)
    files = _hash_paths(references, workers)
    _recheck_manifests(records)
    result.update(manifests=records, files=files, counts=_counts(records, files),
                  manifest_set_sha256=_manifest_hash(records), file_set_sha256=_file_hash(files))
    result["passed"] = (bool(files) and all(m["status"] == "ok" for m in records)
                        and all(f["status"] == "ok" for f in files))
    result.update(updated_at=_timestamp(), elapsed_seconds=time.monotonic() - started)
    return result


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("Invalid inventory integer count")


def _sha256(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid inventory SHA-256")


def _validate_inventory(data, root):
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported inventory schema")
    if data.get("mode") != "inventory" or data.get("passed") is not True or data.get("hash_algorithm") != "sha256":
        raise ValueError("Source inventory is not a successful full SHA-256 inventory")
    if data.get("root") != root:
        raise ValueError("Project root differs from inventory; preserve the original absolute project path")
    if not isinstance(data.get("hostname"), str) or not data["hostname"]:
        raise ValueError("Source inventory hostname is missing")
    known = {_absolute(root, name): rows for name, rows in zip(DEFAULT_MANIFESTS, DEFAULT_ROWS)}
    for key in ("manifests", "files"):
        records = data.get(key)
        if not isinstance(records, list) or not records:
            raise ValueError(f"Inventory {key} must be a nonempty list")
        if key == "manifests" and len(records) != REQUIRED_MANIFEST_COUNT:
            raise ValueError("Inventory must contain exactly three frozen manifests")
        seen = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid inventory {key} record")
            path = record.get("path")
            if (not isinstance(path, str) or not os.path.isabs(path) or "\x00" in path
                    or _absolute(root, path) != path or path in seen):
                raise ValueError(f"Invalid or duplicate inventory {key} path")
            seen.add(path)
            if record.get("status") != "ok":
                raise ValueError("Source inventory contains unsuccessful input records")
            _sha256(record.get("sha256"))
            _integer(record.get("size_bytes"))
            if key == "manifests":
                for field in ("rows", "expected_rows", "references", "unique_files"):
                    _integer(record.get(field), 1)
                if record["rows"] != record["expected_rows"] or record["references"] != 2 * record["rows"]:
                    raise ValueError("Inventory manifest row/reference counts disagree")
                if path in known and record["rows"] != known[path]:
                    raise ValueError("Frozen manifest row count is incorrect")
                _sha256(record.get("references_sha256"))
            else:
                roles = record.get("roles")
                if not isinstance(roles, list) or not roles or roles != sorted(set(roles)) or not set(roles) <= set(AUDIO_FIELDS):
                    raise ValueError("Invalid inventory audio roles")
    if [f["path"] for f in data["files"]] != sorted(f["path"] for f in data["files"]):
        raise ValueError("Inventory files are not in canonical order")
    if data.get("counts") != _counts(data["manifests"], data["files"]):
        raise ValueError("Inventory aggregate counts disagree")
    if (data.get("manifest_set_sha256") != _manifest_hash(data["manifests"])
            or data.get("file_set_sha256") != _file_hash(data["files"])):
        raise ValueError("Inventory aggregate hashes disagree")


def verify_inventory(root, inventory_path, *, workers=8):
    """Verify a trusted source inventory on this host; never repair mismatches."""
    started = time.monotonic()
    result = _base(root, "verification")
    result.update(inventory_path=os.path.abspath(inventory_path), inventory_sha256=None,
                  manifests=[], files=[], counts=_counts([], []))
    try:
        raw = Path(inventory_path).read_bytes()
        result["inventory_sha256"] = hashlib.sha256(raw).hexdigest()
        data = _parse_json(raw)
        _validate_inventory(data, result["root"])
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
        result["errors"].append(f"Invalid source inventory: {exc}")
        return result
    result.update(source_hostname=data["hostname"], expected_counts=data["counts"],
                  expected_manifest_set_sha256=data["manifest_set_sha256"],
                  expected_file_set_sha256=data["file_set_sha256"])
    references = {}
    for expected in data["manifests"]:
        record, found = _scan_manifest(result["root"], expected["path"], expected["rows"])
        record.update(expected_sha256=expected["sha256"], expected_size_bytes=expected["size_bytes"])
        record["matches"] = (record["status"] == "ok" and all(record[key] == expected[key] for key in
                              ("sha256", "size_bytes", "rows", "references", "unique_files", "references_sha256")))
        result["manifests"].append(record)
        for path, roles in found.items():
            references.setdefault(path, set()).update(roles)
    expected_files = {record["path"]: record for record in data["files"]}
    result["coverage"] = {
        "missing_from_inventory": sorted(set(references) - set(expected_files)),
        "unreferenced_inventory_files": sorted(set(expected_files) - set(references)),
        "role_mismatches": sorted(path for path in set(references) & set(expected_files)
                                  if sorted(references[path]) != expected_files[path]["roles"])}
    result["files"] = _hash_paths({path: record["roles"] for path, record in expected_files.items()}, workers)
    for record in result["files"]:
        expected = expected_files[record["path"]]
        record.update(expected_sha256=expected["sha256"], expected_size_bytes=expected["size_bytes"])
        record["matches"] = (record["status"] == "ok" and all(record[key] == expected[key]
                              for key in ("sha256", "size_bytes")))
    _recheck_manifests(result["manifests"])
    result.update(counts=_counts(result["manifests"], result["files"]),
                  manifest_set_sha256=_manifest_hash(result["manifests"]),
                  file_set_sha256=_file_hash(result["files"]))
    result["counts"]["files_verified"] = sum(f["matches"] for f in result["files"])
    result["counts"]["files_mismatched"] = sum(f["status"] == "ok" and not f["matches"]
                                               for f in result["files"])
    result["counts"]["manifests_verified"] = sum(m["status"] == "ok" and m["matches"]
                                                 for m in result["manifests"])
    result["passed"] = (not any(result["coverage"].values())
                        and all(m["status"] == "ok" and m["matches"] for m in result["manifests"])
                        and all(f["matches"] for f in result["files"]))
    result.update(updated_at=_timestamp(), elapsed_seconds=time.monotonic() - started)
    return result


def _protect_output(output, inputs):
    destination = Path(output).resolve()
    for name in inputs:
        source = Path(name)
        if destination == source.resolve() or (destination.exists() and source.exists()
                                                and os.path.samefile(destination, source)):
            raise ValueError(f"Output would overwrite an input: {name}")


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", action="append", help="Repeat for custom manifests; relative to --root")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", help="Build source inventory JSON at this path")
    mode.add_argument("--verify", help="Verify against this unchanged source inventory JSON")
    parser.add_argument("--out", help="Destination verification evidence JSON")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    if args.verify and (not args.out or args.manifest):
        parser.error("--verify requires --out and uses the inventory manifest list, not --manifest")
    if args.inventory and args.out:
        parser.error("Use --inventory PATH without --out to build an inventory")
    output = args.out if args.verify else args.inventory
    protected = [_absolute(args.root, name) for name in (args.manifest or DEFAULT_MANIFESTS)]
    try:
        if args.verify:
            protected.append(os.path.abspath(args.verify))
            try:
                preview = _parse_json(Path(args.verify).read_bytes())
                if isinstance(preview, dict):
                    for key in ("manifests", "files"):
                        records = preview.get(key, [])
                        if isinstance(records, list):
                            protected.extend(record["path"] for record in records if isinstance(record, dict)
                                             and isinstance(record.get("path"), str)
                                             and "\x00" not in record["path"])
            except (OSError, ValueError, UnicodeError):
                pass
        _protect_output(output, protected)
        print(f"Reading all referenced inputs with {args.workers} hash workers; no inputs will be modified.",
              file=sys.stderr, flush=True)
        result = (verify_inventory(args.root, args.verify, workers=args.workers) if args.verify else
                  build_inventory(args.root, args.manifest, workers=args.workers))
        for key in ("manifests", "files"):
            protected.extend(record["path"] for record in result[key])
        _protect_output(output, protected)
        _atomic_json(output, result)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"generic_data_verify: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"passed": result["passed"], "hostname": result["hostname"],
                      "counts": result["counts"], "out": os.path.abspath(output),
                      "inventory_sha256": result.get("inventory_sha256") if args.verify else hash_file(output)["sha256"],
                      "manifest_set_sha256": result.get("manifest_set_sha256"),
                      "file_set_sha256": result.get("file_set_sha256"), "errors": result["errors"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
