"""Read-only, complete-coverage content-identity gate fixtures."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import generic_data_verify as verify


class DataVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        self.audio = self.root / "audio"
        self.audio.mkdir()
        for name, content in (("speech1.flac", b"speech-one"), ("speech2.flac", b"speech-two"),
                              ("music.wav", b"music-content")):
            (self.audio / name).write_bytes(content)
        self.manifests = []
        for index in range(3):
            path = self.root / f"frozen-{index}.jsonl"
            rows = [{"id": f"{index}-a", "speech_audio": "audio/speech1.flac",
                     "music_audio": str(self.audio / "music.wav"), "snr_db": -5},
                    {"id": f"{index}-b", "speech_audio": str(self.audio / "speech2.flac"),
                     "music_audio": "audio/music.wav", "snr_db": 20}]
            path.write_bytes(b"\r\n" + b"\r\n".join(json.dumps(row).encode() for row in rows) + b"\r\n")
            self.manifests.append(path)
        self.inventory_path = self.root.parent / "source_inventory.json"

    def inventory(self):
        result = verify.build_inventory(self.root, self.manifests, workers=2)
        self.inventory_path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def verify(self):
        return verify.verify_inventory(self.root, self.inventory_path, workers=2)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(Path(verify.__file__)),
                               "--root", str(self.root), *map(str, args)],
                              capture_output=True, text=True, check=False, timeout=20)

    def test_complete_inventory_hashes_all_unique_paths_once_and_preserves_inputs(self):
        before = {path: path.read_bytes() for path in [*self.manifests, *self.audio.iterdir()]}
        original = verify.hash_file
        with mock.patch.object(verify, "hash_file", wraps=original) as hashed:
            source = self.inventory()
        self.assertTrue(source["passed"])
        self.assertEqual(source["counts"]["rows"], 6)
        self.assertEqual(source["counts"]["references"], 12)
        self.assertEqual(source["counts"]["unique_files"], 3)
        paths = [call.args[0] for call in hashed.call_args_list]
        for path in self.audio.iterdir():
            self.assertEqual(paths.count(str(path)), 1)
        for manifest in source["manifests"]:
            self.assertEqual(manifest["rows"], 2)
            self.assertEqual(manifest["sha256"], hashlib.sha256(before[Path(manifest["path"])]).hexdigest())
        destination = self.verify()
        self.assertTrue(destination["passed"])
        self.assertEqual(destination["counts"]["files_verified"], 3)
        self.assertEqual(destination["counts"]["bytes_hashed"], sum(len(x) for p, x in before.items()
                                                                   if p.parent == self.audio))
        self.assertEqual(destination["file_set_sha256"], source["file_set_sha256"])
        self.assertEqual(destination["manifest_set_sha256"], source["manifest_set_sha256"])
        self.assertEqual(destination["inventory_sha256"], hashlib.sha256(self.inventory_path.read_bytes()).hexdigest())
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_missing_source_audio_produces_failed_inventory(self):
        (self.audio / "music.wav").unlink()
        source = self.inventory()
        self.assertFalse(source["passed"])
        self.assertEqual(source["counts"]["missing_files"], 1)
        self.assertFalse(self.verify()["passed"])

    def test_missing_destination_audio_cannot_pass(self):
        self.inventory()
        (self.audio / "speech2.flac").unlink()
        result = self.verify()
        self.assertFalse(result["passed"])
        self.assertEqual(result["counts"]["missing_files"], 1)
        self.assertEqual(result["counts"]["files_verified"], 2)

    def test_corrupted_same_size_and_truncated_audio_cannot_pass(self):
        self.inventory()
        path = self.audio / "speech1.flac"
        original = path.read_bytes()
        for content in (b"X" * len(original), original[:-1]):
            path.write_bytes(content)
            result = self.verify()
            self.assertFalse(result["passed"])
            record = next(f for f in result["files"] if f["path"] == str(path))
            self.assertFalse(record["matches"])
            self.assertEqual(result["counts"]["files_mismatched"], 1)
            self.assertEqual(record["size_bytes"], len(content))
            self.assertEqual(record["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(path.read_bytes(), content)

    def test_row_order_and_whitespace_changes_fail_even_when_rows_and_paths_match(self):
        self.inventory()
        path = self.manifests[0]
        original = path.read_bytes()
        rows = [line for line in original.splitlines() if line.strip()]
        for content in (b"\n".join(reversed(rows)) + b"\n", original + b"\n"):
            path.write_bytes(content)
            result = self.verify()
            self.assertFalse(result["passed"])
            self.assertEqual(result["manifests"][0]["rows"], 2)
            self.assertFalse(result["manifests"][0]["matches"])
            self.assertFalse(any(result["coverage"].values()))
            self.assertEqual(path.read_bytes(), content)

    def test_missing_or_malformed_manifest_and_wrong_rows_fail(self):
        self.inventory()
        path = self.manifests[0]
        original = path.read_bytes()
        for content in (b"not-json\n", b"[]\n", b"{}\n", b"", original * 2,
                        b'{"speech_audio":"a","speech_audio":"b","music_audio":"c"}\n'):
            path.write_bytes(content)
            self.assertFalse(self.verify()["passed"])
            if content != original * 2:
                self.assertFalse(verify.build_inventory(self.root, self.manifests, workers=1)["passed"])
        path.unlink()
        result = self.verify()
        self.assertFalse(result["passed"])
        self.assertEqual(result["manifests"][0]["status"], "missing")

    def test_incomplete_inventory_cannot_skip_a_referenced_file(self):
        source = self.inventory()
        source["files"].pop()
        source["counts"] = verify._counts(source["manifests"], source["files"])
        source["file_set_sha256"] = verify._file_hash(source["files"])
        self.inventory_path.write_text(json.dumps(source), encoding="utf-8")
        result = self.verify()
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["coverage"]["missing_from_inventory"]), 1)

    def test_partial_manifest_inventory_cannot_pass_as_complete_dataset(self):
        source = self.inventory()
        source["manifests"].pop()
        source["counts"] = verify._counts(source["manifests"], source["files"])
        source["manifest_set_sha256"] = verify._manifest_hash(source["manifests"])
        self.inventory_path.write_text(json.dumps(source), encoding="utf-8")
        result = self.verify()
        self.assertFalse(result["passed"])
        self.assertIn("exactly three", result["errors"][0])
        for paths in (self.manifests[:2], [self.manifests[0]] * 3):
            with self.assertRaises(ValueError):
                verify.build_inventory(self.root, paths)

    def test_modified_inventory_counts_hashes_duplicate_paths_and_fake_pass_fail(self):
        source = self.inventory()
        mutations = [lambda d: d.update(passed=False), lambda d: d.update(passed=1),
                     lambda d: d["counts"].update(rows=1),
                     lambda d: d["files"][0].update(sha256="not-a-hash"),
                     lambda d: d["files"][0].update(size_bytes=True),
                     lambda d: d["files"].append(copy.deepcopy(d["files"][0])),
                     lambda d: d["manifests"][0].update(rows=99),
                     lambda d: d.update(file_set_sha256="0" * 64),
                     lambda d: d.update(files=[]), lambda d: d.update(manifests=[])]
        for mutate in mutations:
            value = copy.deepcopy(source)
            mutate(value)
            self.inventory_path.write_text(json.dumps(value), encoding="utf-8")
            with self.subTest(mutate=mutate):
                result = self.verify()
                self.assertFalse(result["passed"])
                self.assertTrue(result["errors"])

    def test_corrupt_missing_or_non_object_inventory_returns_failed_evidence(self):
        for content in (b"not json", b"{}", b"[]", b'{"a":NaN}', b"\xff"):
            self.inventory_path.write_bytes(content)
            self.assertFalse(self.verify()["passed"])
        self.inventory_path.unlink()
        self.assertFalse(self.verify()["passed"])

    def test_root_mismatch_is_not_silently_remapped(self):
        self.inventory()
        result = verify.verify_inventory(self.root.parent, self.inventory_path)
        self.assertFalse(result["passed"])
        self.assertIn("preserve the original absolute project path", result["errors"][0])

    def test_hostnames_are_measured_independently_on_each_host(self):
        with mock.patch.object(verify.socket, "gethostname", return_value="gn1-source"):
            self.inventory()
        with mock.patch.object(verify.socket, "gethostname", return_value="rental-destination"):
            result = self.verify()
        self.assertTrue(result["passed"])
        self.assertEqual(result["hostname"], "rental-destination")
        self.assertEqual(result["source_hostname"], "gn1-source")

    def test_stream_hash_multiple_chunks_and_read_mutation_detection(self):
        path = self.audio / "large.wav"
        content = b"abcdef" * 123
        path.write_bytes(content)
        with mock.patch.object(verify, "CHUNK_SIZE", 11):
            result = verify.hash_file(path)
        self.assertEqual(result["sha256"], hashlib.sha256(content).hexdigest())
        original = verify._check_stable

        def mutate(path, stream, before, size):
            Path(path).write_bytes(b"changed!")
            original(path, stream, before, size)

        with mock.patch.object(verify, "_check_stable", side_effect=mutate):
            result = verify.hash_file(path)
        self.assertEqual(result["status"], "error")
        self.assertIn("changed", result["error"])

    def test_directories_and_fifos_are_rejected_without_blocking(self):
        self.assertEqual(verify.hash_file(self.audio)["status"], "error")
        if hasattr(os, "mkfifo"):
            path = self.audio / "fifo"
            os.mkfifo(path)
            self.assertEqual(verify.hash_file(path)["status"], "error")

    def test_default_manifests_enforce_full_frozen_counts(self):
        for name in verify.DEFAULT_MANIFESTS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.manifests[0].read_bytes())
        result = verify.build_inventory(self.root, workers=1)
        self.assertFalse(result["passed"])
        self.assertEqual([m["expected_rows"] for m in result["manifests"]], [28539, 2703, 2620])
        self.assertTrue(all("Expected" in m["errors"][0] for m in result["manifests"]))

    def test_manifest_changes_during_audio_hashing_are_detected(self):
        original = verify._hash_paths

        def changing_hash(*args):
            files = original(*args)
            with self.manifests[0].open("ab") as stream:
                stream.write(b"\n")
            return files

        with mock.patch.object(verify, "_hash_paths", side_effect=changing_hash):
            result = verify.build_inventory(self.root, self.manifests, workers=1)
        self.assertFalse(result["passed"])
        self.assertIn("during audio hashing", result["manifests"][0]["errors"][-1])

    def test_verification_detects_manifest_changes_during_audio_hashing(self):
        self.inventory()
        original = verify._hash_paths

        def changing_hash(*args):
            files = original(*args)
            with self.manifests[0].open("ab") as stream:
                stream.write(b"\n")
            return files

        with mock.patch.object(verify, "_hash_paths", side_effect=changing_hash):
            result = self.verify()
        self.assertFalse(result["passed"])
        self.assertEqual(result["counts"]["manifests_verified"], 2)

    def test_absolute_external_audio_paths_are_not_remapped_under_root(self):
        outside = self.root.parent / "outside.wav"
        outside.write_bytes(b"external music bytes")
        row = {"speech_audio": "audio/speech1.flac", "music_audio": str(outside)}
        self.manifests[0].write_text(json.dumps(row) + "\n", encoding="utf-8")
        source = self.inventory()
        self.assertTrue(source["passed"])
        self.assertIn(str(outside), [f["path"] for f in source["files"]])
        self.assertTrue(self.verify()["passed"])
        outside.unlink()
        self.assertFalse(self.verify()["passed"])

    def test_both_audio_roles_and_absolute_relative_aliases_hash_one_path(self):
        row = {"speech_audio": "audio/../audio/music.wav", "music_audio": str(self.audio / "music.wav")}
        for path in self.manifests:
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        source = self.inventory()
        self.assertTrue(source["passed"])
        self.assertEqual(source["counts"]["unique_files"], 1)
        self.assertEqual(source["files"][0]["roles"], ["music_audio", "speech_audio"])
        self.assertTrue(self.verify()["passed"])

    def test_cli_build_verify_and_failure_exit_codes(self):
        args = [item for path in self.manifests for item in ("--manifest", path)]
        built = self.cli(*args, "--inventory", self.inventory_path, "--workers", 2)
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertTrue(json.loads(built.stdout)["passed"])
        self.assertEqual(json.loads(built.stdout)["inventory_sha256"],
                         hashlib.sha256(self.inventory_path.read_bytes()).hexdigest())
        output = self.root.parent / "evidence/data_verification.json"
        checked = self.cli("--verify", self.inventory_path, "--out", output)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertTrue(json.loads(output.read_text())["passed"])
        (self.audio / "music.wav").unlink()
        failed = self.cli("--verify", self.inventory_path, "--out", output)
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertFalse(json.loads(output.read_text())["passed"])
        self.assertTrue(json.loads(output.read_text())["hostname"])

    def test_cli_writes_failed_evidence_for_broken_inventory(self):
        self.inventory_path.write_bytes(b"{broken")
        output = self.root.parent / "failed.json"
        process = self.cli("--verify", self.inventory_path, "--out", output)
        self.assertEqual(process.returncode, 1, process.stderr)
        self.assertFalse(json.loads(output.read_text())["passed"])

    def test_cli_refuses_input_overwrites_including_symlink_and_hardlink(self):
        self.inventory()
        targets = [self.manifests[0], self.audio / "music.wav", self.inventory_path]
        for link, make in ((self.root.parent / "alias.json", os.symlink),
                           (self.root.parent / "hard.json", os.link)):
            make(self.audio / "music.wav", link)
            targets.append(link)
        before = {p: p.read_bytes() for p in targets}
        for output in targets:
            process = self.cli("--verify", self.inventory_path, "--out", output)
            self.assertEqual(process.returncode, 2, process.stderr)
            self.assertIn("overwrite an input", process.stderr)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        args = [item for path in self.manifests for item in ("--manifest", path)]
        process = self.cli(*args, "--inventory", self.audio / "music.wav")
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertEqual((self.audio / "music.wav").read_bytes(), before[self.audio / "music.wav"])

    def test_custom_relative_manifests_and_invalid_cli_combinations(self):
        relative = [p.relative_to(self.root) for p in self.manifests]
        result = verify.build_inventory(self.root, relative, workers=1)
        self.assertTrue(result["passed"])
        for args in (("--verify", "x"), ("--inventory", "x", "--out", "y"),
                     ("--inventory", "x", "--workers", "0")):
            self.assertEqual(self.cli(*args).returncode, 2)


if __name__ == "__main__":
    unittest.main()
