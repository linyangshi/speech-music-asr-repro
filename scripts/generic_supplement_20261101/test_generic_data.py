"""CPU-only fixtures; no audio decoder, torch, network or remote access needed."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generic_data as data


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        self.rows = (41, 27, 26)
        self.music_counts = (8, 2, 2)
        self.music = []
        for index in range(sum(self.music_counts)):
            path = self.root / "data/raw/musan/music" / ("source_a" if index < 7 else "source_b") / f"m{index}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"fixture music {index}".encode())
            self.music.append(path)
        self.inputs = {}
        for split, count in zip(data.SPLITS, self.rows):
            rows = []
            for index in range(count):
                speech = self.root / f"data/raw/LibriSpeech/{split}/speaker/{index}.flac"
                speech.parent.mkdir(parents=True, exist_ok=True)
                speech.write_bytes(f"fixture speech {split} {index}".encode())
                music = self.music[index % len(self.music)]
                rows.append(dict(id=f"{split}-{index}__oldmusic__snr20",
                                 speech_audio=str(speech.relative_to(self.root)), music_audio=str(music),
                                 snr_db=20., speech_duration=3.25, music_duration=42.,
                                 text=f"WORDS FOR {split} {index}", speaker_id="speaker",
                                 chapter_id=99, extra_speech_metadata={"index": index}))
            self.inputs[split] = rows
        self.inventory_path = self.root / "scripts/generic_supplement_20261031/inventory.json"
        self.make_inventory()

    def make_inventory(self):
        manifests, refs = [], defaultdict(set)
        for split, name in zip(data.SPLITS, data.OLD_MANIFESTS):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = self.inputs[split]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            record, _ = data._read_file(path)
            local = defaultdict(set)
            for row in rows:
                for field in data.AUDIO_FIELDS:
                    audio = data._absolute(str(self.root), row[field])
                    refs[audio].add(field)
                    local[audio].add(field)
            manifests.append({k: record[k] for k in ("path", "sha256", "size_bytes")})
            manifests[-1].update(status="ok", rows=len(rows), expected_rows=len(rows),
                                 references=2 * len(rows), unique_files=len(local),
                                 references_sha256=data._fingerprint([[p, sorted(r)] for p, r in sorted(local.items())]))
        files = []
        for path, roles in sorted(refs.items()):
            record, _ = data._read_file(path)
            files.append({k: record[k] for k in ("path", "sha256", "size_bytes")})
            files[-1].update(status="ok", roles=sorted(roles))
        inventory = dict(schema_version=1, mode="inventory", passed=True, hash_algorithm="sha256",
                         root=str(self.root), hostname="original-host", manifests=manifests, files=files,
                         counts=dict(manifests=3, rows=sum(self.rows), references=2 * sum(self.rows),
                                     unique_files=len(files), files_hashed=len(files), missing_files=0,
                                     failed_files=0, bytes_hashed=sum(f["size_bytes"] for f in files)))
        inventory["manifest_set_sha256"] = data._fingerprint([[m[k] for k in ("path", "sha256", "size_bytes", "rows", "references_sha256")] for m in manifests])
        inventory["file_set_sha256"] = data._fingerprint([[f[k] for k in ("path", "sha256", "size_bytes", "roles")] for f in files])
        self.inventory_path.parent.mkdir(parents=True, exist_ok=True)
        self.inventory_path.write_text(json.dumps(inventory))
        self.audio_count = len(files)

    def run_fixture(self, name="new-data", **kwargs):
        out = self.root / name
        options = dict(workers=2, expected_audio_count=self.audio_count,
                       expected_rows=self.rows, music_counts=self.music_counts)
        options.update(kwargs)
        return data.prepare_data(self.root, self.inventory_path, out, **options)

    def read_rows(self, name="new-data"):
        return {p.stem: [json.loads(line) for line in p.read_text().splitlines()]
                for p in (self.root / name / "manifests").glob("*.jsonl")}

    def assert_failed(self, name="new-data"):
        evidence = json.loads((self.root / name / "verification.json").read_text())
        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["formal_training_allowed"])
        self.assertTrue(evidence["errors"])

    def test_deterministic_disjoint_balanced_metadata_and_clean(self):
        first = self.run_fixture()
        second = self.run_fixture("second-data")
        self.assertTrue(first["passed"])
        self.assertFalse(first["formal_training_allowed"])
        self.assertEqual(first["hostname"], data.socket.gethostname())
        self.assertEqual(first["counts"]["files_verified"], self.audio_count)
        for name in ("train", "dev", "test", "clean_dev", "clean_test"):
            left = self.root / "new-data/manifests" / (name + ".jsonl")
            right = self.root / "second-data/manifests" / (name + ".jsonl")
            self.assertEqual(left.read_bytes(), right.read_bytes())
            self.assertEqual(first["manifests"][name]["sha256"], second["manifests"][name]["sha256"])
        self.assertEqual((self.root / "new-data/split.json").read_bytes(),
                         (self.root / "second-data/split.json").read_bytes())
        rows = self.read_rows()
        report = json.loads((self.root / "new-data/split.json").read_text())
        for split, count in zip(data.SPLITS, self.rows):
            self.assertEqual(len(rows[split]), count)
            snrs = Counter(r["snr_db"] for r in rows[split])
            self.assertEqual(set(snrs), set(data.SNRS))
            self.assertLessEqual(max(snrs.values()) - min(snrs.values()), 1)
            original = self.inputs[split]
            for old, new in zip(original, rows[split]):
                for field in ("text", "speech_duration", "speaker_id", "chapter_id", "extra_speech_metadata"):
                    self.assertEqual(new[field], old[field])
                self.assertEqual(new["source_pair_id"], old["id"])
                self.assertFalse(new["clean"])
                self.assertTrue(Path(new["speech_audio"]).is_absolute())
            self.assertEqual(report["music"][split]["count"], self.music_counts[data.SPLITS.index(split)])
        for left in data.SPLITS:
            for right in data.SPLITS:
                if left >= right:
                    continue
                left_files = report["music"][left]["files"]
                right_files = report["music"][right]["files"]
                for key in ("normalized_path", "sha256"):
                    self.assertFalse({f[key] for f in left_files} & {f[key] for f in right_files})
        for split in ("dev", "test"):
            self.assertEqual(len(rows["clean_" + split]), len(rows[split]))
            for clean, mixed in zip(rows["clean_" + split], rows[split]):
                self.assertTrue(clean["clean"])
                self.assertEqual(clean["paired_mixture_id"], mixed["id"])
                for field in ("speech_audio", "music_audio", "snr_db", "text"):
                    self.assertEqual(clean[field], mixed[field])

    def test_snr_rng_is_independent_of_music_pool_and_not_bound(self):
        self.run_fixture()
        rows = self.read_rows()["train"]
        by_music = defaultdict(set)
        for row in rows:
            by_music[row["music_audio"]].add(row["snr_db"])
        self.assertTrue(all(len(snrs) > 1 for snrs in by_music.values()))
        fake_catalog = {str(p): dict(music_audio=str(p), music_duration=42.) for p in self.music}
        a = data.assign_pairs(self.inputs["train"], "train", list(fake_catalog)[:8], fake_catalog)
        b = data.assign_pairs(self.inputs["train"], "train", list(fake_catalog)[8:], fake_catalog)
        self.assertEqual([r["snr_db"] for r in a], [r["snr_db"] for r in b])
        self.assertNotEqual([r["music_audio"] for r in a], [r["music_audio"] for r in b])

    def test_production_music_quotas_are_exact_and_source_stratified(self):
        music, verified = {}, {}
        source_counts = {"fma-western-art": 93, "fma": 128, "hd-classical": 75,
                         "jamendo": 217, "rfm": 147}
        for source, count in source_counts.items():
            for index in range(count):
                path = f"/fixture/music/{source}/{index}.wav"
                music[path] = {}
                verified[path] = dict(normalized_path=path, sha256=data._fingerprint(path))
        pools = data.split_music(music, verified)
        self.assertEqual([len(pools[s]) for s in data.SPLITS], [462, 99, 99])
        self.assertEqual(pools, data.split_music(dict(reversed(list(music.items()))), verified))
        self.assertEqual(set().union(*(set(p) for p in pools.values())), set(music))
        for split, expected in zip(data.SPLITS, data.EXPECTED_MUSIC_COUNTS):
            counts = Counter(data._source(p) for p in pools[split])
            for source, total in source_counts.items():
                self.assertLessEqual(abs(counts[source] - total * expected / 660), 1)

    def test_music_duplicate_sha_is_rejected_not_ignored(self):
        self.music[-1].write_bytes(self.music[0].read_bytes())
        self.make_inventory()
        with self.assertRaisesRegex(ValueError, "Duplicate music.*SHA-256"):
            self.run_fixture()
        self.assert_failed()
        self.assertFalse((self.root / "new-data/manifests").exists())

    def test_cross_split_speech_content_duplicate_rejected(self):
        train = self.root / self.inputs["train"][0]["speech_audio"]
        dev = self.root / self.inputs["dev"][0]["speech_audio"]
        dev.write_bytes(train.read_bytes())
        self.make_inventory()
        with self.assertRaisesRegex(ValueError, "Cross-split.*SHA-256 overlap"):
            self.run_fixture()
        self.assert_failed()

    def test_cross_split_normalized_path_alias_rejected(self):
        train = self.root / self.inputs["train"][0]["speech_audio"]
        dev = self.root / self.inputs["dev"][0]["speech_audio"]
        dev.unlink()
        dev.symlink_to(train)
        self.make_inventory()
        with self.assertRaisesRegex(ValueError, "Cross-split normalized path"):
            self.run_fixture()
        self.assert_failed()

    def test_modified_unselected_music_still_rehashed(self):
        self.music[-1].write_bytes(b"corruption after inventory")
        with self.assertRaisesRegex(ValueError, "Full audio rehash failed"):
            self.run_fixture()
        self.assert_failed()
        evidence = json.loads((self.root / "new-data/verification.json").read_text())
        self.assertEqual(evidence["counts"]["unique_files"], self.audio_count)
        self.assertEqual(evidence["counts"]["files_verified"], self.audio_count - 1)

    def test_mutated_original_manifest_is_rejected(self):
        with (self.root / data.OLD_MANIFESTS[0]).open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "manifest differs from inventory"):
            self.run_fixture()
        self.assert_failed()

    def test_inventory_aggregate_tampering_is_rejected(self):
        value = json.loads(self.inventory_path.read_text())
        value["files"][0]["sha256"] = "a" * 64
        self.inventory_path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "aggregate SHA-256"):
            self.run_fixture()
        self.assert_failed()

    def test_existing_empty_output_directory_is_not_touched(self):
        out = self.root / "new-data"
        out.mkdir()
        with self.assertRaisesRegex(FileExistsError, "Refusing existing output"):
            self.run_fixture()
        self.assertEqual(list(out.iterdir()), [])

    def test_completed_output_cannot_be_overwritten(self):
        self.run_fixture()
        out = self.root / "new-data"
        before = {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            self.run_fixture()
        self.assertEqual(before, {str(p): p.read_bytes() for p in out.rglob("*") if p.is_file()})

    def test_cli_cannot_accept_small_inventory_as_formal_data(self):
        result = data.main(["--root", str(self.root), "--reference-inventory", str(self.inventory_path),
                            "--out-dir", str(self.root / "new-data")])
        self.assertEqual(result, 1)
        self.assert_failed()

    def test_missing_audio_rejected(self):
        self.music[0].unlink()
        with self.assertRaisesRegex(ValueError, "Full audio rehash failed"):
            self.run_fixture()
        self.assert_failed()

    def test_input_change_after_hashing_invalidates_gate(self):
        original = data._check_still_current
        calls = []

        def change_on_final_check(records):
            calls.append(True)
            if len(calls) == 2:
                self.music[0].write_bytes(b"changed during publication")
            original(records)

        with patch.object(data, "_check_still_current", side_effect=change_on_final_check):
            with self.assertRaisesRegex(ValueError, "Input changed since verification"):
                self.run_fixture()
        self.assert_failed()


if __name__ == "__main__":
    unittest.main()
