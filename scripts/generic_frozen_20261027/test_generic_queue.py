from contextlib import ExitStack
import json
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import generic_queue as queue


class QueueTests(unittest.TestCase):
    def test_no_free_on_low_util_with_pid(self):
        self.assertFalse(queue.free_gpu({"pids": [123], "memory_used": 100, "utilization": 0}))
        self.assertFalse(queue.free_gpu({"pids": [], "memory_used": 4871, "utilization": 0}))
        self.assertTrue(queue.free_gpu({"pids": [], "memory_used": 10, "utilization": 0}))

    def test_paired_graph_and_budgets(self):
        jobs = queue.build_jobs()
        self.assertEqual(len(jobs), 22)
        stage1 = [j for j in jobs if j["kind"] == "stage1"]
        stage2 = [j for j in jobs if j["kind"] == "stage2"]
        self.assertEqual(len(stage1), 3)
        self.assertEqual(len(stage2), 18)
        for seed in (3407, 2026, 42):
            children = [j for j in stage2 if j["seed"] == seed]
            self.assertEqual(len(children), 6)
            self.assertEqual(len({j["init_checkpoint"] for j in children}), 1)
            self.assertEqual(children[0]["depends"], [f"generic_stage1_s{seed}"])
        for job in stage1 + stage2:
            commands = queue.commands(job)
            command = commands[0][1]
            self.assertEqual(command[command.index("--steps") + 1], "6000" if job["kind"] == "stage1" else "3000")
            self.assertNotIn("--allow-nondeterministic", command)
            self.assertEqual(command[command.index("--batch-size") + 1], "12")
            self.assertEqual(command[command.index("--manifest") + 1], queue.MANIFESTS["train"])
            if job["kind"] == "stage2":
                self.assertEqual(command[command.index("--init-checkpoint") + 1], job["init_checkpoint"])
            for phase, command in commands[1:]:
                self.assertEqual(command[command.index("--manifest") + 1], queue.MANIFESTS[phase.split("_")[0]])
                self.assertIn("--keep-snrs=-5,0,5,10", command)
                self.assertNotIn("--limit", command)

    def test_all_architectures_have_repeat_gate(self):
        commands = queue.commands(queue.build_jobs()[0])
        self.assertEqual(len(commands), 14)
        self.assertEqual(len({name for name, _ in commands}), 14)
        arches = [cmd[cmd.index("--arch") + 1] for _, cmd in commands]
        for arch in ("mp_full", *queue.VARIANTS.values()):
            self.assertEqual(arches.count(arch), 2)
        for _, command in commands:
            arch = command[command.index("--arch") + 1]
            self.assertEqual(command[command.index("--manifest") + 1], "data/generic_gate_pairs.jsonl")
            self.assertEqual(command[command.index("--steps") + 1], "10")
            self.assertEqual(command[command.index("--batch-size") + 1], "2" if arch == "mp_full" else "12")

    def test_gpu_query_failure_is_not_free(self):
        with patch.object(queue.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.assertRaises(subprocess.CalledProcessError):
                queue.gpu_snapshot()

    def test_snapshot_uuid_and_index_are_both_retained(self):
        with patch.object(queue.subprocess, "run", side_effect=[
            SimpleNamespace(stdout="7, GPU-abc, 10, 0, Test GPU\n"),
            SimpleNamespace(stdout="GPU-abc, 123\nGPU-other, 456\n"),
        ]):
            card, = queue.gpu_snapshot()
        self.assertEqual(card["uuid"], "GPU-abc")
        self.assertEqual(card["index"], 7)
        self.assertEqual(card["pids"], [123])
        self.assertEqual(card["name"], "Test GPU")
        self.assertIn("GPU-abc", str(queue.gpu_lock_path(card["uuid"])))
        with self.assertRaises(ValueError):
            queue.gpu_lock_path("7")

    def test_signal_handlers_restore_and_raise_once(self):
        originals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        for sig in originals:
            with queue.termination_signals():
                handler = signal.getsignal(sig)
                with self.assertRaises(queue.QueueTerminated):
                    handler(sig, None)
                handler(sig, None)
            self.assertEqual(signal.getsignal(sig), originals[sig])

    def test_owned_group_timeout_and_already_exited_leader(self):
        child = Mock(pid=123)
        child.wait.side_effect = [subprocess.TimeoutExpired("child", 30), 0]
        with patch.object(queue.os, "killpg") as kill:
            queue.stop_owned_process(child)
        self.assertEqual(kill.call_args_list, [unittest.mock.call(123, signal.SIGTERM), unittest.mock.call(123, signal.SIGKILL)])
        child.wait.side_effect = None
        with patch.object(queue.os, "killpg", side_effect=ProcessLookupError):
            queue.stop_owned_process(child)

    def test_rng_loader_checks_complete_cpu_cuda_state_and_checkpoint_provenance(self):
        class Tensor:
            dtype = "uint8"
            ndim = 1

            def __init__(self, value):
                self.value = value

            def numel(self):
                return 1

            def __repr__(self):
                return self.value

        provenance = {"hostname": "rental-host"}
        rng = {"cpu": Tensor("cpu"), "cuda": [Tensor("cuda-a")]}
        checkpoint = {"rng": rng, "provenance": provenance}
        fake_torch = SimpleNamespace(Tensor=Tensor, uint8="uint8", load=Mock(return_value=checkpoint))
        with patch.dict(sys.modules, {"torch": fake_torch, "generic_train": SimpleNamespace(object_hash=repr)}):
            a = queue.rng_evidence("model.pt", provenance)
            rng["cuda"] = [Tensor("cuda-b")]
            b = queue.rng_evidence("model.pt", provenance)
            self.assertEqual(a["cpu_sha256"], b["cpu_sha256"])
            self.assertNotEqual(a["sha256"], b["sha256"])
            fake_torch.load.assert_called_with("model.pt", map_location="cpu", weights_only=True)
            rng["cuda"] = []
            with self.assertRaises(ValueError):
                queue.rng_evidence("model.pt", provenance)
            rng["cuda"] = [Tensor("cuda")]
            with self.assertRaises(ValueError):
                queue.rng_evidence("model.pt", {"hostname": "gn1"})


class QueueFixture(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.directory = self.root / "queue"
        (self.directory / "evidence").mkdir(parents=True)
        self.stack.enter_context(patch.object(queue, "ROOT", self.root))
        self.stack.enter_context(patch.object(queue, "QUEUE", self.directory))
        self.stack.enter_context(patch.object(queue.socket, "gethostname", return_value="rental-host"))
        self.identity = {"sources": {"generic_train.py": "train-source"}, "source_bundle_sha256": "frozen-source"}
        self.stack.enter_context(patch.object(queue, "source_identity", return_value=self.identity))
        self.stack.enter_context(patch.object(queue, "gpu_lock_path", side_effect=lambda uuid: self.root / (uuid + ".lock")))
        self.cpu = {"passed": True, "hostname": "rental-host", "provenance_equal": True,
                    "source_bundle_sha256": "frozen-source"}
        self.marker("cpu_repeat_result.json", self.cpu)
        self.gate = self.root / queue.GATE_MANIFEST
        self.gate.parent.mkdir(parents=True)
        self.prefix = b"".join((json.dumps({"row": index}) + "\n").encode() for index in range(12))
        self.gate.write_bytes(self.prefix)
        self.formal_manifest = self.root / queue.MANIFESTS["train"]
        self.formal_manifest.parent.mkdir(parents=True)
        self.formal_manifest.write_bytes(self.prefix + b'{"row": 12}\n')
        self.card = {"index": 2, "uuid": "GPU-abc", "name": "Test GPU", "pids": [], "memory_used": 10, "utilization": 0}
        self.job = queue.build_jobs()[0]
        self.path = self.directory / "job.json"
        queue.write_json(self.path, self.job)

    def marker(self, name, value):
        queue.write_json(self.directory / "evidence" / name, value)

    def status(self):
        return json.loads((self.directory / (self.job["tag"] + "_worker.json")).read_text())

    def child(self, polls=(None, 0)):
        return Mock(pid=333, returncode=0, poll=Mock(side_effect=polls))


class QueueRuntimeTests(QueueFixture):
    def test_gate_manifest_requires_exact_verbatim_twelve_row_prefix(self):
        evidence = queue.gate_manifest_evidence()
        self.assertEqual(evidence["rows"], 12)
        self.assertEqual(evidence["sha256"], queue.file_hash(self.gate))
        self.assertEqual(evidence["verbatim_prefix_of"], queue.MANIFESTS["train"])
        for invalid in (self.prefix + b'{"row": 12}\n', self.prefix.split(b"\n", 1)[1],
                        self.prefix.replace(b'"row": 0', b'"row": 99'),
                        self.prefix.replace(b"\n", b"\r\n"), b"[]\n" * 12):
            with self.subTest(invalid=invalid):
                self.gate.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    queue.gate_manifest_evidence()

    def test_bad_gate_prefix_is_rejected_before_audit_launch(self):
        self.gate.write_bytes(self.prefix + b'{"row": 12}\n')
        with patch.object(queue.subprocess, "Popen") as launch:
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
        launch.assert_not_called()
        self.assertIn("12", self.status()["error"])

    def test_cpu_requires_rental_host_frozen_source_and_strict_provenance(self):
        for change in ({"hostname": "gn1"}, {"passed": False},
                       {"provenance_equal": False}, {"source_bundle_sha256": "old"}):
            with self.subTest(change=change):
                self.marker("cpu_repeat_result.json", {**self.cpu, **change})
                with self.assertRaises(RuntimeError):
                    queue.require_cpu_prerequisite()

    def test_formal_worker_requires_full_data_marker_on_same_host(self):
        self.job = queue.build_jobs()[1]
        queue.write_json(self.path, self.job)
        for value in (None, {"passed": False, "hostname": "rental-host"}, {"passed": True, "hostname": "gn1"}):
            if value is not None:
                self.marker("data_verification.json", value)
            with patch.object(queue.subprocess, "Popen") as launch:
                self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
                launch.assert_not_called()
        self.marker("data_verification.json", {"passed": True, "hostname": "rental-host"})
        child = self.child((0,))
        with patch.object(queue, "gpu_snapshot", return_value=[self.card]), \
             patch.object(queue.subprocess, "Popen", return_value=child), \
             patch.object(queue, "stop_owned_process"):
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 0)

    def test_uuid_binding_monitoring_reordering_and_audit_before_full_data(self):
        child = self.child()
        reordered = {**self.card, "index": 7, "pids": [child.pid, 334]}
        other = {**self.card, "index": 2, "uuid": "GPU-other", "pids": [999]}
        with patch.object(queue, "commands", return_value=[("audit", ["train"])]), \
             patch.object(queue, "gpu_snapshot", side_effect=[[self.card], [other, reordered]]), \
             patch.object(queue.subprocess, "Popen", return_value=child) as launch, \
             patch.object(queue.os, "getpgid", return_value=child.pid), \
             patch.object(queue.time, "sleep"), patch.object(queue, "compare_repeats") as compare, \
             patch.object(queue, "stop_owned_process") as stop:
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 0)
        self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-abc")
        self.assertTrue(launch.call_args.kwargs["start_new_session"])
        compare.assert_called_once_with(self.job, reordered)
        stop.assert_called_once_with(child)

    def test_busy_recheck_before_second_child_phase(self):
        child = self.child((0,))
        with patch.object(queue, "commands", return_value=[("first", ["train"]), ("second", ["eval"])]), \
             patch.object(queue, "gpu_snapshot", side_effect=[[self.card], [{**self.card, "pids": [999]}]]), \
             patch.object(queue.subprocess, "Popen", return_value=child) as launch, \
             patch.object(queue, "stop_owned_process") as stop:
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
        self.assertEqual(launch.call_count, 1)
        stop.assert_called_once_with(child)
        self.assertIn("before second", self.status()["error"])

    def test_full_data_is_rechecked_before_each_formal_phase(self):
        self.job = queue.build_jobs()[1]
        queue.write_json(self.path, self.job)
        self.marker("data_verification.json", {"passed": True, "hostname": "rental-host"})
        child = self.child((0,))

        def finish_phase(process):
            self.marker("data_verification.json", {"passed": False, "hostname": "rental-host"})

        with patch.object(queue, "commands", return_value=[("first", ["train"]), ("second", ["eval"])]), \
             patch.object(queue, "gpu_snapshot", return_value=[self.card]), \
             patch.object(queue.subprocess, "Popen", return_value=child) as launch, \
             patch.object(queue, "stop_owned_process", side_effect=finish_phase):
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
        self.assertEqual(launch.call_count, 1)
        self.assertIn("full-data", self.status()["error"])

    def test_foreign_conflict_stops_only_own_child(self):
        child = self.child((None,))
        with patch.object(queue, "commands", return_value=[("audit", ["train"])]), \
             patch.object(queue, "gpu_snapshot", side_effect=[[self.card], [{**self.card, "pids": [333, 999]}]]), \
             patch.object(queue.subprocess, "Popen", return_value=child), \
             patch.object(queue.os, "getpgid", return_value=999), \
             patch.object(queue, "stop_owned_process") as stop:
            self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
        stop.assert_called_once_with(child)
        self.assertIn("999", self.status()["error"])

    def test_worker_cleanup_on_interrupt_signal_and_monitor_failure(self):
        for error in (KeyboardInterrupt(), queue.QueueTerminated("SIGTERM"), queue.QueueTerminated("SIGINT"), RuntimeError("query failed")):
            with self.subTest(error=type(error).__name__):
                child = self.child((None,))
                with patch.object(queue, "commands", return_value=[("audit", ["train"])]), \
                     patch.object(queue, "gpu_snapshot", return_value=[self.card]), \
                     patch.object(queue.subprocess, "Popen", return_value=child), \
                     patch.object(queue.time, "sleep", side_effect=error), \
                     patch.object(queue, "stop_owned_process") as stop:
                    self.assertEqual(queue.worker(self.path, "GPU-abc"), 1)
                stop.assert_called_once_with(child)
                self.assertEqual(self.status()["status"], "failed")

    def test_controller_death_is_detected_while_child_runs(self):
        child = self.child((None,))
        with patch.object(queue, "commands", return_value=[("audit", ["train"])]), \
             patch.object(queue.os, "getppid", side_effect=[123, 456]), \
             patch.object(queue, "gpu_snapshot", return_value=[self.card]), \
             patch.object(queue.subprocess, "Popen", return_value=child), \
             patch.object(queue, "stop_owned_process") as stop:
            self.assertEqual(queue.worker(self.path, "GPU-abc", controller_pid=123), 1)
        stop.assert_called_once_with(child)
        self.assertIn("controller exited", self.status()["error"])

    def test_supervisor_busy_recheck_resets_free_since(self):
        clock = Mock(return_value=0)
        sleeps = iter((31, 32))

        def sleep(seconds):
            try:
                clock.return_value = next(sleeps)
            except StopIteration:
                raise KeyboardInterrupt

        with patch.object(queue, "build_jobs", return_value=[self.job]), \
             patch.object(queue, "gpu_snapshot", side_effect=[[self.card], [self.card], [{**self.card, "pids": [999]}], [self.card]]), \
             patch.object(queue.time, "monotonic", clock), patch.object(queue.time, "sleep", side_effect=sleep), \
             patch.object(queue, "publish"), patch.object(queue.subprocess, "Popen") as launch:
            with self.assertRaises(KeyboardInterrupt):
                queue.supervise(1)
        launch.assert_not_called()

    def test_supervisor_termination_cleans_worker_group_and_records_host(self):
        child = self.child((None,))
        clock = Mock(return_value=0)

        def publish(state):
            if child.pid in [j.get("worker_pid") for j in state["jobs"]]:
                raise queue.QueueTerminated("controller SIGTERM")

        with patch.object(queue, "build_jobs", return_value=[self.job]), \
             patch.object(queue, "gpu_snapshot", side_effect=[[self.card], [self.card], [{**self.card, "index": 7}]]), \
             patch.object(queue.time, "monotonic", clock), \
             patch.object(queue.time, "sleep", side_effect=lambda _: setattr(clock, "return_value", 31)), \
             patch.object(queue, "publish", side_effect=publish), \
             patch.object(queue.subprocess, "Popen", return_value=child) as launch, \
             patch.object(queue, "stop_owned_process") as stop:
            with self.assertRaises(queue.QueueTerminated):
                queue.supervise(1)
        stop.assert_called_once_with(child, timeout=45)
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index("--gpu") + 1], "GPU-abc")
        self.assertIn("--controller-pid", command)
        self.assertTrue(launch.call_args.kwargs["start_new_session"])
        state = json.loads((self.directory / "state.json").read_text())
        self.assertEqual(state["hostname"], "rental-host")
        self.assertEqual(state["jobs"][0]["gpu"], 7)
        self.assertEqual(state["jobs"][0]["gpu_uuid"], "GPU-abc")

    def test_supervisor_waits_for_full_data_and_rejects_old_cpu_host(self):
        self.job = queue.build_jobs()[1]
        self.job["depends"] = []
        with patch.object(queue, "build_jobs", return_value=[self.job]), \
             patch.object(queue, "gpu_snapshot", return_value=[self.card]), \
             patch.object(queue.time, "monotonic", side_effect=[0, 31]), \
             patch.object(queue.time, "sleep", side_effect=KeyboardInterrupt), \
             patch.object(queue, "publish"), patch.object(queue.subprocess, "Popen") as launch:
            with self.assertRaises(KeyboardInterrupt):
                queue.supervise(1)
        launch.assert_not_called()
        (self.directory / "state.json").unlink()
        self.marker("cpu_repeat_result.json", {**self.cpu, "hostname": "gn1"})
        with patch.object(queue, "gpu_snapshot") as snapshot:
            with self.assertRaises(RuntimeError):
                queue.supervise(1)
            snapshot.assert_not_called()


class GateTests(QueueFixture):
    def setUp(self):
        super().setUp()
        self.environment = {"python": sys.version, "torch": "test", "cuda": "test", "cudnn": 9,
                            "numpy": "test", "torchaudio": "test"}
        self.stack.enter_context(patch.object(queue, "runtime_environment", return_value=self.environment))
        self.identity_check = Mock(return_value=True)
        self.stack.enter_context(patch.dict(sys.modules, {"generic_verify": SimpleNamespace(provenance_identity=self.identity_check)}))
        self.rng = {"sha256": "full-rng", "cpu_sha256": "cpu-rng", "cuda_sha256": ["cuda-rng"]}
        self.stack.enter_context(patch.object(queue, "rng_evidence", return_value=self.rng))
        manifest = self.gate
        self.folder = self.root / self.job["out_dir"]
        for name, command in queue.commands(self.job):
            folder = self.folder / name
            folder.mkdir(parents=True)
            provenance = {**self.environment, **self.identity, "hostname": "rental-host",
                "gpu": "Test GPU", "cuda_visible_devices": "GPU-abc", "strict_determinism": True,
                "cublas_workspace_config": ":4096:8", "manifest_sha256": queue.file_hash(manifest),
                "init_checkpoint_sha256": None, "args": queue.expected_config(command)}
            queue.write_json(folder / "provenance.json", provenance)
            queue.write_json(folder / "completed.json", {"initial_state_sha256": "initial", "model_sha256": "final",
                "optimizer_sha256": "optimizer", "rng_sha256": "full-rng", "parameters_changed": True, "steps": 10})
            queue.write_json(folder / "loss_history.json", [{"step": step, "loss": 1., "spec_loss": 1.,
                "si_snr_loss": 1., "mrstft_loss": 1., "grad_norm": 1., "update_applied": True,
                "input_sha256": "input" if step in (0, 1, 9) else None} for step in range(10)])

    def mutate(self, filename, change, both=False):
        for repeat in (("a", "b") if both else ("b",)):
            path = self.folder / ("mp_full_" + repeat) / filename
            value = json.loads(path.read_text())
            change(value)
            queue.write_json(path, value)

    def test_gate_records_expected_actual_provenance_and_full_rng(self):
        queue.compare_repeats(self.job, self.card)
        report = json.loads((self.folder / "gate_result.json").read_text())
        self.assertTrue(report["passed"])
        self.assertEqual(report["gpu_uuid"], "GPU-abc")
        self.assertEqual(len(report["architectures"]), 7)
        self.assertEqual(report["architectures"]["mp_full"]["rng"]["mp_full_a"]["cuda_sha256"], ["cuda-rng"])
        self.assertIn("sources", report["provenance"])
        self.assertEqual(report["manifest"]["rows"], 12)
        self.assertEqual(report["manifest"]["path"], queue.GATE_MANIFEST)
        self.assertEqual(report["provenance"]["manifest_sha256"], queue.file_hash(self.gate))
        self.assertNotEqual(report["provenance"]["manifest_sha256"], queue.file_hash(self.formal_manifest))
        for wording in ("determinism/GPU smoke only", "12 rows cycled", "first 10 steps", "not a formal result", "full-run"):
            self.assertIn(wording, report["scope"])
        self.assertEqual(self.identity_check.call_args.kwargs, {"expected_device": "cuda"})

    def test_gate_rejects_identical_but_unexpected_provenance(self):
        for key, value in (("hostname", "gn1"), ("strict_determinism", False),
                           ("source_bundle_sha256", "old"), ("sources", {}),
                           ("cuda_visible_devices", "2"), ("torch", "wrong"), ("manifest_sha256", "old")):
            with self.subTest(key=key):
                originals = [json.loads((self.folder / ("mp_full_" + repeat) / "provenance.json").read_text()) for repeat in ("a", "b")]
                self.mutate("provenance.json", lambda prov: prov.update({key: value}), both=True)
                with self.assertRaises(RuntimeError):
                    queue.compare_repeats(self.job, self.card)
                for repeat, original in zip(("a", "b"), originals):
                    queue.write_json(self.folder / ("mp_full_" + repeat) / "provenance.json", original)

    def test_gate_rejects_unexpected_config_and_identity_failure(self):
        self.mutate("provenance.json", lambda prov: prov["args"].update({"device": "cpu"}), both=True)
        with self.assertRaises(RuntimeError):
            queue.compare_repeats(self.job, self.card)
        self.identity_check.return_value = False
        with self.assertRaises(RuntimeError):
            queue.compare_repeats(self.job, self.card)

    def test_gate_rejects_cpu_only_summary_or_changed_cuda_rng(self):
        self.mutate("completed.json", lambda value: value.update({"rng_sha256": "old-cpu-only"}), both=True)
        with self.assertRaises(RuntimeError):
            queue.compare_repeats(self.job, self.card)
        self.mutate("completed.json", lambda value: value.update({"rng_sha256": "full-rng"}), both=True)
        with patch.object(queue, "rng_evidence", side_effect=[self.rng, {**self.rng, "sha256": "changed-cuda"}] + [self.rng] * 12):
            with self.assertRaises(RuntimeError):
                queue.compare_repeats(self.job, self.card)

    def test_gate_rejects_incomplete_history_and_records_failure(self):
        self.mutate("loss_history.json", lambda rows: rows.pop(), both=True)
        with self.assertRaises(RuntimeError):
            queue.compare_repeats(self.job, self.card)
        report = json.loads((self.folder / "gate_result.json").read_text())
        self.assertFalse(report["architectures"]["mp_full"]["history_equal"])
        self.assertIn("provenance", report["architectures"]["mp_full"])


if __name__ == "__main__":
    unittest.main()
