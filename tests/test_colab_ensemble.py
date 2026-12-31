"""Тесты внешних швов инструментов ансамбля Google Colab."""

from __future__ import annotations

import array
import importlib.util
import io
import json
import struct
import subprocess
import sys
import tarfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

BENCH_DIR = Path(__file__).parents[1] / "scripts" / "benchmarks"


def _load_script(name: str):
    # Под mutmut 3.x мутированные файлы лежат в mutants/ в начале sys.path.
    for base in [Path(p) / "scripts" / "benchmarks" for p in sys.path if p] + [BENCH_DIR]:
        candidate = base / f"{name}.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location(f"scripts.benchmarks.{name}", candidate)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(name)


runner = _load_script("run_colab_ensemble")


def _write_pcm16_wav(path: Path, samples: list[int], sr: int = 16000) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(array.array("h", samples).tobytes())
    return path


def _write_float32_wav(path: Path, samples: list[float], sr: int = 16000) -> Path:
    data = array.array("f", samples).tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data))
    payload = (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_chunk))
        + fmt_chunk
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    path.write_bytes(payload)
    return path


@dataclass
class FakeColabClient:
    """In-memory адаптер транспорта Colab для проверки жизненного цикла без сети и GPU."""

    balances: list[float] = field(default_factory=lambda: [1000.0, 999.25])
    fail_gpus: set[str] = field(default_factory=set)
    orphan_on_fail_gpu: dict[str, str] = field(default_factory=dict)
    exec_rc: int = 0
    exec_error: Exception | None = None
    fail_download: bool = False
    stop_failures_before_ok: int = 0
    sessions_rc: int | Any = 0
    sessions_error_text: str = "requests.exceptions.ConnectionError: network down"
    upload_failures_remaining: int = 0
    archive_files: dict[str, bytes] = field(default_factory=dict)
    remote_files: dict[str, bytes] = field(default_factory=dict)
    download_hook: Any = None

    active_sessions: set[str] = field(default_factory=set)
    orphan_endpoints: list[tuple[str, str]] = field(default_factory=list)
    calls: list[tuple[str, Any]] = field(default_factory=list)
    uploaded: dict[str, bytes] = field(default_factory=dict)
    _usage_idx: int = 0
    _stop_attempts: int = 0

    def sessions(self) -> tuple[int, str]:
        self.calls.append(("sessions", None))
        rc = self.sessions_rc(self) if callable(self.sessions_rc) else self.sessions_rc
        if rc != 0:
            return (rc, self.sessions_error_text)
        lines = [
            f"[{s}] gpu-ep-{s} | Hardware: T4 | Shape: Standard | Variant: GPU"
            for s in sorted(self.active_sessions)
        ]
        lines.extend(
            f"[{name}] {ep} | Hardware: T4 | Shape: Standard | Variant: GPU"
            for name, ep in self.orphan_endpoints
        )
        if not lines:
            return (0, "[colab] No active sessions found on server.\n")
        return (0, "\n".join(lines) + "\n")

    def usage(self) -> str:
        self.calls.append(("usage", None))
        bal = self.balances[min(self._usage_idx, len(self.balances) - 1)]
        self._usage_idx += 1
        return f"Current balance: {bal:.2f} compute units\nUsage rate: 0.00/hr\n"

    def new(self, session: str, gpu: str) -> int:
        self.calls.append(("new", (session, gpu)))
        if gpu in self.fail_gpus:
            if gpu in self.orphan_on_fail_gpu:
                self.orphan_endpoints.append(("?", self.orphan_on_fail_gpu[gpu]))
            return 1
        self.active_sessions.add(session)
        return 0

    def upload(self, session: str, local_path: Path, remote_path: str) -> None:
        self.calls.append(("upload", (session, remote_path)))
        if self.upload_failures_remaining > 0:
            self.upload_failures_remaining -= 1
            raise subprocess.CalledProcessError(1, ["colab", "upload"])
        self.uploaded[remote_path] = local_path.read_bytes()

    def exec_file(self, session: str, local_script: Path) -> int:
        self.calls.append(("exec_file", (session, local_script.name)))
        if self.exec_error is not None:
            raise self.exec_error
        return self.exec_rc

    def download(self, session: str, remote_path: str, local_path: Path) -> int:
        self.calls.append(("download", (session, remote_path)))
        if self.download_hook is not None:
            hook_res = self.download_hook(self, remote_path, local_path)
            if hook_res is not None:
                return int(hook_res)
        if remote_path in self.remote_files:
            local_path.write_bytes(self.remote_files[remote_path])
            return 0
        if remote_path == "/content/results.tar.gz":
            if self.fail_download:
                return 1
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for arcname, content in self.archive_files.items():
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(content)
                    tf.addfile(info, io.BytesIO(content))
            local_path.write_bytes(buf.getvalue())
            return 0
        return 1

    def stop(self, session: str) -> int:
        self.calls.append(("stop", session))
        self._stop_attempts += 1
        if self._stop_attempts <= self.stop_failures_before_ok:
            return 1
        self.active_sessions.discard(session)
        return 0


def test_run_batch_processes_multiple_jobs_in_single_session_and_accounts_cu(tmp_path: Path):
    """Один вызов run_batch поднимает одну GPU-сессию на пачку файлов, конвертирует float32 и считает CU."""
    wav1 = _write_float32_wav(tmp_path / "rec1.wav", [0.0, 1.0, -1.0, 0.5] * 4000)  # 1.0 с
    wav2 = _write_pcm16_wav(tmp_path / "rec2.wav", [0, 1000, -1000, 500] * 2000)  # 0.5 с
    worker = tmp_path / "worker.py"
    worker.write_text("# worker\n", encoding="utf-8")

    fake = FakeColabClient(
        balances=[1000.0, 999.12],
        fail_gpus={"T4"},
        archive_files={
            "out/rec-a/run_meta.json": json.dumps({"duration_s": 1.0, "models": {}}).encode(),
            "out/rec-b/run_meta.json": json.dumps({"duration_s": 0.5, "models": {}}).encode(),
        },
    )

    jobs = [
        runner.AudioJob(job_id="rec-a", audio_path=wav1, expected_speakers=3),
        runner.AudioJob(job_id="rec-b", audio_path=wav2, expected_speakers=2),
    ]
    out_dir = tmp_path / "run"

    report = runner.run_batch(
        jobs,
        out_dir=out_dir,
        gpu_priority=["T4", "L4"],
        models="all",
        language="ru",
        colab=fake,
        worker_script=worker,
    )

    assert report["gpu_used"] == "L4"
    assert report["worker_rc"] == 0
    assert report["cu_spent"] == 0.88
    assert report["session_still_listed"] is False
    # Одна сессия на оба файла: два вызова new (T4 fail, L4 ok) и один stop
    assert [c for c in fake.calls if c[0] == "new"] == [
        ("new", (report["session_name"], "T4")),
        ("new", (report["session_name"], "L4")),
    ]
    assert [c for c in fake.calls if c[0] == "stop"] == [("stop", report["session_name"])]
    # Загружены оба PCM16 WAV (прямо в /content/), batch_manifest.json и воркер
    assert "/content/input_rec-a.pcm16.wav" in fake.uploaded
    assert "/content/input_rec-b.pcm16.wav" in fake.uploaded
    manifest = json.loads(fake.uploaded["/content/batch_manifest.json"].decode())
    assert [(j["job_id"], j["audio_path"], j["expected_speakers"]) for j in manifest["jobs"]] == [
        ("rec-a", "/content/input_rec-a.pcm16.wav", 3),
        ("rec-b", "/content/input_rec-b.pcm16.wav", 2),
    ]
    # Результаты обоих файлов распакованы
    assert (out_dir / "out" / "rec-a" / "run_meta.json").is_file()
    assert (out_dir / "out" / "rec-b" / "run_meta.json").is_file()
    # float32 [0.0, 1.0, -1.0, 0.5] сконвертирован в PCM16 [0, 32767, -32767, 16384]
    with wave.open(str(out_dir / "inputs" / "rec-a.pcm16.wav"), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16000)
        pcm = array.array("h")
        pcm.frombytes(wf.readframes(4))
        assert list(pcm) == [0, 32767, -32767, 16384]


def test_run_batch_validates_inputs_before_touching_colab(tmp_path: Path):
    """Ошибки входов (пусто, дубликат id, path traversal, нет файла) падают до любого вызова Colab."""
    wav = _write_pcm16_wav(tmp_path / "ok.wav", [0, 100] * 100)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient()

    with pytest.raises(ValueError, match="пуст"):
        runner.run_batch([], out_dir=tmp_path / "o1", colab=fake, worker_script=worker)

    with pytest.raises(ValueError, match="Недопустимый job_id"):
        runner.run_batch(
            [runner.AudioJob(job_id="../evil", audio_path=wav)],
            out_dir=tmp_path / "o2",
            colab=fake,
            worker_script=worker,
        )

    with pytest.raises(ValueError, match="Дублирующийся"):
        runner.run_batch(
            [runner.AudioJob("dup", wav), runner.AudioJob("dup", wav)],
            out_dir=tmp_path / "o3",
            colab=fake,
            worker_script=worker,
        )

    with pytest.raises(FileNotFoundError):
        runner.run_batch(
            [runner.AudioJob("missing", tmp_path / "absent.wav")],
            out_dir=tmp_path / "o4",
            colab=fake,
            worker_script=worker,
        )

    assert fake.calls == []


def test_run_batch_when_all_gpus_unavailable_never_calls_stop_and_writes_meta(tmp_path: Path):
    """Если все GPU вернули 503, stop не вызывается, а orchestrator_meta.json фиксирует 0 CU."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(balances=[1000.0, 1000.0], fail_gpus={"T4", "L4"})
    out_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="Не удалось выделить"):
        runner.run_batch(
            [runner.AudioJob("a", wav)],
            out_dir=out_dir,
            gpu_priority=["T4", "L4"],
            colab=fake,
            worker_script=worker,
        )

    assert [c[0] for c in fake.calls if c[0] == "stop"] == []
    meta = json.loads((out_dir / "orchestrator_meta.json").read_text(encoding="utf-8"))
    assert meta["gpu_used"] is None
    assert meta["cu_spent"] == 0.0
    assert meta["session_still_listed"] is False
    assert "Не удалось выделить" in meta["error"]


def test_run_batch_downloads_partial_results_and_retries_stop_on_failure(tmp_path: Path):
    """При rc=1 воркера частичный архив всё равно скачивается, а сбойный stop ретраится до очистки."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(
        balances=[1000.0, 999.80],
        exec_rc=1,
        stop_failures_before_ok=1,
        remote_files={"/content/_launcher_done.json": b'{"rc": 1}'},
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1, "models": {}}'},
    )
    out_dir = tmp_path / "run"
    sleeps: list[float] = []

    report = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=out_dir,
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        sleep_fn=sleeps.append,
    )

    assert report["worker_rc"] == 1
    assert report["download_ok"] is True
    assert (out_dir / "out" / "a" / "run_meta.json").is_file()
    assert len([c for c in fake.calls if c[0] == "stop"]) == 2
    assert sleeps == [2.0]
    assert report["session_still_listed"] is False


def test_run_batch_stops_session_on_exec_exception(tmp_path: Path):
    """При исключении во время exec_file блок finally гарантированно останавливает сессию."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(exec_error=ConnectionError("websocket closed"))
    out_dir = tmp_path / "run"

    with pytest.raises(ConnectionError, match="websocket closed"):
        runner.run_batch(
            [runner.AudioJob("a", wav)],
            out_dir=out_dir,
            gpu_priority=["T4"],
            colab=fake,
            worker_script=worker,
            sleep_fn=lambda _: None,
        )

    assert len([c for c in fake.calls if c[0] == "stop"]) == 1
    assert not fake.active_sessions
    meta = json.loads((out_dir / "orchestrator_meta.json").read_text(encoding="utf-8"))
    assert meta["session_still_listed"] is False
    assert "websocket closed" in meta["error"]


def test_run_batch_splits_large_audio_into_chunks_and_reassembles_in_launcher(tmp_path: Path):
    """Файлы больше лимита чанка грузятся частями .partNNN и собираются побайтно перед воркером."""
    wav = _write_pcm16_wav(tmp_path / "big.wav", [123, -456] * 500)  # 2044 байт
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(archive_files={"out/big/run_meta.json": b"{}"})
    out_dir = tmp_path / "run"

    runner.run_batch(
        [runner.AudioJob("big", wav)],
        out_dir=out_dir,
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        max_upload_chunk_bytes=800,
    )

    part_keys = sorted(k for k in fake.uploaded if ".part" in k)
    assert part_keys == [
        "/content/input_big.pcm16.wav.part000",
        "/content/input_big.pcm16.wav.part001",
        "/content/input_big.pcm16.wav.part002",
    ]
    # Проверяем, что каждый upload получил имя именно созданной сессии
    upload_sessions = {c[1][0] for c in fake.calls if c[0] == "upload"}
    assert len(upload_sessions) == 1
    assert None not in upload_sessions
    reassembled = b"".join(fake.uploaded[k] for k in part_keys)
    assert reassembled == (out_dir / "inputs" / "big.pcm16.wav").read_bytes()
    launcher_text = (out_dir / "_launcher.py").read_text(encoding="utf-8")
    assert "input_big.pcm16.wav.part000" in launcher_text


def test_run_batch_exact_chunk_boundary_uploads_without_splitting_and_stop_exhaustion(tmp_path: Path):
    """На границе size == max_upload_chunk_bytes файл не режется; 3 сбоя stop фиксируют session_still_listed=True."""
    wav = _write_pcm16_wav(tmp_path / "exact.wav", [10, -10] * 100)
    exact_size = wav.stat().st_size
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(
        stop_failures_before_ok=5,
        archive_files={"out/exact/run_meta.json": b"{}"},
    )
    sleeps: list[float] = []
    report = runner.run_batch(
        [runner.AudioJob("exact", wav)],
        out_dir=tmp_path / "run",
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        sleep_fn=sleeps.append,
        max_upload_chunk_bytes=exact_size,
    )

    assert "/content/input_exact.pcm16.wav" in fake.uploaded
    assert not any(".part" in k for k in fake.uploaded)
    assert next(c for c in fake.calls if c[0] == "upload") == (
        "upload",
        (report["session_name"], "/content/input_exact.pcm16.wav"),
    )
    assert len([c for c in fake.calls if c[0] == "stop"]) == 3
    assert sleeps == [2.0, 4.0]
    assert report["session_still_listed"] is True


def test_load_jobs_from_manifest_resolves_relative_paths(tmp_path: Path):
    sub = tmp_path / "data"
    sub.mkdir()
    wav = _write_pcm16_wav(sub / "call.wav", [0] * 160)
    manifest = tmp_path / "batch.json"
    manifest.write_text(
        json.dumps({"jobs": [{"id": "call-1", "audio": "data/call.wav", "expected_speakers": 4}]}),
        encoding="utf-8",
    )

    jobs = runner.load_jobs_from_manifest(manifest)
    assert jobs == [runner.AudioJob(job_id="call-1", audio_path=wav.resolve(), expected_speakers=4)]


def test_run_batch_validates_models_and_strict_job_ids_before_colab(tmp_path: Path):
    """CR-12 + CR-13: опечатка в --models и опасные job_id ('..', 'abc\\n', '-x') падают до Colab."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient()

    assert set(runner.KNOWN_MODELS) == set(worker_mod.ALL_MODELS)

    with pytest.raises(ValueError, match="cannary_1b_v2"):
        runner.run_batch(
            [runner.AudioJob("ok", wav)],
            out_dir=tmp_path / "o1",
            models="whisper_large_v3,cannary_1b_v2",
            colab=fake,
            worker_script=worker,
        )

    for bad_id in ("..", ".", "abc\n", "-flag", ""):
        with pytest.raises(ValueError, match="Недопустимый job_id"):
            runner.run_batch(
                [runner.AudioJob(bad_id, wav)],
                out_dir=tmp_path / "o_bad",
                colab=fake,
                worker_script=worker,
            )

    with pytest.raises(ValueError, match="пуст"):
        runner.run_batch(
            [runner.AudioJob("ok", wav)],
            out_dir=tmp_path / "o_empty_m",
            models=" , ",
            colab=fake,
            worker_script=worker,
        )

    assert fake.calls == []
    id1 = runner.make_job_id(Path("Встреча.wav"), 0)
    id2 = runner.make_job_id(Path("Созвон.wav"), 1)
    assert id1 != id2
    assert runner.JOB_ID_RE.fullmatch(id1)
    assert runner.JOB_ID_RE.fullmatch(id2)
    assert runner.make_job_id(Path("..rec.wav"), 0) == "rec"
    assert runner.make_job_id(Path("!!!.wav"), 2) == "audio-3"


def test_stop_session_does_not_treat_sessions_error_as_stopped(tmp_path: Path):
    """CR-3: сбой `colab sessions` (rc!=0) при очистке НЕ считается подтверждённой остановкой сессии."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    # На старте сеть есть (rc=0), а во время cleanup `colab sessions` падает (rc=1)
    fake = FakeColabClient(
        stop_failures_before_ok=99,
        sessions_rc=lambda c: 1 if any(x[0] == "stop" for x in c.calls) else 0,
        archive_files={"out/a/run_meta.json": b"{}"},
    )
    sleeps: list[float] = []

    report = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run",
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        sleep_fn=sleeps.append,
    )

    assert len([c for c in fake.calls if c[0] == "stop"]) == 3
    assert sleeps == [2.0, 4.0]
    assert report["session_still_listed"] is None
    assert report["stop_confirmed"] is False


def test_run_batch_retries_initial_sessions_and_aborts_if_unavailable(tmp_path: Path):
    """CR-21: при сбое стартового `colab sessions` делаем ретрай; если сеть лежит, GPU не выделяется."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")

    # 1) Стартовый sessions падает все 3 попытки -> отмена до colab new
    fake_down = FakeColabClient(sessions_rc=1)
    with pytest.raises(RuntimeError, match="исходный список"):
        runner.run_batch(
            [runner.AudioJob("a", wav)],
            out_dir=tmp_path / "run_down",
            gpu_priority=["T4"],
            colab=fake_down,
            worker_script=worker,
            sleep_fn=lambda _: None,
        )
    assert [c for c in fake_down.calls if c[0] == "new"] == []

    # 2) Первая попытка упала, вторая вернула чужую сессию -> чужая НЕ считается новой после фейла T4
    calls_n = {"n": 0}

    def flaky_sessions(c: FakeColabClient) -> int:
        calls_n["n"] += 1
        return 1 if calls_n["n"] == 1 else 0

    fake_flaky = FakeColabClient(
        fail_gpus={"T4"},
        sessions_rc=flaky_sessions,
        orphan_endpoints=[("my-other-work", "gpu-a100-s-abc")],
        archive_files={"out/a/run_meta.json": b"{}"},
    )
    report = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run_flaky",
        gpu_priority=["T4", "L4"],
        colab=fake_flaky,
        worker_script=worker,
        sleep_fn=lambda _: None,
    )
    assert report["gpu_used"] == "L4"
    assert report["unexpected_sessions"] == []


def test_run_batch_aborts_gpu_fallback_when_failed_new_leaves_orphan_runtime(tmp_path: Path):
    """CR-4: таймаут `colab new`, оставивший `[?] endpoint`, останавливает перебор GPU и пишет предупреждение."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(
        fail_gpus={"T4"},
        orphan_on_fail_gpu={"T4": "gpu-t4-s-orphan"},
    )
    out_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="gpu-t4-s-orphan"):
        runner.run_batch(
            [runner.AudioJob("a", wav)],
            out_dir=out_dir,
            gpu_priority=["T4", "L4"],
            colab=fake,
            worker_script=worker,
            sleep_fn=lambda _: None,
        )

    # L4 НЕ выделялся!
    assert [c for c in fake.calls if c[0] == "new"] == [("new", (json.loads((out_dir / "orchestrator_meta.json").read_text())["session_name"], "T4"))]
    meta = json.loads((out_dir / "orchestrator_meta.json").read_text(encoding="utf-8"))
    assert meta["gpu_used"] is None
    assert any("gpu-t4-s-orphan" in s for s in meta["unexpected_sessions"])


def test_run_batch_waits_for_launcher_after_websocket_drop_and_downloads_results(tmp_path: Path):
    """CR-2: при обрыве websocket (exec rc=1 без _launcher_done.json) оркестратор ждёт завершения и забирает архив."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    poll_count = {"n": 0}

    def hook(client: FakeColabClient, remote_path: str, local_path: Path) -> int | None:
        if remote_path == "/content/_launcher_done.json":
            poll_count["n"] += 1
            if poll_count["n"] >= 3:
                local_path.write_text(json.dumps({"rc": 0}), encoding="utf-8")
                return 0
            return 1
        return None

    fake = FakeColabClient(
        exec_rc=1,
        remote_files={"/content/_launcher_started.txt": b"started\n"},
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1}'},
        download_hook=hook,
    )
    sleeps: list[float] = []
    out_dir = tmp_path / "run"

    report = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=out_dir,
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        sleep_fn=sleeps.append,
        reconnect_poll_s=5.0,
        reconnect_max_wait_s=60.0,
    )

    assert report["worker_rc"] == 0
    assert report["download_ok"] is True
    assert sleeps == [5.0, 5.0]
    assert (out_dir / "out" / "a" / "run_meta.json").is_file()
    assert report["stop_confirmed"] is True

    # Вариант 2: таймаут ожидания после обрыва — всё равно забираем промежуточный архив и пишем error
    fake_timeout = FakeColabClient(
        exec_rc=1,
        remote_files={"/content/_launcher_started.txt": b"started\n"},
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1}'},
    )
    out_dir2 = tmp_path / "run_timeout"
    rep2 = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=out_dir2,
        gpu_priority=["T4"],
        colab=fake_timeout,
        worker_script=worker,
        sleep_fn=lambda _: None,
        reconnect_poll_s=5.0,
        reconnect_max_wait_s=10.0,
    )
    assert rep2["download_ok"] is True
    assert rep2["error"] is not None
    assert (out_dir2 / "out" / "a" / "run_meta.json").is_file()

    # Вариант 3: сессия пропала на сервере во время ожидания — выходим сразу после 1-й проверки
    vanish_sleeps: list[float] = []

    def drop_session_on_sleep(sec: float) -> None:
        vanish_sleeps.append(sec)
        fake_vanish.active_sessions.clear()

    fake_vanish = FakeColabClient(
        exec_rc=1,
        remote_files={"/content/_launcher_started.txt": b"started\n"},
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1}'},
    )
    rep3 = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run_vanish",
        gpu_priority=["T4"],
        colab=fake_vanish,
        worker_script=worker,
        sleep_fn=drop_session_on_sleep,
        reconnect_poll_s=5.0,
        reconnect_max_wait_s=60.0,
    )
    assert vanish_sleeps == [5.0]
    assert rep3["error"] is not None

    # Вариант 4 (CR-2): сеть недоступна первые 3 обращения после обрыва + один сбой скачивания архива
    dl_calls = {"n": 0}
    arc_blip = {"done": False}

    def outage_hook(client: FakeColabClient, remote_path: str, local_path: Path) -> int | None:
        dl_calls["n"] += 1
        if dl_calls["n"] <= 3:
            return 1  # сеть всё ещё лежит сразу после обрыва websocket
        if remote_path == "/content/_launcher_started.txt":
            local_path.write_text("1\n", encoding="utf-8")
            return 0
        if remote_path == "/content/_launcher_done.json":
            if dl_calls["n"] >= 7:
                local_path.write_text(json.dumps({"rc": 0}), encoding="utf-8")
                return 0
            return 1
        if remote_path == "/content/results.tar.gz" and not arc_blip["done"]:
            arc_blip["done"] = True
            return 1  # разовый сбой скачивания архива переживается ретраем
        return None

    fake_outage = FakeColabClient(
        exec_rc=1,
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1}'},
        download_hook=outage_hook,
    )
    rep4 = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run_outage",
        gpu_priority=["T4"],
        colab=fake_outage,
        worker_script=worker,
        sleep_fn=lambda _: None,
        reconnect_poll_s=5.0,
        reconnect_max_wait_s=60.0,
    )
    assert rep4["worker_rc"] == 0
    assert rep4["download_ok"] is True

    # Вариант 5 (CR-20): ядро погибло без done-маркера и пульса — не ждём 7200 с, выходим за 6 тиков
    dead_sleeps: list[float] = []
    fake_dead = FakeColabClient(
        exec_rc=1,
        remote_files={"/content/_launcher_started.txt": b"1\n"},
        archive_files={"out/a/run_meta.json": b'{"duration_s": 0.1}'},
    )
    rep5 = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run_dead",
        gpu_priority=["T4"],
        colab=fake_dead,
        worker_script=worker,
        sleep_fn=dead_sleeps.append,
        reconnect_poll_s=30.0,
        reconnect_max_wait_s=7200.0,
    )
    assert sum(dead_sleeps) <= 180.0
    assert rep5["download_ok"] is True
    assert rep5["error"] is not None


def test_generated_launcher_executes_byte_exact_reassembly_and_archive_packing(tmp_path: Path):
    """CR-11: реальное выполнение _launcher.py проверяет порядок склейки, архив, маркеры и код возврата."""
    (tmp_path / "in.wav.part000").write_bytes(b"AAA")
    (tmp_path / "in.wav.part001").write_bytes(b"BB")
    (tmp_path / "in.wav.part002").write_bytes(b"CCCC")
    (tmp_path / "colab_ensemble_worker.py").write_text(
        "import argparse, pathlib, sys\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--manifest'); p.add_argument('--out-dir'); p.add_argument('--models')\n"
        "p.add_argument('--language'); p.add_argument('--archive-path')\n"
        "args = p.parse_args()\n"
        "assert args.archive_path.endswith('results.tar.gz')\n"
        "out = pathlib.Path(args.out_dir) / 'rec'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'x.json').write_text('{\"ok\": true}', encoding='utf-8')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    src = runner._build_remote_launcher(
        models="all",
        language="ru",
        reassemble_plan={
            f"{tmp_path}/in.wav": [
                f"{tmp_path}/in.wav.part000",
                f"{tmp_path}/in.wav.part001",
                f"{tmp_path}/in.wav.part002",
            ]
        },
        remote_root=str(tmp_path),
    )
    res = subprocess.run([sys.executable, "-c", src], check=False, capture_output=True, text=True)
    assert res.returncode == 1
    assert (tmp_path / "in.wav").read_bytes() == b"AAABBCCCC"
    assert not (tmp_path / "in.wav.part000").exists()
    assert (tmp_path / "_launcher_started.txt").is_file()
    assert json.loads((tmp_path / "_launcher_done.json").read_text(encoding="utf-8"))["rc"] == 1
    with tarfile.open(tmp_path / "results.tar.gz", "r:gz") as tf:
        assert "out/rec/x.json" in tf.getnames()

    # CR-20: даже если упаковка tar упала (например, конфликт пути/ENOSPC), _launcher_done.json пишется
    d_err = tmp_path / "tar_fail"
    (d_err / "out").mkdir(parents=True)
    (d_err / "results.tar.gz.tmp").mkdir()  # вызовет IsADirectoryError при tarfile.open
    (d_err / "colab_ensemble_worker.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    src_err = runner._build_remote_launcher(models="all", language="ru", reassemble_plan={}, remote_root=str(d_err))
    subprocess.run([sys.executable, "-c", src_err], check=False, capture_output=True, text=True)
    assert (d_err / "_launcher_done.json").is_file()


def test_ensure_pcm16_wav_rewrites_streaming_wav_with_ffffffff_sizes(tmp_path: Path):
    """CR-15: потоковый WAV (data_size=0xFFFFFFFF) переписывается с корректным заголовком."""
    pcm = b"\x01\x00" * 16000  # 1.0 с
    hdr = (
        b"RIFF"
        + struct.pack("<I", 0xFFFFFFFF)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF)
    )
    src = tmp_path / "stream.wav"
    dst = tmp_path / "fixed.wav"
    src.write_bytes(hdr + pcm)
    info = runner.ensure_pcm16_wav(src, dst)
    assert info["duration_s"] == 1.0
    assert info["converted"] is True
    assert worker_mod.read_wav_duration(dst) == 1.0


def test_upload_retries_transient_error(tmp_path: Path):
    """NOTE 3: разовый сетевой сбой при загрузке чанка переживается повтором."""
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    worker = tmp_path / "worker.py"
    worker.write_text("# w\n", encoding="utf-8")
    fake = FakeColabClient(
        upload_failures_remaining=1,
        archive_files={"out/a/run_meta.json": b"{}"},
    )
    sleeps: list[float] = []
    report = runner.run_batch(
        [runner.AudioJob("a", wav)],
        out_dir=tmp_path / "run",
        gpu_priority=["T4"],
        colab=fake,
        worker_script=worker,
        sleep_fn=sleeps.append,
    )
    assert report["download_ok"] is True
    assert sleeps == [1.0]


# -------------------- analyze_ensemble.py --------------------

analyzer = _load_script("analyze_ensemble")


def test_compute_wer_exact_ops_and_tiebreak():
    res = analyzer.compute_wer(["раз", "два", "три", "четыре", "пять"], ["раз", "шесть", "пять"])
    # 1 замена (два->шесть) + 2 удаления (три, четыре) — subs != dels
    assert res == {
        "ref_words": 5,
        "hyp_words": 3,
        "subs": 1,
        "dels": 2,
        "ins": 0,
        "edits": 3,
        "wer": 0.6,
    }
    tie = analyzer.compute_wer(["а", "б"], ["в"])
    assert (tie["subs"], tie["dels"], tie["ins"], tie["edits"]) == (1, 1, 0, 2)
    # Граничные случаи: пустой ref и пустой hyp
    assert analyzer.compute_wer([], ["а", "б"]) == {
        "ref_words": 0,
        "hyp_words": 2,
        "subs": 0,
        "dels": 0,
        "ins": 2,
        "edits": 2,
        "wer": 2.0,
    }
    assert analyzer.compute_wer(["а", "б"], []) == {
        "ref_words": 2,
        "hyp_words": 0,
        "subs": 0,
        "dels": 2,
        "ins": 0,
        "edits": 2,
        "wer": 1.0,
    }


def test_find_long_drops_only_flags_runs_at_least_min_words():
    ref_items = [
        ("один", 0.0, 0.5, "Один"),
        ("два", 0.5, 1.0, "два"),
        ("три", 1.0, 1.5, "три"),
        ("четыре", 1.5, 2.0, "четыре"),
        ("пять", 2.0, 2.5, "пять"),
        ("шесть", 2.5, 3.0, "шесть"),
        ("семь", 3.0, 3.5, "семь"),
        ("восемь", 3.5, 4.0, "восемь"),
    ]
    # Пропущены [два, три] (2 слова — ниже порога) и [пять, шесть, семь] (3 слова — пропуск!)
    hyp_items = [
        ("один", 0.0, 0.5, "Один"),
        ("четыре", 1.5, 2.0, "четыре"),
        ("восемь", 3.5, 4.0, "восемь"),
    ]
    drops = analyzer.find_long_drops(ref_items, hyp_items, min_words=3)
    assert drops == [{"start": 2.0, "end": 3.5, "word_count": 3, "ref_slice": "пять шесть семь"}]


def test_compute_der_overlap_and_collar_exact_literals():
    # Ref: S0 [0..5] (5с) + S1 [4..10] (6с), итого 11с речи с 1с наложением [4..5]
    ref = [{"start": 0.0, "end": 5.0, "cluster": 0}, {"start": 4.0, "end": 10.0, "cluster": 1}]
    # Hyp без наложения: S9 [0..4], S8 [4..8], и ошибка путаницы S9 [8..9], S8 [9..10]
    hyp = [
        {"start": 0.0, "end": 4.0, "cluster": 9},
        {"start": 4.0, "end": 8.0, "cluster": 8},
        {"start": 8.0, "end": 9.0, "cluster": 9},
        {"start": 9.0, "end": 10.0, "cluster": 8},
    ]

    d0 = analyzer.compute_der(ref, hyp, duration=10.0, collar_s=0.0)
    assert d0["der"] == round(2.0 / 11.0, 4)
    assert d0["missed"] == round(1.0 / 11.0, 4)
    assert d0["false_alarm"] == 0.0
    assert d0["confusion"] == round(1.0 / 11.0, 4)
    assert d0["purity"] == round(9.0 / 11.0, 4)
    assert d0["mapping"] == {"9": 0, "8": 1}

    # При collar=0.5 наложение [4..5] маскируется, но путаница [8..9] ПОСЛЕ границы остаётся!
    # Незамаскированная речь: [0.5..3.5]=3с + [5.5..9.5]=4с => 7с, из них 1с путаницы [8..9]
    d50 = analyzer.compute_der(ref, hyp, duration=10.0, collar_s=0.5)
    assert d50["missed"] == 0.0
    assert d50["confusion"] == round(1.0 / 7.0, 4)
    assert d50["der"] == round(1.0 / 7.0, 4)
    assert d50["purity"] == round(6.0 / 7.0, 4)


def test_compute_der_uses_exact_hungarian_assignment_above_8_clusters():
    """Контрпример на 10 кластерах, где жадный маппинг ошибается, а венгерский находит оптимум."""
    # Кластеры 0..7 совпадают 1:1 по 1 с. Кластеры 8 и 9 образуют ловушку для жадного алгоритма:
    # Ref8=[8..12] (4с), Ref9=[12..15] (3с);
    # Hyp8=[8..10.5]+[12..15] (перекрывает Ref8=2.5с, Ref9=3.0с — максимум 3.0 с Ref9!)
    # Но если Hyp9=[12..14.8] (перекрывает только Ref9=2.8с), то:
    #   жадный: Hyp8->Ref9 (3.0), Hyp9->Ref8 (0.0) => сумма 3.0 (ошибка!)
    #   венгерский: Hyp8->Ref8 (2.5), Hyp9->Ref9 (2.8) => сумма 5.3 (оптимум!)
    ref = [{"start": float(i), "end": float(i + 1), "cluster": i} for i in range(8)]
    ref += [
        {"start": 8.0, "end": 12.0, "cluster": 8},
        {"start": 12.0, "end": 15.0, "cluster": 9},
    ]
    hyp = [{"start": float(i), "end": float(i + 1), "cluster": i} for i in range(8)]
    hyp += [
        {"start": 8.0, "end": 10.5, "cluster": 8},
        {"start": 12.0, "end": 15.0, "cluster": 8},
        {"start": 12.0, "end": 14.8, "cluster": 9},
    ]
    res = analyzer.compute_der(ref, hyp, duration=15.0, collar_s=0.0)
    assert res["mapping"]["8"] == 8
    assert res["mapping"]["9"] == 9


def test_build_diarization_consensus_majority_vote_and_silence():
    # [0..5] S0, [5..10] S1, [10..12] тишина.
    # M3 на [4..5] ошибочно голосует за уже существующего спикера S1 (1 против 2 -> кворум 2/3!).
    m1 = [{"start": 0.0, "end": 5.0, "cluster": 0}, {"start": 5.0, "end": 10.0, "cluster": 1}]
    m2 = [{"start": 0.0, "end": 5.0, "cluster": 7}, {"start": 5.0, "end": 10.0, "cluster": 8}]
    m3 = [
        {"start": 0.0, "end": 4.0, "cluster": 2},
        {"start": 4.0, "end": 10.0, "cluster": 3},
    ]
    consensus, disagreements, stats = analyzer.build_diarization_consensus(
        {"m1": m1, "m2": m2, "m3": m3},
        anchor_name="m1",
        duration=12.0,
    )
    assert consensus == [
        {"start": 0.0, "end": 5.0, "cluster": 0},
        {"start": 5.0, "end": 10.0, "cluster": 1},
    ]
    # Только окно [4..5] спорное; тишина [10..12] не попадает в расхождения!
    assert len(disagreements) == 1
    assert disagreements[0]["start"] == 4.0
    assert disagreements[0]["end"] == 5.0
    assert stats["unanimous_speech_ratio"] == 0.9


def test_compute_pairwise_wder_exact_counts_with_remapped_clusters():
    ref = [{"start": 0.0, "end": 4.0, "cluster": 0}, {"start": 5.0, "end": 9.0, "cluster": 1}]
    # Hyp: кластеры переставлены (7->0, 8->1); слово 3 в [5.2..5.8] попало в неверный кластер 7;
    # слово 4 в [8.2..8.8] осталось без интервала в hyp (unassigned); слово 5 в тишине [4.2..4.6] игнорируется в ref_assigned.
    hyp = [{"start": 0.0, "end": 4.0, "cluster": 7}, {"start": 5.0, "end": 6.0, "cluster": 7}, {"start": 6.0, "end": 8.0, "cluster": 8}]
    words = [
        {"start": 0.5, "end": 1.0, "text": "один"},   # ref=0, hyp=7->0 (match)
        {"start": 6.5, "end": 7.0, "text": "два"},    # ref=1, hyp=8->1 (match)
        {"start": 5.2, "end": 5.8, "text": "три"},    # ref=1, hyp=7->0 (wrong)
        {"start": 8.2, "end": 8.8, "text": "четыре"}, # ref=1, hyp=None (unassigned)
        {"start": 4.2, "end": 4.6, "text": "тишина"}, # ref=None (не входит в знаменатель)
    ]
    wder = analyzer.compute_pairwise_wder(words, ref, hyp, duration=10.0)
    assert wder == {
        "total_words": 5,
        "ref_assigned_words": 4,
        "matched": 2,
        "wrong_speaker": 1,
        "hyp_unassigned_on_ref": 1,
        "wder": 0.5,
    }


def test_compute_asr_consensus_stats_exact_asymmetric_histogram():
    # Асимметричный случай: 2 слова 4/4, 1 слово 3/4, 1 слово 2/4, 0 слов 1/4
    models = {
        "m1": [("раз", 0.0, 0.5, "раз"), ("два", 0.5, 1.0, "два"), ("три", 1.0, 1.5, "три"), ("четыре", 1.5, 2.0, "четыре")],
        "m2": [("раз", 0.0, 0.5, "раз"), ("два", 0.5, 1.0, "два"), ("три", 1.0, 1.5, "три"), ("четыре", 1.5, 2.0, "четыре")],
        "m3": [("раз", 0.0, 0.5, "раз"), ("два", 0.5, 1.0, "два"), ("три", 1.0, 1.5, "три"), ("икс", 1.5, 2.0, "икс")],
        "m4": [("раз", 0.0, 0.5, "раз"), ("два", 0.5, 1.0, "два"), ("игрек", 1.0, 1.5, "игрек"), ("зет", 1.5, 2.0, "зет")],
    }
    stats = analyzer.compute_asr_consensus_stats(models, anchor_name="m1")
    assert stats["anchor_words"] == 4
    assert stats["n_models"] == 4
    assert stats["agreement_counts"] == {"4": 2, "3": 1, "2": 1, "1": 0}
    assert stats["ge3_ratio"] == 0.75
    assert stats["ge2_ratio"] == 1.0


def test_analyze_batch_aggregates_multiple_recordings(tmp_path: Path):
    """analyze_batch разбирает out/<job_id>/ для пачки записей и пишет сводку корпуса."""
    run_dir = tmp_path / "batch"
    for job_id, dur in (("rec-1", 10.0), ("rec-2", 20.0)):
        job_out = run_dir / "out" / job_id
        job_out.mkdir(parents=True)
        (job_out / "run_meta.json").write_text(
            json.dumps({"duration_s": dur, "gpu_name": "Tesla T4", "models": {}}),
            encoding="utf-8",
        )
        words = [{"start": 0.5, "end": 1.0, "text": "Привет"}, {"start": 5.5, "end": 6.0, "text": "мир"}]
        (job_out / "asr_a.json").write_text(json.dumps({"words": words}), encoding="utf-8")
        (job_out / "asr_b.json").write_text(json.dumps({"words": words}), encoding="utf-8")
        ivs = [{"start": 0.0, "end": 5.0, "cluster": 0}, {"start": 5.0, "end": dur, "cluster": 1}]
        (job_out / "diar_a.json").write_text(json.dumps({"intervals": ivs}), encoding="utf-8")
        (job_out / "diar_b.json").write_text(json.dumps({"intervals": ivs}), encoding="utf-8")

    summary = analyzer.analyze_batch(run_dir)
    assert summary["recording_count"] == 2
    assert summary["total_duration_s"] == 30.0
    assert sorted(summary["recordings"].keys()) == ["rec-1", "rec-2"]
    assert (run_dir / "out" / "rec-1" / "metrics_anonymized.json").is_file()
    assert (run_dir / "out" / "rec-2" / "diar_consensus.json").is_file()
    assert (run_dir / "out" / "corpus_metrics_anonymized.json").is_file()


def test_build_diarization_consensus_preserves_non_anchor_quorum_speaker(tmp_path: Path):
    """CR-1: говорящий, найденный 2 из 3 моделей без якоря, попадает в консенсус и в расхождения."""
    iv = lambda s, e, c: {"start": float(s), "end": float(e), "cluster": c}
    a = [iv(0, 10, 0), iv(10, 20, 1)]
    b = [iv(0, 10, 0), iv(10, 20, 1), iv(20, 25, 2)]
    c = [iv(0, 10, 0), iv(10, 20, 1), iv(20, 25, 9)]  # другой raw cluster id у третьей модели

    consensus, dis, stats = analyzer.build_diarization_consensus(
        {"a": a, "b": b, "c": c}, anchor_name="a", duration=25.0
    )
    assert consensus == [
        {"start": 0.0, "end": 10.0, "cluster": 0},
        {"start": 10.0, "end": 20.0, "cluster": 1},
        {"start": 20.0, "end": 25.0, "cluster": 2},
    ]
    assert len(dis) == 1
    assert dis[0]["start"] == 20.0
    assert dis[0]["end"] == 25.0
    assert dis[0]["per_model"]["a"] == "тишина"
    assert "S2" in dis[0]["per_model"]["b"]
    assert "S2" in dis[0]["per_model"]["c"]
    assert stats["unanimous_speech_ratio"] == 0.8

    # Одиночный лишний кластер (1 из 3) НЕ входит в консенсус, но считается речью и расхождением
    c_only2 = [iv(0, 10, 0), iv(10, 20, 1)]
    cons2, dis2, stats2 = analyzer.build_diarization_consensus(
        {"a": a, "b": b, "c": c_only2}, anchor_name="a", duration=25.0
    )
    assert [x["cluster"] for x in cons2] == [0, 1]
    assert len(dis2) == 1
    assert dis2[0]["start"] == 20.0
    assert stats2["unanimous_speech_ratio"] == 0.8

    # Проверка сквозного пути через analyze_run (когда якорем выбран 2-кластерный 'a')
    out_dir = tmp_path / "run_cr1"
    out_dir.mkdir()
    (out_dir / "run_meta.json").write_text(json.dumps({"duration_s": 210.0, "models": {}}), encoding="utf-8")
    (out_dir / "diar_a.json").write_text(json.dumps({"intervals": [iv(0, 100, 0), iv(100, 200, 1)]}), encoding="utf-8")
    (out_dir / "diar_b.json").write_text(
        json.dumps({"intervals": [iv(0, 92, 0), iv(100, 200, 1), iv(200, 206, 2)]}), encoding="utf-8"
    )
    (out_dir / "diar_c.json").write_text(
        json.dumps({"intervals": [iv(0, 100, 0), iv(108, 200, 1), iv(200, 206, 5)]}), encoding="utf-8"
    )
    metrics = analyzer.analyze_run(out_dir, print_report=False)
    assert metrics["diar_anchor"] == "diar_a"
    saved = json.loads((out_dir / "diar_consensus.json").read_text(encoding="utf-8"))
    assert any(x["start"] == 200.0 and x["end"] == 206.0 for x in saved["intervals"])


def test_find_long_drops_catches_replace_with_word_deficit():
    """CR-7: длинный пропуск с искажённым словом на краю (replace) тоже ловится по дефициту слов."""
    mk = lambda text: [(w, i * 0.5, i * 0.5 + 0.5, w) for i, w in enumerate(text.split())]
    ref = mk("начало " + " ".join(f"слово{i}" for i in range(10)) + " конец")
    hyp_garbled = mk("начало эм конец")  # 10 слов -> 1 слово (дефицит 9 >= 3)
    drops = analyzer.find_long_drops(ref, hyp_garbled, min_words=3)
    assert len(drops) == 1
    assert drops[0]["word_count"] == 9
    assert drops[0]["start"] == 0.5
    assert drops[0]["end"] == 5.5

    # Перефразирование 4 -> 2 (дефицит 2 < 3) не считается длинным пропуском
    ref_small = mk("а раз два три четыре б")
    hyp_small = mk("а икс игрек б")
    assert analyzer.find_long_drops(ref_small, hyp_small, min_words=3) == []


def test_find_asr_disagreements_catches_anchor_omissions():
    """CR-8: слова, пропущенные самим якорем (opcode insert), попадают в расхождения и аудит."""
    mk = lambda text: [(w, i * 0.5, i * 0.5 + 0.5, w) for i, w in enumerate(text.split())]
    full = mk("привет один два три четыре пять пока")
    short = [full[0], full[-1]]  # якорь пропустил 5 слов на [0.5..3.0]

    spans = analyzer.find_asr_disagreements(
        {"anchor": short, "b": full, "c": full, "d": full},
        anchor_name="anchor",
    )
    assert len(spans) == 1
    assert spans[0]["start"] == 0.5
    assert spans[0]["end"] == 3.0
    assert spans[0]["anchor_word_count"] == 0
    assert spans[0]["min_other_confirmations"] == 0
    assert spans[0]["severity"] == 15
    assert "один два три четыре пять" in spans[0]["texts"]["b"]

    # Смешанный случай: спорная замена в якоре на [0.5..1.0] и отдельное расхождение на [5.0..6.0]
    a_mix = [("привет", 0.0, 0.5, "привет"), ("кот", 0.5, 1.0, "кот"), ("мир", 5.0, 5.5, "мир"), ("дом", 5.5, 6.0, "дом")]
    b_mix = [("привет", 0.0, 0.5, "привет"), ("кит", 0.5, 1.0, "кит"), ("сыр", 5.0, 5.5, "сыр"), ("сом", 5.5, 6.0, "сом")]
    c_mix = [("привет", 0.0, 0.5, "привет"), ("кот", 0.5, 1.0, "кот"), ("сыр", 5.0, 5.5, "сыр"), ("сом", 5.5, 6.0, "сом")]
    mix_spans = analyzer.find_asr_disagreements({"a": a_mix, "b": b_mix, "c": c_mix}, anchor_name="a")
    assert len(mix_spans) == 2
    # Сначала более тяжёлое окно [5.0..6.0] (2 слова * 2 модели = 4), потом [0.5..1.0] (1 слово * 1 модель = 1)
    assert (mix_spans[0]["start"], mix_spans[0]["end"], mix_spans[0]["severity"]) == (5.0, 6.0, 4)
    assert (mix_spans[1]["start"], mix_spans[1]["end"], mix_spans[1]["severity"]) == (0.5, 1.0, 1)

    # CR-22: якорь пропустил 5 слов, но дал 1 искажённое 'эм' (opcode replace) — окно расширяется и получает полную severity
    a_rep = [full[0], ("эм", 1.0, 1.1, "эм"), full[-1]]
    rep_spans = analyzer.find_asr_disagreements(
        {"anchor": a_rep, "b": full, "c": full, "d": full},
        anchor_name="anchor",
    )
    assert len(rep_spans) == 1
    assert (rep_spans[0]["start"], rep_spans[0]["end"], rep_spans[0]["severity"]) == (0.5, 3.0, 15)
    assert "один два три четыре пять" in rep_spans[0]["texts"]["b"]


def test_levenshtein_ops_matches_naive_dp_and_symmetry():
    """CR-14: быстрый banded Левенштейн точно совпадает с эталонным DP и симметричен по del/ins."""
    import random

    def naive_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
        n, m = len(ref), len(hyp)
        prev = [(j, 0, 0, j) for j in range(m + 1)]
        for i in range(1, n + 1):
            cur = [(i, 0, i, 0)]
            for j in range(1, m + 1):
                diag = prev[j - 1] if ref[i - 1] == hyp[j - 1] else (prev[j - 1][0] + 1, prev[j - 1][1] + 1, prev[j - 1][2], prev[j - 1][3])
                up = (prev[j][0] + 1, prev[j][1], prev[j][2] + 1, prev[j][3])
                left = (cur[j - 1][0] + 1, cur[j - 1][1], cur[j - 1][2], cur[j - 1][3] + 1)
                best = diag
                if up[0] < best[0]:
                    best = up
                if left[0] < best[0]:
                    best = left
                cur.append(best)
            prev = cur
        e, s, d, ins = prev[m]
        return (s, d, ins, e)

    rng = random.Random(42)
    # Включая случай с >64 правками (расширение полосы band) и с разными длинами
    pairs = [
        ([f"a{i}" for i in range(90)], [f"b{i}" for i in range(85)]),
        ([f"w{rng.randrange(12)}" for _ in range(120)], [f"w{rng.randrange(12)}" for _ in range(95)]),
        (["x"] * 80, ["y"] * 10 + ["x"] * 70),
    ]
    for ref, hyp in pairs:
        got = analyzer.levenshtein_ops(ref, hyp)
        exp = naive_ops(ref, hyp)
        assert got == exp
        rev = analyzer.levenshtein_ops(hyp, ref)
        assert rev[3] == got[3]


def test_analyze_cli_binds_existing_ref_on_orchestrator_layout_and_rejects_mismatch(tmp_path: Path):
    """CR-10: --existing-ref/--existing-sidecar работают на out/<job_id>/ и не игнорируются молча."""
    # 1) Одиночная запись в формате оркестратора out/rec-1/
    run1 = tmp_path / "run1"
    o1 = run1 / "out" / "rec-1"
    o1.mkdir(parents=True)
    (run1 / "inputs").mkdir(parents=True)
    _write_pcm16_wav(run1 / "inputs" / "rec-1.pcm16.wav", [0] * 16000)
    (o1 / "run_meta.json").write_text(json.dumps({"duration_s": 1.0, "models": {}}), encoding="utf-8")
    for n in ("a", "b"):
        (o1 / f"diar_{n}.json").write_text(json.dumps({"intervals": [{"start": 0.0, "end": 1.0, "cluster": 0}]}), encoding="utf-8")
        (o1 / f"asr_{n}.json").write_text(json.dumps({"words": [{"start": 0.1, "end": 0.5, "text": "привет"}]}), encoding="utf-8")
    ref_path = tmp_path / "ref1.json"
    ref_path.write_text(json.dumps({"turns": [{"speaker": "S0", "start": 0.0, "end": 1.0}]}), encoding="utf-8")
    sidecar_path = tmp_path / "sc1.json"
    sidecar_path.write_text(json.dumps([{"start": 0.1, "end": 0.5, "text": "привет"}]), encoding="utf-8")

    rc = analyzer.main(["--run-dir", str(run1), "--existing-ref", str(ref_path), "--existing-sidecar", str(sidecar_path)])
    assert rc == 0
    m1 = json.loads((o1 / "metrics_anonymized.json").read_text(encoding="utf-8"))
    assert "existing_reference" in m1["diar_cluster_counts"]
    assert "local_gigaam_sidecar" in m1["asr_word_counts"]

    # 2) Пакет из 2 записей: job_id=path работает, а голый path или неверный job_id дают ошибку
    run2 = tmp_path / "run2"
    for jid in ("rec-1", "rec-2"):
        oj = run2 / "out" / jid
        oj.mkdir(parents=True)
        (oj / "run_meta.json").write_text(json.dumps({"duration_s": 1.0, "models": {}}), encoding="utf-8")
        for n in ("a", "b"):
            (oj / f"diar_{n}.json").write_text(json.dumps({"intervals": [{"start": 0.0, "end": 1.0, "cluster": 0}]}), encoding="utf-8")

    with pytest.raises(SystemExit):
        analyzer.main(["--run-dir", str(run2), "--existing-ref", str(ref_path)])
    with pytest.raises(SystemExit):
        analyzer.main(["--run-dir", str(run2), "--existing-ref", f"unknown={ref_path}"])
    rc2 = analyzer.main(["--run-dir", str(run2), "--existing-ref", f"rec-1={ref_path}"])
    assert rc2 == 0
    assert "existing_reference" in json.loads((run2 / "out" / "rec-1" / "metrics_anonymized.json").read_text())["diar_cluster_counts"]
    assert "existing_reference" not in json.loads((run2 / "out" / "rec-2" / "metrics_anonymized.json").read_text())["diar_cluster_counts"]


def test_write_audit_html_refuses_path_inside_git_repo_and_no_dead_normalize_word(tmp_path: Path):
    """CR-18 + CR-19: HTML-аудит отклоняется внутри Git-репозитория; мёртвый normalize_word удалён."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    wav = _write_pcm16_wav(tmp_path / "a.wav", [0] * 1600)
    with pytest.raises(ValueError, match="Git"):
        analyzer.write_audit_html(repo / "docs" / "audit.html", wav, [], [])
    assert not (repo / "docs" / "audit.html").exists()
    assert not hasattr(analyzer, "normalize_word")


# -------------------- colab_ensemble_worker.py --------------------

worker_mod = _load_script("colab_ensemble_worker")


def test_resolve_batch_jobs_from_manifest(tmp_path: Path):
    """CR-19: воркер использует единый формат пакета (--manifest -> out/<job_id>/)."""
    wav1 = _write_pcm16_wav(tmp_path / "a.wav", [0] * 16000)
    wav2 = _write_pcm16_wav(tmp_path / "b.wav", [0] * 8000)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "jobs": [
                    {"job_id": "rec-a", "audio_path": str(wav1), "expected_speakers": 3},
                    {"job_id": "rec-b", "audio_path": str(wav2), "expected_speakers": None},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_root = tmp_path / "out"
    batch_jobs = worker_mod.resolve_batch_jobs(manifest_path=manifest, out_root=out_root)
    assert [(j["job_id"], j["duration_s"], j["expected_speakers"], j["out_dir"]) for j in batch_jobs] == [
        ("rec-a", 1.0, 3, str(out_root / "rec-a")),
        ("rec-b", 0.5, None, str(out_root / "rec-b")),
    ]


def test_run_worker_batch_executes_model_major_and_isolates_failures(tmp_path: Path):
    """Каждая модель вызывается ровно один раз на всю пачку; сбой одной модели не ломает остальные."""
    wav1 = _write_pcm16_wav(tmp_path / "a.wav", [0] * 16000)
    wav2 = _write_pcm16_wav(tmp_path / "b.wav", [0] * 16000)
    out_root = tmp_path / "out"
    jobs = [
        {"job_id": "rec-a", "audio_path": str(wav1), "duration_s": 1.0, "expected_speakers": 2, "out_dir": str(out_root / "rec-a")},
        {"job_id": "rec-b", "audio_path": str(wav2), "duration_s": 1.0, "expected_speakers": 3, "out_dir": str(out_root / "rec-b")},
    ]

    invocations: list[tuple[str, list[str]]] = []

    def fake_executor(model_name: str, batch_jobs: list[dict[str, Any]], language: str) -> dict[str, dict[str, Any]]:
        invocations.append((model_name, [j["job_id"] for j in batch_jobs]))
        if model_name == "canary_1b_v2":
            raise RuntimeError("boom on canary")
        per_job = {}
        for j in batch_jobs:
            p = Path(j["out_dir"])
            p.mkdir(parents=True, exist_ok=True)
            fname = f"asr_{model_name}.json"
            (p / fname).write_text(json.dumps({"words": [], "meta": {"load_s": 1.5, "infer_s": 0.4}}), encoding="utf-8")
            per_job[j["job_id"]] = {"status": "ok", "install_s": 2.0, "load_s": 1.5, "infer_s": 0.4, "output_file": fname}
        return per_job

    ok_all = worker_mod.run_worker_batch(
        jobs=jobs,
        selected_models=["whisper_large_v3", "canary_1b_v2", "gigaam_v4_fp32"],
        language="ru",
        gpu_info={"gpu_name": "Tesla T4"},
        model_executor=fake_executor,
    )

    assert ok_all is False
    # Каждая модель вызвана ровно 1 раз со списком обеих записей (model-major!)
    assert invocations == [
        ("whisper_large_v3", ["rec-a", "rec-b"]),
        ("canary_1b_v2", ["rec-a", "rec-b"]),
        ("gigaam_v4_fp32", ["rec-a", "rec-b"]),
    ]
    meta_a = json.loads((out_root / "rec-a" / "run_meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((out_root / "rec-b" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta_a["models"]["whisper_large_v3"]["status"] == "ok"
    assert meta_a["models"]["canary_1b_v2"]["status"] == "error"
    assert "boom on canary" in meta_a["models"]["canary_1b_v2"]["error"]
    assert meta_b["models"]["gigaam_v4_fp32"]["status"] == "ok"


def test_split_audio_chunks_cuts_at_silence_and_preserves_exact_samples():
    import numpy as np

    sr = 16000
    # 200 с громкого сигнала с двумя тихими паузами на [75..76] с и [155..156] с
    samples = np.full(200 * sr, 0.4, dtype=np.float32)
    samples[75 * sr : 76 * sr] = 0.0
    samples[155 * sr : 156 * sr] = 0.0

    chunks = worker_mod.split_audio_chunks(samples, sr, target_s=80.0, min_s=65.0, max_s=95.0)
    assert len(chunks) == 3
    assert 74.9 <= chunks[0][1] <= 76.1
    assert 154.9 <= chunks[1][1] <= 156.1
    assert all((e - s) <= 95.01 for s, e, _ in chunks)
    reconstructed = np.concatenate([arr for _, _, arr in chunks])
    assert np.array_equal(reconstructed, samples)


def test_tokens_to_words_handles_with_and_without_end_timestamps():
    # С end_timestamps (Canary)
    w_end = worker_mod.tokens_to_words(
        tokens=[" При", "вет", " мир"],
        timestamps=[0.1, 0.3, 0.8],
        end_timestamps=[0.25, 0.55, 1.2],
        seg_start=10.0,
        seg_end=12.0,
    )
    assert w_end == [
        {"start": 10.1, "end": 10.55, "text": "Привет"},
        {"start": 10.8, "end": 11.2, "text": "мир"},
    ]
    # Без end_timestamps (GigaAM)
    w_no_end = worker_mod.tokens_to_words(
        tokens=[" При", "вет", " мир"],
        timestamps=[0.1, 0.3, 0.8],
        end_timestamps=None,
        seg_start=10.0,
        seg_end=12.0,
    )
    assert w_no_end == [
        {"start": 10.1, "end": 10.8, "text": "Привет"},
        {"start": 10.8, "end": 12.0, "text": "мир"},
    ]
    # Пустой вход и расхождение длин возвращают пустой список
    assert worker_mod.tokens_to_words([], [], None, 0.0, 1.0) == []
    assert worker_mod.tokens_to_words(["а", "б"], [0.1], None, 0.0, 1.0) == []


def test_worker_subscripts_guard_t4_vram_and_use_offline_nemotron():
    # Все встроенные субскрипты и сгенерированный launcher синтаксически валидны
    for attr in (
        "SUBSCRIPT_WHISPER",
        "SUBSCRIPT_ONNX_ASR",
        "SUBSCRIPT_QWEN",
        "SUBSCRIPT_DIARIZEN",
        "SUBSCRIPT_NEMOTRON_DIAR",
        "SUBSCRIPT_SENKO",
    ):
        compile(getattr(worker_mod, attr), attr, "exec")
    launcher = runner._build_remote_launcher(
        models="all",
        language="ru",
        reassemble_plan={"/content/input_a.pcm16.wav": ["/content/input_a.pcm16.wav.part000"]},
    )
    compile(launcher, "_launcher.py", "exec")

    # Nemotron-3 offline сам режет длинное аудио на 30.4с чанки — стриминг-ветка не нужна
    assert "is_streaming=True" not in worker_mod.SUBSCRIPT_NEMOTRON_DIAR
    # CR-9: DiariZen не делает лишний второй проход oracle (VBxClustering игнорирует min/max_clusters)
    assert "intervals_oracle" not in worker_mod.SUBSCRIPT_DIARIZEN
    # CR-11: защита T4 от OOM проверена поведенчески, а не подстрокой
    assert worker_mod.diarizen_batch_sizes(15.0) == (8, 16)
    assert worker_mod.diarizen_batch_sizes(17.0) == (8, 16)
    assert worker_mod.diarizen_batch_sizes(17.1) == (32, 32)
    assert worker_mod.diarizen_batch_sizes(24.0) == (32, 32)
    assert worker_mod.diarizen_batch_sizes(None) == (32, 32)
    # Senko не тратит ~2 мин на лишний Numba warmup
    assert "warmup=False" in worker_mod.SUBSCRIPT_SENKO
    # ONNX-ASR не падает молча на CPU при наличии GPU (раздельные venv whisper и onnx_asr)
    assert "CUDAExecutionProvider недоступен" in worker_mod.SUBSCRIPT_ONNX_ASR
    worker_src = (BENCH_DIR / "colab_ensemble_worker.py").read_text(encoding="utf-8")
    assert '"asr_whisper"' in worker_src and '"asr_onnx"' in worker_src


def test_split_audio_chunks_never_exceeds_max_s_with_silence_at_edge():
    """CR-16: даже при тишине у самой границы max_s чанк строго не длиннее max_s."""
    import numpy as np

    sr = 16000
    samples = np.full(200 * sr, 0.4, dtype=np.float32)
    samples[int(94.9 * sr) : int(95.4 * sr)] = 0.0
    chunks = worker_mod.split_audio_chunks(samples, sr, target_s=80.0, min_s=65.0, max_s=95.0)
    assert all((e - s) <= 95.0 for s, e, _ in chunks)
    assert np.array_equal(np.concatenate([arr for _, _, arr in chunks]), samples)


def test_run_model_subscript_preserves_completed_and_continues_after_sigkill(tmp_path: Path):
    """CR-5 + CR-11: жёсткая смерть субпроцесса на r3 сохраняет r1/r2 и докатывает r4."""
    out_root = tmp_path / "out"
    scripts_dir = tmp_path / "scripts"
    jobs = [
        {"job_id": f"r{i}", "out_json": str(out_root / f"r{i}" / "asr.json")}
        for i in (1, 2, 3, 4)
    ]
    code = """
import json, os, signal, sys
from pathlib import Path

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
statuses = {}
def save():
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses), encoding="utf-8")
    os.replace(tmp, status_path)

for j in task["jobs"]:
    jid = j["job_id"]
    statuses[jid] = {"status": "running"}
    save()
    if jid == "r3":
        os.kill(os.getpid(), signal.SIGKILL)
    p = Path(j["out_json"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ok": jid}), encoding="utf-8")
    statuses[jid] = {"status": "ok", "output_file": p.name}
    save()
"""
    res = worker_mod._run_model_subscript(
        Path(sys.executable),
        tmp_path,
        "test_sigkill",
        code,
        {"jobs": jobs},
        install_s=1.25,
        scripts_dir=scripts_dir,
    )
    assert res["r1"]["status"] == "ok" and res["r1"]["install_s"] == 1.25
    assert res["r2"]["status"] == "ok"
    assert res["r3"]["status"] == "error"
    assert res["r4"]["status"] == "ok"
    assert (out_root / "r1" / "asr.json").is_file()
    assert (out_root / "r4" / "asr.json").is_file()

    # CR-23: timeout_s ограничивает общее время модели целиком, а не запускает оставшиеся записи заново
    import time as _time

    hang_code = """
import json, os, sys, time
from pathlib import Path
task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sp = Path(sys.argv[2])
st = {}
for j in task["jobs"]:
    st[j["job_id"]] = {"status": "running"}
    sp.write_text(json.dumps(st), encoding="utf-8")
    time.sleep(30)
"""
    t0 = _time.monotonic()
    hang_res = worker_mod._run_model_subscript(
        Path(sys.executable),
        tmp_path,
        "test_hang",
        hang_code,
        {"jobs": jobs},
        install_s=0.0,
        scripts_dir=scripts_dir,
        timeout_s=0.4,
    )
    elapsed = _time.monotonic() - t0
    assert elapsed < 1.5
    assert all(hang_res[f"r{i}"]["status"] == "error" for i in (1, 2, 3, 4))


def test_ensure_venv_cleans_up_on_install_failure_and_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CR-6: при сбое pip install недособранный venv удаляется и следующая попытка ставит пакеты заново."""
    monkeypatch.setattr(worker_mod, "VENV_ROOT", tmp_path / "venvs")
    calls: list[list[str]] = []
    fail_once = {"done": False}

    def fake_run_checked(cmd: list[str], **_kwargs: Any) -> None:
        calls.append(cmd)
        if cmd[1] == "venv":
            p = Path(cmd[-1]) / "bin"
            p.mkdir(parents=True, exist_ok=True)
            (p / "python").write_text("", encoding="utf-8")
        elif cmd[1] == "pip" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("network drop during pip install")

    monkeypatch.setattr(worker_mod, "run_checked", fake_run_checked)

    with pytest.raises(RuntimeError, match="network drop"):
        worker_mod.ensure_venv("uv", "asr_whisper_onnx", ["faster-whisper"])

    # Недособранный venv не считается готовым
    assert not (tmp_path / "venvs" / "asr_whisper_onnx" / ".ready").exists()

    # Повторный вызов заново создаёт venv и ставит пакеты, а третий — уже берёт готовый из кэша
    venv_dir, py_bin, _ = worker_mod.ensure_venv("uv", "asr_whisper_onnx", ["faster-whisper"])
    assert (venv_dir / ".ready").is_file()
    assert py_bin.is_file()
    calls_before_cached = len(calls)
    worker_mod.ensure_venv("uv", "asr_whisper_onnx", ["faster-whisper"])
    assert len(calls) == calls_before_cached


def test_run_worker_batch_packs_archive_incrementally_after_each_model(tmp_path: Path):
    """CR-2: после каждой модели архив results.tar.gz атомарно переупаковывается до запуска следующей."""
    wav1 = _write_pcm16_wav(tmp_path / "a.wav", [0] * 16000)
    out_root = tmp_path / "out"
    archive_path = tmp_path / "results.tar.gz"
    jobs = [
        {"job_id": "rec-a", "audio_path": str(wav1), "duration_s": 1.0, "expected_speakers": 2, "out_dir": str(out_root / "rec-a")}
    ]
    seen_archive_before_m2: list[str] = []

    def fake_executor(model_name: str, batch_jobs: list[dict[str, Any]], language: str) -> dict[str, dict[str, Any]]:
        if model_name == "m2" and archive_path.is_file():
            with tarfile.open(archive_path, "r:gz") as tf:
                seen_archive_before_m2.extend(tf.getnames())
        p = Path(batch_jobs[0]["out_dir"])
        p.mkdir(parents=True, exist_ok=True)
        (p / f"asr_{model_name}.json").write_text("{}", encoding="utf-8")
        return {"rec-a": {"status": "ok", "output_file": f"asr_{model_name}.json"}}

    ok = worker_mod.run_worker_batch(
        jobs=jobs,
        selected_models=["m1", "m2"],
        language="ru",
        gpu_info={"gpu_name": "Tesla T4"},
        model_executor=fake_executor,
        out_root=out_root,
        archive_path=archive_path,
    )
    assert ok is True
    assert "out/rec-a/asr_m1.json" in seen_archive_before_m2
    assert "out/rec-a/run_meta.json" in seen_archive_before_m2
    with tarfile.open(archive_path, "r:gz") as tf:
        final_names = tf.getnames()
    assert "out/rec-a/asr_m2.json" in final_names
