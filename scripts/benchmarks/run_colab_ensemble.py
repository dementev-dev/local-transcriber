#!/usr/bin/env python3
"""Локальный оркестратор пакетного прогона ансамбля моделей в Google Colab.

Подготавливает 16 кГц mono PCM16 WAV для всех записей пачки, фиксирует баланс CU
и список сессий до выделения GPU, прогоняет все записи на одной Colab VM в режиме
model-major (загрузка весов один раз на сессию), скачивает архив результатов
вне Git и гарантированно останавливает созданную сессию.

Внимание по данным: передавай в Colab только открытые или разрешённые для
облачной обработки записи; сырые аудио, тексты и HTML-аудит хранятся вне Git.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

WORKER_SCRIPT = Path(__file__).with_name("colab_ensemble_worker.py")
DEFAULT_OUT_ROOT = Path.home() / ".cache" / "local-transcriber" / "colab-bench" / "runs"
# Начинается с буквы/цифры: запрещает '.', '..', '-flag' и с fullmatch отклоняет '\n'.
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)")
# colab upload шлёт один base64 JSON PUT; 12 МБ raw ≈ 16 МБ JSON (ниже лимита прокси Colab ~32 МБ).
DEFAULT_MAX_UPLOAD_CHUNK_BYTES = 12 * 1024 * 1024
KNOWN_MODELS: tuple[str, ...] = (
    "whisper_large_v3",
    "canary_1b_v2",
    "gigaam_v4_fp32",
    "qwen3_asr_1_7b",
    "diarizen_wavlm_large",
    "nemotron3_diar_gpu",
    "senko_campp",
)
_CYR_TRANSLIT = str.maketrans(
    {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
        "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
        "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
        "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
        "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    }
)


@dataclass(frozen=True)
class AudioJob:
    """Единица пакетного прогона: локальное аудио и опциональные метаданные."""

    job_id: str
    audio_path: Path
    expected_speakers: int | None = None


class ColabClient(Protocol):
    """Узкий шов транспорта Google Colab CLI."""

    def sessions(self) -> tuple[int, str]: ...
    def usage(self) -> str: ...
    def new(self, session: str, gpu: str) -> int: ...
    def upload(self, session: str, local_path: Path, remote_path: str) -> None: ...
    def exec_file(self, session: str, local_script: Path) -> int: ...
    def download(self, session: str, remote_path: str, local_path: Path) -> int: ...
    def stop(self, session: str) -> int: ...


class CliColabClient:
    """Боевой адаптер поверх установленного `colab` CLI."""

    @staticmethod
    def _run(cmd: list[str], *, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, check=check, text=True, capture_output=capture)

    def sessions(self) -> tuple[int, str]:
        res = self._run(["colab", "sessions"], check=False)
        out = "\n".join(part for part in (res.stdout.strip(), res.stderr.strip()) if part)
        return (res.returncode, out)

    def usage(self) -> str:
        res = self._run(["colab", "usage"], check=False)
        return res.stdout or res.stderr

    def new(self, session: str, gpu: str) -> int:
        res = self._run(["colab", "new", "-s", session, "--gpu", gpu], check=False, capture=False)
        return res.returncode

    def upload(self, session: str, local_path: Path, remote_path: str) -> None:
        self._run(["colab", "upload", "-s", session, str(local_path), remote_path], check=True, capture=False)

    def exec_file(self, session: str, local_script: Path) -> int:
        res = self._run(
            ["colab", "exec", "-s", session, "--timeout", "0", "-f", str(local_script)],
            check=False,
            capture=False,
        )
        return res.returncode

    def download(self, session: str, remote_path: str, local_path: Path) -> int:
        res = self._run(
            ["colab", "download", "-s", session, remote_path, str(local_path)],
            check=False,
            capture=False,
        )
        return res.returncode

    def stop(self, session: str) -> int:
        res = self._run(["colab", "stop", "-s", session], check=False)
        out = (res.stdout + "\n" + res.stderr).strip()
        if out:
            print(out)
        return res.returncode


def parse_balance_cu(usage_text: str) -> float | None:
    match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", usage_text)
    return float(match.group(1)) if match else None


def _parse_session_entries(sessions_text: str) -> set[tuple[str, str]]:
    """Извлекает пары (name, endpoint) из вывода `colab sessions`, игнорируя служебные строки `[colab]`."""
    entries: set[tuple[str, str]] = set()
    for line in sessions_text.splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m and m.group(1).lower() != "colab":
            entries.add((m.group(1), m.group(2)))
    return entries


def _session_is_listed(sessions_text: str, session: str) -> bool:
    return any(name == session or ep == session for name, ep in _parse_session_entries(sessions_text))


def make_job_id(audio_path: Path, index: int = 0) -> str:
    """Строит безопасный ASCII job_id из имени файла с транслитерацией кириллицы."""
    translit = audio_path.stem.lower().translate(_CYR_TRANSLIT)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", translit).strip("._-")
    if slug and JOB_ID_RE.fullmatch(slug):
        return slug
    return f"audio-{index + 1}"


def ensure_pcm16_wav(src: Path, dst: Path) -> dict[str, Any]:
    """Гарантирует 16 кГц mono 16-bit PCM WAV с корректным RIFF/data заголовком."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_bytes = src.read_bytes()
    src_sha256 = hashlib.sha256(src_bytes).hexdigest()

    if src.suffix.lower() == ".wav" and len(src_bytes) >= 12 and src_bytes[:4] == b"RIFF" and src_bytes[8:12] == b"WAVE":
        riff_sz = struct.unpack("<I", src_bytes[4:8])[0]
        fmt_info: tuple[int, int, int, int] | None = None
        pcm_bytes: bytes | None = None
        streaming_header = riff_sz == 0xFFFFFFFF
        pos = 12
        while pos + 8 <= len(src_bytes):
            cid = src_bytes[pos : pos + 4]
            csz = struct.unpack("<I", src_bytes[pos + 4 : pos + 8])[0]
            body_start = pos + 8
            if cid == b"fmt " and csz >= 16 and body_start + 16 <= len(src_bytes):
                audio_fmt, nch, sr, _br, _ba, bps = struct.unpack(
                    "<HHIIHH", src_bytes[body_start : body_start + 16]
                )
                fmt_info = (audio_fmt, nch, sr, bps)
            elif cid == b"data":
                if csz == 0xFFFFFFFF or body_start + csz > len(src_bytes):
                    streaming_header = True
                    pcm_bytes = src_bytes[body_start:]
                else:
                    pcm_bytes = src_bytes[body_start : body_start + csz]
                break
            if csz == 0xFFFFFFFF:
                break
            pos = body_start + csz + (csz & 1)

        if fmt_info is not None and pcm_bytes is not None:
            audio_fmt, nch, sr, bps = fmt_info
            if nch == 1 and sr == 16000 and audio_fmt == 1 and bps == 16:
                usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
                if not streaming_header and usable == len(pcm_bytes):
                    shutil.copy2(src, dst)
                    return {
                        "source_sha256": src_sha256,
                        "pcm16_sha256": src_sha256,
                        "duration_s": round(usable / (2 * 16000), 4),
                        "converted": False,
                    }
                # Переписываем заголовок потокового/обрезанного WAV, чтобы wave.open читал реальную длительность.
                with wave.open(str(dst), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(pcm_bytes[:usable])
                dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
                return {
                    "source_sha256": src_sha256,
                    "pcm16_sha256": dst_sha,
                    "duration_s": round(usable / (2 * 16000), 4),
                    "converted": True,
                }
            if nch == 1 and sr == 16000 and audio_fmt == 3 and bps == 32:
                usable = len(pcm_bytes) - (len(pcm_bytes) % 4)
                floats = array.array("f")
                floats.frombytes(pcm_bytes[:usable])
                ints = array.array(
                    "h",
                    (max(-32768, min(32767, round(x * 32767.0))) for x in floats),
                )
                with wave.open(str(dst), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(ints.tobytes())
                dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
                return {
                    "source_sha256": src_sha256,
                    "pcm16_sha256": dst_sha,
                    "duration_s": round(len(ints) / 16000.0, 4),
                    "converted": True,
                }

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "Для конвертации входного файла не в формате 16 кГц mono WAV требуется ffmpeg"
        )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    with wave.open(str(dst), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    return {
        "source_sha256": src_sha256,
        "pcm16_sha256": dst_sha,
        "duration_s": round(dur, 4),
        "converted": True,
    }


def _validate_models(models: str) -> None:
    raw = models.strip()
    if raw.lower() == "all":
        return
    names = [m.strip() for m in raw.split(",") if m.strip()]
    if not names:
        raise ValueError("Список моделей (--models) пуст")
    unknown = [m for m in names if m not in KNOWN_MODELS]
    if unknown:
        raise ValueError(
            f"Неизвестные модели: {', '.join(unknown)}. Допустимы: all или {', '.join(KNOWN_MODELS)}"
        )


def _validate_jobs(jobs: Sequence[AudioJob], worker_script: Path) -> None:
    if not jobs:
        raise ValueError("Список записей для прогона пуст")
    if not worker_script.is_file():
        raise FileNotFoundError(f"Скрипт воркера не найден: {worker_script}")
    seen: set[str] = set()
    for job in jobs:
        if not JOB_ID_RE.fullmatch(job.job_id):
            raise ValueError(
                f"Недопустимый job_id {job.job_id!r} (нужно начинать с [A-Za-z0-9], далее [A-Za-z0-9._-])"
            )
        if job.job_id in seen:
            raise ValueError(f"Дублирующийся job_id: {job.job_id!r}")
        seen.add(job.job_id)
        if not job.audio_path.is_file():
            raise FileNotFoundError(f"Входной файл не найден: {job.audio_path}")


def _stop_session_reliably(
    colab: ColabClient,
    session: str,
    *,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Останавливает сессию с ретраями; подтверждением считается только `sessions` с rc=0 без имени."""
    for attempt in range(1, max_attempts + 1):
        rc = colab.stop(session)
        print(f"[cleanup attempt {attempt}] colab stop -s {session} (rc={rc})")
        s_rc, s_out = colab.sessions()
        if s_rc == 0 and not _session_is_listed(s_out, session):
            return True
        if s_rc != 0:
            print(f"[cleanup attempt {attempt}] не удалось проверить colab sessions (rc={s_rc}): {s_out[:200]}")
        if attempt < max_attempts:
            sleep_fn(2.0 * attempt)
    print(f"[WARNING] Сессия {session} всё ещё может быть активна! Проверь `colab sessions` вручную!")
    return False


def _upload_with_retry(
    colab: ColabClient,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            colab.upload(session, local_path, remote_path)
            return
        except (subprocess.SubprocessError, OSError) as exc:
            if attempt >= max_attempts:
                raise
            print(f"[upload retry {attempt}/{max_attempts}] {remote_path}: {exc}")
            sleep_fn(float(attempt))


def _download_with_retry(
    colab: ColabClient,
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    rc = 1
    for attempt in range(1, max_attempts + 1):
        rc = colab.download(session, remote_path, local_path)
        if rc == 0 and local_path.is_file():
            return 0
        if attempt < max_attempts:
            print(f"[download retry {attempt}/{max_attempts}] {remote_path} (rc={rc})")
            sleep_fn(float(attempt))
    return rc


def _fetch_sessions_with_retry(
    colab: ColabClient,
    *,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, str]:
    rc, out = 1, ""
    for attempt in range(1, max_attempts + 1):
        rc, out = colab.sessions()
        if rc == 0:
            return (0, out)
        if attempt < max_attempts:
            print(f"[sessions retry {attempt}/{max_attempts}] rc={rc}: {out[:160]}")
            sleep_fn(float(attempt))
    return (rc, out)


def _upload_with_chunking(
    colab: ColabClient,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    max_chunk_bytes: int,
    scratch_dir: Path,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Загружает файл целиком или частями .partNNN с повторами, возвращая список частей для склейки."""
    size = local_path.stat().st_size
    if size <= max_chunk_bytes:
        _upload_with_retry(colab, session, local_path, remote_path, sleep_fn=sleep_fn)
        return []

    parts: list[str] = []
    with local_path.open("rb") as src:
        idx = 0
        while True:
            chunk = src.read(max_chunk_bytes)
            if not chunk:
                break
            part_remote = f"{remote_path}.part{idx:03d}"
            part_local = scratch_dir / f"{local_path.name}.part{idx:03d}"
            try:
                part_local.write_bytes(chunk)
                _upload_with_retry(colab, session, part_local, part_remote, sleep_fn=sleep_fn)
            finally:
                part_local.unlink(missing_ok=True)
            parts.append(part_remote)
            idx += 1
    return parts


def _build_remote_launcher(
    *,
    models: str,
    language: str,
    reassemble_plan: dict[str, list[str]],
    remote_root: str = "/content",
) -> str:
    root = remote_root.rstrip("/")
    worker_args = [
        f"{root}/colab_ensemble_worker.py",
        "--manifest",
        f"{root}/batch_manifest.json",
        "--out-dir",
        f"{root}/out",
        "--models",
        models,
        "--language",
        language,
        "--archive-path",
        f"{root}/results.tar.gz",
    ]
    return (
        "import json, os, pathlib, subprocess, sys, tarfile, threading, time\n"
        f"root = pathlib.Path({root!r})\n"
        "(root / '_launcher_started.txt').write_text(f'{time.time():.3f}\\n', encoding='utf-8')\n"
        "hb_stop = threading.Event()\n"
        "def _write_hb():\n"
        "    tmp = root / '_launcher_heartbeat.txt.tmp'\n"
        "    tmp.write_text(f'{time.time():.3f}\\n', encoding='utf-8')\n"
        "    os.replace(tmp, root / '_launcher_heartbeat.txt')\n"
        "def _hb_loop():\n"
        "    while not hb_stop.wait(20.0):\n"
        "        try:\n"
        "            _write_hb()\n"
        "        except OSError:\n"
        "            pass\n"
        "_write_hb()\n"
        "threading.Thread(target=_hb_loop, daemon=True).start()\n"
        "rc = 1\n"
        "try:\n"
        f"    reassemble = {reassemble_plan!r}\n"
        "    for dst_str, part_list in reassemble.items():\n"
        "        dst = pathlib.Path(dst_str)\n"
        "        with dst.open('wb') as out_f:\n"
        "            for p_str in part_list:\n"
        "                p = pathlib.Path(p_str)\n"
        "                out_f.write(p.read_bytes())\n"
        "                p.unlink(missing_ok=True)\n"
        "        print(f'[launcher] reassembled {dst} ({dst.stat().st_size} bytes from {len(part_list)} parts)', flush=True)\n"
        f"    cmd = [sys.executable, *{worker_args!r}]\n"
        "    print('[launcher] running:', cmd, flush=True)\n"
        "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    assert p.stdout is not None\n"
        "    for line in p.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = p.wait()\n"
        "finally:\n"
        "    hb_stop.set()\n"
        "    try:\n"
        "        out_dir = root / 'out'\n"
        "        if out_dir.exists():\n"
        "            arc = root / 'results.tar.gz'\n"
        "            tmp_arc = root / 'results.tar.gz.tmp'\n"
        "            with tarfile.open(tmp_arc, 'w:gz') as tf:\n"
        "                tf.add(out_dir, arcname='out')\n"
        "            os.replace(tmp_arc, arc)\n"
        "            print(f'[launcher] packed {arc}', flush=True)\n"
        "    finally:\n"
        "        done_tmp = root / '_launcher_done.json.tmp'\n"
        "        done_tmp.write_text(json.dumps({'rc': rc}), encoding='utf-8')\n"
        "        os.replace(done_tmp, root / '_launcher_done.json')\n"
        "        print(f'[launcher] worker_rc={rc}', flush=True)\n"
        "sys.exit(rc)\n"
    )


def _await_launcher_after_disconnect(
    client: ColabClient,
    session_name: str,
    out_dir: Path,
    *,
    poll_s: float,
    max_wait_s: float,
    sleep_fn: Callable[[float], None],
    stale_hb_limit: int = 6,
) -> tuple[int | None, bool]:
    """Ждёт завершения лаунчера после обрыва websocket, различая сбой сети, незапуск и гибель ядра."""
    done_local = out_dir / "_launcher_done.json"
    started_local = out_dir / "_launcher_started.txt"
    hb_local = out_dir / "_launcher_heartbeat.txt"

    done_local.unlink(missing_ok=True)
    if client.download(session_name, "/content/_launcher_done.json", done_local) == 0 and done_local.is_file():
        return (int(json.loads(done_local.read_text(encoding="utf-8"))["rc"]), True)

    started_local.unlink(missing_ok=True)
    started_seen = client.download(session_name, "/content/_launcher_started.txt", started_local) == 0
    if started_seen:
        print(
            f"[colab] связь с exec потеряна, но лаунчер запущен на VM — жду /content/_launcher_done.json "
            f"(шаг {poll_s:.0f}s, предел {max_wait_s:.0f}s)...",
            flush=True,
        )

    waited = 0.0
    step = max(0.0, poll_s)
    online_not_started = 0
    last_hb: str | None = None
    stale_hb_polls = 0

    while waited < max_wait_s:
        s_rc, s_out = client.sessions()
        if s_rc == 0 and not _session_is_listed(s_out, session_name):
            print("[WARNING] сессия исчезла на сервере во время ожидания лаунчера", file=sys.stderr)
            return (None, False)

        if not started_seen:
            if s_rc == 0:
                online_not_started += 1
                if online_not_started >= 3:
                    return (None, False)
        elif s_rc == 0:
            hb_local.unlink(missing_ok=True)
            if client.download(session_name, "/content/_launcher_heartbeat.txt", hb_local) == 0 and hb_local.is_file():
                cur_hb = hb_local.read_text(encoding="utf-8").strip()
                if cur_hb == last_hb:
                    stale_hb_polls += 1
                else:
                    last_hb = cur_hb
                    stale_hb_polls = 0
            else:
                stale_hb_polls += 1
            if stale_hb_polls >= stale_hb_limit:
                print(
                    "[WARNING] пульс лаунчера не обновляется — вероятно, ядро перезапустилось; "
                    "завершаю ожидание и пробую забрать последний чекпоинт",
                    file=sys.stderr,
                )
                return (None, False)

        sleep_fn(step)
        waited += step if step > 0 else max_wait_s

        done_local.unlink(missing_ok=True)
        if client.download(session_name, "/content/_launcher_done.json", done_local) == 0 and done_local.is_file():
            rc = int(json.loads(done_local.read_text(encoding="utf-8"))["rc"])
            print(f"[colab] лаунчер завершился на VM с rc={rc}", flush=True)
            return (rc, True)
        if not started_seen:
            started_local.unlink(missing_ok=True)
            if client.download(session_name, "/content/_launcher_started.txt", started_local) == 0:
                started_seen = True
                online_not_started = 0
                print("[colab] связь восстановлена, лаунчер работает на VM — продолжаю ждать...", flush=True)
    return (None, False)


def run_batch(
    jobs: Sequence[AudioJob],
    *,
    out_dir: Path,
    gpu_priority: Sequence[str] = ("T4", "L4"),
    models: str = "all",
    language: str = "ru",
    colab: ColabClient | None = None,
    worker_script: Path = WORKER_SCRIPT,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_upload_chunk_bytes: int = DEFAULT_MAX_UPLOAD_CHUNK_BYTES,
    reconnect_poll_s: float = 30.0,
    reconnect_max_wait_s: float = 7200.0,
) -> dict[str, Any]:
    """Прогоняет пачку записей в одной Colab GPU-сессии с гарантированным освобождением VM."""
    _validate_jobs(jobs, worker_script)
    _validate_models(models)
    gpu_list = [g.strip().upper() for g in gpu_priority if g.strip()]
    if not gpu_list:
        raise ValueError("Список приоритета GPU пуст")
    if max_upload_chunk_bytes <= 0:
        raise ValueError("max_upload_chunk_bytes должен быть положительным")

    client = colab or CliColabClient()
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    prepared_jobs: list[dict[str, Any]] = []
    remote_manifest_jobs: list[dict[str, Any]] = []
    for job in jobs:
        pcm16_local = inputs_dir / f"{job.job_id}.pcm16.wav"
        info = ensure_pcm16_wav(job.audio_path.expanduser().resolve(), pcm16_local)
        # Jupyter Contents API PUT не создаёт родительские каталоги — грузим прямо в /content/.
        remote_audio = f"/content/input_{job.job_id}.pcm16.wav"
        print(
            f"[prep] id={job.job_id} dur={info['duration_s']}s "
            f"sha={str(info['pcm16_sha256'])[:16]}..."
        )
        prepared_jobs.append(
            {
                "job_id": job.job_id,
                "expected_speakers": job.expected_speakers,
                "local_pcm16": str(pcm16_local),
                "remote_audio": remote_audio,
                **info,
            }
        )
        remote_manifest_jobs.append(
            {
                "job_id": job.job_id,
                "audio_path": remote_audio,
                "expected_speakers": job.expected_speakers,
            }
        )

    batch_manifest_local = out_dir / "batch_manifest.json"
    batch_manifest_local.write_text(
        json.dumps({"jobs": remote_manifest_jobs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rc_before, sessions_before = _fetch_sessions_with_retry(client, sleep_fn=sleep_fn)
    before_entries = _parse_session_entries(sessions_before) if rc_before == 0 else set()
    usage_before = client.usage()
    bal_before = parse_balance_cu(usage_before)
    print(f"[before] colab sessions (rc={rc_before}):\n{sessions_before.strip()}")
    print(f"[before] colab usage:\n{usage_before.strip()}")

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    session_name = f"tr-ens-{ts}"
    t0 = time.monotonic()
    created = False
    gpu_used: str | None = None
    worker_rc: int | None = None
    download_ok = False
    error_message: str | None = None

    try:
        if rc_before != 0:
            raise RuntimeError(
                f"Не удалось получить исходный список `colab sessions` (rc={rc_before}); "
                "выделение GPU отменено, чтобы не перепутать чужие сессии с новыми"
            )
        for gpu in gpu_list:
            print(f"[colab] создаю сессию {session_name} с --gpu {gpu}...")
            if client.new(session_name, gpu) == 0:
                created = True
                gpu_used = gpu
                break
            # При таймауте colab new машина могла выделиться под [?]; проверяем до перебора GPU.
            rc_mid, sessions_mid = client.sessions()
            if rc_mid != 0:
                raise RuntimeError(
                    f"colab new --gpu {gpu} завершился с ошибкой, а проверка colab sessions не удалась "
                    f"(rc={rc_mid}); перебор GPU остановлен во избежание дублирования машин"
                )
            appeared = _parse_session_entries(sessions_mid) - before_entries
            if appeared:
                if any(name == session_name for name, _ep in appeared):
                    created = True
                appeared_str = ", ".join(f"[{n}] {ep}" for n, ep in sorted(appeared))
                for _n, ep in sorted(appeared):
                    print(f"[WARNING] Новая машина после неудачного colab new: colab stop -s {ep}", file=sys.stderr)
                raise RuntimeError(
                    f"colab new --gpu {gpu} завершился с ошибкой, но на сервере появились новые машины: "
                    f"{appeared_str}; перебор GPU остановлен"
                )
            print(f"[colab] GPU {gpu} недоступен, пробую следующий вариант...")
        if not created:
            raise RuntimeError(f"Не удалось выделить ни один GPU из {gpu_list}")

        print(f"[colab] загружаю {len(prepared_jobs)} аудио, манифест и скрипт воркера...")
        reassemble_plan: dict[str, list[str]] = {}
        for item in prepared_jobs:
            parts = _upload_with_chunking(
                client,
                session_name,
                Path(item["local_pcm16"]),
                item["remote_audio"],
                max_chunk_bytes=max_upload_chunk_bytes,
                scratch_dir=inputs_dir,
                sleep_fn=sleep_fn,
            )
            if parts:
                reassemble_plan[item["remote_audio"]] = parts
        _upload_with_retry(client, session_name, batch_manifest_local, "/content/batch_manifest.json", sleep_fn=sleep_fn)
        _upload_with_retry(client, session_name, worker_script, "/content/colab_ensemble_worker.py", sleep_fn=sleep_fn)

        launcher_local = out_dir / "_launcher.py"
        launcher_local.write_text(
            _build_remote_launcher(
                models=models,
                language=language,
                reassemble_plan=reassemble_plan,
            ),
            encoding="utf-8",
        )

        print("[colab] запускаю пакетный ансамбль на GPU...")
        worker_rc = client.exec_file(session_name, launcher_local)
        print(f"[colab] завершение colab exec: rc={worker_rc}")

        if worker_rc != 0:
            done_rc, done_confirmed = _await_launcher_after_disconnect(
                client,
                session_name,
                out_dir,
                poll_s=reconnect_poll_s,
                max_wait_s=reconnect_max_wait_s,
                sleep_fn=sleep_fn,
            )
            if done_confirmed and done_rc is not None:
                worker_rc = done_rc
            else:
                error_message = (
                    f"colab exec завершился с rc={worker_rc} без подтверждения _launcher_done.json; "
                    "пробую забрать последний промежуточный архив"
                )

        archive_local = out_dir / "results.tar.gz"
        print("[colab] скачиваю /content/results.tar.gz...")
        dl_rc = _download_with_retry(
            client, session_name, "/content/results.tar.gz", archive_local, sleep_fn=sleep_fn
        )
        if dl_rc == 0 and archive_local.is_file():
            with tarfile.open(archive_local, "r:gz") as tf:
                tf.extractall(out_dir, filter="data")
            download_ok = True
            print(f"[local] результаты распакованы в {out_dir / 'out'}")
        else:
            msg = f"Не удалось скачать /content/results.tar.gz (rc={dl_rc})"
            print(f"[WARNING] {msg}", file=sys.stderr)
            if error_message is None:
                error_message = msg
    except BaseException as exc:
        error_message = str(exc)
        raise
    finally:
        stop_confirmed = True
        if created:
            stop_confirmed = _stop_session_reliably(client, session_name, sleep_fn=sleep_fn)
        rc_after, sessions_after = client.sessions()
        usage_after = client.usage()
        bal_after = parse_balance_cu(usage_after)
        print(f"[after] colab sessions (rc={rc_after}):\n{sessions_after.strip()}")
        print(f"[after] colab usage:\n{usage_after.strip()}")

        session_still_listed: bool | None = (
            _session_is_listed(sessions_after, session_name) if rc_after == 0 else None
        )
        if created and (rc_after != 0 or session_still_listed is not False):
            stop_confirmed = False

        unexpected_sessions: list[str] = []
        if rc_before == 0 and rc_after == 0:
            diff = _parse_session_entries(sessions_after) - before_entries
            unexpected_sessions = sorted(f"[{n}] {ep}" for n, ep in diff)
            for n, ep in sorted(diff):
                print(
                    f"[WARNING] После прогона осталась новая сессия [{n}] {ep} — проверь и при необходимости останови: colab stop -s {ep}",
                    file=sys.stderr,
                )

        wall_s = round(time.monotonic() - t0, 2)
        cu_delta = (
            round(bal_before - bal_after, 4)
            if bal_before is not None and bal_after is not None
            else None
        )
        report = {
            "session_name": session_name,
            "gpu_priority": gpu_list,
            "gpu_used": gpu_used,
            "models_requested": models,
            "language": language,
            "jobs": [
                {
                    "job_id": item["job_id"],
                    "expected_speakers": item["expected_speakers"],
                    "duration_s": item["duration_s"],
                    "source_sha256": item["source_sha256"],
                    "pcm16_sha256": item["pcm16_sha256"],
                    "converted": item["converted"],
                }
                for item in prepared_jobs
            ],
            "wall_s": wall_s,
            "worker_rc": worker_rc,
            "download_ok": download_ok,
            "error": error_message,
            "balance_before_cu": bal_before,
            "balance_after_cu": bal_after,
            "cu_spent": cu_delta,
            "sessions_after_rc": rc_after,
            "session_still_listed": session_still_listed,
            "stop_confirmed": stop_confirmed,
            "unexpected_sessions": unexpected_sessions,
            "timestamp_utc": ts,
        }
        (out_dir / "orchestrator_meta.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"[done] wall={wall_s}s gpu={gpu_used} cu_before={bal_before} "
            f"cu_after={bal_after} cu_spent={cu_delta} stop_confirmed={stop_confirmed} out={out_dir}"
        )

    return report


def load_jobs_from_manifest(manifest_path: Path) -> list[AudioJob]:
    """Читает JSON-манифест пачки: `{"jobs": [{"id": ..., "audio": ..., "expected_speakers": ...}]}`."""
    manifest_path = manifest_path.expanduser().resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw["jobs"] if isinstance(raw, dict) and "jobs" in raw else raw
    if not isinstance(entries, list):
        raise TypeError("Манифест должен содержать список записей или ключ 'jobs'")
    jobs: list[AudioJob] = []
    for entry in entries:
        job_id = str(entry.get("job_id") or entry.get("id") or "").strip()
        audio_raw = entry.get("audio_path") or entry.get("audio")
        if not job_id or not audio_raw:
            raise ValueError(f"Запись манифеста должна содержать id/job_id и audio/audio_path: {entry}")
        audio_path = Path(str(audio_raw)).expanduser()
        if not audio_path.is_absolute():
            audio_path = (manifest_path.parent / audio_path).resolve()
        exp = entry.get("expected_speakers")
        jobs.append(
            AudioJob(
                job_id=job_id,
                audio_path=audio_path,
                expected_speakers=int(exp) if exp is not None else None,
            )
        )
    return jobs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Пакетный запуск ансамбля ASR и диаризации в Google Colab с гарантированным освобождением GPU. "
            "Передавай в облако только открытые или разрешённые записи."
        )
    )
    parser.add_argument(
        "--audio",
        action="append",
        type=Path,
        default=None,
        help="Путь к локальному аудио/видео (можно указывать несколько раз).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSON-манифест пачки записей (id, audio, expected_speakers).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Короткое имя прогона (по умолчанию по имени файла/манифеста и UTC-метке).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Локальный каталог результатов (вне Git).",
    )
    parser.add_argument(
        "--gpu",
        default="T4,L4",
        help="Приоритет GPU через запятую при 503 (по умолчанию T4,L4).",
    )
    parser.add_argument(
        "--expected-speakers",
        type=int,
        default=None,
        help="Ожидаемое число говорящих (сохраняется в метаданных прогона; применяется к записям из --audio).",
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Список моделей через запятую или 'all'.",
    )
    parser.add_argument(
        "--language",
        default="ru",
        help="Код языка для ASR (по умолчанию ru).",
    )
    args = parser.parse_args(argv)

    if bool(args.audio) == bool(args.manifest):
        parser.error("Укажи либо --audio (один или несколько раз), либо --manifest")

    if args.manifest is not None:
        jobs = load_jobs_from_manifest(args.manifest)
        default_stem = args.manifest.stem
    else:
        assert args.audio is not None
        jobs = [
            AudioJob(
                job_id=make_job_id(p, idx),
                audio_path=p,
                expected_speakers=args.expected_speakers,
            )
            for idx, p in enumerate(args.audio)
        ]
        default_stem = jobs[0].job_id if len(jobs) == 1 else f"batch-{len(jobs)}"

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"{default_stem}-{ts}"
    out_dir = (args.out_dir or (DEFAULT_OUT_ROOT / run_name)).expanduser().resolve()
    gpu_priority = [g.strip().upper() for g in args.gpu.split(",") if g.strip()]

    report = run_batch(
        jobs,
        out_dir=out_dir,
        gpu_priority=gpu_priority,
        models=args.models,
        language=args.language,
    )
    ok = (
        report["worker_rc"] == 0
        and report["download_ok"]
        and report["stop_confirmed"]
        and not report["unexpected_sessions"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
