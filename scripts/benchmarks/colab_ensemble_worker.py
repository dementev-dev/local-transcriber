#!/usr/bin/env python3
"""GPU-воркер пакетного ансамбля ASR и разметки говорящих для Google Colab.

Запускается внутри Colab VM как один автономный файл. Для каждого семейства
моделей поднимает изолированный `uv`-venv и выполняет прогон в порядке
model-major: веса каждой модели загружаются один раз на сессию и последовательно
обрабатывают все записи пачки. Сбой одной модели или одной записи изолирован.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ALL_MODELS = [
    "whisper_large_v3",
    "canary_1b_v2",
    "gigaam_v4_fp32",
    "qwen3_asr_1_7b",
    "diarizen_wavlm_large",
    "nemotron3_diar_gpu",
    "senko_campp",
]

MODEL_OUTPUT_FILES: dict[str, str] = {
    "whisper_large_v3": "asr_whisper_large_v3.json",
    "canary_1b_v2": "asr_canary_1b_v2.json",
    "gigaam_v4_fp32": "asr_gigaam_v4_fp32.json",
    "qwen3_asr_1_7b": "asr_qwen3_1_7b.json",
    "diarizen_wavlm_large": "diar_diarizen_wavlm_large.json",
    "nemotron3_diar_gpu": "diar_nemotron3_gpu.json",
    "senko_campp": "diar_senko_campp.json",
}

VENV_ROOT = Path("/content/venvs")
SRC_ROOT = Path("/content/src")


def log(msg: str) -> None:
    print(f"[worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# -------------------- Чистые утилиты (единый источник правды) --------------------

def read_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate()), 3)


def resolve_batch_jobs(
    *,
    manifest_path: Path,
    out_root: Path,
) -> list[dict[str, Any]]:
    """Читает JSON-манифест пачки в единый список задач с каталогом out/<job_id>/."""
    out_root = out_root.resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw["jobs"] if isinstance(raw, dict) and "jobs" in raw else raw
    jobs: list[dict[str, Any]] = []
    for entry in entries:
        job_id = str(entry["job_id"])
        a_path = Path(str(entry["audio_path"])).resolve()
        exp = entry.get("expected_speakers")
        jobs.append(
            {
                "job_id": job_id,
                "audio_path": str(a_path),
                "duration_s": read_wav_duration(a_path),
                "expected_speakers": int(exp) if exp is not None else None,
                "out_dir": str(out_root / job_id),
            }
        )
    return jobs


def diarizen_batch_sizes(total_vram_gb: float | None) -> tuple[int, int]:
    """Возвращает (segmentation_batch_size, embedding_batch_size) с защитой T4 (15 ГБ) от OOM."""
    # На 15 ГБ Tesla T4 batch_size=32 давал 11.2 ГБ уже на 5 мин; на 26 мин возможен OOM.
    if total_vram_gb is not None and total_vram_gb <= 17.0:
        return (8, 16)
    return (32, 32)


def pack_archive_atomic(out_root: Path, archive_path: Path) -> None:
    """Атомарно переупаковывает каталог out_root в tar.gz через временный файл и os.replace."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_name(archive_path.name + ".tmp")
    try:
        with tarfile.open(tmp_path, "w:gz") as tf:
            tf.add(out_root, arcname="out")
        os.replace(tmp_path, archive_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def split_audio_chunks(
    samples: Any,
    sample_rate: int,
    target_s: float = 80.0,
    min_s: float = 65.0,
    max_s: float = 95.0,
) -> list[tuple[float, float, Any]]:
    """Режет аудио по минимуму RMS в окне [min_s, max_s], строго не превышая max_s."""
    import numpy as np

    total = len(samples)
    chunks: list[tuple[float, float, Any]] = []
    pos = 0
    win = max(1, int(0.3 * sample_rate))
    hop = max(1, int(0.1 * sample_rate))
    max_samples = int(max_s * sample_rate)
    while pos < total:
        remaining = total - pos
        if remaining <= max_samples:
            chunks.append((pos / sample_rate, total / sample_rate, samples[pos:total]))
            break
        lo = pos + int(min_s * sample_rate)
        # Учитываем смещение +win//2 в best_cut, чтобы длина чанка не выходила за max_s.
        hi = min(total - win, pos + max_samples - win // 2)
        best_cut = min(total, pos + int(target_s * sample_rate), pos + max_samples)
        if hi >= lo:
            best_rms = float("inf")
            for c in range(lo, hi + 1, hop):
                seg = samples[c : c + win]
                rms = float(np.sqrt(np.mean(seg * seg)))
                if rms < best_rms:
                    best_rms = rms
                    best_cut = c + win // 2
        chunks.append((pos / sample_rate, best_cut / sample_rate, samples[pos:best_cut]))
        pos = best_cut
    return chunks


def tokens_to_words(
    tokens: Sequence[str],
    timestamps: Sequence[float],
    end_timestamps: Sequence[float] | None,
    seg_start: float,
    seg_end: float,
) -> list[dict[str, Any]]:
    """Группирует подслова ONNX-ASR с таймкодами в слова с временной привязкой."""
    if not tokens or not timestamps or len(tokens) != len(timestamps):
        return []
    has_ends = end_timestamps is not None and len(end_timestamps) == len(tokens)
    grouped: list[tuple[float, float | None, str]] = []
    cur_start = float(timestamps[0])
    cur_end: float | None = None
    cur_toks: list[str] = []
    for idx, (tok, ts) in enumerate(zip(tokens, timestamps, strict=True)):
        ets = float(end_timestamps[idx]) if has_ends and end_timestamps is not None else None
        if tok[:1].isspace() and cur_toks:
            grouped.append((cur_start, cur_end, "".join(cur_toks).strip()))
            cur_start = float(ts)
            cur_end = ets
            cur_toks = []
        cur_toks.append(tok)
        if ets is not None:
            cur_end = ets
    if cur_toks:
        grouped.append((cur_start, cur_end, "".join(cur_toks).strip()))

    words: list[dict[str, Any]] = []
    for idx, (rel_s, rel_e, txt) in enumerate(grouped):
        if not txt:
            continue
        w_start = min(seg_end, max(seg_start, seg_start + rel_s))
        if rel_e is not None and rel_e >= rel_s:
            w_end = min(seg_end, max(w_start, seg_start + rel_e))
        else:
            next_s = next((c_s for c_s, _, _ in grouped[idx + 1 :] if c_s > rel_s), None)
            w_end = max(w_start, min(seg_end, seg_start + next_s) if next_s is not None else seg_end)
        words.append({"start": round(w_start, 3), "end": round(w_end, 3), "text": txt})
    return words


# -------------------- Внутренние batch-субскрипты моделей --------------------

SUBSCRIPT_WHISPER = """
import ctypes, gc, glob, json, os, sys, time
from pathlib import Path
import soundfile as sf

# Предзагрузка CUDA 12 библиотек для CTranslate2 (в Colab системно стоит CUDA 13)
for pat in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"):
    for so in sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/lib/{pat}")):
        try:
            ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

from faster_whisper import WhisperModel

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
language = task["language"]

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

t0 = time.monotonic()
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
load_s = round(time.monotonic() - t0, 2)
print(f"loaded whisper large-v3 in {load_s}s", flush=True)

statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        # Читаем WAV через soundfile, обходя несовместимость faster-whisper 1.2.1 с PyAV 19.
        audio, sr = sf.read(job["audio_path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == 16000, f"Ожидалось 16 кГц, получено {sr}"
        t1 = time.monotonic()
        segments_iter, info = model.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        segments, words = [], []
        for seg in segments_iter:
            segments.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip()})
            if seg.words:
                for w in seg.words:
                    txt = (w.word or "").strip()
                    if txt:
                        words.append({
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                            "text": txt,
                            "prob": round(float(w.probability), 4),
                        })
        infer_s = round(time.monotonic() - t1, 2)
        result = {
            "model": "Systran/faster-whisper-large-v3",
            "compute_type": "float16",
            "duration": round(float(info.duration), 3),
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "text": " ".join(s["text"] for s in segments if s["text"]),
            "segments": segments,
            "words": words,
            "meta": {"load_s": load_s, "infer_s": infer_s, "word_count": len(words), "segment_count": len(segments)},
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s words={len(words)} segments={len(segments)}", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
"""

SUBSCRIPT_ONNX_ASR = """
import ctypes, gc, glob, json, os, shutil, sys, time
from pathlib import Path

# Предзагрузка CUDA 12 библиотек для onnxruntime-gpu (в Colab системно стоит CUDA 13)
for pat in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"):
    for so in sorted(glob.glob(f"{sys.prefix}/lib/python*/site-packages/nvidia/*/lib/{pat}")):
        try:
            ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

import onnxruntime as ort
import onnx_asr
import soundfile as sf

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
worker_dir = str(Path(task["worker_file"]).parent)
if worker_dir not in sys.path:
    sys.path.insert(0, worker_dir)
from colab_ensemble_worker import tokens_to_words

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

model_id = task["model_id"]
language = task["language"]

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print(f"preload_dlls warn: {e}", flush=True)

avail = ort.get_available_providers()
if shutil.which("nvidia-smi") and "CUDAExecutionProvider" not in avail:
    raise RuntimeError(
        f"CUDAExecutionProvider недоступен в onnxruntime (avail={avail}); "
        "отказ от медленного CPU-фолбэка на GPU-машине"
    )
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
print(f"model={model_id} providers={providers}", flush=True)

t0 = time.monotonic()
# ORT >= 1.32 отклоняет внешние .onnx.data через симлинки HF-кеша;
# локальный каталог (path=...) скачивает веса плоско.
local_model_dir = Path("/content/models") / model_id.replace("/", "_")
local_model_dir.parent.mkdir(parents=True, exist_ok=True)
load_kwargs = {"quantization": None, "providers": providers}
if "canary" in model_id:
    load_kwargs["path"] = str(local_model_dir)
asr = onnx_asr.load_model(model_id, **load_kwargs)
vad = onnx_asr.load_vad("silero", providers=providers)
pipe = asr.with_vad(vad).with_timestamps()
load_s = round(time.monotonic() - t0, 2)
print(f"loaded {model_id} in {load_s}s", flush=True)

statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        audio, sr = sf.read(job["audio_path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration = len(audio) / float(sr)
        t1 = time.monotonic()
        segments, words = [], []
        for seg in pipe.recognize(audio, sample_rate=sr, language=language):
            s_start = max(0.0, float(seg.start))
            s_end = max(s_start, float(seg.end))
            if s_end <= s_start:
                continue
            segments.append({"start": round(s_start, 3), "end": round(s_end, 3), "text": (seg.text or "").strip()})
            words.extend(
                tokens_to_words(
                    getattr(seg, "tokens", None) or [],
                    getattr(seg, "timestamps", None) or [],
                    getattr(seg, "end_timestamps", None),
                    s_start,
                    s_end,
                )
            )
        infer_s = round(time.monotonic() - t1, 2)
        result = {
            "model": f"onnx-asr/{model_id} (fp32)",
            "providers": providers,
            "duration": round(duration, 3),
            "language": language,
            "text": " ".join(s["text"] for s in segments if s["text"]),
            "segments": segments,
            "words": words,
            "meta": {"load_s": load_s, "infer_s": infer_s, "word_count": len(words), "segment_count": len(segments)},
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s words={len(words)} segments={len(segments)}", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
"""

SUBSCRIPT_QWEN = """
import gc, json, os, sys, tempfile, time
from pathlib import Path
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
worker_dir = str(Path(task["worker_file"]).parent)
if worker_dir not in sys.path:
    sys.path.insert(0, worker_dir)
from colab_ensemble_worker import split_audio_chunks

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

lang_map = {"ru": "Russian", "en": "English"}
qwen_lang = lang_map.get(task["language"].lower(), None)

t0 = time.monotonic()
use_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=use_dtype,
    device_map="cuda:0",
    max_inference_batch_size=4,
    max_new_tokens=2048,
    forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
    forced_aligner_kwargs=dict(dtype=use_dtype, device_map="cuda:0"),
)
load_s = round(time.monotonic() - t0, 2)
print(f"loaded Qwen3-ASR-1.7B + ForcedAligner ({use_dtype}) in {load_s}s", flush=True)

statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        audio, sr = sf.read(job["audio_path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration = len(audio) / float(sr)
        chunks = split_audio_chunks(audio, sr)
        print(f"  [{jid}] duration={duration:.1f}s chunks={len(chunks)}", flush=True)
        t1 = time.monotonic()
        segments, words = [], []
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, (c_start, c_end, c_samples) in enumerate(chunks):
                c_wav = str(Path(tmpdir) / f"chunk_{idx}.wav")
                sf.write(c_wav, c_samples, sr, subtype="PCM_16")
                res_list = model.transcribe(
                    audio=[c_wav],
                    language=[qwen_lang] if qwen_lang else None,
                    return_time_stamps=True,
                )
                r = res_list[0]
                segments.append({"start": round(c_start, 3), "end": round(c_end, 3), "text": (r.text or "").strip()})
                ts_items = getattr(r, "time_stamps", None) or []
                for item in ts_items:
                    t_txt = str(getattr(item, "text", "")).strip()
                    w_s = float(getattr(item, "start_time", 0.0)) + c_start
                    w_e = float(getattr(item, "end_time", w_s)) + c_start
                    if t_txt:
                        words.append({"start": round(w_s, 3), "end": round(max(w_s, w_e), 3), "text": t_txt})
        infer_s = round(time.monotonic() - t1, 2)
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        result = {
            "model": "Qwen/Qwen3-ASR-1.7B + Qwen/Qwen3-ForcedAligner-0.6B",
            "dtype": str(use_dtype),
            "duration": round(duration, 3),
            "language": qwen_lang or task["language"],
            "text": " ".join(s["text"] for s in segments if s["text"]),
            "segments": segments,
            "words": words,
            "meta": {"load_s": load_s, "infer_s": infer_s, "chunks": len(chunks), "word_count": len(words), "peak_vram_mb": peak_mb},
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s words={len(words)} peak_vram={peak_mb}MB", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""

SUBSCRIPT_DIARIZEN = """
import gc, json, os, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio

# Совместимость со старым кодом pyannote/speechbrain при NumPy 2.x и torchaudio>=2.9
if not hasattr(np, "NaN"):
    np.NaN = np.nan

if not hasattr(torchaudio, "AudioMetaData"):
    @dataclass
    class _AudioMetaData:
        sample_rate: int
        num_frames: int
        num_channels: int
        bits_per_sample: int = 16
        encoding: str = "PCM_S"
    torchaudio.AudioMetaData = _AudioMetaData

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda backend: None

def _safe_ta_info(filepath, *args, **kwargs):
    info = sf.info(str(filepath))
    return torchaudio.AudioMetaData(int(info.samplerate), int(info.frames), int(info.channels))

def _safe_ta_load(filepath, frame_offset=0, num_frames=-1, *args, **kwargs):
    frames = num_frames if num_frames is not None and num_frames > 0 else -1
    data, sr = sf.read(str(filepath), start=int(frame_offset or 0), frames=frames, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), int(sr)

torchaudio.info = _safe_ta_info
torchaudio.load = _safe_ta_load

from diarizen.pipelines.inference import DiariZenPipeline

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
worker_dir = str(Path(task["worker_file"]).parent)
if worker_dir not in sys.path:
    sys.path.insert(0, worker_dir)
from colab_ensemble_worker import diarizen_batch_sizes

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

def annotation_to_intervals(ann):
    spk_map = {}
    intervals = []
    for turn, _, speaker in sorted(ann.itertracks(yield_label=True), key=lambda x: (x[0].start, x[0].end, str(x[2]))):
        s, e = round(float(turn.start), 3), round(float(turn.end), 3)
        if e <= s:
            continue
        cid = spk_map.setdefault(str(speaker), len(spk_map))
        intervals.append({"start": s, "end": e, "cluster": cid})
    return intervals

t0 = time.monotonic()
pipe = DiariZenPipeline.from_pretrained("BUT-FIT/diarizen-wavlm-large-s80-md-v2")
total_gb = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if torch.cuda.is_available()
    else None
)
pipe.segmentation_batch_size, pipe.embedding_batch_size = diarizen_batch_sizes(total_gb)
load_s = round(time.monotonic() - t0, 2)
print(
    f"loaded DiariZen in {load_s}s (seg_bs={pipe.segmentation_batch_size}, emb_bs={pipe.embedding_batch_size})",
    flush=True,
)

# VBxClustering в diarizen-wavlm-large-s80-md-v2 игнорирует min_clusters/max_clusters —
# второй oracle-проход не фиксирует число говорящих и удваивает время GPU, поэтому выполняем один проход.
statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        t1 = time.monotonic()
        ann_auto = pipe(job["audio_path"], sess_name=jid)
        infer_s = round(time.monotonic() - t1, 2)
        intervals_auto = annotation_to_intervals(ann_auto)
        rttm_auto = ann_auto.to_rttm()
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        result = {
            "model": "BUT-FIT/diarizen-wavlm-large-s80-md-v2",
            "cluster_count": len({iv["cluster"] for iv in intervals_auto}),
            "intervals": intervals_auto,
            "rttm": rttm_auto,
            "meta": {
                "load_s": load_s,
                "infer_s": infer_s,
                "expected_speakers": job.get("expected_speakers"),
                "seg_batch_size": pipe.segmentation_batch_size,
                "peak_vram_mb": peak_mb,
            },
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s clusters={result['cluster_count']} segments={len(intervals_auto)} peak_vram={peak_mb}MB", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""

SUBSCRIPT_NEMOTRON_DIAR = """
import gc, json, os, sys, time
from pathlib import Path
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])
model_id = "nvidia/Nemotron-3-Diarization"

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

t0 = time.monotonic()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForAudioFrameClassification.from_pretrained(model_id, device_map="auto")
model.eval()
load_s = round(time.monotonic() - t0, 2)
print(f"loaded {model_id} in {load_s}s (transformers {transformers.__version__})", flush=True)

statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        audio, sr = sf.read(job["audio_path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        # Offline-режим transformers сам режет запись любой длины на 30.4с чанки (chunk_length=340).
        t1 = time.monotonic()
        inputs = processor(audio, sampling_rate=sr).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            logits = model(**inputs).logits
        raw_segments = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
        infer_s = round(time.monotonic() - t1, 2)

        spk_map, intervals, rttm_lines = {}, [], []
        for seg in sorted(raw_segments, key=lambda x: (float(x["Start"]), float(x["End"]), str(x["Speaker"]))):
            s, e = round(float(seg["Start"]), 3), round(float(seg["End"]), 3)
            if e <= s:
                continue
            cid = spk_map.setdefault(str(seg["Speaker"]), len(spk_map))
            intervals.append({"start": s, "end": e, "cluster": cid})
            rttm_lines.append(f"SPEAKER {jid} 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{cid} <NA> <NA>")

        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        result = {
            "model": model_id,
            "mode": "offline",
            "transformers_version": transformers.__version__,
            "cluster_count": len({iv["cluster"] for iv in intervals}),
            "intervals": intervals,
            "rttm": "\\n".join(rttm_lines) + ("\\n" if rttm_lines else ""),
            "meta": {"load_s": load_s, "infer_s": infer_s, "peak_vram_mb": peak_mb},
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s clusters={result['cluster_count']} segments={len(intervals)} peak_vram={peak_mb}MB", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""

SUBSCRIPT_SENKO = """
import gc, json, os, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

if not hasattr(np, "NaN"):
    np.NaN = np.nan

try:
    import torchaudio
    if not hasattr(torchaudio, "AudioMetaData"):
        @dataclass
        class _AudioMetaData:
            sample_rate: int
            num_frames: int
            num_channels: int
            bits_per_sample: int = 16
            encoding: str = "PCM_S"
        torchaudio.AudioMetaData = _AudioMetaData
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda backend: None
    def _safe_ta_info(filepath, *args, **kwargs):
        info = sf.info(str(filepath))
        return torchaudio.AudioMetaData(int(info.samplerate), int(info.frames), int(info.channels))
    def _safe_ta_load(filepath, frame_offset=0, num_frames=-1, *args, **kwargs):
        frames = num_frames if num_frames is not None and num_frames > 0 else -1
        data, sr = sf.read(str(filepath), start=int(frame_offset or 0), frames=frames, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)
    torchaudio.info = _safe_ta_info
    torchaudio.load = _safe_ta_load
except Exception:
    pass

# PyTorch 2.16 удалил torch.jit.load; подгружаем штатные eager-веса CAMPPlus из wheel Senko.
if not hasattr(torch.jit, "load"):
    from senko.camplusplus import CAMPPlus
    def _compat_jit_load(path, map_location=None):
        p = Path(str(path))
        pt_path = p.parent / "speech_campplus_sv_zh_en_16k-common_advanced" / "campplus_cn_en_common.pt"
        if not pt_path.is_file():
            cands = [c for c in p.parent.rglob("*.pt") if "jit" not in c.name.lower() and "traced" not in c.name.lower()]
            if not cands:
                raise FileNotFoundError(f"Не найдены eager-веса CAMPPlus рядом с {p}")
            pt_path = cands[0]
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        model.load_state_dict(torch.load(str(pt_path), map_location=map_location, weights_only=True))
        model.eval()
        return model.to(map_location) if map_location is not None else model
    torch.jit.load = _compat_jit_load

import senko

task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
status_path = Path(sys.argv[2])

def _save_status(statuses):
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(statuses, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)

t0 = time.monotonic()
vad_used = "pyannote"
try:
    diarizer = senko.Diarizer(device="cuda", vad="pyannote", warmup=False, quiet=False)
except Exception as e:
    print(f"pyannote VAD fallback to silero: {e}", flush=True)
    vad_used = "silero"
    diarizer = senko.Diarizer(device="cuda", vad="silero", warmup=False, quiet=False)
load_s = round(time.monotonic() - t0, 2)
print(f"loaded Senko ({vad_used} VAD) in {load_s}s", flush=True)

statuses = {}
for job in task["jobs"]:
    jid = job["job_id"]
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    statuses[jid] = {"status": "running", "load_s": load_s}
    _save_status(statuses)
    try:
        t1 = time.monotonic()
        res = diarizer.diarize(job["audio_path"], generate_colors=False)
        infer_s = round(time.monotonic() - t1, 2)
        merged = (res or {}).get("merged_segments", [])
        spk_map, intervals, rttm_lines = {}, [], []
        for seg in sorted(merged, key=lambda x: (float(x["start"]), float(x["end"]), str(x["speaker"]))):
            s, e = round(float(seg["start"]), 3), round(float(seg["end"]), 3)
            if e <= s:
                continue
            cid = spk_map.setdefault(str(seg["speaker"]), len(spk_map))
            intervals.append({"start": s, "end": e, "cluster": cid})
            rttm_lines.append(f"SPEAKER {jid} 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{cid} <NA> <NA>")
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
        result = {
            "model": f"senko (CAM++ + {vad_used} VAD)",
            "vad_used": vad_used,
            "cluster_count": len({iv["cluster"] for iv in intervals}),
            "intervals": intervals,
            "rttm": "\\n".join(rttm_lines) + ("\\n" if rttm_lines else ""),
            "meta": {"load_s": load_s, "infer_s": infer_s, "peak_vram_mb": peak_mb},
        }
        out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        statuses[jid] = {"status": "ok", "load_s": load_s, "infer_s": infer_s, "output_file": out_json.name}
        print(f"  [{jid}] OK infer={infer_s}s clusters={result['cluster_count']} segments={len(intervals)} peak_vram={peak_mb}MB", flush=True)
    except Exception as exc:
        statuses[jid] = {"status": "error", "load_s": load_s, "infer_s": None, "error": str(exc)[:2000]}
        print(f"  [{jid}] ERROR: {exc}", flush=True)
    _save_status(statuses)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""


# -------------------- Инфраструктура venv и model-major оркестрация --------------------

def run_checked(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, text=True, env=env, cwd=str(cwd) if cwd else None)


def ensure_uv() -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    log("Устанавливаю uv...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    if not Path(uv).is_file():
        raise RuntimeError("uv не найден после установки")
    return uv


def build_cuda_env(venv_dir: Path | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs: list[str] = []
    search_roots = [
        "/usr/local/lib/python*/dist-packages/nvidia/*/lib",
        "/usr/local/lib/python*/site-packages/nvidia/*/lib",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ]
    if venv_dir is not None:
        search_roots.insert(0, str(venv_dir / "lib/python*/site-packages/nvidia/*/lib"))
    for pattern in search_roots:
        for path in sorted(glob.glob(pattern)):
            if os.path.isdir(path) and path not in lib_dirs:
                lib_dirs.append(path)
    prev = env.get("LD_LIBRARY_PATH", "")
    if prev:
        lib_dirs.append(prev)
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update(extra)
    return env


def ensure_venv(
    uv: str,
    name: str,
    packages: list[str],
    extra_cmds: list[list[str]] | None = None,
    *,
    system_site_packages: bool = True,
) -> tuple[Path, Path, float]:
    venv_dir = VENV_ROOT / name
    py_bin = venv_dir / "bin" / "python"
    ready_marker = venv_dir / ".ready"
    t0 = time.monotonic()
    if ready_marker.is_file() and py_bin.is_file():
        return venv_dir, py_bin, 0.0

    # Недоустановленный venv удаляем полностью, чтобы соседние модели не подхватили сломанное окружение.
    if venv_dir.exists():
        shutil.rmtree(venv_dir, ignore_errors=True)
    VENV_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        venv_cmd = [uv, "venv"]
        if system_site_packages:
            venv_cmd.append("--system-site-packages")
        venv_cmd.append(str(venv_dir))
        run_checked(venv_cmd)
        if packages:
            run_checked([uv, "pip", "install", "--python", str(py_bin), *packages])
        if extra_cmds:
            for cmd in extra_cmds:
                resolved = [str(py_bin) if c == "__PY__" else c for c in cmd]
                run_checked(resolved)
        ready_marker.write_text("ok\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(venv_dir, ignore_errors=True)
        raise
    return venv_dir, py_bin, round(time.monotonic() - t0, 2)


def _capture_venv_metadata(uv: str, py_bin: Path, repo_dir: Path | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        res = subprocess.run(
            [uv, "pip", "freeze", "--python", str(py_bin)],
            check=False,
            text=True,
            capture_output=True,
        )
        if res.returncode == 0:
            meta["packages"] = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    except OSError:
        pass
    if repo_dir is not None and repo_dir.is_dir():
        try:
            rev = subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                check=False,
                text=True,
                capture_output=True,
            )
            if rev.returncode == 0:
                meta["git_head"] = rev.stdout.strip()
        except OSError:
            pass
    return meta


def _run_model_subscript(
    py_bin: Path,
    venv_dir: Path,
    model_name: str,
    code: str,
    task_payload: dict[str, Any],
    install_s: float,
    extra_env: dict[str, str] | None = None,
    *,
    scripts_dir: Path = Path("/content/scripts"),
    timeout_s: float | None = None,
) -> dict[str, dict[str, Any]]:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script_path = scripts_dir / f"run_{model_name}.py"
    task_path = scripts_dir / f"task_{model_name}.json"
    status_path = scripts_dir / f"status_{model_name}.json"
    script_path.write_text(textwrap.dedent(code).lstrip(), encoding="utf-8")

    env = build_cuda_env(venv_dir, extra=extra_env)
    pending_jobs: list[dict[str, Any]] = list(task_payload["jobs"])
    final_statuses: dict[str, dict[str, Any]] = {}
    deadline = (time.monotonic() + timeout_s) if (timeout_s is not None and timeout_s > 0) else None

    while pending_jobs:
        cur_timeout: float | None = None
        if deadline is not None:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                for job in pending_jobs:
                    final_statuses[job["job_id"]] = {
                        "status": "error",
                        "install_s": install_s,
                        "load_s": None,
                        "infer_s": None,
                        "error": f"timeout={timeout_s}s",
                    }
                break
            cur_timeout = remaining_s

        status_path.unlink(missing_ok=True)
        run_payload = {**task_payload, "jobs": pending_jobs}
        task_path.write_text(json.dumps(run_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        proc = subprocess.Popen(
            [str(py_bin), str(script_path), str(task_path), str(status_path)],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        timed_out = False
        timer: threading.Timer | None = None
        if cur_timeout is not None:
            def _kill_on_timeout(target_proc: subprocess.Popen[str] = proc) -> None:
                nonlocal timed_out
                timed_out = True
                try:
                    target_proc.kill()
                except OSError:
                    pass

            timer = threading.Timer(cur_timeout, _kill_on_timeout)
            timer.daemon = True
            timer.start()

        assert proc.stdout is not None
        tail_lines: list[str] = []
        try:
            for line in proc.stdout:
                print(f"  [{model_name}] {line}", end="", flush=True)
                tail_lines.append(line.rstrip())
                if len(tail_lines) > 30:
                    tail_lines.pop(0)
            rc = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()

        partial: dict[str, dict[str, Any]] = {}
        if status_path.is_file():
            try:
                partial = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                partial = {}

        tail = "\n".join(tail_lines[-20:])
        err_prefix = f"timeout={timeout_s}s" if timed_out else f"exit={rc}"
        crashed_during_job = False
        next_pending: list[dict[str, Any]] = []
        for job in pending_jobs:
            jid = job["job_id"]
            st = partial.get(jid)
            if st is not None and st.get("status") in {"ok", "error"}:
                st["install_s"] = install_s
                final_statuses[jid] = st
            elif st is not None and st.get("status") == "running":
                crashed_during_job = True
                final_statuses[jid] = {
                    "status": "error",
                    "install_s": install_s,
                    "load_s": st.get("load_s"),
                    "infer_s": None,
                    "error": f"{err_prefix}\n{tail}".strip()[:2000],
                }
            else:
                next_pending.append(job)

        if not next_pending:
            break
        if rc != 0 and crashed_during_job and not timed_out:
            # Изолируем жёсткий сбой (SIGKILL/OOM) одной записи и докатываем оставшиеся в пределах общего срока.
            pending_jobs = next_pending
            continue
        reason = (
            "модель завершилась с rc=0, но не вернула статус"
            if rc == 0
            else f"{err_prefix}\n{tail}".strip()
        )
        for job in next_pending:
            final_statuses[job["job_id"]] = {
                "status": "error",
                "install_s": install_s,
                "load_s": None,
                "infer_s": None,
                "error": reason[:2000],
            }
        break

    return final_statuses


def _make_colab_executor(
    uv: str,
    *,
    venv_versions: dict[str, dict[str, Any]] | None = None,
    model_timeout_s: float | None = None,
) -> Callable[[str, list[dict[str, Any]], str], dict[str, dict[str, Any]]]:
    """Создаёт боевой model-major исполнитель, кэширующий venv между моделями одного семейства."""
    venv_cache: dict[str, tuple[Path, Path, float]] = {}

    def get_family_venv(family: str) -> tuple[Path, Path, float]:
        if family in venv_cache:
            vd, pb, _ = venv_cache[family]
            return vd, pb, 0.0
        repo_dir: Path | None = None
        if family == "whisper":
            # Держим отдельно от onnx-asr: faster-whisper тянет CPU-пакет onnxruntime,
            # который в общем venv перезаписывает onnxruntime-gpu и лишает CUDAExecutionProvider.
            res = ensure_venv(
                uv,
                "asr_whisper",
                ["faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "soundfile"],
            )
        elif family == "onnx_asr":
            # Изолированный venv без --system-site-packages: гарантирует чистый onnxruntime-gpu.
            res = ensure_venv(
                uv,
                "asr_onnx",
                ["onnx-asr[gpu,hub]>=0.14", "onnxruntime-gpu", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "soundfile"],
                system_site_packages=False,
            )
        elif family == "qwen":
            res = ensure_venv(uv, "asr_qwen", ["qwen-asr", "soundfile"])
        elif family == "diarizen":
            repo = SRC_ROOT / "DiariZen"
            repo_dir = repo
            if not repo.exists():
                SRC_ROOT.mkdir(parents=True, exist_ok=True)
                run_checked(["git", "clone", "--depth", "1", "https://github.com/BUTSpeechFIT/DiariZen.git", str(repo)])
            res = ensure_venv(
                uv,
                "diar_diarizen",
                [
                    "einops", "toml", "soundfile", "scipy", "huggingface_hub", "joblib",
                    "pandas", "pyyaml", "tabulate", "tqdm", "accelerate",
                    "pyannote.core==5.0.0", "pyannote.database==5.1.3", "pyannote.metrics==3.2.1", "pyannote.pipeline==3.0.1",
                    "asteroid-filterbanks>=0.4", "lightning>=2.0.1", "torchmetrics>=0.11.0",
                    "omegaconf>=2.1,<3.0", "optuna>=3.1", "pytorch-metric-learning>=2.1.0",
                    "semver>=3.0.0", "speechbrain>=1.0.0", "torch-audiomentations>=0.11.0",
                    "tensorboardX>=2.6", "rich>=12.0.0", "setuptools<81", "onnxruntime-gpu",
                ],
                extra_cmds=[
                    [uv, "pip", "install", "--python", "__PY__", "--no-deps", "-e", str(repo / "pyannote-audio")],
                    [uv, "pip", "install", "--python", "__PY__", "--no-deps", "-e", str(repo)],
                ],
            )
        elif family == "nemotron":
            res = ensure_venv(
                uv,
                "diar_nemotron",
                ["git+https://github.com/huggingface/transformers", "accelerate", "librosa", "soundfile"],
            )
        elif family == "senko":
            # Изолируем без --system-site-packages, чтобы системный numba_cuda Colab не ломал numba 0.68.
            res = ensure_venv(
                uv,
                "diar_senko",
                [
                    "torch", "torchaudio", "scikit-learn", "umap-learn", "hdbscan", "numba",
                    "pyyaml", "soundfile", "termcolor", "psutil", "colour-science", "silero-vad",
                    "pyannote.core==5.0.0", "pyannote.database==5.1.3", "pyannote.metrics==3.2.1", "pyannote.pipeline==3.0.1",
                    "asteroid-filterbanks>=0.4", "lightning>=2.0.1", "torchmetrics>=0.11.0",
                    "omegaconf>=2.1,<3.0", "pytorch-metric-learning>=2.1.0", "semver>=3.0.0",
                    "einops", "speechbrain>=1.0.0", "tensorboardX>=2.6", "torch-audiomentations>=0.11.0",
                    "setuptools<81",
                ],
                extra_cmds=[
                    [uv, "pip", "install", "--python", "__PY__", "--no-deps", "pyannote-audio==3.4.0", "senko"],
                ],
                system_site_packages=False,
            )
        else:
            raise ValueError(f"Неизвестное семейство: {family}")
        venv_cache[family] = res
        if venv_versions is not None:
            venv_versions[family] = _capture_venv_metadata(uv, res[1], repo_dir=repo_dir)
        return res

    def execute(model_name: str, jobs: list[dict[str, Any]], language: str) -> dict[str, dict[str, Any]]:
        out_fname = MODEL_OUTPUT_FILES[model_name]
        payload: dict[str, Any] = {
            "language": language,
            "worker_file": str(Path(__file__).resolve()),
            "jobs": [
                {
                    "job_id": j["job_id"],
                    "audio_path": j["audio_path"],
                    "expected_speakers": j.get("expected_speakers"),
                    "out_json": str(Path(j["out_dir"]) / out_fname),
                }
                for j in jobs
            ],
        }
        if model_name == "whisper_large_v3":
            vd, pb, inst_s = get_family_venv("whisper")
            return _run_model_subscript(pb, vd, model_name, SUBSCRIPT_WHISPER, payload, inst_s, timeout_s=model_timeout_s)
        if model_name == "canary_1b_v2":
            vd, pb, inst_s = get_family_venv("onnx_asr")
            payload["model_id"] = "nemo-canary-1b-v2-timestamps"
            return _run_model_subscript(pb, vd, model_name, SUBSCRIPT_ONNX_ASR, payload, inst_s, timeout_s=model_timeout_s)
        if model_name == "gigaam_v4_fp32":
            vd, pb, inst_s = get_family_venv("onnx_asr")
            payload["model_id"] = "gigaam-v4-e2e-rnnt"
            return _run_model_subscript(pb, vd, model_name, SUBSCRIPT_ONNX_ASR, payload, inst_s, timeout_s=model_timeout_s)
        if model_name == "qwen3_asr_1_7b":
            vd, pb, inst_s = get_family_venv("qwen")
            return _run_model_subscript(pb, vd, model_name, SUBSCRIPT_QWEN, payload, inst_s, timeout_s=model_timeout_s)
        if model_name == "diarizen_wavlm_large":
            vd, pb, inst_s = get_family_venv("diarizen")
            return _run_model_subscript(
                pb, vd, model_name, SUBSCRIPT_DIARIZEN, payload, inst_s,
                extra_env={"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
                timeout_s=model_timeout_s,
            )
        if model_name == "nemotron3_diar_gpu":
            vd, pb, inst_s = get_family_venv("nemotron")
            return _run_model_subscript(pb, vd, model_name, SUBSCRIPT_NEMOTRON_DIAR, payload, inst_s, timeout_s=model_timeout_s)
        if model_name == "senko_campp":
            vd, pb, inst_s = get_family_venv("senko")
            return _run_model_subscript(
                pb, vd, model_name, SUBSCRIPT_SENKO, payload, inst_s,
                extra_env={"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
                timeout_s=model_timeout_s,
            )
        raise ValueError(f"Неизвестная модель: {model_name}")

    return execute


def run_worker_batch(
    *,
    jobs: list[dict[str, Any]],
    selected_models: Sequence[str],
    language: str,
    gpu_info: dict[str, Any],
    model_executor: Callable[[str, list[dict[str, Any]], str], dict[str, dict[str, Any]]],
    out_root: Path | None = None,
    archive_path: Path | None = None,
    venv_versions: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Исполняет все модели в порядке model-major, сохраняя run_meta.json и архив после каждой модели."""
    per_job_meta: dict[str, dict[str, Any]] = {}
    for j in jobs:
        out_dir = Path(j["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        per_job_meta[j["job_id"]] = {
            "job_id": j["job_id"],
            "duration_s": j["duration_s"],
            "language": language,
            "expected_speakers": j.get("expected_speakers"),
            "gpu_name": gpu_info.get("gpu_name"),
            "env": dict(gpu_info),
            "models": {},
        }

    for model_name in selected_models:
        log(f"=== Модель {model_name} ({len(jobs)} записей) ===")
        t0 = time.monotonic()
        try:
            per_job_statuses = model_executor(model_name, jobs, language)
            elapsed = round(time.monotonic() - t0, 2)
            for j in jobs:
                jid = j["job_id"]
                st = per_job_statuses.get(
                    jid,
                    {"status": "error", "error": f"модель {model_name} не вернула статус для {jid}"},
                )
                st.setdefault("total_s", elapsed)
                per_job_meta[jid]["models"][model_name] = st
        except Exception as exc:  # noqa: BLE001 — изоляция сбоя одной модели ансамбля
            log(f"[ERROR] {model_name}: {exc}")
            elapsed = round(time.monotonic() - t0, 2)
            for j in jobs:
                per_job_meta[j["job_id"]]["models"][model_name] = {
                    "status": "error",
                    "install_s": None,
                    "load_s": None,
                    "infer_s": None,
                    "total_s": elapsed,
                    "error": str(exc)[:2000],
                }
        # Сохраняем run_meta.json и атомарно обновляем архив после каждой модели (живучесть при обрыве).
        for j in jobs:
            if venv_versions:
                per_job_meta[j["job_id"]]["env"]["venvs"] = dict(venv_versions)
            (Path(j["out_dir"]) / "run_meta.json").write_text(
                json.dumps(per_job_meta[j["job_id"]], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if archive_path is not None and out_root is not None and out_root.exists():
            pack_archive_atomic(out_root, archive_path)
            log(f"[checkpoint] обновлён архив {archive_path} после {model_name}")

    all_ok = True
    for j in jobs:
        models_map = per_job_meta[j["job_id"]]["models"]
        ok_cnt = sum(1 for v in models_map.values() if v.get("status") == "ok")
        log(f"ИТОГО [{j['job_id']}]: {ok_cnt}/{len(selected_models)} моделей успешно.")
        if ok_cnt != len(selected_models):
            all_ok = False
    return all_ok


def _detect_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        info["nvidia_smi"] = smi.stdout.strip()
        info["gpu_name"] = smi.stdout.strip().split(",")[0].strip()
    except (subprocess.SubprocessError, OSError) as exc:
        info["nvidia_smi_error"] = str(exc)
    try:
        import torch  # type: ignore[import-not-found]

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
    except ImportError as exc:
        info["torch_error"] = str(exc)
    return info


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU воркер пакетного ансамбля ASR и диаризации.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--models", default="all")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--archive-path", type=Path, default=None)
    parser.add_argument("--model-timeout-s", type=float, default=None)
    args = parser.parse_args(argv)

    jobs = resolve_batch_jobs(manifest_path=args.manifest, out_root=args.out_dir)
    selected = (
        list(ALL_MODELS)
        if args.models.strip().lower() == "all"
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    unknown = [m for m in selected if m not in MODEL_OUTPUT_FILES]
    if unknown:
        parser.error(f"Неизвестные модели: {', '.join(unknown)}")

    total_dur = sum(j["duration_s"] for j in jobs)
    model_timeout_s = args.model_timeout_s if args.model_timeout_s is not None else max(2400.0, total_dur * 1.5)
    gpu_info = _detect_gpu_info()
    log(f"GPU info: {gpu_info}")
    log(f"Batch jobs={len(jobs)} total_dur={total_dur:.1f}s models={selected} timeout_per_model={model_timeout_s:.0f}s")

    uv = ensure_uv()
    venv_versions: dict[str, dict[str, Any]] = {}
    ok_all = run_worker_batch(
        jobs=jobs,
        selected_models=selected,
        language=args.language,
        gpu_info=gpu_info,
        model_executor=_make_colab_executor(uv, venv_versions=venv_versions, model_timeout_s=model_timeout_s),
        out_root=args.out_dir.resolve(),
        archive_path=args.archive_path.resolve() if args.archive_path is not None else None,
        venv_versions=venv_versions,
    )
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
