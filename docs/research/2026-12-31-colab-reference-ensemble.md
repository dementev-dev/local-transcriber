# Облачный ансамбль опорной разметки в Google Colab

Исследование проверяет воспроизводимый стек из 7 открытых моделей (4 распознавания речи + 3 разметки говорящих) на бюджетной GPU Tesla T4 в Google Colab, чтобы строить независимую опорную разметку и компактный слуховой аудит расхождений.

## Что показал пилот (`source-01-fragment`, 300 с, 3 говорящих)

Условия замера: Google Colab `Tesla T4` (15 ГБ VRAM), декабрь 2026 (`Python 3.13.18`, `CUDA 13.0`, `PyTorch 2.14.1+cu130` системно / `2.16.0` в изолированных venv, `google-colab-cli 0.8.1`). Все 7 моделей скачались без `HF_TOKEN`. Суммарный расход трёх проходов отладки и финального пилота: `0,48 CU` (`1000,00 → 999,52 CU`), активных сессий после завершения — `0`.

### Разметка говорящих

Все три облачные модели автоматически нашли ровно `3` голосовых кластера (при ожидаемых `3`).

| Пара (`ref \ hyp`) | DER (`collar=0.25s`) | DER (`collar=0.0s`) | Путаница (`0.25s`) | Чистота (`0.25s`) |
|---|---:|---:|---:|---:|
| `DiariZen WavLM-Large v2` → `Nemotron-3 GPU` | **1,3%** | 3,5% | **0,0%** | 99,0% |
| `Nemotron-3 GPU` → `DiariZen WavLM-Large v2` | **0,2%** | 3,6% | **0,0%** | 99,9% |
| `DiariZen WavLM-Large v2` → `Senko CAM++` | 8,0% | 17,2% | 0,5% | 94,9% |
| `Nemotron-3 GPU` → `Senko CAM++` | 7,6% | 18,4% | 0,5% | 95,3% |
| `existing_reference` → `DiariZen` / `Nemotron-3` / `Senko` | **24,1–27,5%** | 27,8–33,2% | **18,8–19,3%** | 74,1–76,5% |

Пословное сведение на словах с временной привязкой (`asr_gigaam_v4_fp32`, `779` слов, из них `738` в консенсусе) по правилам [ADR-007](../adr/007-word-level-speaker-diarization.md):

- `DiariZen WavLM-Large v2`: `WDER = 0,9%` (`0` ошибочных слов, `7` без назначения).
- `Nemotron-3-Diarization GPU`: `WDER = 1,5%` (`1` ошибочное слово, `10` без назначения).
- `Senko CAM++`: `WDER = 2,7%` (`20` ошибочных слов, `0` без назначения).
- Старая `existing_reference`: **`WDER = 17,8%`** (`113` ошибочных слов, `18` без назначения).

**Вывод по диаризации.** Независимые модели двух разных семейств (`DiariZen WavLM-Large + VBx` и `Nemotron-3 Sortformer offline`) совпали по атрибуции говорящих практически идеально (`0,0%` путаницы), и третий независимый кластеризатор (`Senko CAM++`) подтвердил их разбиение (`0,5%` путаницы). Расхождение `~19–20%` путаницы сидит в прежней `existing_reference`, что напрямую объясняет заниженную чистоту Nemotron (`0,64`) на первом фрагменте в [замерах на ZBook](../benchmarks/2026-12-31-tinyasr-diarization-zbook.md).

### Распознавание речи (4 облачные модели + локальный sidecar)

На словах модели-якоря (`asr_gigaam_v4_fp32`, `797` слов): дословно совпали `≥3/4` моделей на **79,8%** слов (`4/4` — `474`, `3/4` — `162`), `≥2/4` — на **91,1%** (`2/4` — `90`), одиночных расхождений — `71` слово (`8,9%`); выявлено `117` спорных участков (с учётом пропусков самого якоря).

- Ближайшая межсемейная пара: `GigaAM-v4 FP32` и `Canary-1B-v2 FP32` (`WER = 23,0–23,3%`).
- `Qwen3-ASR-1.7B + ForcedAligner-0.6B`: `WER = 30,5–33,5%` к паре `GigaAM`/`Canary`, но полезен как третья независимая архитектура (LLM-ASR) при разрешении спорных мест.
- `Whisper large-v3` (`724` слова против `797–808`): `WER = 31,5–39,0%` и `9–10` длинных пропусков (`≥3` слов подряд) относительно остальных моделей — непригоден как единственная опорная разметка.

## Состав стека и грабли среды Colab (декабрь 2026)

| Модель в воркере | Источник весов (все открытые) | Измеренный infer на 5 мин (T4) | Известные грабли и обходы в воркере |
|---|---|---|---|
| `whisper_large_v3` | `Systran/faster-whisper-large-v3` | 32,0 с | `PyAV 19` ломает `faster-whisper 1.2.1` → читаем WAV через `soundfile`; системная `CUDA 13` → ставим `nvidia-cublas-cu12`/`cudnn-cu12` и предзагружаем `ctypes.CDLL(..., RTLD_GLOBAL)`. |
| `canary_1b_v2` | `istupakov/canary-1b-v2-onnx` (`nemo-canary-1b-v2-timestamps`) | 19,2 с | Требуется `onnx-asr>=0.14` в отдельном изолированном venv `asr_onnx` (если ставить вместе с `faster-whisper`, его CPU-зависимость `onnxruntime` перезаписывает `onnxruntime-gpu` и лишает `CUDAExecutionProvider`); `ORT 1.32` отклоняет `.onnx.data` через симлинки HF-кеша → передаём плоский локальный `path=/content/models/...`. |
| `gigaam_v4_fp32` | `istupakov/gigaam-v4-onnx` (`gigaam-v4-e2e-rnnt`) | 11,0 с | Общий изолированный venv `asr_onnx` с Canary (`onnxruntime-gpu` + предзагрузка CUDA 12, отказ от тихого CPU-фолбэка). |
| `qwen3_asr_1_7b` | `Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B` | 112,2 с | Вход режется по минимуму RMS на чанки строго `≤95 с` (`split_audio_chunks`). |
| `diarizen_wavlm_large` | `BUT-FIT/diarizen-wavlm-large-s80-md-v2` | 32,5 с | `torchaudio 2.11` удалил `AudioMetaData`/бэкенды, `NumPy 2` удалил `np.NaN` → shims на `soundfile` + `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. На GPU `≤17 ГБ` снижаем `segmentation_batch_size=8`, `embedding_batch_size=16` (при `32` было `11,2 ГБ` уже на 5 мин). `VBxClustering` игнорирует `min_clusters`/`max_clusters` — второй oracle-проход не делаем. |
| `nemotron3_diar_gpu` | `nvidia/Nemotron-3-Diarization` | 3,6 с | `transformers` из `main` в offline-режиме сам режет длинную запись чанками `30,4 с` (`chunk_length=340`); стриминг-ветка не нужна. |
| `senko_campp` | `senko` (PyPI, Pyannote 3.0 + CAM++) | 5,3 с | Изолированный venv без `--system-site-packages` (конфликт системного `numba_cuda`); `PyTorch 2.16` удалил `torch.jit.load` → shim грузит eager-веса `CAMPPlus` из wheel; `warmup=False` экономит ~2 мин. |

## Как запускать и анализировать

Инструменты лежат в [`scripts/benchmarks/`](../../scripts/benchmarks/):

- [`run_colab_ensemble.py`](../../scripts/benchmarks/run_colab_ensemble.py) — локальный оркестратор (подготовка PCM16 WAV, чанкованная загрузка по 12 МиБ, выбор GPU по приоритету `T4,L4`, ожидание после обрыва websocket, гарантированная остановка и сверка `colab sessions`/`colab usage`).
- [`colab_ensemble_worker.py`](../../scripts/benchmarks/colab_ensemble_worker.py) — автономный GPU-воркер в режиме model-major (загрузка весов один раз на всю пачку, инкрементальный статус по каждой записи, атомарная переупаковка `results.tar.gz` после каждой модели).
- [`analyze_ensemble.py`](../../scripts/benchmarks/analyze_ensemble.py) — локальный расчёт WER, длинных пропусков, DER (`collar=0.0/0.25s`), мажоритарного консенсуса разметки говорящих, WDER и HTML-аудита спорных окон.

**Отступление от `colab run`.** В [исследовании TinyASR](2026-12-28-tinyasr.md#если-используешь-colab) для разового скрипта рекомендован `colab run` без `--keep`. Для пакетного прогона нескольких длинных WAV он не подходит: `colab upload` шлёт файл одним base64 PUT (лимит прокси Colab ~32 МБ), а результаты нужно забирать архивом с промежуточными чекпоинтами. Поэтому оркестратор использует управляемый цикл `colab new → upload (частями) → exec → download → stop` с ретраями остановки, проверкой исходного и итогового `colab sessions` и отказом от выделения второй машины при таймауте `colab new`.

**Политика данных.** В облако передавай только открытые записи или записи с явным разрешением на облачную обработку. Сырые аудио, JSON с текстом, таймкоды и HTML-аудит храни строго вне Git (`~/.cache/local-transcriber/colab-bench/`); `analyze_ensemble.py` отказывается писать `--audit-html` внутри Git-репозитория. В Git попадают только обезличенные метрики и выводы.

### Команды

Пакетный прогон по JSON-манифесту (`{"jobs": [{"id": "...", "audio": "...", "expected_speakers": 3}]}`):

```bash
uv run --no-sync python scripts/benchmarks/run_colab_ensemble.py \
  --manifest ~/.cache/local-transcriber/colab-bench/corpus-3full-manifest.json \
  --run-name corpus-3full \
  --gpu T4,L4
```

Локальный анализ пачки с привязкой локальных sidecar и HTML-аудитом вне Git:

```bash
uv run --no-sync python scripts/benchmarks/analyze_ensemble.py \
  --run-dir ~/.cache/local-transcriber/colab-bench/runs/corpus-3full \
  --existing-sidecar source-01-full=~/.cache/local-transcriber/colab-bench/sidecars/source-01-full.words.json \
  --existing-sidecar source-02-full=~/.cache/local-transcriber/colab-bench/sidecars/source-02-full.words.json \
  --existing-sidecar source-03-full=~/.cache/local-transcriber/colab-bench/sidecars/source-03-full.words.json \
  --audit-html ~/.cache/local-transcriber/colab-bench/runs/corpus-3full/audit
```

После любого запуска Colab проверяй `colab sessions` (0 оставшихся машин прогона) и `colab usage` (`Usage rate: 0.00/hr`).
