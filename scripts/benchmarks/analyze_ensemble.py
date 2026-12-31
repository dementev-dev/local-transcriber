#!/usr/bin/env python3
"""Локальный анализ результатов ансамбля ASR и разметки говорящих.

Считает:
- попарную матрицу WER и детектор длинных пропусков (≥3 слов подряд) между ASR-моделями;
- попарную матрицу DER (сетка 10 мс, венгерское сопоставление кластеров, collar 0.0 и 0.25 с)
  и mapped speaker purity относительно опорных интервалов;
- консенсус разметки говорящих и список спорных временных окон;
- пословную согласованность назначения говорящих (WDER) по правилам local_transcriber.diarization;
- опциональный локальный HTML-отчёт с короткими WAV-клипами только для спорных мест
  (сохранять строго вне Git).
"""

from __future__ import annotations

import argparse
import base64
import difflib
import html
import io
import json
import math
import re
import sys
import wave
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Подключаем local_transcriber из корня репозитория при прямом запуске скрипта
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from local_transcriber.diarization import _assign_cluster, build_speaker_transcript
from local_transcriber.types import SpeakerInterval, Word

WORD_RE = re.compile(r"[a-zа-я0-9]+")


def extract_norm_words(words_raw: list[dict[str, Any]]) -> list[tuple[str, float, float, str]]:
    """Возвращает [(norm, start, end, raw_text), ...] без пустых токенов."""
    out: list[tuple[str, float, float, str]] = []
    for w in words_raw:
        raw_t = str(w.get("text", "")).strip()
        start = float(w.get("start", 0.0))
        end = float(w.get("end", start))
        parts = WORD_RE.findall(raw_t.lower().replace("ё", "е"))
        if not parts:
            continue
        if len(parts) == 1:
            out.append((parts[0], start, end, raw_t))
        else:
            step = (end - start) / len(parts)
            for idx, part in enumerate(parts):
                out.append((part, start + idx * step, start + (idx + 1) * step, part))
    return out


def levenshtein_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Точный Левенштейн по словам: (subs, dels, ins, total_edits).

    Использует точное отсечение общего префикса/суффикса и расширяющуюся полосу
    Укконена с упаковкой (cost, sub, del, ins) в один int (до 1M слов).
    """
    start = 0
    n, m = len(ref), len(hyp)
    while start < n and start < m and ref[start] == hyp[start]:
        start += 1
    while n > start and m > start and ref[n - 1] == hyp[m - 1]:
        n -= 1
        m -= 1
    r = ref[start:n]
    h = hyp[start:m]
    rn, rm = len(r), len(h)
    if rn == 0:
        return (0, 0, rm, rm)
    if rm == 0:
        return (0, rn, 0, rn)

    sub_inc = (1 << 60) | (1 << 40)
    del_inc = (1 << 60) | (1 << 20)
    ins_inc = (1 << 60) | 1
    inf = 1 << 80

    max_band = max(rn, rm)
    band = min(max_band, max(64, abs(rn - rm) * 2, min(rn, rm) // 6))
    while True:
        prev = [inf] * (rm + 1)
        cur = [inf] * (rm + 1)
        for j in range(min(rm, band) + 1):
            prev[j] = (j << 60) | j
        for i in range(1, rn + 1):
            ri = r[i - 1]
            j_lo = max(1, i - band)
            j_hi = min(rm, i + band)
            if i <= band:
                left = (i << 60) | (i << 20)
                cur[0] = left
            else:
                left = inf
                cur[j_lo - 1] = inf
            if j_hi < rm:
                cur[j_hi + 1] = inf
            for j in range(j_lo, j_hi + 1):
                p_diag = prev[j - 1]
                best = p_diag if ri == h[j - 1] else p_diag + sub_inc
                up = prev[j] + del_inc
                if (up >> 60) < (best >> 60):
                    best = up
                lft = left + ins_inc
                if (lft >> 60) < (best >> 60):
                    best = lft
                cur[j] = best
                left = best
            prev, cur = cur, prev

        ans = prev[rm]
        edits = ans >> 60
        if edits < band or band >= max_band:
            subs = (ans >> 40) & 0xFFFFF
            dels = (ans >> 20) & 0xFFFFF
            ins = ans & 0xFFFFF
            return (subs, dels, ins, edits)
        band = min(max_band, band * 2)


def _wer_dict(ref_len: int, hyp_len: int, subs: int, dels: int, ins: int, edits: int) -> dict[str, Any]:
    return {
        "ref_words": ref_len,
        "hyp_words": hyp_len,
        "subs": subs,
        "dels": dels,
        "ins": ins,
        "edits": edits,
        "wer": round(edits / max(1, ref_len), 4),
    }


def compute_wer(ref: list[str], hyp: list[str]) -> dict[str, Any]:
    subs, dels, ins, edits = levenshtein_ops(ref, hyp)
    return _wer_dict(len(ref), len(hyp), subs, dels, ins, edits)


def find_long_drops(
    ref_items: list[tuple[str, float, float, str]],
    hyp_items: list[tuple[str, float, float, str]],
    min_words: int = 3,
) -> list[dict[str, Any]]:
    """Ищет последовательности с потерей ≥min_words слов (delete или replace с дефицитом слов)."""
    ref_toks = [x[0] for x in ref_items]
    hyp_toks = [x[0] for x in hyp_items]
    sm = difflib.SequenceMatcher(a=ref_toks, b=hyp_toks, autojunk=False)
    drops: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            deficit = i2 - i1
        elif tag == "replace":
            deficit = (i2 - i1) - (j2 - j1)
        else:
            continue
        if deficit >= min_words and i2 > i1:
            drops.append(
                {
                    "start": round(ref_items[i1][1], 2),
                    "end": round(ref_items[i2 - 1][2], 2),
                    "word_count": deficit,
                    "ref_slice": " ".join(x[3] for x in ref_items[i1:i2]),
                }
            )
    return drops


def compute_asr_consensus_stats(
    models_words: Mapping[str, list[tuple[str, float, float, str]]],
    anchor_name: str,
) -> dict[str, Any]:
    """Считает распределение дословной согласованности облачных ASR-моделей на словах якоря."""
    anchor = models_words[anchor_name]
    anchor_toks = [x[0] for x in anchor]
    votes = [1] * len(anchor)
    for name, items in models_words.items():
        if name == anchor_name:
            continue
        other_toks = [x[0] for x in items]
        sm = difflib.SequenceMatcher(a=anchor_toks, b=other_toks, autojunk=False)
        for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
            if tag == "equal":
                for idx in range(i1, i2):
                    votes[idx] += 1

    counts = Counter(votes)
    n_models = len(models_words)
    n_words = len(anchor)
    denom = max(1, n_words)
    agreement_counts = {str(k): int(counts.get(k, 0)) for k in range(n_models, 0, -1)}
    ge3 = sum(cnt for k, cnt in counts.items() if k >= 3)
    ge2 = sum(cnt for k, cnt in counts.items() if k >= 2)
    return {
        "anchor_words": n_words,
        "n_models": n_models,
        "agreement_counts": agreement_counts,
        "ge3_ratio": round(ge3 / denom, 4),
        "ge2_ratio": round(ge2 / denom, 4),
    }


def _collect_window_texts(
    models_words: Mapping[str, list[tuple[str, float, float, str]]],
    start_t: float,
    end_t: float,
) -> dict[str, str]:
    return {
        m_name: " ".join(
            x[3] for x in m_items if x[2] >= start_t - 0.35 and x[1] <= end_t + 0.35
        )
        for m_name, m_items in models_words.items()
    }


def find_asr_disagreements(
    models_words: dict[str, list[tuple[str, float, float, str]]],
    anchor_name: str,
    window_s: float = 0.5,
) -> list[dict[str, Any]]:
    """Находит участки расхождений ансамбля ASR, включая слова, пропущенные самим якорем."""
    anchor = models_words[anchor_name]
    anchor_toks = [x[0] for x in anchor]
    other_names = [m for m in models_words if m != anchor_name]

    confirmed = [0] * len(anchor)
    insert_events: list[tuple[float, float, str, int]] = []

    for other in other_names:
        o_items = models_words[other]
        o_toks = [x[0] for x in o_items]
        sm = difflib.SequenceMatcher(a=anchor_toks, b=o_toks, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for idx in range(i1, i2):
                    confirmed[idx] += 1
            elif (tag == "insert" and j2 > j1) or (tag == "replace" and (j2 - j1) > (i2 - i1)):
                insert_events.append((o_items[j1][1], o_items[j2 - 1][2], other, j2 - j1))

    total_others = len(other_names)
    spans: list[dict[str, Any]] = []
    i = 0
    while i < len(anchor):
        if confirmed[i] < total_others:
            j = i + 1
            while j < len(anchor) and (
                (confirmed[j] < total_others and anchor[j][1] - anchor[j - 1][2] <= window_s)
                or (
                    j + 1 < len(anchor)
                    and confirmed[j + 1] < total_others
                    and anchor[j + 1][1] - anchor[j - 1][2] <= window_s
                )
            ):
                j += 1
            start_t = max(0.0, anchor[i][1])
            end_t = anchor[j - 1][2]
            min_conf = min(confirmed[k] for k in range(i, j))
            severity = (total_others - min_conf) * (j - i)
            spans.append(
                {
                    "start": round(start_t, 2),
                    "end": round(end_t, 2),
                    "anchor_word_count": j - i,
                    "min_other_confirmations": min_conf,
                    "total_other_models": total_others,
                    "severity": severity,
                    "texts": _collect_window_texts(models_words, start_t, end_t),
                }
            )
            i = j
        else:
            i += 1

    # Объединяем пропуски самого якоря (insert в других моделях) в окна расхождений
    insert_events.sort(key=lambda ev: (ev[0], ev[1]))
    insert_clusters: list[dict[str, Any]] = []
    for ev_s, ev_e, other, cnt in insert_events:
        if insert_clusters and ev_s <= insert_clusters[-1]["end"] + window_s:
            cl = insert_clusters[-1]
            cl["end"] = max(cl["end"], ev_e)
            cl["models"][other] = cl["models"].get(other, 0) + cnt
        else:
            insert_clusters.append({"start": ev_s, "end": ev_e, "models": {other: cnt}})

    for cl in insert_clusters:
        c_start = max(0.0, float(cl["start"]))
        c_end = float(cl["end"])
        n_ins_models = len(cl["models"])
        max_ins_words = max(cl["models"].values())
        ins_severity = n_ins_models * max_ins_words
        overlapping = next(
            (sp for sp in spans if sp["start"] - window_s <= c_end and c_start <= sp["end"] + window_s),
            None,
        )
        if overlapping is not None:
            new_s = min(overlapping["start"], round(c_start, 2))
            new_e = max(overlapping["end"], round(c_end, 2))
            overlapping["start"] = new_s
            overlapping["end"] = new_e
            overlapping["severity"] = max(overlapping["severity"], ins_severity)
            overlapping["texts"] = _collect_window_texts(models_words, new_s, new_e)
        else:
            spans.append(
                {
                    "start": round(c_start, 2),
                    "end": round(c_end, 2),
                    "anchor_word_count": 0,
                    "min_other_confirmations": max(0, total_others - n_ins_models),
                    "total_other_models": total_others,
                    "severity": ins_severity,
                    "texts": _collect_window_texts(models_words, c_start, c_end),
                }
            )

    spans.sort(key=lambda s: (-s["severity"], s["start"]))
    return spans


# -------------------- Диаризация: DER, WDER и консенсус --------------------

def intervals_to_frame_sets(
    intervals: list[dict[str, Any]],
    duration: float,
    step: float = 0.01,
) -> list[frozenset[int]]:
    n_frames = max(1, math.ceil(duration / step))
    grid: list[set[int]] = [set() for _ in range(n_frames)]
    for iv in intervals:
        c = int(iv["cluster"])
        s = max(0, round(float(iv["start"]) / step))
        e = min(n_frames, round(float(iv["end"]) / step))
        for k in range(s, e):
            grid[k].add(c)
    return [frozenset(g) for g in grid]


def _hungarian_max_weight(
    h_list: list[int],
    r_list: list[int],
    overlap: dict[tuple[int, int], int],
) -> dict[int, int]:
    """Точный венгерский алгоритм O(N^3) для максимального паросочетания hyp -> ref."""
    n = max(len(h_list), len(r_list))
    max_w = max(overlap.values(), default=0)
    # Квадратная матрица стоимостей минимизации (1-индексированная)
    cost = [[max_w] * (n + 1) for _ in range(n + 1)]
    for i, h in enumerate(h_list, 1):
        for j, r in enumerate(r_list, 1):
            cost[i][j] = max_w - overlap.get((h, r), 0)

    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    mapping: dict[int, int] = {}
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= len(h_list) and 1 <= j <= len(r_list):
            h = h_list[i - 1]
            r = r_list[j - 1]
            if overlap.get((h, r), 0) > 0:
                mapping[h] = r
    return mapping


def _optimal_cluster_mapping(
    ref_grid: list[frozenset[int]],
    hyp_grid: list[frozenset[int]],
    mask: list[bool],
) -> dict[int, int]:
    """Оптимальное взаимно-однозначное сопоставление hyp_cluster -> ref_cluster."""
    overlap: dict[tuple[int, int], int] = defaultdict(int)
    ref_clusters: set[int] = set()
    hyp_clusters: set[int] = set()
    for r_set, h_set, keep in zip(ref_grid, hyp_grid, mask, strict=True):
        if not keep:
            continue
        for rc in r_set:
            ref_clusters.add(rc)
        for hc in h_set:
            hyp_clusters.add(hc)
        for rc in r_set:
            for hc in h_set:
                overlap[(hc, rc)] += 1

    r_list = sorted(ref_clusters)
    h_list = sorted(hyp_clusters)
    if not r_list or not h_list:
        return {}
    return _hungarian_max_weight(h_list, r_list, overlap)


def _build_collar_mask(
    ref_intervals: list[dict[str, Any]],
    n_frames: int,
    step: float,
    collar_s: float,
) -> list[bool]:
    if collar_s <= 0:
        return [True] * n_frames
    mask = [True] * n_frames
    half = round(collar_s / step)
    for iv in ref_intervals:
        for edge_t in (float(iv["start"]), float(iv["end"])):
            c = round(edge_t / step)
            for k in range(max(0, c - half), min(n_frames, c + half)):
                mask[k] = False
    return mask


def compute_der(
    ref_intervals: list[dict[str, Any]],
    hyp_intervals: list[dict[str, Any]],
    duration: float,
    collar_s: float = 0.0,
    step: float = 0.01,
) -> dict[str, Any]:
    """Точный DER (missed, false_alarm, confusion) по 10-мс сетке с оптимальным маппингом."""
    ref_grid = intervals_to_frame_sets(ref_intervals, duration, step)
    hyp_grid = intervals_to_frame_sets(hyp_intervals, duration, step)
    n_frames = len(ref_grid)
    mask = _build_collar_mask(ref_intervals, n_frames, step, collar_s)
    mapping = _optimal_cluster_mapping(ref_grid, hyp_grid, mask)

    total_ref_speech = 0
    missed = 0
    false_alarm = 0
    confusion = 0
    correct = 0

    for r_set, h_set, keep in zip(ref_grid, hyp_grid, mask, strict=True):
        if not keep:
            continue
        mapped_h = {mapping.get(h, -(h + 1000)) for h in h_set}
        n_ref = len(r_set)
        n_hyp = len(mapped_h)
        n_correct = len(r_set & mapped_h)
        total_ref_speech += n_ref
        correct += n_correct
        missed += max(0, n_ref - n_hyp)
        false_alarm += max(0, n_hyp - n_ref)
        confusion += min(n_ref, n_hyp) - n_correct

    denom = max(1, total_ref_speech)
    der = (missed + false_alarm + confusion) / denom
    return {
        "collar_s": collar_s,
        "der": round(der, 4),
        "missed": round(missed / denom, 4),
        "false_alarm": round(false_alarm / denom, 4),
        "confusion": round(confusion / denom, 4),
        "purity": round(correct / denom, 4),
        "ref_clusters": len({int(iv["cluster"]) for iv in ref_intervals}),
        "hyp_clusters": len({int(iv["cluster"]) for iv in hyp_intervals}),
        "mapping": {str(k): int(v) for k, v in mapping.items()},
    }


def build_diarization_consensus(
    diar_models: dict[str, list[dict[str, Any]]],
    anchor_name: str,
    duration: float,
    step: float = 0.01,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    """Строит покадровый мажоритарный консенсус и список спорных интервалов.

    Несмапленные к якорю кластеры сопоставляются между остальными моделями
    и получают новые канонические ID, чтобы говорящий, найденный кворумом без якоря,
    не терялся и отражался в расхождениях.
    """
    anchor_grid = intervals_to_frame_sets(diar_models[anchor_name], duration, step)
    n_frames = len(anchor_grid)
    all_mask = [True] * n_frames

    anchor_clusters = {c for frame in anchor_grid for c in frame}
    next_canonical_id = max(anchor_clusters, default=-1) + 1
    extra_accum: list[set[int]] = [set() for _ in range(n_frames)]
    extra_has_any = False

    mapped_grids: dict[str, list[frozenset[int]]] = {anchor_name: anchor_grid}
    for name in sorted(m for m in diar_models if m != anchor_name):
        g = intervals_to_frame_sets(diar_models[name], duration, step)
        mp = _optimal_cluster_mapping(anchor_grid, g, all_mask)
        model_clusters = {c for frame in g for c in frame}
        unmapped = sorted(model_clusters - set(mp.keys()))
        if unmapped:
            unmapped_set = set(unmapped)
            if extra_has_any:
                g_unmapped = [frozenset(c for c in frame if c in unmapped_set) for frame in g]
                extra_frozen = [frozenset(s) for s in extra_accum]
                mp_extra = _optimal_cluster_mapping(extra_frozen, g_unmapped, all_mask)
            else:
                mp_extra = {}
            for c in unmapped:
                canon = mp_extra.get(c)
                if canon is None:
                    canon = next_canonical_id
                    next_canonical_id += 1
                mp[c] = canon
            for k, frame in enumerate(g):
                for c in frame:
                    if c in unmapped_set:
                        extra_accum[k].add(mp[c])
                        extra_has_any = True
        mapped_grids[name] = [frozenset(mp[c] for c in frame) for frame in g]

    n_models = len(mapped_grids)
    quorum = (n_models // 2) + 1  # 2 из 3 или 2 из 2

    consensus_grid: list[frozenset[int]] = []
    disagree_flags: list[bool] = []
    unanimous_speech_frames = 0
    total_any_speech_frames = 0

    model_names = list(mapped_grids.keys())
    for k in range(n_frames):
        votes: Counter[int] = Counter()
        per_model_sets = [mapped_grids[m][k] for m in model_names]
        for s in per_model_sets:
            for spk in s:
                votes[spk] += 1
        active = frozenset(spk for spk, cnt in votes.items() if cnt >= quorum)
        consensus_grid.append(active)
        any_speech = any(bool(s) for s in per_model_sets)
        if any_speech:
            total_any_speech_frames += 1
            if len(set(per_model_sets)) == 1:
                unanimous_speech_frames += 1
                disagree_flags.append(False)
            else:
                disagree_flags.append(True)
        else:
            disagree_flags.append(False)

    # Переводим consensus_grid в интервалы
    all_speakers = sorted({spk for frame in consensus_grid for spk in frame})
    consensus_intervals: list[dict[str, Any]] = []
    for spk in all_speakers:
        in_seg = False
        seg_start = 0
        for k, frame in enumerate(consensus_grid):
            if spk in frame and not in_seg:
                in_seg = True
                seg_start = k
            elif spk not in frame and in_seg:
                in_seg = False
                if (k - seg_start) * step >= 0.1:
                    consensus_intervals.append(
                        {
                            "start": round(seg_start * step, 3),
                            "end": round(k * step, 3),
                            "cluster": int(spk),
                        }
                    )
        if in_seg and (n_frames - seg_start) * step >= 0.1:
            consensus_intervals.append(
                {
                    "start": round(seg_start * step, 3),
                    "end": round(n_frames * step, 3),
                    "cluster": int(spk),
                }
            )
    consensus_intervals.sort(key=lambda x: (x["start"], x["end"], x["cluster"]))

    # Собираем окна расхождений (объединяем зазоры ≤ 0.5 с, оставляем ≥ 0.6 с)
    raw_windows: list[tuple[float, float]] = []
    in_d = False
    d_start = 0
    for k, flag in enumerate(disagree_flags):
        if flag and not in_d:
            in_d = True
            d_start = k
        elif not flag and in_d:
            in_d = False
            raw_windows.append((d_start * step, k * step))
    if in_d:
        raw_windows.append((d_start * step, n_frames * step))

    merged: list[list[float]] = []
    for s, e in raw_windows:
        if merged and s - merged[-1][1] <= 0.5:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    disagree_windows: list[dict[str, Any]] = []
    for s, e in merged:
        if e - s < 0.6:
            continue
        k0 = round(s / step)
        k1 = min(n_frames, round(e / step))
        votes_summary: dict[str, str] = {}
        for m in model_names:
            c_counts = Counter(
                spk for frame in mapped_grids[m][k0:k1] for spk in frame
            )
            if not c_counts:
                votes_summary[m] = "тишина"
            else:
                votes_summary[m] = ", ".join(
                    f"S{spk}({cnt * step:.1f}s)" for spk, cnt in c_counts.most_common()
                )
        disagree_windows.append(
            {
                "start": round(s, 2),
                "end": round(e, 2),
                "duration_s": round(e - s, 2),
                "per_model": votes_summary,
            }
        )
    disagree_windows.sort(key=lambda w: (-w["duration_s"], w["start"]))

    stats = {
        "n_models": n_models,
        "unanimous_speech_ratio": round(
            unanimous_speech_frames / max(1, total_any_speech_frames), 4
        ),
        "disagreement_windows_ge_0_6s": len(disagree_windows),
        "total_disagreement_s": round(sum(w["duration_s"] for w in disagree_windows), 2),
    }
    return consensus_intervals, disagree_windows, stats


def compute_word_diarization_metrics(
    words_raw: list[dict[str, Any]],
    diar_intervals: list[dict[str, Any]],
    duration: float,
) -> dict[str, Any]:
    words = [
        Word(
            start=float(w["start"]),
            end=float(w["end"]),
            text=str(w["text"]),
        )
        for w in words_raw
        if str(w.get("text", "")).strip()
    ]
    intervals = [
        SpeakerInterval(
            start=float(iv["start"]),
            end=float(iv["end"]),
            cluster=int(iv["cluster"]),
        )
        for iv in diar_intervals
    ]
    transcript = build_speaker_transcript(words, intervals, duration)
    return {
        "word_count": len(words),
        "turn_count": len(transcript.turns),
        "cluster_count": transcript.cluster_count,
        "unassigned_words": transcript.unassigned_word_count,
        "unassigned_ratio": round(
            transcript.unassigned_word_count / max(1, len(words)), 4
        ),
        "small_clusters": len(transcript.small_clusters),
    }


def compute_pairwise_wder(
    words_raw: list[dict[str, Any]],
    ref_intervals: list[dict[str, Any]],
    hyp_intervals: list[dict[str, Any]],
    duration: float,
) -> dict[str, Any]:
    """Пословная ошибка назначения говорящего (WDER) после оптимального маппинга кластеров."""
    ref_grid = intervals_to_frame_sets(ref_intervals, duration, 0.01)
    hyp_grid = intervals_to_frame_sets(hyp_intervals, duration, 0.01)
    mapping = _optimal_cluster_mapping(ref_grid, hyp_grid, [True] * len(ref_grid))

    r_ivs = [SpeakerInterval(float(i["start"]), float(i["end"]), int(i["cluster"])) for i in ref_intervals]
    h_ivs = [SpeakerInterval(float(i["start"]), float(i["end"]), int(i["cluster"])) for i in hyp_intervals]

    total = 0
    matched = 0
    ref_assigned = 0
    hyp_unassigned_on_ref = 0
    wrong_speaker = 0

    for w in words_raw:
        t = str(w.get("text", "")).strip()
        if not t:
            continue
        word = Word(float(w["start"]), float(w["end"]), t)
        rc = _assign_cluster(word, r_ivs)
        hc = _assign_cluster(word, h_ivs)
        hc_mapped = mapping.get(hc) if hc is not None else None
        total += 1
        if rc is not None:
            ref_assigned += 1
            if hc_mapped == rc:
                matched += 1
            elif hc is None:
                hyp_unassigned_on_ref += 1
            else:
                wrong_speaker += 1

    return {
        "total_words": total,
        "ref_assigned_words": ref_assigned,
        "matched": matched,
        "wrong_speaker": wrong_speaker,
        "hyp_unassigned_on_ref": hyp_unassigned_on_ref,
        "wder": round((wrong_speaker + hyp_unassigned_on_ref) / max(1, ref_assigned), 4),
    }


def _wav_slice_data_uri(wav_path: Path, start_s: float, end_s: float) -> str:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        n_total = wf.getnframes()
        f0 = max(0, int(start_s * sr))
        f1 = min(n_total, int(end_s * sr))
        wf.setpos(f0)
        frames = wf.readframes(max(0, f1 - f0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wf:
        out_wf.setnchannels(nch)
        out_wf.setsampwidth(sw)
        out_wf.setframerate(sr)
        out_wf.writeframes(frames)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _ensure_outside_git_repo(path: Path) -> None:
    resolved = path.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            raise ValueError(
                f"Отказ: путь HTML-аудита {resolved} находится внутри Git-репозитория ({parent}); "
                "сохраняй аудио и тексты строго вне Git."
            )


def write_audit_html(
    out_html: Path,
    wav_path: Path,
    asr_disagreements: list[dict[str, Any]],
    diar_disagreements: list[dict[str, Any]],
    max_asr: int = 25,
    max_diar: int = 20,
) -> None:
    """Генерирует компактный локальный HTML-аудит со встроенными аудиоклипами (строго вне Git)."""
    _ensure_outside_git_repo(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>",
        "<title>Аудит расхождений ансамбля</title>",
        (
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#0f1117;color:#e6edf3}"
            "h1,h2{border-bottom:1px solid #30363d;padding-bottom:6px}"
            ".card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin:12px 0}"
            ".ts{color:#79c0ff;font-weight:600;margin-bottom:6px}"
            "table{width:100%;border-collapse:collapse;margin-top:8px}td,th{border:1px solid #30363d;padding:6px 8px;text-align:left;font-size:14px}"
            "audio{width:100%;margin-top:8px}</style></head><body>"
        ),
        "<h1>Точечный слуховой аудит расхождений ансамбля</h1>",
        f"<h2>Топ-{min(max_asr, len(asr_disagreements))} расхождений ASR</h2>",
    ]
    for idx, sp in enumerate(asr_disagreements[:max_asr], 1):
        c0 = max(0.0, sp["start"] - 1.5)
        c1 = sp["end"] + 1.5
        uri = _wav_slice_data_uri(wav_path, c0, c1)
        rows = "".join(
            f"<tr><th>{html.escape(m)}</th><td>{html.escape(t)}</td></tr>"
            for m, t in sp["texts"].items()
        )
        parts.append(
            f"<div class='card'><div class='ts'>#{idx} [{sp['start']:.2f}s – {sp['end']:.2f}s] "
            f"(severity={sp['severity']}, слов={sp['anchor_word_count']})</div>"
            f"<audio controls preload='none' src='{uri}'></audio>"
            f"<table>{rows}</table></div>"
        )

    parts.append(f"<h2>Топ-{min(max_diar, len(diar_disagreements))} расхождений разметки говорящих</h2>")
    for idx, w in enumerate(diar_disagreements[:max_diar], 1):
        c0 = max(0.0, w["start"] - 1.5)
        c1 = w["end"] + 1.5
        uri = _wav_slice_data_uri(wav_path, c0, c1)
        rows = "".join(
            f"<tr><th>{html.escape(m)}</th><td>{html.escape(v)}</td></tr>"
            for m, v in w["per_model"].items()
        )
        parts.append(
            f"<div class='card'><div class='ts'>#{idx} [{w['start']:.2f}s – {w['end']:.2f}s] "
            f"(длительность {w['duration_s']:.2f}s)</div>"
            f"<audio controls preload='none' src='{uri}'></audio>"
            f"<table>{rows}</table></div>"
        )

    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")


def _load_existing_reference(ref_path: Path) -> list[dict[str, Any]]:
    data = json.loads(ref_path.read_text(encoding="utf-8"))
    turns = data.get("turns", [])
    spk_map: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    for t in turns:
        label = str(t["speaker"])
        cid = spk_map.setdefault(label, len(spk_map))
        out.append({"start": float(t["start"]), "end": float(t["end"]), "cluster": cid})
    return out


def analyze_run(
    out_dir: Path,
    *,
    existing_ref: Path | None = None,
    existing_sidecar: Path | None = None,
    audio_wav: Path | None = None,
    audit_html: Path | None = None,
    print_report: bool = True,
) -> dict[str, Any]:
    """Анализирует один каталог результатов (содержащий run_meta.json и asr_*/diar_*)."""
    run_meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    duration = float(run_meta["duration_s"])

    asr_raw: dict[str, dict[str, Any]] = {}
    diar_raw: dict[str, dict[str, Any]] = {}
    for p in sorted(out_dir.glob("asr_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("words"):
            asr_raw[p.stem] = d
    for p in sorted(out_dir.glob("diar_*.json")):
        if p.stem == "diar_consensus":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("intervals"):
            diar_raw[p.stem] = d

    if existing_sidecar and existing_sidecar.is_file():
        sc = json.loads(existing_sidecar.read_text(encoding="utf-8"))
        asr_raw["local_gigaam_sidecar"] = {"model": "local_gigaam_sidecar", "words": sc}

    asr_norm = {k: extract_norm_words(v["words"]) for k, v in asr_raw.items()}

    # 1. ASR попарный WER (используем точную симметрию dels/ins), длинные пропуски и согласованность
    asr_names = list(asr_norm.keys())
    asr_pairwise: dict[str, dict[str, Any]] = {m: {} for m in asr_names}
    asr_drops: dict[str, dict[str, int]] = {m: {} for m in asr_names}
    for i, m_ref in enumerate(asr_names):
        ref_items = asr_norm[m_ref]
        ref_toks = [x[0] for x in ref_items]
        for j in range(i + 1, len(asr_names)):
            m_hyp = asr_names[j]
            hyp_items = asr_norm[m_hyp]
            hyp_toks = [x[0] for x in hyp_items]
            subs, dels, ins, edits = levenshtein_ops(ref_toks, hyp_toks)
            asr_pairwise[m_ref][m_hyp] = _wer_dict(len(ref_toks), len(hyp_toks), subs, dels, ins, edits)
            asr_pairwise[m_hyp][m_ref] = _wer_dict(len(hyp_toks), len(ref_toks), subs, ins, dels, edits)
            asr_drops[m_ref][m_hyp] = len(find_long_drops(ref_items, hyp_items, min_words=3))
            asr_drops[m_hyp][m_ref] = len(find_long_drops(hyp_items, ref_items, min_words=3))

    cloud_asr = {k: v for k, v in asr_norm.items() if k != "local_gigaam_sidecar"}
    asr_disagreements: list[dict[str, Any]] = []
    asr_consensus_stats: dict[str, Any] = {}
    asr_anchor = None
    if len(cloud_asr) >= 2:
        asr_anchor = min(
            cloud_asr.keys(),
            key=lambda m: sum(asr_pairwise[m][o]["wer"] for o in cloud_asr if o != m)
            / max(1, len(cloud_asr) - 1),
        )
        asr_disagreements = find_asr_disagreements(cloud_asr, asr_anchor)
        asr_consensus_stats = compute_asr_consensus_stats(cloud_asr, asr_anchor)

    # 2. Диаризация: попарный DER и консенсус
    diar_sets: dict[str, list[dict[str, Any]]] = {
        k: v["intervals"] for k, v in diar_raw.items()
    }
    if existing_ref and existing_ref.is_file():
        diar_sets["existing_reference"] = _load_existing_reference(existing_ref)

    diar_pairwise_c0: dict[str, dict[str, Any]] = {}
    diar_pairwise_c25: dict[str, dict[str, Any]] = {}
    for m_ref, r_ivs in diar_sets.items():
        diar_pairwise_c0[m_ref] = {}
        diar_pairwise_c25[m_ref] = {}
        for m_hyp, h_ivs in diar_sets.items():
            if m_ref == m_hyp:
                continue
            diar_pairwise_c0[m_ref][m_hyp] = compute_der(r_ivs, h_ivs, duration, collar_s=0.0)
            diar_pairwise_c25[m_ref][m_hyp] = compute_der(r_ivs, h_ivs, duration, collar_s=0.25)

    cloud_diar = {k: v for k, v in diar_sets.items() if k != "existing_reference"}
    consensus_intervals: list[dict[str, Any]] = []
    diar_disagreements: list[dict[str, Any]] = []
    diar_consensus_stats: dict[str, Any] = {}
    diar_anchor = None
    if len(cloud_diar) >= 2:
        diar_anchor = min(
            cloud_diar.keys(),
            key=lambda m: sum(diar_pairwise_c25[m][o]["der"] for o in cloud_diar if o != m)
            / max(1, len(cloud_diar) - 1),
        )
        consensus_intervals, diar_disagreements, diar_consensus_stats = build_diarization_consensus(
            cloud_diar, diar_anchor, duration
        )
        (out_dir / "diar_consensus.json").write_text(
            json.dumps(
                {
                    "anchor": diar_anchor,
                    "models": list(cloud_diar.keys()),
                    "stats": diar_consensus_stats,
                    "intervals": consensus_intervals,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # 3. Пословное сведение на словах якоря ASR
    word_eval: dict[str, Any] = {}
    eval_word_source = asr_anchor or next(iter(asr_raw), None)
    if eval_word_source and consensus_intervals:
        ref_words = asr_raw[eval_word_source]["words"]
        for d_name, d_ivs in diar_sets.items():
            word_eval[d_name] = {
                "summary": compute_word_diarization_metrics(ref_words, d_ivs, duration),
                "vs_consensus": compute_pairwise_wder(ref_words, consensus_intervals, d_ivs, duration),
            }

    metrics = {
        "duration_s": duration,
        "gpu": run_meta.get("gpu_name"),
        "model_statuses": {
            k: {
                "status": v.get("status"),
                "install_s": v.get("install_s"),
                "load_s": v.get("load_s"),
                "infer_s": v.get("infer_s"),
                "error": v.get("error"),
            }
            for k, v in run_meta.get("models", {}).items()
        },
        "asr_word_counts": {k: len(v) for k, v in asr_norm.items()},
        "asr_anchor": asr_anchor,
        "asr_consensus_stats": asr_consensus_stats,
        "asr_pairwise_wer": asr_pairwise,
        "asr_long_drops_ge3": asr_drops,
        "asr_disagreement_spans": len(asr_disagreements),
        "diar_anchor": diar_anchor,
        "diar_cluster_counts": {k: len({int(i["cluster"]) for i in v}) for k, v in diar_sets.items()},
        "diar_pairwise_der_collar_0": diar_pairwise_c0,
        "diar_pairwise_der_collar_025": diar_pairwise_c25,
        "diar_consensus_stats": diar_consensus_stats,
        "word_eval_source": eval_word_source,
        "word_eval": word_eval,
    }
    (out_dir / "metrics_anonymized.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if audit_html is not None:
        _ensure_outside_git_repo(audit_html)
        if audio_wav is None or not audio_wav.is_file():
            raise FileNotFoundError(
                f"Для генерации HTML-аудита не найден WAV-файл (ожидался {audio_wav})"
            )
        write_audit_html(
            audit_html,
            audio_wav,
            asr_disagreements,
            diar_disagreements,
        )
        print(f"[audit] HTML-отчёт сохранён вне Git: {audit_html}")

    if print_report:
        _print_single_report(metrics, asr_norm, diar_sets)
    return metrics


def _print_single_report(
    metrics: dict[str, Any],
    asr_norm: dict[str, list[Any]],
    diar_sets: dict[str, list[dict[str, Any]]],
) -> None:
    print("\n=== СТАТУСЫ МОДЕЛЕЙ ===")
    for k, st in metrics["model_statuses"].items():
        print(
            f"  {k:24s} | {st['status']:6s} | install={st['install_s']}s "
            f"load={st['load_s']}s infer={st['infer_s']}s"
            + (f" | ERR: {st['error']}" if st.get("error") else "")
        )

    print(f"\n=== ASR СЛОВ И ПОПАРНЫЙ WER (якорь: {metrics['asr_anchor']}) ===")
    for k, cnt in metrics["asr_word_counts"].items():
        print(f"  {k:24s}: {cnt} слов")
    asr_names = list(asr_norm.keys())
    if len(asr_names) >= 2:
        header = "  " + f"{'ref \\\\ hyp':24s}" + "".join(f"{m[:14]:>15s}" for m in asr_names)
        print(header)
        for mr in asr_names:
            row = f"  {mr:24s}"
            for mh in asr_names:
                if mr == mh:
                    row += f"{'-':>15s}"
                else:
                    w = metrics["asr_pairwise_wer"][mr][mh]["wer"] * 100
                    d = metrics["asr_long_drops_ge3"][mr][mh]
                    row += f"{f'{w:.1f}% (d{d})':>15s}"
            print(row)
        if metrics["asr_consensus_stats"]:
            cs = metrics["asr_consensus_stats"]
            print(
                f"  Согласованность ASR: >=3={cs['ge3_ratio']*100:.1f}% "
                f">=2={cs['ge2_ratio']*100:.1f}% counts={cs['agreement_counts']} "
                f"| спорных участков: {metrics['asr_disagreement_spans']}"
            )

    print(f"\n=== ДИАРИЗАЦИЯ: ПОПАРНЫЙ DER (collar=0.25s / collar=0.0s, якорь: {metrics['diar_anchor']}) ===")
    for k, cnt in metrics["diar_cluster_counts"].items():
        print(f"  {k:24s}: {cnt} голосовых кластеров")
    d_names = list(diar_sets.keys())
    if len(d_names) >= 2:
        header = "  " + f"{'ref \\\\ hyp':24s}" + "".join(f"{m[:14]:>15s}" for m in d_names)
        print(header)
        for mr in d_names:
            row = f"  {mr:24s}"
            for mh in d_names:
                if mr == mh:
                    row += f"{'-':>15s}"
                else:
                    d25 = metrics["diar_pairwise_der_collar_025"][mr][mh]["der"] * 100
                    d0 = metrics["diar_pairwise_der_collar_0"][mr][mh]["der"] * 100
                    row += f"{f'{d25:.1f}/{d0:.1f}%':>15s}"
            print(row)
    if metrics["diar_consensus_stats"]:
        print(f"  Консенсус диаризации: {metrics['diar_consensus_stats']}")

    if metrics["word_eval"]:
        print(f"\n=== ПОСЛОВНОЕ СВЕДЕНИЕ (слова: {metrics['word_eval_source']}) ===")
        for d_name, ev in metrics["word_eval"].items():
            s = ev["summary"]
            vc = ev["vs_consensus"]
            print(
                f"  {d_name:24s} | clusters={s['cluster_count']} turns={s['turn_count']:3d} "
                f"Speaker?={s['unassigned_words']:3d} ({s['unassigned_ratio']*100:.1f}%) "
                f"| WDER vs consensus={vc['wder']*100:.1f}% (wrong={vc['wrong_speaker']}, unass={vc['hyp_unassigned_on_ref']})"
            )


def _find_job_wav(run_dir: Path, out_root: Path, job_id: str) -> Path | None:
    candidates = [
        run_dir / "inputs" / f"{job_id}.pcm16.wav",
        out_root.parent / "inputs" / f"{job_id}.pcm16.wav",
        out_root.parent.parent / "inputs" / f"{job_id}.pcm16.wav",
        run_dir / "input.pcm16.wav",
    ]
    return next((c for c in candidates if c.is_file()), None)


def _parse_job_path_bindings(
    raw_items: Sequence[str] | None,
    job_ids: Sequence[str],
    flag_name: str,
) -> dict[str, Path]:
    """Разбирает повторяемые флаги `PATH` (только при 1 записи) или `JOB_ID=PATH`."""
    bindings: dict[str, Path] = {}
    if not raw_items:
        return bindings
    known = set(job_ids)
    for item in raw_items:
        if "=" in item:
            jid, raw_path = item.split("=", 1)
            jid = jid.strip()
            if jid not in known:
                raise ValueError(
                    f"{flag_name}: неизвестный job_id {jid!r} (доступны: {', '.join(job_ids)})"
                )
        else:
            if len(job_ids) != 1:
                raise ValueError(
                    f"{flag_name}: без префикса JOB_ID= путь допустим только для одной записи "
                    f"(найдено {len(job_ids)}: {', '.join(job_ids)})"
                )
            jid = job_ids[0]
            raw_path = item
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{flag_name}: файл не найден: {path}")
        bindings[jid] = path
    return bindings


def analyze_batch(
    run_dir: Path,
    *,
    refs_by_job: Mapping[str, Path] | None = None,
    sidecars_by_job: Mapping[str, Path] | None = None,
    audit_dir: Path | None = None,
) -> dict[str, Any]:
    """Разбирает пакетный прогон (`out/<job_id>/run_meta.json`) и сохраняет сводку корпуса."""
    out_root = run_dir / "out" if (run_dir / "out").is_dir() else run_dir
    job_dirs = sorted(p.parent for p in out_root.glob("*/run_meta.json"))
    if not job_dirs:
        raise FileNotFoundError(f"В {out_root} не найдены подкаталоги <job_id>/run_meta.json")

    known_ids = {d.name for d in job_dirs}
    for label, mapping in (("refs_by_job", refs_by_job), ("sidecars_by_job", sidecars_by_job)):
        if mapping:
            unknown = sorted(set(mapping) - known_ids)
            if unknown:
                raise ValueError(f"{label}: неизвестные job_id {unknown}")

    single_html_target = (
        audit_dir is not None
        and len(job_dirs) == 1
        and audit_dir.suffix.lower() in {".html", ".htm"}
    )
    if audit_dir is not None and len(job_dirs) > 1 and audit_dir.suffix.lower() in {".html", ".htm"}:
        raise ValueError("Для пачки из нескольких записей --audit-html должен указывать каталог, а не .html-файл")

    recordings: dict[str, Any] = {}
    total_duration = 0.0
    for job_dir in job_dirs:
        job_id = job_dir.name
        print(f"\n================ {job_id} ================")
        wav_cand = _find_job_wav(run_dir, out_root, job_id)
        if audit_dir is None:
            audit_path = None
        elif single_html_target:
            audit_path = audit_dir
        else:
            audit_path = audit_dir / f"audit_{job_id}.html"
        m = analyze_run(
            job_dir,
            existing_ref=(refs_by_job or {}).get(job_id),
            existing_sidecar=(sidecars_by_job or {}).get(job_id),
            audio_wav=wav_cand,
            audit_html=audit_path,
            print_report=True,
        )
        recordings[job_id] = m
        total_duration += float(m["duration_s"])

    corpus = {
        "recording_count": len(recordings),
        "total_duration_s": round(total_duration, 3),
        "recordings": recordings,
    }
    (out_root / "corpus_metrics_anonymized.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return corpus


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Анализ результатов Colab-ансамбля (одна запись или пачка).")
    parser.add_argument("--run-dir", required=True, type=Path, help="Каталог прогона (с подпапкой out/).")
    parser.add_argument(
        "--existing-ref",
        action="append",
        default=None,
        help="Опорные интервалы: PATH (для 1 записи) или JOB_ID=PATH (можно повторять).",
    )
    parser.add_argument(
        "--existing-sidecar",
        action="append",
        default=None,
        help="Локальный sidecar: PATH (для 1 записи) или JOB_ID=PATH (можно повторять).",
    )
    parser.add_argument(
        "--audit-html",
        type=Path,
        default=None,
        help="Путь для HTML-аудита (.html для 1 записи или каталог для пачки; строго вне Git).",
    )
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    out_root = run_dir / "out" if (run_dir / "out").is_dir() else run_dir
    if (out_root / "run_meta.json").is_file():
        meta = json.loads((out_root / "run_meta.json").read_text(encoding="utf-8"))
        jid = str(meta.get("job_id") or out_root.name)
        try:
            refs = _parse_job_path_bindings(args.existing_ref, [jid], "--existing-ref")
            sidecars = _parse_job_path_bindings(args.existing_sidecar, [jid], "--existing-sidecar")
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        analyze_run(
            out_root,
            existing_ref=refs.get(jid),
            existing_sidecar=sidecars.get(jid),
            audio_wav=_find_job_wav(run_dir, out_root, jid),
            audit_html=args.audit_html,
            print_report=True,
        )
    else:
        job_dirs = sorted(p.parent for p in out_root.glob("*/run_meta.json"))
        if not job_dirs:
            parser.error(f"В {out_root} не найдены run_meta.json или <job_id>/run_meta.json")
        job_ids = [d.name for d in job_dirs]
        try:
            refs = _parse_job_path_bindings(args.existing_ref, job_ids, "--existing-ref")
            sidecars = _parse_job_path_bindings(args.existing_sidecar, job_ids, "--existing-sidecar")
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        analyze_batch(
            run_dir,
            refs_by_job=refs,
            sidecars_by_job=sidecars,
            audit_dir=args.audit_html,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
