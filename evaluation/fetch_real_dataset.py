"""Sample a clean, band-balanced dataset of 1,000 real Academic IELTS Writing essays
(100 per half-band from 4.0 to 8.5+, including 200 essays at Band 8.0–9.0) from
`ndtran0101/writing9-ielts-essays` on HuggingFace using fast HTTP Range requests.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import urllib.request

TEST_URL = "https://huggingface.co/datasets/ndtran0101/writing9-ielts-essays/resolve/main/data/test.jsonl"
TEST_BYTES = 111329302
TRAIN_URL = "https://huggingface.co/datasets/ndtran0101/writing9-ielts-essays/resolve/main/data/train.jsonl"
TRAIN_BYTES = 259692521
OUT_PATH = Path(__file__).resolve().parent / "dataset" / "real_ielts_essays.json"

TARGET_PER_BAND = 100  # 10 half-band bins (4.0 .. 8.5+) -> 1,000 balanced real essays
VALID_BANDS = (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5)
LETTER_RE = re.compile(r"^\s*dear\b", re.IGNORECASE)


def _parse_band(val) -> float | None:
    if val is None:
        return None
    m = re.search(r"(\d(?:\.\d)?)", str(val))
    if not m:
        return None
    score = float(m.group(1))
    if 1.0 <= score <= 9.0 and abs(score * 2 - round(score * 2)) < 1e-6:
        return round(score * 2) / 2.0
    return None


def _fetch_chunk(url: str, total_bytes: int, start: int, size: int = 450000) -> list[str]:
    end = min(total_bytes - 1, start + size)
    req = urllib.request.Request(
        url, headers={"User-Agent": "ielts-writing-analyzer/1.0", "Range": f"bytes={start}-{end}"}
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        lines = resp.read().decode("utf-8", errors="ignore").splitlines()
    return lines[1:-1] if len(lines) > 2 else []


def _collect_from_url(
    url: str,
    total_bytes: int,
    fractions: list[float],
    buckets: dict[float, list[dict]],
    seen_hashes: set[str],
) -> None:
    for frac in fractions:
        if all(len(buckets[b]) >= TARGET_PER_BAND for b in VALID_BANDS):
            return
        start = int(total_bytes * frac)
        try:
            lines = _fetch_chunk(url, total_bytes, start)
        except Exception as exc:
            print(f"Skip {frac:.3f}: {exc}")
            continue

        for line in lines:
            try:
                row = json.loads(line)
            except Exception:
                continue

            prompt = (row.get("question") or "").strip()
            essay = (row.get("essay") or "").strip()
            if len(prompt) < 20 or len(essay) < 400 or len(essay) > 4000:
                continue
            if LETTER_RE.match(essay):
                continue

            overall = _parse_band(row.get("band_overall"))
            tr = _parse_band(row.get("band_task"))
            cc = _parse_band(row.get("band_coherence"))
            lr = _parse_band(row.get("band_lexical"))
            gra = _parse_band(row.get("band_grammar"))
            if None in (overall, tr, cc, lr, gra):
                continue

            bucket = 8.5 if overall >= 8.5 else overall
            if bucket not in buckets or len(buckets[bucket]) >= TARGET_PER_BAND:
                continue

            h = hashlib.sha1(essay[:300].lower().encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            raw_task = str(row.get("task_type") or "").lower()
            is_task1 = (
                "task 1" in raw_task
                or "graph" in prompt.lower()
                or "chart" in prompt.lower()
                or "table" in prompt.lower()
                or "diagram" in prompt.lower()
            )
            prompt_group = "P_" + hashlib.sha1(prompt[:120].lower().encode("utf-8")).hexdigest()[:8]

            buckets[bucket].append(
                {
                    "id": f"W9_{row.get('id') or len(seen_hashes)}",
                    "author_id": prompt_group,
                    "source": "ndtran0101/writing9-ielts-essays",
                    "task_type": "task1" if is_task1 else "task2",
                    "prompt": prompt,
                    "essay": essay,
                    "is_off_topic": False,
                    "task_response": tr,
                    "coherence_cohesion": cc,
                    "lexical_resource": lr,
                    "grammatical_range": gra,
                    "overall": overall,
                }
            )


def main() -> None:
    buckets: dict[float, list[dict]] = {b: [] for b in VALID_BANDS}
    seen_hashes: set[str] = set()

    # Probe across train.jsonl first (259 MB, huge diversity), then top up any remaining bands from test.jsonl
    train_fracs = [i / 35.0 for i in range(0, 35)] + [0.975, 0.985, 0.992, 0.996]
    _collect_from_url(TRAIN_URL, TRAIN_BYTES, train_fracs, buckets, seen_hashes)

    if not all(len(buckets[b]) >= TARGET_PER_BAND for b in VALID_BANDS):
        test_fracs = [i / 25.0 for i in range(0, 25)] + [0.97, 0.985, 0.992]
        _collect_from_url(TEST_URL, TEST_BYTES, test_fracs, buckets, seen_hashes)

    collected = [rec for b in VALID_BANDS for rec in buckets[b]]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved {len(collected)} clean Academic IELTS essays to {OUT_PATH}")
    print("Band distribution:", sorted(Counter(r["overall"] for r in collected).items()))
    print("Task distribution:", dict(Counter(r["task_type"] for r in collected)))


if __name__ == "__main__":
    main()
