"""Turn gathered audio and captions into reviewed OmniVoice training manifests.

    python dataset_preparing.py segment   # cut 24 kHz mono segments + review CSVs
    (edit dataset/review/<video_id>.csv while listening to the audio)
    python dataset_preparing.py export    # apply acceptance rules, split, write manifests

In a review CSV, set transcript_status to "human_verified" only when the text matches
the audio word for word, one speaker (the listed speaker_id) is talking, there is no
music, overlap or heavy noise, and no word is cut off. Otherwise set "rejected" and a
rejection_reason. Clear any prefilled rejection_reason when accepting. Segments left as
"auto_generated" are never exported for training.

Not automated here: VAD, diarization, forced alignment, ASR verification, and music or
overlap detection. Cut points come from caption timestamps snapped to quiet audio, so
the human review is what establishes alignment and speaker identity.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from dataset_gathering import (
    APPROVED_RIGHTS, DEFAULT_DATA_DIR, get_speaker, is_true, parse_video_id,
    read_json, rights_status, write_json, write_text_atomic,
)

SAMPLE_RATE = 24_000
HOP = SAMPLE_RATE // 100          # 10 ms
FRAME = SAMPLE_RATE // 50         # 20 ms
MIN_SECONDS, MAX_SECONDS = 1.0, 30.0
MAX_CLIPPING_RATIO = 0.001
TRAINABLE_STATUSES = {"human_verified", "asr_verified"}
REVIEW_COLUMNS = [
    "sample_id", "audio_file", "duration_seconds", "speaker_id",
    "transcript_status", "rejection_reason", "flags", "text",
]


# --------------------------------------------------------------------------- text

CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ـ": None,
    **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)},   # Arabic-Indic digits
})
# Short vowels, tanween, shadda, sukun. Hamza and madda (U+0653-0655) are kept.
DIACRITICS = re.compile("[ً-ْٰ]")
INVISIBLE = re.compile("[​‍‎‏‪-‮⁦-⁩﻿]")
BRACKETED = re.compile(r"\[[^\]]*\]|[♪♫]+")
MUSIC = re.compile(r"موسیقی|آهنگ|music|[♪♫]", re.I)
SPEAKER_MARK = re.compile(r">>+|^\s*[-–—]\s+")


def normalize_text(text):
    """Unicode clean-up only. Wording, colloquial forms and numbers are left as written."""
    text = unicodedata.normalize("NFC", text).translate(CHAR_MAP)
    text = unicodedata.normalize("NFC", INVISIBLE.sub("", DIACRITICS.sub("", text)))
    text = re.sub(r"\s+", " ", text)
    text = re.sub("‌{2,}", "‌", text)
    text = re.sub("‌* ‌*", " ", text)
    return text.strip(" ‌")


def persian_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters)


# --------------------------------------------------------------------------- captions

def parse_captions(path, automatic):
    """Return timed units: words for automatic captions, cues for human ones."""
    units = []
    for event in read_json(path).get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        start = event.get("tStartMs", 0) / 1000
        end = start + event.get("dDurationMs", 0) / 1000
        if automatic:
            for seg in segs:
                text = seg.get("utf8", "").strip()
                if text:
                    units.append({"start": start + seg.get("tOffsetMs", 0) / 1000,
                                  "end": end, "text": text})
        else:
            text = "".join(s.get("utf8", "") for s in segs).strip()
            if text:
                units.append({"start": start, "end": end, "text": text})

    units.sort(key=lambda u: u["start"])
    for i, unit in enumerate(units):
        if i + 1 < len(units):
            unit["end"] = min(unit["end"], units[i + 1]["start"])
        if automatic:   # word end times are not provided
            unit["end"] = min(unit["end"], unit["start"] + 1.5)
        unit["end"] = max(unit["end"], unit["start"] + 0.05)

        raw = unit["text"]
        markers = BRACKETED.findall(raw)
        unit["music"] = any(MUSIC.search(m) for m in markers)
        unit["noise"] = bool(markers) and not unit["music"]
        unit["speaker_change"] = bool(SPEAKER_MARK.search(raw))
        unit["text"] = normalize_text(SPEAKER_MARK.sub(" ", BRACKETED.sub(" ", raw)))
    return units


def parse_time(value):
    if isinstance(value, (int, float)):
        return float(value)
    seconds = 0.0
    for part in str(value).split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def split_runs(units, excluded, max_gap):
    """Split units where a segment must never cross: pauses, markers, excluded ranges."""
    runs, current = [], []
    for unit in units:
        blocked = not unit["text"] or any(
            unit["start"] < b and unit["end"] > a for a, b in excluded
        )
        if current and (blocked or unit["speaker_change"]
                        or unit["start"] - current[-1]["end"] > max_gap):
            runs.append(current)
            current = []
        if not blocked:
            current.append(unit)
    if current:
        runs.append(current)
    return runs


# --------------------------------------------------------------------------- audio

def decode_audio(path):
    """Decode the original file once, straight to 24 kHz mono float."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace").strip())
    return np.frombuffer(proc.stdout, dtype=np.float32)


def frame_levels(audio):
    """RMS level in dBFS of 20 ms frames every 10 ms."""
    squared = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    starts = np.arange(0, max(len(audio) - FRAME, 0) + 1, HOP)
    ends = np.minimum(starts + FRAME, len(audio))
    power = (squared[ends] - squared[starts]) / FRAME
    return 10 * np.log10(np.maximum(power, 1e-10))


class Levels:
    def __init__(self, audio):
        self.db = frame_levels(audio)
        self.noise = float(np.percentile(self.db, 5))
        self.speech = float(np.percentile(self.db, 90))
        self.quiet = min(max(self.noise + 8, self.speech - 30), self.speech - 15)

    def index(self, seconds):
        return int(np.clip(seconds * SAMPLE_RATE / HOP, 0, len(self.db) - 1))

    def quietest(self, low, high):
        """Return (time, is_quiet) for the quietest frame between two times."""
        a, b = self.index(low), self.index(high) + 1
        i = a + int(np.argmin(self.db[a:b]))
        return (i * HOP + FRAME / 2) / SAMPLE_RATE, bool(self.db[i] <= self.quiet)


def segment_run(run, levels, lower, upper, target, maximum):
    """Choose cut points so segments are near the target length and end in quiet audio.

    lower/upper keep the cuts away from neighbouring runs and excluded ranges.
    Yields (units, start, end, boundary_is_quiet).
    """
    cuts = [levels.quietest(max(lower, run[0]["start"] - 0.35), run[0]["start"] + 0.05)]
    for prev, nxt in zip(run, run[1:]):
        low = max(min(prev["end"], nxt["start"]) - 0.3, prev["start"] + 0.05)
        cuts.append(levels.quietest(low, max(nxt["start"] + 0.12, low)))
    last = run[-1]["end"]
    cuts.append(levels.quietest(min(last - 0.1, upper), min(last + 0.5, upper)))

    n = len(run)
    best, back = [0.0] + [float("inf")] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            duration = cuts[j][0] - cuts[i][0]
            if duration > maximum and i < j - 1:
                break
            cost = ((duration - target) / target) ** 2
            cost += 0 if cuts[j][1] else 10               # cutting through sound
            cost += 3 if duration < 2 else 0
            cost -= 0.3 if run[j - 1]["text"].endswith((".", "!", "?", "؟", "…")) else 0
            if best[i] + cost < best[j]:
                best[j], back[j] = best[i] + cost, i

    bounds = [n]
    while bounds[-1] > 0:
        bounds.append(back[bounds[-1]])
    bounds.reverse()
    for i, j in zip(bounds, bounds[1:]):
        yield run[i:j], cuts[i][0], cuts[j][0], cuts[i][1] and cuts[j][1]


def trim_silence(levels, start, end, pad=0.15):
    a, b = levels.index(start), levels.index(end) + 1
    active = np.nonzero(levels.db[a:b] > levels.quiet)[0]
    if not len(active):
        return start, end
    first = (a + active[0]) * HOP / SAMPLE_RATE
    last = ((a + active[-1]) * HOP + FRAME) / SAMPLE_RATE
    return max(start, first - pad), min(end, last + pad)


def quality(clip, levels):
    peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
    loudness = None
    if len(clip) >= int(0.4 * SAMPLE_RATE):
        value = torchaudio.functional.loudness(
            torch.from_numpy(clip.copy())[None], SAMPLE_RATE
        ).item()
        loudness = round(value, 2) if np.isfinite(value) else None
    voiced = float(np.percentile(frame_levels(clip), 75)) if len(clip) else -100.0
    return {
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-10)), 2),
        "clipping_ratio": round(float(np.mean(np.abs(clip) >= 0.999)), 6) if len(clip) else 0.0,
        "estimated_loudness_lufs": loudness,
        # Rough screening value: segment level against the quietest 5% of the recording.
        "snr_db": round(voiced - levels.noise, 1),
        "music_probability": None,
        "overlap_probability": None,
        "speech_probability": None,
    }


# --------------------------------------------------------------------------- segment

def write_csv(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=REVIEW_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    # The BOM lets spreadsheet programs open Persian text correctly.
    write_text_atomic(path, buffer.getvalue(), encoding="utf-8-sig")


def write_jsonl(path, rows):
    write_text_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def load_entries(data_dir):
    entries = {}
    for entry in read_json(data_dir / "youtube.json", []):
        video_id = parse_video_id(str(entry.get("link") or ""))
        if video_id:
            entries.setdefault(video_id, entry)
    return entries


def segment_video(data_dir, record, entry, args):
    video_id = record["video_id"]
    caption = next(c for c in record["captions"] if c["path"] == record["primary_caption"])
    automatic = caption["source"] == "automatic"
    audio = decode_audio(data_dir / record["audio_path"])
    if len(audio) < SAMPLE_RATE:
        raise RuntimeError("audio is shorter than one second")
    total = len(audio) / SAMPLE_RATE
    levels = Levels(audio)

    units = parse_captions(data_dir / caption["path"], automatic)
    units = [u for u in units if u["start"] < total]
    excluded = [(parse_time(a), parse_time(b)) for a, b in entry.get("exclude_ranges") or []]
    # Markers and excluded ranges are walls that cut points may not cross.
    walls = excluded + [(u["start"], u["end"]) for u in units if not u["text"]]
    runs = split_runs(units, excluded, args.max_gap)

    audio_dir = data_dir / "prepared" / "audio" / video_id
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True)

    segments, rows, previous_end = [], [], 0.0
    for r, run in enumerate(runs):
        first, last = run[0]["start"], run[-1]["end"]
        lower = max([previous_end] + [b for _, b in walls if b <= first])
        upper = min([total] + [a for a, _ in walls if a >= last]
                    + ([runs[r + 1][0]["start"]] if r + 1 < len(runs) else []))
        for chunk, start, end, clean in segment_run(
            run, levels, lower, upper, args.target_seconds, args.max_seconds
        ):
            start, end = trim_silence(levels, max(start, lower), min(end, upper, total))
            previous_end = end
            clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
            if not len(clip):
                continue
            sample_id = f"fa_{video_id}_{len(segments) + 1:05d}"
            path = audio_dir / f"{sample_id}.wav"
            sf.write(path, np.clip(clip, -1.0, 32767 / 32768), SAMPLE_RATE, subtype="PCM_16")

            text = normalize_text(" ".join(u["text"] for u in chunk))
            metrics = quality(clip, levels)
            duration = round(len(clip) / SAMPLE_RATE, 3)

            reason = ""
            if any(u["music"] for u in chunk):
                reason = "music_present"
            elif duration < MIN_SECONDS:
                reason = "too_short"
            elif duration > MAX_SECONDS:
                reason = "too_long_unsegmented"
            elif metrics["clipping_ratio"] > MAX_CLIPPING_RATIO:
                reason = "clipping_or_distortion"
            elif persian_ratio(text) < 0.7:
                reason = "non_persian_or_mixed_unusable"

            flags = [name for name, on in (
                ("boundary_uncertain", not clean),
                ("digits", bool(re.search(r"\d", text))),
                ("latin_text", bool(re.search(r"[A-Za-z]", text))),
                ("noise_marker", any(u["noise"] for u in chunk)),
                ("speaker_change", chunk[0]["speaker_change"]),
                ("under_2s", duration < 2),
            ) if on]

            segments.append({
                "sample_id": sample_id,
                "text": text,
                "audio_path": str(path.relative_to(data_dir)),
                "audio_sha256": hashlib.sha256(clip.tobytes()).hexdigest(),
                "duration_seconds": duration,
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "source_video_id": video_id,
                "start_time_seconds": round(start, 3),
                "end_time_seconds": round(end, 3),
                "language": "fa",
                "transcript_source": f"youtube_{'auto' if automatic else 'human'}_caption",
                **metrics,
                "clipping_detected": metrics["clipping_ratio"] > MAX_CLIPPING_RATIO,
                "flags": flags,
            })
            rows.append({
                "sample_id": sample_id,
                "audio_file": str(path),
                "duration_seconds": duration,
                "speaker_id": get_speaker(entry),
                "transcript_status": "rejected" if reason else "auto_generated",
                "rejection_reason": reason,
                "flags": " ".join(flags),
                "text": text,
            })

    write_jsonl(data_dir / "prepared" / "segments" / f"{video_id}.jsonl", segments)
    write_csv(data_dir / "review" / f"{video_id}.csv", rows)
    rejected = sum(bool(r["rejection_reason"]) for r in rows)
    hours = sum(s["duration_seconds"] for s in segments) / 3600
    print(f"{video_id}: {len(segments)} segments ({hours:.2f} h), {rejected} auto-rejected")


def cmd_segment(args):
    data_dir = args.data_dir.resolve()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required")
    entries = load_entries(data_dir)
    failed = 0
    for record_path in sorted((data_dir / "sources").glob("*.json")):
        record = read_json(record_path)
        video_id = record["video_id"]
        if args.video and video_id not in args.video:
            continue
        if video_id not in entries:
            print(f"{video_id}: not in youtube.json, skipped")
            continue
        if not record.get("audio_path") or not record.get("primary_caption"):
            print(f"{video_id}: audio or captions missing, skipped")
            continue
        review = data_dir / "review" / f"{video_id}.csv"
        if review.exists():
            if not args.force:
                print(f"{video_id}: review file exists, skipped (--force to redo)")
                continue
            backup = review.with_name(f"{video_id}.{datetime.now():%Y%m%d-%H%M%S}.csv.bak")
            shutil.copy2(review, backup)
            print(f"{video_id}: previous review saved as {backup.name}")
        try:
            segment_video(data_dir, record, entries[video_id], args)
        except (RuntimeError, OSError, ValueError, StopIteration) as error:
            print(f"{video_id}: failed: {error}")
            failed += 1
    if failed:
        raise SystemExit(1)


# --------------------------------------------------------------------------- export

def read_review(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(REVIEW_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: missing columns {sorted(missing)} (save as comma-separated CSV)")
        return {row["sample_id"]: row for row in reader}


def judge(segment, row, entry, speaker):
    """Apply the mandatory checks. Returns (review_status, rejection_reason)."""
    status = row["transcript_status"].strip().lower()
    reason = row["rejection_reason"].strip()
    if status == "rejected":
        return "rejected", reason or "transcript_mismatch"
    if reason:
        return "rejected", reason
    if rights_status(entry) not in APPROVED_RIGHTS:
        return "rejected", "rights_not_cleared"
    if speaker and speaker.get("rights_status") in {"denied", "not_cleared"}:
        return "rejected", "rights_not_cleared"
    if status not in TRAINABLE_STATUSES:
        return "pending", "transcript_not_verified"
    if not speaker or speaker.get("identity_review_status") not in {"reviewed", "verified"}:
        return "pending", "speaker_uncertain"
    # Only a person listening can confirm who speaks when the video has several voices.
    if status == "asr_verified" and not is_true(entry.get("single_speaker")):
        return "pending", "speaker_uncertain"
    if segment["duration_seconds"] < MIN_SECONDS:
        return "rejected", "too_short"
    if segment["duration_seconds"] > MAX_SECONDS:
        return "rejected", "too_long_unsegmented"
    if not segment["text"]:
        return "rejected", "transcript_mismatch"
    return "accepted", ""


def assign_splits(accepted, saved, unseen, dev_share, test_share):
    """Split by source video. Earlier assignments are kept so test data stays held out."""
    duration, owners = defaultdict(float), defaultdict(Counter)
    for s in accepted:
        duration[s["source_video_id"]] += s["duration_seconds"]
        owners[s["source_video_id"]][s["speaker_id"]] += s["duration_seconds"]

    splits = dict(saved)
    known = [v for v in duration if not set(owners[v]) & unseen]
    total = sum(duration[v] for v in known)
    new = sorted((v for v in known if v not in splits),
                 key=lambda v: hashlib.sha256(v.encode()).hexdigest())
    used = Counter()
    for v in known:
        if v in splits:
            used[splits[v]] += duration[v]

    for i, video in enumerate(new):
        speaker = owners[video].most_common(1)[0][0]
        # A held-out video needs another video of the same speaker that is, or can be, in train.
        others = [v for v in known if v != video and speaker in owners[v]
                  and (splits.get(v) == "train" or v in new[i + 1:])]
        deficits = {"dev": dev_share * total - used["dev"],
                    "test": test_share * total - used["test"]}
        choice = max(deficits, key=deficits.get)
        # Hold out only if that brings the split closer to its target share.
        if not others or duration[video] >= 2 * deficits[choice]:
            choice = "train"
        splits[video] = choice
        used[choice] += duration[video]
    return splits


def cmd_export(args):
    data_dir = args.data_dir.resolve()
    entries = load_entries(data_dir)
    speakers = {s["speaker_id"]: s for s in read_json(data_dir / "speakers.json", [])}
    records = {r["video_id"]: r for r in
               (read_json(p) for p in sorted((data_dir / "sources").glob("*.json")))}

    samples, seen_audio, seen_text = [], set(), set()
    for path in sorted((data_dir / "prepared" / "segments").glob("*.jsonl")):
        video_id = path.stem
        review_path = data_dir / "review" / f"{video_id}.csv"
        if video_id not in entries or video_id not in records or not review_path.exists():
            print(f"{video_id}: missing list entry, source record or review file, skipped")
            continue
        entry, record, review = entries[video_id], records[video_id], read_review(review_path)
        for line in path.read_text(encoding="utf-8").splitlines():
            segment = json.loads(line)
            row = review.get(segment["sample_id"])
            if not row:      # a deleted row counts as a rejection
                row = {"transcript_status": "rejected", "rejection_reason": "",
                       "speaker_id": "", "text": segment["text"]}
            speaker_id = row["speaker_id"].strip()
            speaker = speakers.get(speaker_id)
            text = normalize_text(row["text"])
            if text != segment["text"]:
                segment["transcript_source"] = "human_corrected_" + segment["transcript_source"]
            segment["text"] = text
            status, reason = judge(segment, row, entry, speaker)

            audio_path = data_dir / segment["audio_path"]
            if status == "accepted" and not audio_path.is_file():
                status, reason = "rejected", "corrupt_audio"
            if status == "accepted":
                # Short phrases legitimately recur, so only long identical text counts.
                long_text = text if len(text) >= 40 else None
                if segment["audio_sha256"] in seen_audio or long_text in seen_text:
                    status, reason = "rejected", "duplicate"
                else:
                    seen_audio.add(segment["audio_sha256"])
                    if long_text:
                        seen_text.add(long_text)

            samples.append({
                **segment,
                "speaker_id": speaker_id,
                "gender": (speaker or {}).get("gender", "unknown"),
                "source_platform": "youtube",
                "source_channel_id": record.get("channel_id"),
                "source_url": record.get("source_url"),
                "dialect": entry.get("dialect") or "unknown",
                "speaking_style": entry.get("speaking_style") or "unknown",
                "transcript_status": row["transcript_status"].strip().lower(),
                "rights_status": rights_status(entry),
                "review_status": status,
                "rejection_reason": reason,
            })

    accepted = [s for s in samples if s["review_status"] == "accepted"]
    unseen = {i for i, s in speakers.items() if is_true(s.get("unseen_test"))}
    split_path = data_dir / "splits.json"
    splits = assign_splits(accepted, read_json(split_path, {}), unseen,
                           args.dev_share, args.test_share)
    write_json(split_path, splits)

    manifests = {"train": [], "dev": [], "test": [], "test_unseen": []}
    unseen_videos = {s["source_video_id"] for s in accepted if s["speaker_id"] in unseen}
    for s in accepted:
        if s["speaker_id"] in unseen:
            s["split"] = "test_unseen"
        elif s["source_video_id"] in unseen_videos:
            s["split"] = "held_out"        # same recording as an unseen speaker
            continue
        else:
            s["split"] = splits[s["source_video_id"]]
        line = {
            "id": s["sample_id"],
            "audio_path": str(data_dir / s["audio_path"]),
            "text": s["text"],
            "language_id": "fa",
        }
        # OmniVoice ignores speaker_id; gender is an attribute its instruct field accepts.
        if s["gender"] in {"male", "female"}:
            line["instruct"] = s["gender"]
        manifests[s["split"]].append(line)

    export_dir = data_dir / "export"
    write_jsonl(export_dir / "segments.jsonl", samples)
    for name, lines in manifests.items():
        write_jsonl(export_dir / f"{name}.jsonl", lines)

    def hours(items):
        return round(sum(s["duration_seconds"] for s in items) / 3600, 4)

    def hours_by(key, items):
        groups = defaultdict(list)
        for s in items:
            groups[s[key]].append(s)
        return {k: hours(v) for k, v in sorted(groups.items())}

    train_speakers = {s["speaker_id"] for s in accepted if s["split"] == "train"}
    warnings = []
    for name in ("dev", "test"):
        if accepted and not manifests[name]:
            warnings.append(f"{name} split is empty: it needs more videos (at least two per "
                            "speaker, some small enough to fit the target share)")
        missing = {s["speaker_id"] for s in accepted if s["split"] == name} - train_speakers
        if missing:
            warnings.append(f"{name} speakers absent from train: {sorted(missing)}")
    digits = sum(bool(re.search(r"\d", s["text"])) for s in accepted)
    if digits:
        warnings.append(f"{digits} accepted transcripts contain digits; check the number policy")

    report = {
        "raw_audio_hours": round(sum(
            r.get("audio_duration_seconds") or 0 for r in records.values()) / 3600, 4),
        "accepted_speech_hours": hours(accepted),
        "accepted_segments": len(accepted),
        "average_segment_seconds": round(float(np.mean(
            [s["duration_seconds"] for s in accepted])), 2) if accepted else 0,
        "human_verified_rate": round(sum(
            s["transcript_status"] == "human_verified" for s in samples) / max(len(samples), 1), 4),
        "rights_cleared_hours": hours([s for s in samples if s["rights_status"] in APPROVED_RIGHTS]),
        "hours_by_speaker": hours_by("speaker_id", accepted),
        "hours_by_gender": hours_by("gender", accepted),
        "hours_by_dialect": hours_by("dialect", accepted),
        "hours_by_style": hours_by("speaking_style", accepted),
        "hours_by_split": hours_by("split", accepted),
        "rejected_by_reason": dict(Counter(
            s["rejection_reason"] for s in samples if s["review_status"] == "rejected")),
        "pending_by_reason": dict(Counter(
            s["rejection_reason"] for s in samples if s["review_status"] == "pending")),
        "warnings": warnings,
    }
    write_json(export_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nManifests written to {export_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    commands = parser.add_subparsers(dest="command", required=True)

    seg = commands.add_parser("segment", help="cut audio into segments and write review files")
    seg.add_argument("--video", action="append", help="only this video ID (repeatable)")
    seg.add_argument("--force", action="store_true", help="redo reviewed videos (CSV is backed up)")
    seg.add_argument("--target-seconds", type=float, default=7.0)
    seg.add_argument("--max-seconds", type=float, default=20.0)
    seg.add_argument("--max-gap", type=float, default=1.0, help="always split at longer pauses")
    seg.set_defaults(func=cmd_segment)

    exp = commands.add_parser("export", help="write OmniVoice manifests from reviewed segments")
    exp.add_argument("--dev-share", type=float, default=0.10)
    exp.add_argument("--test-share", type=float, default=0.05)
    exp.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
