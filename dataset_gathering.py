"""Download Persian captions and original audio for the videos in dataset/youtube.json.

Covers steps 1-3 of the pipeline in persian_omnivoice_dataset_specification.md
(source registration, audio extraction, caption retrieval).

Outputs, all under the data directory:
    raw_voices/<video_id>.<ext>             original audio, never converted
    raw_texts/<video_id>.<lang>.json3       captions with timestamps
    sources/<video_id>.json                 source metadata written by this script
    speakers.json                           speaker table (you fill in the details)

Examples:
    python dataset_gathering.py --add-fields        # add the new fields to youtube.json
    python dataset_gathering.py                     # download rights-cleared videos
    python dataset_gathering.py --single-speaker true --dialect iranian_standard
    python dataset_gathering.py --captions-only
    python dataset_gathering.py --proxy socks5://127.0.0.1:1080
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "dataset"

APPROVED_RIGHTS = {"permission_granted", "licensed", "own_content"}

# Fields a person fills in for each video. "link", "finished" and "Speaker" already exist.
ENTRY_DEFAULTS = {
    "rights_status": "pending",
    "rights_scope": [],
    "rights_note": "",
    "single_speaker": None,
    "speaking_style": "unknown",
    "dialect": "unknown",
    "exclude_ranges": [],
    "notes": "",
}


# --------------------------------------------------------------------------- shared helpers

def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_text_atomic(path, text, encoding="utf-8"):
    """Write through a temporary file so an interrupted run cannot truncate the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, data):
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=4) + "\n")


def get_speaker(entry):
    for key in ("speaker_id", "Speaker", "speaker"):
        value = str(entry.get(key) or "").strip()
        if value:
            return value
    return ""


def is_true(value):
    return str(value).strip().lower() in {"true", "yes", "1"}


def rights_status(entry):
    return str(entry.get("rights_status") or "pending").strip().lower()


def parse_video_id(link):
    """Return the 11-character video ID from the usual YouTube URL forms, else None."""
    url = urlparse(link.strip() if "://" in link else f"https://{link.strip()}")
    host = (url.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    parts = [p for p in url.path.split("/") if p]
    candidate = None
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in {"youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parts[:1] == ["watch"]:
            candidate = parse_qs(url.query).get("v", [None])[0]
        elif len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
            candidate = parts[1]
    if candidate and re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        return candidate
    return None


# --------------------------------------------------------------------------- yt-dlp

class YtDlpError(RuntimeError):
    pass


class YtDlp:
    def __init__(self, args):
        if args.yt_dlp:
            self.base = [args.yt_dlp]
        elif importlib.util.find_spec("yt_dlp"):
            self.base = [sys.executable, "-m", "yt_dlp"]
        elif shutil.which("yt-dlp"):
            self.base = [shutil.which("yt-dlp")]
        else:
            raise SystemExit('yt-dlp not found. Install it with: pip install "yt-dlp[default]"')

        self.common = ["--no-playlist", "--retries", "5", "--socket-timeout", "30"]
        # YouTube needs a JavaScript runtime; yt-dlp only enables deno by default.
        if not shutil.which("deno") and shutil.which("node"):
            self.common += ["--js-runtimes", "node"]
        if args.proxy:
            self.common += ["--proxy", args.proxy]
        if args.cookies:
            self.common += ["--cookies", args.cookies]
        if args.cookies_from_browser:
            self.common += ["--cookies-from-browser", args.cookies_from_browser]
        if args.sleep:
            self.common += ["--sleep-requests", str(args.sleep), "--sleep-subtitles", str(args.sleep)]

    def run(self, extra):
        proc = subprocess.run(self.base + self.common + extra, capture_output=True, text=True)
        self.last_stderr = proc.stderr
        if proc.returncode != 0:
            lines = proc.stderr.splitlines()
            errors = [ln for ln in lines if ln.startswith("ERROR")]
            # The warnings printed before an error often say why it happened.
            warnings = [ln for ln in lines if ln.startswith("WARNING")][-2:]
            raise YtDlpError("\n".join((errors + warnings) if errors else lines[-3:]))
        return proc.stdout

    def info(self, url):
        # The flag lets captions be read even when no audio stream is offered.
        return json.loads(self.run(["-J", "--ignore-no-formats-error", url]))

    def reason(self):
        """The warnings yt-dlp printed on its last call, which usually explain a blocked request."""
        return "\n".join(ln for ln in self.last_stderr.splitlines() if ln.startswith("WARNING"))


def has_media(info):
    """True if YouTube offered any audio or video stream (not just storyboard images)."""
    return any(
        f.get("acodec") not in (None, "none") or f.get("vcodec") not in (None, "none")
        for f in info.get("formats") or []
    )


# --------------------------------------------------------------------------- captions

def select_captions(info):
    """Return the original (not machine-translated) Persian caption tracks, human first."""
    tracks = []

    manual = info.get("subtitles") or {}
    keys = [
        k for k in manual
        if (k.lower() == "fa" or k.lower().startswith("fa-")) and k.lower() != "fa-af"
    ]
    if keys:
        keys.sort(key=lambda k: (k.lower() != "fa", k.lower() != "fa-ir", k))
        tracks.append({"language": keys[0], "source": "human"})

    auto = info.get("automatic_captions") or {}
    for key in ("fa-orig", "fa"):
        formats = auto.get(key)
        # A "tlang" parameter marks a translation from another language, not a transcript.
        if formats and not any("tlang=" in (f.get("url") or "") for f in formats):
            tracks.append({"language": key, "source": "automatic"})
            break

    return tracks


def download_captions(ytdlp, info_path, video_id, track, text_dir):
    target = text_dir / f"{video_id}.{track['language']}.json3"
    target.unlink(missing_ok=True)
    # Human and automatic tracks share a file name pattern, so request one kind at a time.
    flag = "--write-subs" if track["source"] == "human" else "--write-auto-subs"
    ytdlp.run([
        "--load-info-json", str(info_path),
        "--skip-download", "--ignore-no-formats-error", flag,
        "--sub-langs", re.escape(track["language"]),
        "--sub-format", "json3",
        "-o", str(text_dir / f"{video_id}.%(ext)s"),
    ])
    if not target.exists():
        raise YtDlpError(f"caption file was not created: {target.name}")
    return target


# --------------------------------------------------------------------------- audio

def find_audio(voice_dir, video_id):
    files = [
        p for p in voice_dir.glob(f"{video_id}.*")
        if p.suffix not in {".part", ".ytdl", ".json"} and ".part" not in p.name
    ]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def download_audio(ytdlp, info_path, video_id, voice_dir, force):
    extra = [
        "--load-info-json", str(info_path),
        # Original-language audio only where tracks are labelled; avoid the compressed "drc" variants.
        "-f", "ba[format_id!*=drc][language^=fa]/ba[format_id!*=drc]/ba/b",
        "-o", str(voice_dir / f"{video_id}.%(ext)s"),
    ]
    if force:
        extra.append("--force-overwrites")
    ytdlp.run(extra)
    path = find_audio(voice_dir, video_id)
    if not path:
        raise YtDlpError("audio file was not created")
    return path


def probe_audio(path):
    if not shutil.which("ffprobe"):
        return {}
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return {}
    data = json.loads(proc.stdout)
    stream = (data.get("streams") or [{}])[0]
    duration = (data.get("format") or {}).get("duration")
    return {
        "audio_codec": stream.get("codec_name"),
        "audio_sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "audio_channels": stream.get("channels"),
        "audio_duration_seconds": float(duration) if duration else None,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- gathering

def gather_video(ytdlp, entry, video_id, data_dir, args):
    """Collect one video. Returns (status, source_record)."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    text_dir, voice_dir = data_dir / "raw_texts", data_dir / "raw_voices"
    text_dir.mkdir(parents=True, exist_ok=True)
    voice_dir.mkdir(parents=True, exist_ok=True)
    record_path = data_dir / "sources" / f"{video_id}.json"
    previous = read_json(record_path, {})

    info = ytdlp.info(url)
    if info.get("live_status") in {"is_live", "is_upcoming"}:
        return "live_or_upcoming", None

    tracks = select_captions(info)
    if not tracks and not has_media(info):
        # A blocked request (bot check, login required) looks the same as a video without
        # captions, so report it as a failure instead of recording "no captions".
        raise YtDlpError("YouTube returned no captions and no streams.\n" + ytdlp.reason())
    language = info.get("language")
    if language and not language.lower().startswith("fa"):
        print(f"  warning: YouTube labels this video's language as '{language}', not Persian")

    record = {
        **previous,
        "video_id": video_id,
        "source_platform": "youtube",
        "source_url": url,
        "channel_id": info.get("channel_id"),
        "channel": info.get("channel"),
        "title": info.get("title"),
        "upload_date": info.get("upload_date"),
        "collection_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": info.get("duration"),
        "video_language": language,
        # Informational only: a YouTube license label is not proof of permission.
        "youtube_license": info.get("license"),
        "rights_status_at_collection": rights_status(entry),
    }

    if not tracks:
        record["captions"] = []
        write_json(record_path, record)
        return "no_persian_captions", record

    with tempfile.TemporaryDirectory() as tmp:
        info_path = Path(tmp) / "info.json"
        info_path.write_text(json.dumps(info), encoding="utf-8")

        captions = []
        for track in tracks:
            # Both kinds can use the language key "fa", so keep human and automatic apart.
            path = download_captions(ytdlp, info_path, video_id, track, text_dir)
            final = text_dir / f"{video_id}.{track['language']}.{track['source']}.json3"
            os.replace(path, final)
            captions.append({**track, "path": str(final.relative_to(data_dir))})
        record["captions"] = captions
        wanted = "automatic" if args.prefer_auto else "human"
        record["primary_caption"] = next(
            (c for c in captions if c["source"] == wanted), captions[0]
        )["path"]
        write_json(record_path, record)
        print("  captions: " + ", ".join(f"{c['language']} ({c['source']})" for c in captions))

        if args.captions_only:
            return "captions_only", record

        audio = download_audio(ytdlp, info_path, video_id, voice_dir, args.force)

    record["audio_path"] = str(audio.relative_to(data_dir))
    record["audio_sha256"] = sha256_file(audio)
    record.update(probe_audio(audio))
    write_json(record_path, record)
    print(f"  audio: {audio.name}")
    return "done", record


def update_entries(entries, values):
    """Add missing fields to entries that have a link, and fill unset ones from values.

    Values already chosen for a video are kept. Returns the number of changed entries.
    """
    changed = 0
    for entry in entries:
        if not str(entry.get("link") or "").strip():
            continue
        before = dict(entry)
        for key, default in ENTRY_DEFAULTS.items():
            entry.setdefault(key, default)
        for key, value in values.items():
            if entry[key] in (None, "", "unknown"):
                entry[key] = value
        changed += entry != before
    return changed


def sync_speakers(data_dir, entries):
    """Add new speakers to speakers.json and refresh their video lists; keep manual edits."""
    path = data_dir / "speakers.json"
    speakers = read_json(path, [])
    by_id = {s["speaker_id"]: s for s in speakers}
    videos = {}
    for entry in entries:
        speaker = get_speaker(entry)
        video_id = parse_video_id(str(entry.get("link") or ""))
        if speaker and video_id:
            videos.setdefault(speaker, set()).add(video_id)

    for speaker, ids in videos.items():
        if speaker not in by_id:
            by_id[speaker] = {
                "speaker_id": speaker,
                "display_name_or_alias": "",
                "gender": "unknown",
                "accent_or_dialect": "unknown",
                "voice_description": "",
                "source_video_ids": [],
                "rights_status": "pending",
                "identity_review_status": "pending",
                "unseen_test": False,
            }
            speakers.append(by_id[speaker])
        by_id[speaker]["source_video_ids"] = sorted(ids)

    if speakers:
        write_json(path, speakers)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--list", type=Path, help="video list (default: <data-dir>/youtube.json)")
    parser.add_argument("--add-fields", action="store_true",
                        help="add missing fields to entries that have a link, then exit")
    parser.add_argument("--single-speaker", choices=["true", "false"],
                        help="set single_speaker on videos where it is not set yet")
    parser.add_argument("--dialect",
                        choices=["iranian_standard", "tehrani_colloquial", "other", "unknown"],
                        help="set dialect on videos where it is not set yet")
    parser.add_argument("--allow-uncleared-rights", action="store_true",
                        help="also download videos whose rights_status is not approved "
                             "(they are still rejected at export)")
    parser.add_argument("--captions-only", action="store_true")
    parser.add_argument("--prefer-auto", action="store_true",
                        help="use automatic captions as primary even if human ones exist")
    parser.add_argument("--force", action="store_true", help="re-download finished videos")
    parser.add_argument("--proxy", help="proxy URL passed to yt-dlp")
    parser.add_argument("--cookies", help="cookies.txt file passed to yt-dlp")
    parser.add_argument("--cookies-from-browser", help="e.g. chrome, firefox, safari")
    parser.add_argument("--sleep", type=float, default=2.0, help="seconds between requests")
    parser.add_argument("--yt-dlp", help="path to a specific yt-dlp executable")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    list_path = args.list or data_dir / "youtube.json"
    entries = read_json(list_path)
    if entries is None:
        raise SystemExit(f"Video list not found: {list_path}")

    values = {}
    if args.single_speaker:
        values["single_speaker"] = args.single_speaker == "true"
    if args.dialect:
        values["dialect"] = args.dialect

    if args.add_fields or values:
        changed = update_entries(entries, values)
        if changed:
            write_json(list_path, entries)
        print(f"Updated fields in {changed} entries of {list_path}")
        if args.add_fields:
            sync_speakers(data_dir, entries)
            return

    ytdlp = YtDlp(args)
    counts, seen = {}, set()

    def count(status):
        counts[status] = counts.get(status, 0) + 1

    for number, entry in enumerate(entries, 1):
        link = str(entry.get("link") or "").strip()
        if not link:
            continue
        video_id = parse_video_id(link)
        if not video_id:
            print(f"[{number}] not a YouTube video link: {link}")
            count("invalid_link")
            continue
        if video_id in seen:
            print(f"[{number}] {video_id}: duplicate link, skipped")
            count("duplicate_link")
            continue
        seen.add(video_id)

        record = read_json(data_dir / "sources" / f"{video_id}.json", {})
        have_audio = record.get("audio_path") and (data_dir / record["audio_path"]).exists()
        if is_true(entry.get("finished")) and have_audio and not args.force:
            count("already_finished")
            continue

        print(f"[{number}] {video_id} ({get_speaker(entry) or 'no speaker'})")
        if rights_status(entry) not in APPROVED_RIGHTS and not args.allow_uncleared_rights:
            print(f"  skipped: rights_status is '{rights_status(entry)}'. Set it to one of "
                  f"{sorted(APPROVED_RIGHTS)}, or pass --allow-uncleared-rights.")
            count("rights_not_cleared")
            continue

        try:
            status, _ = gather_video(ytdlp, entry, video_id, data_dir, args)
        except (YtDlpError, json.JSONDecodeError, OSError) as error:
            print(f"  failed: {error}")
            count("failed")
            if "not a bot" in str(error):
                # Every further request would be refused too, and may prolong the block.
                print("  stopping: YouTube wants a signed-in session. Rerun with "
                      "--cookies-from-browser chrome (or firefox, safari), or change network.")
                break
            if re.search(r"reset by peer|timed out|resolve|Unable to download", str(error), re.I):
                print("  hint: check that YouTube is reachable; --proxy sets a proxy for yt-dlp")
            continue

        count(status)
        if status == "no_persian_captions":
            print("  no original Persian captions; audio not downloaded")
        if status == "done":
            # Keep the type the file already uses ("false" string or false boolean).
            entry["finished"] = True if isinstance(entry.get("finished"), bool) else "true"
            write_json(list_path, entries)

    sync_speakers(data_dir, entries)

    records = [read_json(p) for p in sorted((data_dir / "sources").glob("*.json"))]
    hours = sum(
        r.get("audio_duration_seconds") or r.get("duration_seconds") or 0
        for r in records if r.get("audio_path")
    ) / 3600
    print("\nSummary: " + (", ".join(f"{k}={v}" for k, v in counts.items()) or "no links found"))
    print(f"raw_audio_hours: {hours:.2f}")
    if counts.get("failed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
