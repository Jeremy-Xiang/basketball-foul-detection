"""Download the Last Two Minute report clips listed in l2m_study_set.csv.

Run from the project folder:

    python3 scripts/l2m_download.py                 # all clips
    python3 scripts/l2m_download.py --limit 6       # a small test first

It looks for l2m_study_set.csv in data/ and then in ~/Downloads, copies it into data/, and saves the clips to
data/l2m_clips/. Safe to stop and rerun: clips already on disk are skipped. Clips are for local analysis only
and are never committed (the script adds data/l2m_clips/ to .gitignore).
"""
import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://ak-static.cms.nba.com/wp-content/uploads/referee-clips/{g}_{e}_DF%20BCAST_1509kbps.mp4"
PLACEHOLDER_MD5 = "ba77f14c629236bdb1e13d116d9fb07b"   # the NBA's "Video Not Available" card
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0 Safari/537.36"}
MAX_MB = 40   # a normal clip is about 4 MB; anything far larger is a mis-cut file and is skipped


def find_csv():
    for p in (Path("data/l2m_study_set.csv"), Path.home() / "Downloads" / "l2m_study_set.csv"):
        if p.exists():
            return p
    sys.exit("l2m_study_set.csv not found in data/ or in ~/Downloads")


def fetch(url, dest):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers.get("Content-Length") or 0)
        if size > MAX_MB * 1e6:
            return f"too large ({size / 1e6:.0f} MB)"
        data = r.read()
    if len(data) < 50_000:
        return "tiny file"
    if hashlib.md5(data).hexdigest() == PLACEHOLDER_MD5:
        return "placeholder"
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only fetch this many (takes both rulings evenly)")
    ap.add_argument("--out", default="data/l2m_clips")
    a = ap.parse_args()
    if not Path("foulvision").is_dir():
        sys.exit("Run this from the project folder (the one that contains foulvision/).")
    src = find_csv()
    dst = Path("data/l2m_study_set.csv")
    if src != dst:
        shutil.copy(src, dst)
        print("copied", src, "->", dst)
    rows = list(csv.DictReader(open(dst, newline="", encoding="utf-8")))
    if a.limit:   # the list alternates incorrect / correct, so the head of it is balanced
        rows = rows[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gi = Path(".gitignore")   # keep 2 GB of video out of git
    lines = gi.read_text().splitlines() if gi.exists() else []
    if "data/l2m_clips/" not in lines:
        gi.write_text("\n".join(lines + ["data/l2m_clips/", "data/l2m_tracks/", "data/l2m_tracks2/"]) + "\n")
    todo = [r for r in rows if not (out / f"{r['video_id']}.mp4").exists()]
    free_gb = shutil.disk_usage(out).free / 1e9
    need_gb = len(todo) * 4.2 / 1000
    print(f"{len(rows)} clips listed, {len(rows) - len(todo)} already here, {len(todo)} to fetch "
          f"(about {need_gb:.1f} GB, {free_gb:.1f} GB free)")
    if need_gb > free_gb - 1.0:
        sys.exit("Not enough free disk space. Free some up, or run with --limit.")
    bad = []
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        dest = out / f"{r['video_id']}.mp4"
        err = None
        for attempt in range(3):
            try:
                err = fetch(URL.format(g=r["game_id"], e=r["event_num"]), dest)
                break
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}"
                if e.code in (403, 404):
                    break
            except Exception as e:  # noqa: BLE001 - network hiccups: wait and retry
                err = type(e).__name__
            time.sleep(2 + 3 * attempt)
        if err:
            bad.append((r["video_id"], r["decision"], err))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  ({len(bad)} failed, {time.time() - t0:.0f} s)")
        time.sleep(0.15)
    have = [r for r in rows if (out / f"{r['video_id']}.mp4").exists()]
    n_ic = sum(r["decision"] == "IC" for r in have)
    mb = sum((out / f"{r['video_id']}.mp4").stat().st_size for r in have) / 1e6
    print(f"\ndone: {len(have)} clips on disk ({mb:.0f} MB): {n_ic} incorrect calls, {len(have) - n_ic} correct calls")
    if bad:
        print(f"{len(bad)} could not be fetched:")
        for v, d, e in bad[:30]:
            print("  ", v, d, e)


if __name__ == "__main__":
    main()
