"""Relabel the Video Rulebook index, delete clips the project cannot use, and fetch the ones still missing.

Run from the repository folder, after rulebook_crawl.py has written data/rulebook.csv:
    python ~/Downloads/rulebook_fix.py            # relabel, free disk space, download what is missing
    python ~/Downloads/rulebook_fix.py --dry-run  # only print what it would do

Only contact plays are kept: fouls, legal contact, flops and the league's "offense-initiated contact" family.
Technical fouls, statistics examples, travels and other violations are removed (they can always be re-downloaded).
"""
import argparse
import csv
import hashlib
import random
import re
import shutil
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0 Safari/537.36"}
PLACEHOLDER_MD5 = "ba77f14c629236bdb1e13d116d9fb07b"

# rule pages about player-to-player contact
CONTACT_RULES = {
    "fouls-in-the-act-of-shooting", "defensive-fouls-in-the-post", "offensive-fouls-in-the-post", "pickn-rolls",
    "rip-throughs-and-lunge-aways", "closeouts-on-jump-shots-high-fives", "closeouts-on-jump-shots-landing-space",
    "offense-initiated-contact-on-ball", "offense-initiated-contact-off-ball", "overt-leg-kick-vs-natural-shooting-motion",
    "other-loose-ball-fouls", "freedom-of-movement", "restricted-area-blocking-fouls", "restricted-area-charging-fouls",
    "restricted-area-does-not-apply", "other-block-charge-plays", "defensive-fouls-defenders-do-not-jump-vertically",
    "legal-defensive-plays-defenders-jump-vertically", "straight-line-pathway-plays", "on-ball-blocking-fouls",
    "on-ball-charging-fouls", "handoff-screens", "back-screens", "off-ball-screens", "away-from-the-basket",
    "offensive-player-veering-into-defender", "offensive-player-hooks-defender-with-off-arm", "upward-shooting-motion",
    "side-to-side-movement", "handcheck", "non-basketball-moves", "shooter-launches-into-defender-at-abnormal-angle",
    "legal-post-defense", "legal-reactions", "flopping", "flopping-penalty", "not-a-flopping-penalty"}
# the league's own foul-baiting taxonomy
BAIT_RULES = {"non-basketball-moves", "offense-initiated-contact-on-ball", "offense-initiated-contact-off-ball",
              "overt-leg-kick-vs-natural-shooting-motion", "offensive-player-veering-into-defender",
              "offensive-player-hooks-defender-with-off-arm", "shooter-launches-into-defender-at-abnormal-angle",
              "rip-throughs-and-lunge-aways"}
DROP = re.compile(r"technical|taunt|flagrant|travel|violation(?!-committed)|goaltend|interference|delay-of-game|"
                  r"assist|rebound|steal|turnover|table-stat|3-seconds|three-seconds|jump-ball|free-throw|in-bound|"
                  r"inbound|backcourt|bench|hanging|take-foul|clear-path|gesture|respect-for|discontinued")


def label(slug, rules):
    """(study_class, bait_family) for one clip, from its page name and the rule pages listing it."""
    rs = set(rules)
    if slug.startswith("flopping-violation") or "flopping-penalty" in rs:
        return "flop", False
    if "not-a-flopping-penalty" in rs or "legal-reactions" in rs or slug.startswith(("not-a-flop", "legal-reaction")):
        return "not_flop", False
    if DROP.search(slug) or not (rs & CONTACT_RULES):
        return "other", False
    bait = bool(rs & BAIT_RULES)
    if re.search(r"offensive-foul|off-foul|charg|illegal-screen", slug):
        return "offense", bait
    if re.search(r"defensive-foul|def-foul|shooting-foul|blocking|illegal-contact|personal-foul|loose-ball-foul|"
                 r"hand-check|handcheck|defender-(makes|initiates)-contact|foul-on-(the-)?defender", slug):
        return "defense", bait
    if re.search(r"^legal|no-foul|not-a-foul|marginal|incidental|no-call|correct-no", slug):
        return "legal", bait
    return "contact_unlabelled", bait


def get(url):
    for k in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 + 2 * k)
    print("   gave up on", url, type(err).__name__)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    data = Path(a.data)
    clips = data / "clips"
    rows = list(csv.DictReader(open(data / "rulebook.csv", newline="")))
    for r in rows:
        r["study_class"], bait = label(r["video_id"], [x for x in r["rules"].split("|") if x])
        r["bait_family"] = "1" if bait else "0"
        r["title"] = r["video_id"].replace("-", " ")
    keep = [r for r in rows if r["study_class"] != "other" and r["url"]]
    counts = {}
    for r in keep:
        counts[r["study_class"]] = counts.get(r["study_class"], 0) + 1
    print(f"{len(rows)} clips indexed, {len(keep)} are contact plays:", counts)
    print("in the league's offense-initiated-contact family:", sum(r["bait_family"] == "1" for r in keep))
    unl = [r["video_id"] for r in keep if r["study_class"] == "contact_unlabelled"]
    if unl:
        print(f"\n{len(unl)} contact clips with no outcome in their name (paste these back so they can be labelled):")
        for s in unl:
            print("  ", s)

    keep_ids = {r["video_id"] for r in keep}
    junk = [f for f in clips.glob("*.mp4") if f.stem not in keep_ids] + list(clips.glob("*.part"))
    junk_mb = sum(f.stat().st_size for f in junk) / 1e6
    have_mb = sum(f.stat().st_size for f in clips.glob("*.mp4") if f.stem in keep_ids) / 1e6
    have = [f for f in clips.glob("*.mp4") if f.stem in keep_ids]
    avg = have_mb / max(len(have), 1)
    missing = [r for r in keep if not (clips / f"{r['video_id']}.mp4").exists()]
    free_mb = shutil.disk_usage(clips).free / 1e6
    print(f"\non disk: {len(have)} useful clips ({have_mb:.0f} MB, {avg:.0f} MB each on average), "
          f"{len(junk)} unusable clips ({junk_mb:.0f} MB)")
    print(f"still to download: {len(missing)} clips, roughly {len(missing) * (avg or 30):.0f} MB. Free space now: {free_mb:.0f} MB")
    if a.dry_run:
        print("\n(dry run: nothing changed)")
        return

    for f in junk:
        f.unlink()
    print(f"deleted {len(junk)} unusable clips, freed {junk_mb:.0f} MB")
    fields = ["video_id", "game_id", "study_class", "bait_family", "rules", "title", "description", "url"]
    with open(data / "study_set.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(keep)
    print(f"wrote {data}/study_set.csv with {len(keep)} clips")

    ok = bad = 0
    for i, r in enumerate(missing, 1):
        if shutil.disk_usage(clips).free < 300e6:
            print("stopping: under 300 MB of disk left. Free some space and run this again; it resumes.")
            break
        d = get(r["url"])
        if not d or len(d) < 50_000 or hashlib.md5(d).hexdigest() == PLACEHOLDER_MD5:
            bad += 1
            continue
        tmp = clips / f"{r['video_id']}.part"
        tmp.write_bytes(d)
        tmp.rename(clips / f"{r['video_id']}.mp4")
        ok += 1
        if i % 20 == 0:
            print(f"  {i}/{len(missing)} fetched")
        time.sleep(random.uniform(0.8, 1.5))
    n = len([f for f in clips.glob("*.mp4")])
    total = sum(f.stat().st_size for f in clips.glob("*.mp4")) / 1e6
    print(f"done: {ok} downloaded, {bad} failed. {n} of {len(keep)} clips on disk, {total:.0f} MB")


if __name__ == "__main__":
    main()
