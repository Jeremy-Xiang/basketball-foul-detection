"""Build a labelled clip set from the NBA Video Rulebook (videorulebook.nba.com).

Run from the repository folder:
    python rulebook_crawl.py --test        # 2 rule pages, 5 clips: check it works
    python rulebook_crawl.py               # everything (resumes if interrupted)

Writes data/rulebook.csv (every clip: title, description, rules, mp4 url), data/study_set.csv (the format the
rest of the pipeline reads) and the clips into data/clips/. Clips are for local analysis only; do not commit them.
"""
import argparse
import csv
import hashlib
import html as htmllib
import json
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://videorulebook.nba.com"
SEED = BASE + "/rule/flopping-penalty/"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0 Safari/537.36"}
PLACEHOLDER_MD5 = "ba77f14c629236bdb1e13d116d9fb07b"  # NBA's "Video Not Available" clip
RULE_RE = re.compile(r'href="https?://videorulebook\.nba\.com/rule/([a-z0-9\-]+)/"')
ITEM_RE = re.compile(r'href="https?://videorulebook\.nba\.com/archive/(?!page/)([a-z0-9\-]+)/"')
MP4_RE = re.compile(r'https?://[^"\'\s<>\\]+?\.mp4')


def get(url, binary=False, tries=3):
    for k in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return data if binary else data.decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(2 + 2 * k)
    print("   gave up on", url, type(err).__name__, err)
    return None


def paged(url_first, max_pages=80):
    """Yield the html of a listing and of its /page/N/ continuations until one is missing or adds nothing."""
    seen = set()
    for n in range(1, max_pages + 1):
        page = get(url_first if n == 1 else f"{url_first}page/{n}/")
        if not page:
            return
        items = set(ITEM_RE.findall(page))
        if n > 1 and not (items - seen):
            return
        seen |= items
        yield page
        time.sleep(0.4)


def text_of(fragment):
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", fragment)
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", t))).strip()


def parse_item(page):
    """title, description and mp4 url from one clip page. Missing parts come back as ''."""
    flat = page.replace("\\/", "/")
    mp4 = MP4_RE.findall(flat)
    m = re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]*)"', page) or re.search(r"(?is)<h1[^>]*>(.*?)</h1>", page)
    title = text_of(m.group(1)) if m else ""
    title = re.sub(r"\s*[|\-–]\s*NBA Video Rulebook.*$", "", title)
    desc = ""
    m = re.search(r'(?is)<div[^>]+class="[^"]*(?:entry-content|post-content|video-description|description)[^"]*"[^>]*>(.*?)</div>', page)
    if m:
        desc = text_of(m.group(1))
    if len(desc) < 30:
        m = re.search(r'<meta[^>]+(?:property="og:description"|name="description")[^>]+content="([^"]*)"', page)
        if m:
            desc = text_of(m.group(1))
    if len(desc) < 30:  # last resort: the longest paragraph on the page
        paras = [text_of(p) for p in re.findall(r"(?is)<p[^>]*>(.*?)</p>", page)]
        desc = max(paras, key=len) if paras else desc
    return title, desc, (mp4[0] if mp4 else "")


def study_class(rules, title):
    """Best-effort label from the rule pages a clip is filed under. Refined later from data/rulebook.csv."""
    s = " ".join(rules) + " " + title.lower().replace(" ", "-")
    if "not-a-flopping" in s or "legal-reaction" in s:
        return "not_flop"
    if "flopping" in s:
        return "flop"
    if "flagrant" in s:
        return "other"
    if "charging" in s or "offensive-foul" in s:
        return "offense"
    if "blocking" in s or "defensive-foul" in s or "act-of-shooting" in s or "handcheck" in s:
        return "defense"
    if "legal" in s:
        return "legal"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="two rule pages and five clips only")
    ap.add_argument("--no-download", action="store_true", help="index only")
    ap.add_argument("--all-classes", action="store_true", help="also download clips labelled 'other' (travels etc.)")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out)
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    cache_path = out / "rulebook_index.json"
    idx = json.loads(cache_path.read_text()) if cache_path.exists() and not a.test else {"rules": {}, "items": {}}

    # 0. clear out NBA placeholder clips left by the earlier download
    removed = 0
    for f in clips.glob("*.mp4"):
        if hashlib.md5(f.read_bytes()).hexdigest() == PLACEHOLDER_MD5:
            f.unlink(); removed += 1
    if removed:
        print(f"removed {removed} placeholder clips from {clips}")

    # 1. which rule pages exist
    seed = get(SEED)
    if not seed:
        sys.exit("could not load " + SEED)
    rules = sorted(set(RULE_RE.findall(seed)))
    print(f"{len(rules)} rule pages")
    if a.test:
        rules = [r for r in rules if r in ("flopping-penalty", "not-a-flopping-penalty")] or rules[:2]

    # 2. which clips each rule page lists
    for i, r in enumerate(rules, 1):
        if r in idx["rules"]:
            continue
        items = []
        for page in paged(f"{BASE}/rule/{r}/"):
            main_part = page.split("<footer")[0]
            items += [s for s in ITEM_RE.findall(main_part) if s not in items]
        idx["rules"][r] = items
        print(f"  [{i}/{len(rules)}] {r}: {len(items)} clips")
        if not a.test:
            cache_path.write_text(json.dumps(idx))
    # 3. the full archive, for clips filed under no rule page we visited
    if not a.test and "_archive" not in idx["rules"]:
        items = []
        for page in paged(f"{BASE}/archive/"):
            items += [s for s in ITEM_RE.findall(page) if s not in items]
        idx["rules"]["_archive"] = items
        print(f"  archive listing: {len(items)} clips")
        cache_path.write_text(json.dumps(idx))

    by_item = {}
    for r, items in idx["rules"].items():
        for s in items:
            by_item.setdefault(s, [])
            if r != "_archive":
                by_item[s].append(r)
    # A clip that appears under most rule pages is site navigation (e.g. a "featured" box), not a member.
    n_rules = max(len([r for r in idx["rules"] if r != "_archive"]), 1)
    if n_rules >= 6:
        for s, rs in by_item.items():
            if len(rs) > 0.5 * n_rules:
                by_item[s] = []
    slugs = sorted(by_item)
    if a.test:
        slugs = slugs[:5]
    print(f"{len(slugs)} distinct clips to index")

    # 4. each clip's page
    no_mp4 = 0
    for i, s in enumerate(slugs, 1):
        if s in idx["items"]:
            continue
        page = get(f"{BASE}/archive/{s}/")
        if not page:
            continue
        title, desc, mp4 = parse_item(page)
        if not mp4:
            no_mp4 += 1
            if no_mp4 <= 2:
                (out / f"debug_item_{s}.html").write_text(page)
                print(f"   no mp4 found on {s}: page saved to {out}/debug_item_{s}.html")
        idx["items"][s] = dict(title=title, description=desc, mp4=mp4)
        if i % 25 == 0 or a.test:
            print(f"  [{i}/{len(slugs)}] {s}  |  {title[:60]}  |  {'mp4 ok' if mp4 else 'NO MP4'}")
            if not a.test:
                cache_path.write_text(json.dumps(idx))
        time.sleep(0.4)
    if not a.test:
        cache_path.write_text(json.dumps(idx))

    # 5. tables
    rows = []
    for s in slugs:
        it = idx["items"].get(s)
        if not it:
            continue
        rs = by_item[s]
        rows.append(dict(video_id=s, game_id=s, study_class=study_class(rs, it["title"]), rules="|".join(rs),
                         title=it["title"], description=it["description"], url=it["mp4"]))
    if not a.test:
        old = out / "study_set.csv"
        if old.exists() and not (out / "study_set_nsva.csv").exists():
            shutil.copy(old, out / "study_set_nsva.csv")
        for name in ("rulebook.csv", "study_set.csv"):
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["study_class"]] = counts.get(r["study_class"], 0) + 1
    print("indexed", len(rows), "clips, with an mp4:", sum(bool(r["url"]) for r in rows), "| by class:", counts)
    rule_counts = sorted(((len(v), k) for k, v in idx["rules"].items()), reverse=True)
    print("clips per rule page:", ", ".join(f"{k}={n}" for n, k in rule_counts[:70]))
    if a.test and rows:
        print("example:", json.dumps(rows[0], indent=1)[:900])

    # 6. download
    if a.no_download:
        return
    ok = bad = skipped = 0
    for i, r in enumerate(rows, 1):
        dest = clips / f"{r['video_id']}.mp4"
        if dest.exists() or not r["url"] or (r["study_class"] == "other" and not a.all_classes):
            skipped += 1
            continue
        data = get(r["url"], binary=True)
        if not data or len(data) < 50_000 or hashlib.md5(data).hexdigest() == PLACEHOLDER_MD5:
            bad += 1
            print("   bad clip:", r["video_id"], "(missing, tiny or the NBA placeholder)")
        else:
            dest.write_bytes(data); ok += 1
            if a.test:
                print(f"   saved {dest}  {len(data) / 1e6:.1f} MB")
        if i % 25 == 0:
            print(f"  downloaded {ok}, failed {bad}, of {len(rows)}")
        time.sleep(random.uniform(0.8, 1.6))
    total = sum(f.stat().st_size for f in clips.glob("*.mp4")) / 1e6
    print(f"done: {ok} new clips, {bad} failed, {skipped} skipped. {len(list(clips.glob('*.mp4')))} clips on disk, {total:.0f} MB")
    if a.test:
        print("\nNow watch one:   open " + str(clips) + "/" + (rows[0]["video_id"] if rows else "") + ".mp4")


if __name__ == "__main__":
    main()
