"""Collect openly licensed candidate images from Wikimedia Commons and Openverse.

Candidates land in data/candidates/<class>/ and every download is logged in
data/candidates/sources_<class>.csv (source URL, creator, license). Candidates
are NOT the dataset: they must be reviewed by hand, and the keepers moved into
data/raw/<class>/ (see README, "Dataset").

Usage:
    python src/collect_data.py --classes notebook sticker photo --redownload   # exact set used in the report
    python src/collect_data.py --classes notebook sticker photo --per-class 220  # search for new candidates
"""
import argparse
import csv
import io
import re
import time
from pathlib import Path

import requests
from PIL import Image

UA = {"User-Agent": "scrapbook-dataset-builder/0.1 (course project; python-requests)"}
COMMONS = "https://commons.wikimedia.org/w/api.php"
OPENVERSE = "https://api.openverse.org/v1/images/"

# Search queries per class. Commons queries use CirrusSearch syntax.
QUERIES = {
    "notebook": {
        "commons": ['deepcategory:"Notebooks"', 'deepcategory:"Spiral notebooks"',
                    'deepcategory:"Moleskine"', "spiral notebook", "paper notebook journal",
                    "sketchbook cover", "diary notebook",
                    'deepcategory:"Exercise books"', "composition notebook", "notepad stationery",
                    "journal diary cover", "school exercise book"],
        "openverse": ["spiral notebook", "moleskine notebook", "paper notebook desk"],
    },
    "sticker": {
        "commons": ['deepcategory:"Stickers"', 'deepcategory:"Bumper stickers"',
                    "sticker", "vinyl sticker", "laptop sticker",
                    'deepcategory:"Wikimedia stickers"', 'deepcategory:"Fruit stickers"',
                    "die cut sticker", "sticker sheet", "round sticker logo", "sticker decal closeup",
                    "holographic sticker", "sticker design mascot",
                    'incategory:"Wikipedia stickers"', 'incategory:"Wikimedia stickers"',
                    'incategory:"Sticker art"', 'incategory:"Laptop stickers"'],
        "openverse": ["sticker", "vinyl sticker", "die cut sticker"],
    },
    "photo": {
        "commons": ['deepcategory:"Polaroid photographs"', 'deepcategory:"Instant photographs"',
                    'deepcategory:"Instax"', "polaroid photo print", "instant photo instax",
                    "printed photograph snapshot", "photo print hand holding",
                    'incategory:"Cabinet cards"', 'incategory:"Cartes de visite"', 'incategory:"Tintypes"',
                    'incategory:"Photographs of photographs"', 'incategory:"Old photographs"',
                    'incategory:"Polaroid"', 'incategory:"Snapshots"'],
        "openverse": ["polaroid photo", "instax photo", "printed photograph"],
    },
    "ticket": {
        "commons": ['deepcategory:"Tickets"', "ticket stub", "concert ticket"],
        "openverse": ["ticket stub", "concert ticket"],
    },
    "sticky_note": {
        "commons": ['deepcategory:"Post-it notes"', "post-it note", "sticky note"],
        "openverse": ["post-it note", "sticky note"],
    },
}

FIELDS = ["class", "file", "source", "source_url", "image_url", "title", "creator", "license"]


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def commons_search(query, limit):
    """Yield metadata dicts for bitmap files matching a Commons search."""
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 50,
        "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 640,
    }
    got = 0
    while got < limit:
        r = requests.get(COMMONS, params=params, headers=UA, timeout=30)
        r.raise_for_status()
        d = r.json()
        for p in d.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            if ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            if min(ii.get("width", 0), ii.get("height", 0)) < 200:
                continue
            md = ii.get("extmetadata", {})
            yield {
                "source": "wikimedia commons",
                "source_url": ii.get("descriptionurl", ""),
                "image_url": ii.get("thumburl") or ii.get("url"),
                "title": p.get("title", ""),
                "creator": strip_html(md.get("Artist", {}).get("value", "")),
                "license": md.get("LicenseShortName", {}).get("value", ""),
            }
            got += 1
        if "continue" not in d:
            break
        params.update(d["continue"])
        time.sleep(0.5)


def openverse_search(query, limit):
    """Yield metadata dicts from Openverse (anonymous access, 20 results per page)."""
    for page in range(1, limit // 20 + 2):
        try:
            r = requests.get(OPENVERSE, params={"q": query, "page_size": 20, "page": page},
                             headers=UA, timeout=40)
            r.raise_for_status()
            results = r.json().get("results", [])
        except Exception as e:  # Openverse is often rate-limited or down; Commons is the fallback
            print(f"  openverse '{query}' page {page} failed: {e}")
            return
        if not results:
            return
        for x in results:
            yield {
                "source": f"openverse/{x.get('source', '')}",
                "source_url": x.get("foreign_landing_url", ""),
                "image_url": x.get("url", ""),
                "title": x.get("title") or "",
                "creator": x.get("creator") or "",
                "license": f"CC {x.get('license', '')} {x.get('license_version') or ''}".strip(),
            }
        time.sleep(1.0)


def download(url, dest, max_side=640):
    r = requests.get(url, headers=UA, timeout=40)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(dest, "JPEG", quality=92)


def collect(cls, per_class, out_dir, commons_queries=None, per_query=60):
    """Download up to per_class NEW candidates. Re-running resumes: anything already
    listed in sources_<cls>.csv is skipped and numbering continues."""
    cdir = out_dir / cls
    cdir.mkdir(parents=True, exist_ok=True)
    seen, rows, old = set(), [], []
    csv_path = out_dir / f"sources_{cls}.csv"
    if csv_path.exists():
        old = list(csv.DictReader(open(csv_path)))
        seen = {r["source_url"] for r in old}
    q = QUERIES[cls]
    if commons_queries:  # ad-hoc top-up with specific queries only
        searches = [(commons_search, s) for s in commons_queries]
    else:
        searches = [(commons_search, s) for s in q["commons"]] + [(openverse_search, s) for s in q["openverse"]]

    def save():
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(old + rows)
    for fn, query in searches:
        if len(rows) >= per_class:
            break
        n0 = len(rows)
        try:
            for m in fn(query, per_query):
                if len(rows) >= per_class:
                    break
                if not m["image_url"] or m["source_url"] in seen:
                    continue
                seen.add(m["source_url"])
                name = f"web_{cls}_{len(old) + len(rows) + 1:03d}.jpg"
                try:
                    download(m["image_url"], cdir / name)
                except Exception as e:
                    print(f"  skip {m['image_url'][:70]}: {e}")
                    continue
                rows.append({"class": cls, "file": f"{cls}/{name}", **m})
                time.sleep(0.2)
        except Exception as e:
            print(f"  query '{query}' failed: {e}")
        save()  # after every query, so an interrupted run keeps its provenance log
        print(f"[{cls}] {fn.__name__} '{query}': +{len(rows) - n0} (total {len(old) + len(rows)})", flush=True)


def redownload(cls, out_dir):
    """Fetch exactly the files listed in sources_<cls>.csv (same names, same numbering)."""
    for r in csv.DictReader(open(out_dir / f"sources_{cls}.csv")):
        dest = out_dir / r["file"]
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            download(r["image_url"], dest)
        except Exception as e:
            print(f"  failed {r['file']}: {e}")
        time.sleep(1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["notebook", "sticker", "photo"], choices=list(QUERIES))
    ap.add_argument("--per-class", type=int, default=220)
    ap.add_argument("--out", default="data/candidates")
    ap.add_argument("--commons-queries", nargs="+", default=None,
                    help="run only these Commons search queries instead of the built-in list")
    ap.add_argument("--per-query", type=int, default=60)
    ap.add_argument("--redownload", action="store_true",
                    help="re-fetch the exact candidates logged in data/candidates/sources_<class>.csv")
    a = ap.parse_args()
    for c in a.classes:
        if a.redownload:
            redownload(c, Path(a.out))
            continue
        collect(c, a.per_class, Path(a.out), a.commons_queries, a.per_query)
