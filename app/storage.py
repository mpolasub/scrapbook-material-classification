"""File-based storage for the web app. Everything lives under app_data/ (git-ignored).

app_data/drafts/<id>/   extraction results not yet saved by the user
app_data/items/<id>/    saved collection items: original.jpg, asset.png, mask.png, overlay.jpg, metadata.json
app_data/pages/<id>.json  notebook page layouts
"""
import json
import re
import shutil
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "app_data"
DRAFTS, ITEMS, PAGES = ROOT / "drafts", ROOT / "items", ROOT / "pages"
for d in (DRAFTS, ITEMS, PAGES):
    d.mkdir(parents=True, exist_ok=True)

ID_RE = re.compile(r"^[0-9a-f]{12}$")


def new_id():
    return uuid.uuid4().hex[:12]


def check_id(i):
    """IDs become path components, so only accept ones we generated."""
    if not ID_RE.match(i or ""):
        raise KeyError(i)
    return i


def read_meta(d):
    return json.loads((d / "metadata.json").read_text())


def write_meta(d, meta):
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))


def with_urls(kind, meta):
    base = f"/files/{kind}/{meta['id']}"
    v = meta.get("version", 0)  # cache-buster: a re-cut rewrites the same file names
    return {**meta, "urls": {k: f"{base}/{k}?v={v}" for k in ("original.jpg", "asset.png", "overlay.jpg")}}


# ---- items -------------------------------------------------------------------
def list_items(category=None):
    items = [read_meta(d) for d in ITEMS.iterdir() if (d / "metadata.json").exists()]
    if category:
        items = [m for m in items if m["user_category"] == category]
    return [with_urls("items", m) for m in sorted(items, key=lambda m: m["created_at"], reverse=True)]


def get_item(i):
    d = ITEMS / check_id(i)
    if not d.exists():
        raise KeyError(i)
    return with_urls("items", read_meta(d))


def save_draft_as_item(draft_id, category, name):
    src = DRAFTS / check_id(draft_id)
    if not src.exists():
        raise KeyError(draft_id)
    meta = read_meta(src)
    meta.update(user_category=category, name=name or "", created_at=time.time())
    write_meta(src, meta)
    shutil.move(str(src), str(ITEMS / draft_id))
    return get_item(draft_id)


def update_item(i, **changes):
    d = ITEMS / check_id(i)
    if not d.exists():
        raise KeyError(i)
    meta = read_meta(d)
    meta.update({k: v for k, v in changes.items() if v is not None})
    write_meta(d, meta)
    return with_urls("items", meta)


def delete_item(i):
    d = ITEMS / check_id(i)
    if not d.exists():
        raise KeyError(i)
    shutil.rmtree(d)


def delete_draft(i):
    shutil.rmtree(DRAFTS / check_id(i), ignore_errors=True)


# ---- notebook pages ----------------------------------------------------------
def list_pages():
    pages = [json.loads(p.read_text()) for p in PAGES.glob("*.json")]
    return [{"id": p["id"], "title": p["title"], "updated_at": p["updated_at"], "n_elements": len(p["elements"])}
            for p in sorted(pages, key=lambda p: p["created_at"])]


def create_page(title):
    page = {"id": new_id(), "title": title or "Untitled page", "elements": [],
            "created_at": time.time(), "updated_at": time.time()}
    (PAGES / f"{page['id']}.json").write_text(json.dumps(page))
    return page


def get_page(i):
    p = PAGES / f"{check_id(i)}.json"
    if not p.exists():
        raise KeyError(i)
    return json.loads(p.read_text())


def save_page(i, title, elements):
    page = get_page(i)
    page.update(title=title or page["title"], elements=elements, updated_at=time.time())
    (PAGES / f"{i}.json").write_text(json.dumps(page))
    return page


def delete_page(i):
    get_page(i)
    (PAGES / f"{i}.json").unlink()
