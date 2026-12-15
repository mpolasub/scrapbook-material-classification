"""Scrapbook web app: a thin FastAPI layer over src/pipeline.py.

    uvicorn app.server:app --port 8000          (run from the repository root)

Local, single-user demo. No accounts; data is stored as files under app_data/.
"""
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)  # pipeline.py resolves checkpoints/ and outputs/ relative to the repo root
sys.path.insert(0, str(REPO / "src"))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from app import storage
from models import CLASSES
from pipeline import best_checkpoint, load_classifier, process_image, save_result
from segment import load_predictor
from train import get_device

STATIC = Path(__file__).parent / "static"
MAX_SIDE = 1024
MAX_UPLOAD = 25 * 1024 * 1024
Category = Literal["notebook", "sticky_note", "sticker", "photo", "ticket"]
ML = {}


@asynccontextmanager
async def lifespan(app):
    ML["device"] = get_device()
    ML["ckpt"] = best_checkpoint()
    ML["model"] = load_classifier(ML["ckpt"], ML["device"])
    ML["predictor"] = load_predictor()
    print(f"models loaded: classifier {ML['ckpt']} on {ML['device']}, SAM 2 ready")
    yield


app = FastAPI(title="Scrapbook", lifespan=lifespan)


def not_found(e):
    raise HTTPException(404, f"not found: {e.args[0]}")


def extract_into(draft_dir, image, point):
    old = storage.read_meta(draft_dir) if (draft_dir / "metadata.json").exists() else {}
    meta, asset, mask, over = process_image(image, ML["model"], ML["predictor"], ML["device"], point, classify_crop=True)
    meta.update(id=draft_dir.name, classifier_checkpoint=str(ML["ckpt"]),
                prompt_point=list(point) if point else None, version=old.get("version", 0) + 1)
    save_result(draft_dir, meta, asset, mask, over)
    return storage.with_urls("drafts", meta)


# Endpoints are sync (def) on purpose: FastAPI runs them in a worker thread, so model
# inference does not block the event loop.
@app.post("/api/extract")
def extract(image: UploadFile = File(...)):
    """Upload a photo -> draft with predicted category, bbox and preview files."""
    data = image.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "image larger than 25 MB")
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # phone photos carry rotation in EXIF
    except Exception:
        raise HTTPException(400, "could not read that file as an image")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    d = storage.DRAFTS / storage.new_id()
    d.mkdir(parents=True)
    im.save(d / "original.jpg", quality=92)
    return extract_into(d, im, None)


@app.post("/api/drafts/{draft_id}/recut")
def recut(draft_id: str, x: float = Form(..., ge=0, le=1), y: float = Form(..., ge=0, le=1)):
    """Re-run SAM 2 with the point the user tapped (x, y as fractions of width / height)."""
    try:
        d = storage.DRAFTS / storage.check_id(draft_id)
    except KeyError as e:
        not_found(e)
    if not d.exists():
        raise HTTPException(404, "draft not found")
    im = Image.open(d / "original.jpg").convert("RGB")
    return extract_into(d, im, (x * im.width, y * im.height))


@app.delete("/api/drafts/{draft_id}")
def discard(draft_id: str):
    try:
        storage.delete_draft(draft_id)
    except KeyError as e:
        not_found(e)
    return {"ok": True}


class SaveItem(BaseModel):
    draft_id: str
    category: Category
    name: str = Field("", max_length=80)


class EditItem(BaseModel):
    user_category: Optional[Category] = None
    name: Optional[str] = Field(None, max_length=80)


@app.post("/api/items")
def save_item(body: SaveItem):
    try:
        return storage.save_draft_as_item(body.draft_id, body.category, body.name.strip())
    except KeyError as e:
        not_found(e)


@app.get("/api/items")
def items(category: Optional[Category] = None):
    return storage.list_items(category)


@app.patch("/api/items/{item_id}")
def edit_item(item_id: str, body: EditItem):
    try:
        return storage.update_item(item_id, user_category=body.user_category, name=body.name)
    except KeyError as e:
        not_found(e)


@app.delete("/api/items/{item_id}")
def remove_item(item_id: str):
    try:
        storage.delete_item(item_id)
    except KeyError as e:
        not_found(e)
    return {"ok": True}


class Element(BaseModel):
    type: Literal["item", "text"]
    x: float
    y: float
    rotation: float = 0
    scale: float = 1
    item_id: Optional[str] = None
    text: Optional[str] = Field(None, max_length=2000)
    font: Optional[str] = Field(None, max_length=60)
    size: Optional[float] = None
    color: Optional[str] = Field(None, max_length=20)
    width: Optional[float] = None


class PageBody(BaseModel):
    title: str = Field("", max_length=80)
    elements: list[Element] = Field(default_factory=list, max_length=500)


@app.get("/api/pages")
def pages():
    return storage.list_pages()


@app.post("/api/pages")
def new_page(body: PageBody):
    return storage.create_page(body.title.strip())


@app.get("/api/pages/{page_id}")
def page(page_id: str):
    try:
        return storage.get_page(page_id)
    except KeyError as e:
        not_found(e)


@app.put("/api/pages/{page_id}")
def put_page(page_id: str, body: PageBody):
    try:
        return storage.save_page(page_id, body.title.strip(), [e.model_dump(exclude_none=True) for e in body.elements])
    except KeyError as e:
        not_found(e)


@app.delete("/api/pages/{page_id}")
def remove_page(page_id: str):
    try:
        storage.delete_page(page_id)
    except KeyError as e:
        not_found(e)
    return {"ok": True}


@app.get("/api/meta")
def meta():
    return {"classes": CLASSES}


# ---- pages and files -----------------------------------------------------------
@app.get("/")
def capture_page():
    return FileResponse(STATIC / "index.html")


@app.get("/collection")
def collection_page():
    return FileResponse(STATIC / "collection.html")


@app.get("/notebook")
def notebook_page():
    return FileResponse(STATIC / "notebook.html")


app.mount("/files", StaticFiles(directory=storage.ROOT), name="files")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
