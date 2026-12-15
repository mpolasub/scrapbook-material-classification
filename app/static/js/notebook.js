nav("/notebook");
const $ = (id) => document.getElementById(id);
const W = 800, H = 1100;            // logical page size; the stage is scaled to fit the screen
let items = [], itemsById = {}, pages = [], page = null, saveTimer = null, loading = false;

const stage = new Konva.Stage({ container: "stage", width: W, height: H });
const paper = new Konva.Layer({ listening: false });
const layer = new Konva.Layer();
stage.add(paper, layer);
const tr = new Konva.Transformer({ keepRatio: true, enabledAnchors: ["top-left", "top-right", "bottom-left", "bottom-right"], rotateAnchorOffset: 28 });
layer.add(tr);

// Paper background: cream sheet with ruled lines and a margin line (included in the PNG export).
paper.add(new Konva.Rect({ width: W, height: H, fill: "#fffdf6" }));
for (let y = 90; y < H - 30; y += 34) paper.add(new Konva.Line({ points: [0, y, W, y], stroke: "#dfe6ee", strokeWidth: 1 }));
paper.add(new Konva.Line({ points: [70, 0, 70, H], stroke: "#f0c9c2", strokeWidth: 1.5 }));

function fit() {
  const avail = $("stageWrap").clientWidth - 24;
  const s = Math.min(1, avail / W);
  stage.width(W * s); stage.height(H * s); stage.scale({ x: s, y: s });
}
window.addEventListener("resize", fit);

// ---- elements ------------------------------------------------------------------
function nodes() { return layer.getChildren((n) => n !== tr); }

function wire(node) {
  node.draggable(true);
  node.on("dragend transformend", changed);
  node.on("mousedown touchstart", () => select(node));
}

function addItemNode(e) {
  const it = itemsById[e.item_id];
  if (!it) return Promise.resolve();      // the item was deleted from the collection
  return new Promise((resolve) => {
    Konva.Image.fromURL(it.urls["asset.png"], (img) => {
      const w = img.width(), h = img.height();
      const scale = e.scale ?? Math.min(1, 260 / Math.max(w, h));
      img.setAttrs({ x: e.x, y: e.y, offsetX: w / 2, offsetY: h / 2, scaleX: scale, scaleY: scale, rotation: e.rotation || 0,
        shadowColor: "#000", shadowBlur: 8, shadowOpacity: 0.25, shadowOffset: { x: 0, y: 3 } });
      img.setAttr("el", { type: "item", item_id: e.item_id });
      wire(img); layer.add(img); tr.moveToTop(); resolve(img);
    }, () => resolve());
  });
}

function addTextNode(e) {
  const t = new Konva.Text({ x: e.x, y: e.y, text: e.text ?? "Write a note", fontFamily: e.font || $("font").value,
    fontSize: e.size || 24, fill: e.color || "#2b2620", width: e.width || 280, rotation: e.rotation || 0, lineHeight: 1.25 });
  t.setAttr("el", { type: "text" });
  wire(t);
  // Resizing a note changes its width (text reflows) instead of stretching the letters.
  t.on("transform", () => { t.width(Math.max(60, t.width() * t.scaleX())); t.scaleX(1); t.scaleY(1); });
  t.on("dblclick dbltap", () => editText(t));
  layer.add(t); tr.moveToTop();
  return t;
}

function serialize() {
  return nodes().map((n) => {
    const base = { ...n.getAttr("el"), x: n.x(), y: n.y(), rotation: n.rotation() };
    return base.type === "item" ? { ...base, scale: n.scaleX() }
      : { ...base, text: n.text(), font: n.fontFamily(), size: n.fontSize(), color: n.fill(), width: n.width() };
  });
}

// ---- selection -----------------------------------------------------------------
function selected() { return tr.nodes()[0]; }
function select(node) {
  tr.nodes(node ? [node] : []);
  $("selTools").hidden = !node;
  if (node) {
    const isText = node.getAttr("el").type === "text";
    $("textTools").hidden = !isText;
    tr.enabledAnchors(isText ? ["middle-left", "middle-right"] : ["top-left", "top-right", "bottom-left", "bottom-right"]);
    if (isText) { $("font").value = node.fontFamily(); $("size").value = String(node.fontSize()); $("color").value = node.fill(); }
  }
  layer.batchDraw();
}
stage.on("mousedown touchstart", (ev) => { if (ev.target === stage) select(null); });
// The paper layer does not listen for events, so clicks on empty paper reach the stage.

$("front").onclick = () => { const n = selected(); if (n) { n.moveUp(); tr.moveToTop(); changed(); } };
$("back").onclick = () => { const n = selected(); if (n) { n.moveDown(); changed(); } };
$("remove").onclick = () => { const n = selected(); if (n) { n.destroy(); select(null); changed(); } };
$("font").onchange = () => { selected()?.fontFamily($("font").value); changed(); };
$("size").onchange = () => { selected()?.fontSize(Number($("size").value)); changed(); };
$("color").oninput = () => { selected()?.fill($("color").value); changed(); };
$("editText").onclick = () => { const n = selected(); if (n) editText(n); };
window.addEventListener("keydown", (ev) => {
  if ((ev.key === "Delete" || ev.key === "Backspace") && selected() && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
    ev.preventDefault(); $("remove").onclick();
  }
});

function editText(t) {
  select(null);
  t.hide(); layer.batchDraw();
  const s = stage.scaleX(), pos = t.absolutePosition();
  const ta = el("textarea", { className: "edit", value: t.text() });
  Object.assign(ta.style, { left: pos.x + "px", top: pos.y + "px", width: t.width() * s + "px", fontSize: t.fontSize() * s + "px",
    fontFamily: t.fontFamily(), color: t.fill(), transformOrigin: "left top", transform: `rotate(${t.rotation()}deg)`,
    height: Math.max(t.height() * s, t.fontSize() * s * 1.4) + "px" });
  $("stage").append(ta);
  ta.focus(); ta.select();
  const grow = () => { ta.style.height = "auto"; ta.style.height = ta.scrollHeight + "px"; };
  ta.oninput = grow; grow();
  const done = () => {
    t.text(ta.value.trim() ? ta.value : "Write a note");
    ta.remove(); t.show(); select(t); changed();
  };
  ta.onblur = done;
  ta.onkeydown = (ev) => { if (ev.key === "Escape") ta.blur(); };
}

// ---- saving --------------------------------------------------------------------
function changed() {
  if (loading || !page) return;
  layer.batchDraw();
  $("status").textContent = "Saving…";
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 600);
}
async function save() {
  if (!page) return;
  clearTimeout(saveTimer);
  try {
    await api("PUT", `/api/pages/${page.id}`, { title: $("title").value, elements: serialize() });
    $("status").textContent = "Saved";
    const p = pages.find((p) => p.id === page.id);
    if (p && p.title !== $("title").value) { p.title = $("title").value || p.title; renderPages(); }
  } catch (e) { $("status").textContent = "Not saved"; toast("Couldn't save the page: " + e.message); }
}
$("title").oninput = changed;

// ---- pages ---------------------------------------------------------------------
function renderPages() {
  $("pages").replaceChildren(...pages.map((p) => {
    const b = el("button", { textContent: p.title, className: page && p.id === page.id ? "on" : "" });
    b.onclick = () => openPage(p.id);
    return b;
  }));
}
async function openPage(id) {
  if (saveTimer) await save();
  loading = true;
  select(null);
  nodes().forEach((n) => n.destroy());
  page = await api("GET", `/api/pages/${id}`);
  $("title").value = page.title;
  for (const e of page.elements) {            // sequential, so array order = stacking order
    if (e.type === "item") await addItemNode(e); else addTextNode(e);
  }
  loading = false;
  $("status").textContent = "";
  layer.batchDraw(); renderPages();
  localStorage.setItem("lastPage", id);
}
$("newPage").onclick = async () => {
  const p = await api("POST", "/api/pages", { title: `Page ${pages.length + 1}`, elements: [] });
  pages.push(p); await openPage(p.id);
};
$("delPage").onclick = async () => {
  if (!page || !confirm(`Delete "${page.title}"? This can't be undone.`)) return;
  clearTimeout(saveTimer); saveTimer = null;
  await api("DELETE", `/api/pages/${page.id}`);
  pages = pages.filter((p) => p.id !== page.id); page = null;
  if (!pages.length) pages.push(await api("POST", "/api/pages", { title: "Page 1", elements: [] }));
  await openPage(pages[0].id);
};

$("addNote").onclick = () => { const t = addTextNode({ x: 110 + Math.random() * 60, y: 120 + Math.random() * 60 }); select(t); changed(); editText(t); };
$("export").onclick = () => {
  select(null);
  const a = el("a", { href: stage.toDataURL({ pixelRatio: 2 / stage.scaleX() }), download: ($("title").value || "page") + ".png" });
  a.click();
};

// ---- item drawer ---------------------------------------------------------------
function renderDrawer() {
  const f = $("drawerFilter").value;
  const shown = items.filter((i) => !f || i.user_category === f);
  $("drawer").replaceChildren(...shown.map((i) => {
    const b = el("button", { className: "item", title: i.name || LABELS[i.user_category] }, el("img", { src: i.urls["asset.png"], alt: i.name || LABELS[i.user_category], loading: "lazy" }));
    b.onclick = () => place(i.id);
    return b;
  }));
  if (!shown.length) $("drawer").append(el("p", { className: "muted" }, "No items here yet. ", el("a", { href: "/", textContent: "Capture one" }), "."));
}
async function place(id) {
  const n = await addItemNode({ item_id: id, x: W / 2 + (Math.random() - 0.5) * 120, y: H / 3 + (Math.random() - 0.5) * 120 });
  if (n) { select(n); changed(); }
}

(async function init() {
  fit();
  items = await api("GET", "/api/items");
  itemsById = Object.fromEntries(items.map((i) => [i.id, i]));
  $("drawerFilter").append(el("option", { value: "", textContent: "All items" }), ...CLASSES.map((c) => el("option", { value: c, textContent: LABELS[c] })));
  $("drawerFilter").onchange = renderDrawer;
  renderDrawer();
  pages = await api("GET", "/api/pages");
  if (!pages.length) pages.push(await api("POST", "/api/pages", { title: "Page 1", elements: [] }));
  const last = localStorage.getItem("lastPage");
  await openPage(pages.some((p) => p.id === last) ? last : pages[0].id);
  const add = new URLSearchParams(location.search).get("add");
  if (add && itemsById[add]) { await place(add); history.replaceState(null, "", "/notebook"); }
})().catch((e) => toast("Couldn't load the notebook: " + e.message));
