nav("/collection");
const $ = (id) => document.getElementById(id);
let items = [], filter = null, current = null;

async function load() {
  items = await api("GET", "/api/items");
  render();
}

function render() {
  const count = (c) => items.filter((i) => !c || i.user_category === c).length;
  $("tabs").replaceChildren(...[null, ...CLASSES].map((c) => {
    const b = el("button", { className: "chip" + (c === filter ? " on" : ""), textContent: c ? LABELS[c] : "All" });
    b.append(el("small", { textContent: count(c) }));
    b.onclick = () => { filter = c; render(); };
    return b;
  }));
  const shown = items.filter((i) => !filter || i.user_category === filter);
  $("grid").replaceChildren(...shown.map((i) => {
    const t = el("button", { className: "tile" },
      el("div", { className: "thumb" }, el("img", { src: i.urls["asset.png"], alt: i.name || LABELS[i.user_category], loading: "lazy" })),
      el("div", { className: "name", textContent: i.name || "Untitled" }),
      el("div", { className: "cat", textContent: LABELS[i.user_category] }));
    t.onclick = () => open(i);
    return t;
  }));
  $("empty").hidden = shown.length > 0;
}

function open(i) {
  current = i;
  $("dImg").src = i.urls["asset.png"];
  $("dName").value = i.name || "";
  $("dCat").replaceChildren(...CLASSES.map((c) => el("option", { value: c, textContent: LABELS[c], selected: c === i.user_category })));
  $("dGuess").textContent = `Model guessed ${LABELS[i.category]} (${Math.round(i.confidence * 100)}%)`;
  $("dDate").textContent = "Captured " + new Date(i.created_at * 1000).toLocaleString();
  $("dOrig").href = i.urls["original.jpg"];
  $("detail").showModal();
}

$("dClose").onclick = () => $("detail").close();
$("dSave").onclick = async () => {
  try {
    await api("PATCH", `/api/items/${current.id}`, { name: $("dName").value, user_category: $("dCat").value });
    $("detail").close(); toast("Saved."); load();
  } catch (e) { toast("Couldn't save: " + e.message); }
};
$("dDelete").onclick = async () => {
  if (!confirm("Delete this item? It will also disappear from any notebook pages.")) return;
  try { await api("DELETE", `/api/items/${current.id}`); $("detail").close(); load(); }
  catch (e) { toast("Couldn't delete: " + e.message); }
};
$("dAdd").onclick = () => { location.href = "/notebook?add=" + current.id; };

load().catch((e) => toast("Couldn't load your collection: " + e.message));
