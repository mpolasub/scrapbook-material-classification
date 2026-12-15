nav("/");
const $ = (id) => document.getElementById(id);
let draft = null, chosen = null;

async function upload(file) {
  if (!file) return;
  $("pickError").textContent = "";
  $("pickBusy").hidden = false;
  try {
    const fd = new FormData();
    fd.append("image", file);
    show(await api("POST", "/api/extract", fd), true);
  } catch (e) {
    $("pickError").textContent = "That didn't work: " + e.message;
  } finally {
    $("pickBusy").hidden = true;
    $("camera").value = $("file").value = "";
  }
}

function show(d, fresh) {
  draft = d;
  if (fresh) { chosen = d.category; $("name").value = ""; }
  $("overlay").src = d.urls["overlay.jpg"];
  $("asset").src = d.urls["asset.png"];
  $("guess").textContent = `– best guess: ${LABELS[d.category]} (${Math.round(d.confidence * 100)}% sure). Change it if it's wrong.`;
  renderChips();
  $("pick").hidden = true;
  $("review").hidden = false;
}

function renderChips() {
  $("chips").replaceChildren(...CLASSES.map((c) => {
    const b = el("button", { className: "chip" + (c === chosen ? " on" : ""), textContent: LABELS[c] });
    b.append(el("small", { textContent: Math.round(draft.probabilities[c] * 100) + "%" }));
    b.onclick = () => { chosen = c; renderChips(); };
    return b;
  }));
}

$("overlay").onclick = async (ev) => {
  if (!draft) return;
  const r = ev.target.getBoundingClientRect();
  const fd = new FormData();
  fd.append("x", ((ev.clientX - r.left) / r.width).toFixed(4));
  fd.append("y", ((ev.clientY - r.top) / r.height).toFixed(4));
  $("recutBusy").hidden = false;
  try { show(await api("POST", `/api/drafts/${draft.id}/recut`, fd), false); }
  catch (e) { toast("Couldn't cut again: " + e.message); }
  finally { $("recutBusy").hidden = true; }
};

function reset() { draft = null; $("review").hidden = true; $("pick").hidden = false; }

$("save").onclick = async () => {
  $("save").disabled = true;
  try {
    await api("POST", "/api/items", { draft_id: draft.id, category: chosen, name: $("name").value });
    toast("Saved to your collection.", { href: "/collection", text: "View" });
    reset();
  } catch (e) { toast("Couldn't save: " + e.message); }
  finally { $("save").disabled = false; }
};

$("discard").onclick = async () => {
  const id = draft.id;
  reset();
  try { await api("DELETE", `/api/drafts/${id}`); } catch {}
};

$("camera").onchange = (e) => upload(e.target.files[0]);
$("file").onchange = (e) => upload(e.target.files[0]);
const drop = $("pick");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); };
