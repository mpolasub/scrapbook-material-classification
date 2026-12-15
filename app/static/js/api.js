// Shared helpers for all three pages.
const LABELS = { notebook: "Notebook", sticky_note: "Sticky note", sticker: "Sticker", photo: "Photo", ticket: "Ticket" };
const CLASSES = Object.keys(LABELS);

async function api(method, path, body) {
  const opts = { method };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) { opts.headers = { "content-type": "application/json" }; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return r.json();
}

function el(tag, props = {}, ...children) {
  const n = Object.assign(document.createElement(tag), props);
  for (const c of children) n.append(c);
  return n;
}

function toast(text, link) {
  document.querySelector(".toast")?.remove();
  const t = el("div", { className: "toast", textContent: text });
  if (link) t.append(el("a", { href: link.href, textContent: link.text }));
  document.body.append(t);
  setTimeout(() => t.remove(), 4000);
}

function nav(active) {
  const n = el("nav", {}, el("span", { className: "brand", textContent: "Scrapbook" }));
  for (const [href, text] of [["/", "Capture"], ["/collection", "Collection"], ["/notebook", "Notebook"]])
    n.append(el("a", { href, textContent: text, className: href === active ? "active" : "" }));
  document.body.prepend(n);
}
