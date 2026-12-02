"""Local review page for the teacher pilot's disagreements: crops where a teacher said a tag is
present and the gold says 0.

Shows one (crop, tag) at a time with three answers (tag applies / doesn't apply / can't tell) and
saves each answer as you click. Standard library only, and it listens on 127.0.0.1, so nothing
leaves this machine.

    python3 teacher_pilot/review.py --run pilot2          # the rows marked in_review_sample
    python3 teacher_pilot/review.py --run pilot2 --all    # every disagreement

Answers go to two places:

- ``work/expert_verdicts.csv``, keyed by (label_uid, tag). This is the durable copy. It is about the
  image, not about a run, so it carries over to later runs on the same sample, and ``pilot.py score``
  reads it back so rescoring never loses an answer.
- the ``expert_verdict`` and ``expert_note`` columns of the run's ``score/review_disagreements.csv``.

The page doesn't show which models said present or the gold's status, so they can't anchor the answer.
"""
import argparse
import csv
import datetime as dt
import html
import json
import os
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICTS = ("present", "absent", "cannot_tell")
VERDICT_COLS = ["label_uid", "label_type", "tag", "crop_file", "expert_verdict", "expert_note", "reviewed_at"]


def verdicts_path(work):
    return os.path.join(work, "expert_verdicts.csv")


def load_verdicts(path):
    """{(label_uid, tag): row} from expert_verdicts.csv, or {} if it doesn't exist yet.

    >>> load_verdicts("/nonexistent/expert_verdicts.csv")
    {}
    """
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        k = (r["label_uid"], r["tag"])
        if k in out:
            raise SystemExit(f"{path}: duplicate (label_uid, tag) {k}")
        out[k] = r
    return out


def _atomic_write_csv(path, cols, rows):
    """Write to a temp file in the same directory, then rename, so a crash never leaves half a file."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def save_verdict(work, disagreements_csv, item, verdict, note, now=None):
    """Record one answer in expert_verdicts.csv and in the run's review_disagreements.csv.

    ``verdict`` is one of VERDICTS, or "" to clear an answer. Returns the stored row.
    """
    if verdict not in VERDICTS + ("",):
        raise ValueError(f"verdict must be one of {VERDICTS} or empty, not {verdict!r}")
    note = (note or "").strip()
    key = (item["label_uid"], item["tag"])
    vpath = verdicts_path(work)
    store = load_verdicts(vpath)
    row = {"label_uid": key[0], "label_type": item["label_type"], "tag": key[1], "crop_file": item["crop_file"],
           "expert_verdict": verdict, "expert_note": note,
           "reviewed_at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")}
    if verdict or note:
        store[key] = row
    else:
        store.pop(key, None)
    _atomic_write_csv(vpath, VERDICT_COLS, sorted(store.values(), key=lambda r: (r["label_type"], r["tag"], r["label_uid"])))

    with open(disagreements_csv, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        cols, rows = rd.fieldnames, list(rd)
    for r in rows:
        if (r["label_uid"], r["tag"]) == key:
            r["expert_verdict"], r["expert_note"] = verdict, note
    _atomic_write_csv(disagreements_csv, cols, rows)
    return row


# Definitions of unfamiliar words in the prompt questions, shown when the reviewer hovers over or tabs
# to the word. Display only: the models never saw them, and prompts_v1.json stays unchanged because
# runs record its sha256. Keys match whole words, case-insensitively.
GLOSSARY = {
    "setts": (
        "Rectangular blocks of cut stone, usually granite, with flat tops and regular joints, laid in "
        "rows; in the US often called Belgian block or granite pavers. Cobblestones, by contrast, are "
        "rounded, naturally worn stones with a lumpy surface."
    ),
}


def tag_questions(prompts):
    """{(label_type, tag): (question, when)}: the prompt question behind each tag and the answer that sets it."""
    out = {}
    for lt, spec in prompts["label_types"].items():
        for q in spec["questions"]:
            for m in q["maps"]:
                out[(lt, m["tag"])] = (q["question"], m["when"])
    return out


def load_items(disagreements_csv, work, prompts, include_all=False):
    """The rows to review, in file order (grouped by label type and tag), with any saved answers."""
    with open(disagreements_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    store = load_verdicts(verdicts_path(work))
    qs = tag_questions(prompts)
    items = []
    for r in rows:
        if not include_all and r["in_review_sample"] != "True":
            continue
        q, when = qs.get((r["label_type"], r["tag"]), ("", "present"))
        saved = store.get((r["label_uid"], r["tag"]), {})
        items.append({"label_uid": r["label_uid"], "label_type": r["label_type"], "tag": r["tag"],
                      "crop_file": r["crop_file"], "question": q, "when": when,                      "feature": prompts["label_types"].get(r["label_type"], {}).get("feature", r["label_type"]),
                      "verdict": saved.get("expert_verdict") or r.get("expert_verdict") or "",
                      "note": saved.get("expert_note") or r.get("expert_note") or ""})
    return items


def make_handler(items, crops_dir, work, disagreements_csv, title):
    by_key = {(i["label_uid"], i["tag"]): i for i in items}
    crop_names = {i["crop_file"] for i in items}
    page = (PAGE.replace("__TITLE__", html.escape(title))
            .replace("__GLOSSARY__", json.dumps(GLOSSARY).replace("</", "<\\/")))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # keep the terminal quiet
            pass

        def _local(self):
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._local():
                return self._send(403, b"forbidden", "text/plain")
            if self.path == "/":
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self._send(200, json.dumps(items).encode(), "application/json")
            if self.path.startswith("/crops/"):
                name = self.path[len("/crops/"):]
                if name not in crop_names:  # only files the review list names; no path traversal
                    return self._send(404, b"not found", "text/plain")
                try:
                    with open(os.path.join(crops_dir, name), "rb") as fh:
                        return self._send(200, fh.read(), "image/jpeg")
                except FileNotFoundError:
                    return self._send(404, b"crop file missing", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self._local() or self.path != "/api/verdict":
                return self._send(403, b"forbidden", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                item = by_key[(d["label_uid"], d["tag"])]
                save_verdict(work, disagreements_csv, item, d.get("verdict", ""), d.get("note", ""))
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            item["verdict"], item["note"] = d.get("verdict", ""), (d.get("note") or "").strip()
            self._send(200, b'{"ok": true}', "application/json")

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="run name under work/runs/")
    ap.add_argument("--work", default=os.path.join(HERE, "work"))
    ap.add_argument("--prompts", default=os.path.join(HERE, "prompts_v1.json"))
    ap.add_argument("--all", action="store_true", help="every disagreement, not only the in_review_sample rows")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open a browser tab")
    a = ap.parse_args(argv)
    work = os.path.abspath(a.work)
    dcsv = os.path.join(work, "runs", a.run, "score", "review_disagreements.csv")
    if not os.path.exists(dcsv):
        sys.exit(f"{dcsv} not found: run `pilot.py --run {a.run} score` first")
    with open(a.prompts, encoding="utf-8") as fh:
        prompts = json.load(fh)
    items = load_items(dcsv, work, prompts, a.all)
    if not items:
        sys.exit(f"nothing to review in {dcsv}")
    srv = HTTPServer(("127.0.0.1", a.port),
                     make_handler(items, os.path.join(work, "crops"), work, dcsv, f"Tag review: {a.run}"))
    url = f"http://127.0.0.1:{a.port}/"
    done = sum(1 for i in items if i["verdict"])
    print(f"{len(items)} items, {done} already answered. Answers save as you click, to\n"
          f"  {verdicts_path(work)}\n  {dcsv}\nOpen {url}  (Ctrl+C to stop)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #f6f5f2; --panel: #ffffff; --fg: #1d1d1b; --muted: #5d5c57; --line: #d9d7d0;
    --accent: #1f5fae; --yes: #1d7a46; --no: #a8352b; --unsure: #8a6d12; --focus: #e07b00;
    color-scheme: light;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #161615; --panel: #20201e; --fg: #ecebe6; --muted: #a9a8a1; --line: #3a3936;
            --accent: #7fb0ee; --yes: #5cc48a; --no: #f08a7f; --unsure: #e2c25a; --focus: #ffab40; color-scheme: dark; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 16px; display: grid; gap: 16px;
          grid-template-columns: minmax(0, 1fr) 340px; }
  @media (max-width: 900px) { .wrap { grid-template-columns: minmax(0, 1fr); } }
  header { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; }
  h1 { font-size: 1.1rem; margin: 0; }
  .progress { color: var(--muted); font-variant-numeric: tabular-nums; }
  .bar { flex: 1 1 200px; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--accent); width: 0; }
  figure { margin: 0; position: relative; background: #808080; border-radius: 6px; overflow: hidden; }
  figure img { display: block; width: 100%; height: auto; max-height: 82vh; object-fit: contain;
               cursor: zoom-in; transition: transform .12s ease-out; }
  figure.zoomed img { transform: scale(3); cursor: zoom-out; }
  figure.zoomed.cross::before, figure.zoomed.cross::after { display: none; }  /* center mark is wrong once zoomed */
  .cross::before, .cross::after { content: ""; position: absolute; background: rgba(255, 60, 60, .85);
         pointer-events: none; }
  .cross::before { left: 50%; top: calc(50% - 22px); width: 2px; height: 44px; margin-left: -1px; }
  .cross::after { top: 50%; left: calc(50% - 22px); height: 2px; width: 44px; margin-top: -1px; }
  aside { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px;
          display: flex; flex-direction: column; gap: 14px; align-self: start; min-width: 0; }
  .type { color: var(--muted); font-size: .85rem; text-transform: uppercase; letter-spacing: .05em; margin: 0; }
  .tag { font-size: 1.5rem; font-weight: 650; margin: 0; overflow-wrap: anywhere; }
  /* "New tag" cue: a banner over the image plus a flash on the tag name when the tag changes. */
  .tagpos { color: var(--muted); font-size: .85rem; margin: 2px 0 0; font-variant-numeric: tabular-nums; }
  .newtag { position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 5;
            background: var(--focus); color: #111; font-weight: 650; padding: 8px 16px; border-radius: 6px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, .3); pointer-events: none; white-space: nowrap; }
  .tagbox.is-new { animation: flash 1.6s ease-out; border-radius: 6px; }
  @keyframes flash { 0%, 40% { background: var(--focus); color: #111; box-shadow: 0 0 0 6px var(--focus); }
                     100% { background: transparent; box-shadow: 0 0 0 6px transparent; } }
  @media (prefers-reduced-motion: reduce) { .tagbox.is-new { animation: none; outline: 3px solid var(--focus); } }
  .q { margin: 0; }
  .when { margin: 0; color: var(--muted); font-size: .9rem; }
  /* Glossary terms: dotted underline; the definition pops up on hover or keyboard focus. */
  .term { position: relative; text-decoration: underline dotted; text-underline-offset: 3px; cursor: help; }
  .term:focus-visible { outline: 3px solid var(--focus); outline-offset: 1px; border-radius: 2px; }
  .term .tip { position: absolute; left: 0; top: calc(100% + 6px); z-index: 10; width: 280px;
               padding: 8px 10px; font-size: .85rem; line-height: 1.4; background: var(--fg); color: var(--bg);
               border-radius: 6px; box-shadow: 0 4px 14px rgba(0, 0, 0, .25); visibility: hidden; opacity: 0;
               transition: opacity .1s; pointer-events: none; }
  .term:hover .tip, .term:focus .tip { visibility: visible; opacity: 1; }
  .answers { display: grid; gap: 8px; }
  button { font: inherit; border: 2px solid var(--line); background: var(--panel); color: var(--fg);
           border-radius: 6px; padding: 9px 12px; cursor: pointer; text-align: left; }
  button:focus-visible, textarea:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
  button kbd { float: right; color: var(--muted); }
  .answers button[aria-pressed="true"] { color: #fff; }
  #b-present[aria-pressed="true"] { background: var(--yes); border-color: var(--yes); }
  #b-absent[aria-pressed="true"] { background: var(--no); border-color: var(--no); }
  #b-cannot_tell[aria-pressed="true"] { background: var(--unsure); border-color: var(--unsure); }
  @media (prefers-color-scheme: dark) { .answers button[aria-pressed="true"] { color: #111; } }
  label { font-size: .9rem; color: var(--muted); display: block; margin-bottom: 4px; }
  textarea { width: 100%; min-height: 64px; font: inherit; background: var(--bg); color: var(--fg);
             border: 1px solid var(--line); border-radius: 6px; padding: 8px; }
  .nav { display: flex; flex-wrap: wrap; gap: 8px; }
  .nav button { flex: 1 1 auto; text-align: center; }
  .meta { font-size: .85rem; color: var(--muted); overflow-wrap: anywhere; }
  .meta code { user-select: all; }
  #status { min-height: 1.3em; font-size: .9rem; }
  #status.err { color: var(--no); }
  details { font-size: .85rem; color: var(--muted); }
  .visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  kbd { font: .8rem ui-monospace, monospace; border: 1px solid var(--line); border-radius: 3px; padding: 0 4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>__TITLE__</h1>
    <span class="progress" id="progress"></span>
    <div class="bar" aria-hidden="true"><div id="bar"></div></div>
  </header>
  <figure id="fig" class="cross">
    <img id="img" alt="">
    <div class="newtag" id="newtag" hidden></div>
  </figure>
  <aside aria-label="Answer for this crop">
    <div class="tagbox" id="tagbox">
      <p class="type" id="type"></p>
      <p class="tag" id="tag"></p>
      <p class="tagpos" id="tagpos"></p>
    </div>
    <div class="visually-hidden" id="tagannounce" role="status" aria-live="assertive"></div>
    <p class="q" id="q"></p>
    <p class="when" id="when"></p>    <div class="answers" role="group" aria-label="Does the tag apply?">
      <button id="b-present" data-v="present" aria-pressed="false">Tag applies <kbd>1</kbd></button>
      <button id="b-absent" data-v="absent" aria-pressed="false">Doesn't apply <kbd>2</kbd></button>
      <button id="b-cannot_tell" data-v="cannot_tell" aria-pressed="false">Can't tell from this crop <kbd>3</kbd></button>
    </div>
    <div>
      <label for="note">Note (optional, saved on leaving the box)</label>
      <textarea id="note"></textarea>
    </div>
    <div class="nav">
      <button id="prev">&larr; Prev</button>
      <button id="next-open">Next unanswered <kbd>N</kbd></button>
      <button id="next">Next &rarr;</button>
    </div>
    <div id="status" role="status" aria-live="polite"></div>
    <p class="meta">Label <code id="uid"></code> &middot; <a id="full" target="_blank" rel="noopener">full-size crop</a></p>
    <details>
      <summary>Keys and what to judge</summary>
      <p><kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> answer and move on, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> move,
      <kbd>N</kbd> next unanswered, <kbd>X</kbd> center mark on or off,
      <kbd>Z</kbd> or click the image to magnify 3x (move the mouse to pan, <kbd>Esc</kbd> to zoom out), <kbd>0</kbd> clear the answer.</p>
      <p>Judge only the labelled feature at the center mark. A model said this tag applies and no
      Project Sidewalk user applied it. Which models said so is hidden on purpose.</p>
    </details>
  </aside>
</div>
<script>
(() => {
  const $ = (id) => document.getElementById(id);
  let items = [], i = 0;

  const GLOSSARY = __GLOSSARY__;
  const termRe = Object.keys(GLOSSARY).length
    ? new RegExp(`\\b(${Object.keys(GLOSSARY).join("|")})\\b`, "gi") : null;

  /**
   * Writes text into el, wrapping each glossary word in a focusable span whose definition shows on
   * hover or focus. Built from text nodes, so nothing in the question is parsed as HTML.
   * e.g. "brick, cobblestone or setts" -> "brick, cobblestone or " + <span class="term">setts<tip/></span>
   */
  function renderQuestion(el, text) {
    el.replaceChildren();
    let last = 0;
    for (const m of termRe ? text.matchAll(termRe) : []) {
      el.append(text.slice(last, m.index));
      const term = document.createElement("span");
      term.className = "term"; term.tabIndex = 0;
      const tip = document.createElement("span");
      tip.className = "tip"; tip.setAttribute("role", "tooltip");
      tip.textContent = GLOSSARY[m[0].toLowerCase()];
      tip.id = `tip-${m.index}`; term.setAttribute("aria-describedby", tip.id);
      term.append(m[0], tip);
      el.append(term);
      last = m.index + m[0].length;
    }
    el.append(text.slice(last));
  }

  const tagKey = (x) => `${x.label_type}/${x.tag}`;
  let shownKey = null, bannerTimer = null;

  /**
   * Shows "k of n" for the current tag, and when the tag differs from the last one shown, flashes the
   * tag name, puts a "New tag" banner over the image for a few seconds, and announces it to screen
   * readers. Items arrive grouped by label type and tag, so this fires once per group.
   */
  function showTagChange(it) {
    const key = tagKey(it);
    const group = items.filter((x) => tagKey(x) === key);
    $("tagpos").textContent = `item ${group.indexOf(it) + 1} of ${group.length} for this tag`;
    if (key === shownKey) return;
    const first = shownKey === null;
    shownKey = key;
    if (first) return;  // no cue on page load
    const box = $("tagbox");
    box.classList.remove("is-new"); void box.offsetWidth; box.classList.add("is-new");  // restart animation
    $("newtag").textContent = `New tag: ${it.label_type} · ${it.tag}`;
    $("newtag").hidden = false;
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => { $("newtag").hidden = true; }, 3000);
    $("tagannounce").textContent = `New tag: ${it.tag}, ${group.length} items`;
  }

  /** Shows item i: image, tag, question and any saved answer. */
  function show() {
    const it = items[i];
    unzoom();
    $("img").src = "/crops/" + encodeURIComponent(it.crop_file);
    $("img").alt = `${it.feature} crop ${it.label_uid}, centered on the labelled feature`;
    $("full").href = $("img").src;
    $("type").textContent = it.label_type;
    $("tag").textContent = it.tag;
    showTagChange(it);
    renderQuestion($("q"), it.question || "(no prompt question maps to this tag)");
    $("when").textContent = it.when === "absent"
      ? "This tag applies when the answer to the question is NO."
      : "This tag applies when the answer to the question is YES.";
    $("uid").textContent = it.label_uid;
    $("note").value = it.note || "";
    for (const b of document.querySelectorAll(".answers button")) {
      b.setAttribute("aria-pressed", String(b.dataset.v === it.verdict));
    }
    const done = items.filter((x) => x.verdict).length;
    $("progress").textContent = `${i + 1} of ${items.length} · ${done} answered`;
    $("bar").style.width = `${(100 * done) / items.length}%`;
  }

  /** Saves the current item's answer and note; returns true on success. */
  async function save(verdict, note) {
    const it = items[i];
    try {
      const r = await fetch("/api/verdict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label_uid: it.label_uid, tag: it.tag, verdict, note }),
      });
      if (!r.ok) throw new Error((await r.json()).error || r.statusText);
      it.verdict = verdict; it.note = note;
      $("status").className = ""; $("status").textContent = verdict ? `Saved: ${verdict.replace("_", " ")}` : "Saved";
      return true;
    } catch (e) {
      $("status").className = "err"; $("status").textContent = `Not saved: ${e.message}. Is review.py still running?`;
      return false;
    }
  }

  /**
   * Magnifier: click the image (or press Z) to zoom 3x; while zoomed, the zoom follows the mouse,
   * so moving the pointer pans. Click again, press Z or Esc, or change item to zoom back out.
   */
  function zoomAt(e) {
    const r = $("img").getBoundingClientRect();
    const x = e ? ((e.clientX - r.left) / r.width) * 100 : 50;
    const y = e ? ((e.clientY - r.top) / r.height) * 100 : 50;
    $("img").style.transformOrigin = `${x}% ${y}%`;
  }
  function unzoom() { $("fig").classList.remove("zoomed"); $("img").style.transformOrigin = ""; }
  function toggleZoom(e) {
    if ($("fig").classList.contains("zoomed")) return unzoom();
    zoomAt(e); $("fig").classList.add("zoomed");
  }
  $("img").addEventListener("click", toggleZoom);
  $("img").addEventListener("mousemove", (e) => { if ($("fig").classList.contains("zoomed")) zoomAt(e); });

  function go(j) { i = Math.max(0, Math.min(items.length - 1, j)); show(); }
  function nextOpen() {
    for (let k = 1; k <= items.length; k++) {
      const j = (i + k) % items.length;
      if (!items[j].verdict) return go(j);
    }
    $("status").className = ""; $("status").textContent = "Everything is answered. You can close this tab.";
  }
  async function answer(v) {
    if (await save(v, $("note").value.trim())) { show(); if (v) setTimeout(nextOpen, 150); }
  }

  for (const b of document.querySelectorAll(".answers button")) b.addEventListener("click", () => answer(b.dataset.v));
  $("prev").addEventListener("click", () => go(i - 1));
  $("next").addEventListener("click", () => go(i + 1));
  $("next-open").addEventListener("click", nextOpen);
  $("note").addEventListener("change", () => save(items[i].verdict || "", $("note").value.trim()));
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA" || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "1") answer("present");
    else if (k === "2") answer("absent");
    else if (k === "3") answer("cannot_tell");
    else if (k === "0") answer("");
    else if (k === "arrowleft") go(i - 1);
    else if (k === "arrowright") go(i + 1);
    else if (k === "n") nextOpen();
    else if (k === "x") $("fig").classList.toggle("cross");
    else if (k === "z") toggleZoom(null);
    else if (k === "escape") unzoom();
    else return;
    e.preventDefault();
  });

  fetch("/api/items").then((r) => r.json()).then((d) => {
    items = d;
    const first = items.findIndex((x) => !x.verdict);
    go(first < 0 ? 0 : first);
  });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
