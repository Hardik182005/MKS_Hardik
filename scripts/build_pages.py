"""Freeze the Flask dashboard into a static site for GitHub Pages.

    python scripts/build_pages.py [out_dir]        (default: site/)

Renders every tab with no filter and with each single filter (family, region, channel,
customer), follows each view's own toggles and dropdowns, and rewrites links to the saved
pages. Dropdowns jump to the matching saved page through routes.js; a combination that was
not pre-rendered shows a note pointing to the local version (python dashboard/app.py).
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import sys
from collections import deque
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
import app as A  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site"
FILTER_KEYS = {"fam", "reg", "chn", "cus", "sku"}
FRONTIER_FILTERS = ("fam", "reg", "chn", "cus")      # SKU-level views stay local-only (601 SKUs)
MAX_PAGES = 4000
MAX_EXPORT_BYTES = 5_000_000


def canon(qs: str) -> str:
    pairs = sorted((k, v) for k, v in parse_qsl(qs, keep_blank_values=True) if v)
    tab = dict(pairs).get("tab", "overview")
    pairs = [(k, v) for k, v in pairs if k != "tab"] + [("tab", tab)]
    return urlencode(sorted(pairs))


def allowed(key: str) -> bool:
    q = dict(parse_qsl(key))
    f = [k for k in q if k in FILTER_KEYS]
    view = [k for k in q if k not in FILTER_KEYS and k != "tab"]
    # one filter with default view settings, or no filter with one view toggle changed
    return (q.get("tab", "overview") in A.VIEWS and "sku" not in f
            and ((len(f) <= 1 and not view) or (not f and len(view) <= 1)))


def fname(prefix: str, key: str, ext: str) -> str:
    if prefix == "p" and key == canon("tab=overview"):
        return "index.html"
    return f"{prefix}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.{ext}"


def form_variants(page: str):
    """URLs reachable by changing one dropdown in any GET form on the page."""
    for form in re.findall(r"<form[^>]*>(.*?)</form>", page, flags=re.S):
        base = {html.unescape(n): html.unescape(v) for n, v in
                re.findall(r'<input type="hidden" name="([^"]*)" value="([^"]*)"', form)}
        selects = re.findall(r'<select name="([^"]*)"[^>]*>(.*?)</select>', form, flags=re.S)
        cur = {}
        for name, body in selects:
            m = re.search(r'<option value="([^"]*)" selected', body)
            cur[html.unescape(name)] = html.unescape(m.group(1)) if m else ""
        for name, body in selects:
            name = html.unescape(name)
            for v in re.findall(r'<option value="([^"]*)"', body):
                q = {**base, **cur, name: html.unescape(v)}
                yield urlencode(q)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "files").mkdir(parents=True)
    (OUT / "static").mkdir()
    cl = A.app.test_client()
    (OUT / "static" / "plotly.js").write_bytes(cl.get("/static/plotly.js").data)
    for n in A.FILES:
        if (A.OUT / n).exists():
            shutil.copy2(A.OUT / n, OUT / "files" / n)

    seeds = [canon(f"tab={t}") for t in A.VIEWS]
    for t in A.VIEWS:
        for k in FRONTIER_FILTERS:
            seeds += [canon(urlencode({"tab": t, k: v})) for v in A.OPTS[k]]
    pages, queue, seen = {}, deque(seeds), set(seeds)
    while queue and len(pages) < MAX_PAGES:
        key = queue.popleft()
        r = cl.get("/?" + key)
        if r.status_code != 200:
            continue
        body = r.get_data(as_text=True)
        pages[key] = body
        cand = [canon(html.unescape(h)) for h in re.findall(r'href="/\?([^"]*)"', body)]
        cand += [canon(q) for q in form_variants(body)]
        for c in cand:
            if c not in seen and allowed(c):
                seen.add(c)
                queue.append(c)

    routes = {k: fname("p", k, "html") for k in pages}
    js_routes = {json.dumps(parse_qsl(k), separators=(",", ":"), ensure_ascii=False): f for k, f in routes.items()}
    exports = {}

    def export_href(path_qs: str):
        path, _, qs = path_qs.partition("?")
        if any(k in FILTER_KEYS for k, _ in parse_qsl(qs)):
            return None
        key = path + "?" + canon(qs)
        if key not in exports:
            r = cl.get(path + "?" + qs)
            ok = r.status_code == 200 and len(r.data) <= MAX_EXPORT_BYTES
            name = fname("x", key, "csv") if ok else None
            if ok:
                (OUT / "files" / name).write_bytes(r.data)
            exports[key] = name
        return f"files/{exports[key]}" if exports[key] else None

    def rewrite(m):
        raw = html.unescape(m.group(1))
        if raw == "/" or raw.startswith("/?"):
            tgt = routes.get(canon(raw[2:] if raw.startswith("/?") else ""))
        elif raw.startswith("/files/"):
            tgt = "files/" + raw[len("/files/"):]
        elif raw.startswith("/export/"):
            tgt = export_href(raw)
        elif raw.startswith("/static/"):
            tgt = raw[1:]
        else:
            return m.group(0)
        if tgt is None:
            return 'href="#" data-local-only="1"'
        return f'href="{html.escape(tgt)}"'

    shim = ('<div id="static-note" style="font:13px system-ui;background:#fff8e1;border-bottom:1px solid #fbb315;'
            'padding:6px 16px">Static snapshot of the Celeris control tower. Each tab works with one filter at a time (view toggles and CSV exports without filters); '
            'for SKU-level and combined filters run <code>python dashboard/app.py</code> locally.'
            '<span id="static-miss" style="display:none;color:#b42318;margin-left:8px">'
            'That combination is only available in the local version.</span></div>'
            '<script src="routes.js"></script><script src="static_nav.js"></script>')
    for key, body in pages.items():
        body = re.sub(r'href="(/[^"]*)"', rewrite, body)
        body = re.sub(r'src="/static/', 'src="static/', body)
        body = re.sub(r"(<body[^>]*>)", r"\1" + shim, body, count=1)
        (OUT / routes[key]).write_text(body, encoding="utf-8")

    (OUT / "routes.js").write_text("window.ROUTES=" + json.dumps(js_routes, ensure_ascii=False) + ";", encoding="utf-8")
    (OUT / "static_nav.js").write_text(NAV_JS, encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{len(pages)} pages, {sum(1 for v in exports.values() if v)} exports, {total / 1e6:.1f} MB -> {OUT}")


NAV_JS = r"""
(function () {
  function canon(params) {
    var p = [], tab = "overview";
    params.forEach(function (v, k) { if (!v) return; if (k === "tab") tab = v; else p.push([k, v]); });
    p.push(["tab", tab]);
    p.sort(function (a, b) { return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0); });
    return JSON.stringify(p);
  }
  function miss() { var s = document.getElementById("static-miss"); if (s) s.style.display = "inline"; }
  function go(form) {
    var key = canon(new URLSearchParams(new FormData(form)));
    var f = window.ROUTES && window.ROUTES[key];
    if (f) location.href = f; else miss();
  }
  HTMLFormElement.prototype.submit = function () { go(this); };
  document.addEventListener("submit", function (e) { e.preventDefault(); go(e.target); }, true);
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a[data-local-only]");
    if (a) { e.preventDefault(); miss(); }
  }, true);
})();
"""

if __name__ == "__main__":
    main()
