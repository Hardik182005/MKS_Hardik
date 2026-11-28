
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
