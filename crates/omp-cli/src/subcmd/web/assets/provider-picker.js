"use strict";
// Composer model menu: provider -> model, then effort.
// Providers are the ones the agent can actually use (the same catalogue as
// the TUI /model picker: every provider with credentials, models.db and
// models.yml). Recent picks come first.
(function (OMP) {
  const { el } = OMP;
  const RECENT_KEY = "omt-recent-models";
  const RECENT_MAX = 6;
  const LIST_CAP = 300;
  const key = (m) => m.provider + "/" + m.id;
  const label = (m) => m.name || m.id;

  function loadRecent() {
    try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); } catch { return []; }
  }
  function pushRecent(m) {
    const k = key(m);
    const list = [k, ...loadRecent().filter((x) => x !== k)].slice(0, RECENT_MAX);
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch { /* storage blocked */ }
  }

  /** Subsequence score (higher is better), -1 = no match. */
  function score(hay, q) {
    if (!q) return 0;
    const h = hay.toLowerCase();
    const at = h.indexOf(q);
    if (at >= 0) return 1000 - at - (h.length - q.length) * 0.01;
    let pos = 0, gaps = 0;
    for (const ch of q) {
      const n = h.indexOf(ch, pos);
      if (n < 0) return -1;
      gaps += n - pos;
      pos = n + 1;
    }
    return 500 - gaps;
  }

  const fmt = (n) => (n ? OMP.fmtTokens(n) : "");

  /**
   * Open the menu anchored to a button.
   * opts: { anchor, models, current, levels, level, extras, onPick, onLevel, focus }
   *   models  - get_available_models rows
   *   current - {provider, id} or null
   *   levels  - effort level names for the current model
   *   extras  - [[name, title]] extra effort choices (ultra modes, "ultra off")
   *   focus   - "model" | "effort"
   */
  function open(opts) {
    const anchor = opts.anchor;
    const models = opts.models || [];
    const current = opts.current || null;
    const curKey = current ? key(current) : "";
    const curProv = (current && current.provider) || "";
    const byKey = new Map(models.map((m) => [key(m), m]));
    const recentKeys = loadRecent();
    const recent = recentKeys.map((k) => byKey.get(k)).filter(Boolean);

    // Providers in a useful order: ones with recent picks, then the current one, then alphabetical.
    const providers = [];
    const indexOf = new Map();
    for (const m of models) {
      if (!indexOf.has(m.provider)) {
        indexOf.set(m.provider, providers.length);
        providers.push({ id: m.provider, models: [] });
      }
      providers[indexOf.get(m.provider)].models.push(m);
    }
    const usedRecently = (p) => recentKeys.some((k) => (byKey.get(k) || {}).provider === p);
    providers.sort((a, b) =>
      Number(usedRecently(b.id)) - Number(usedRecently(a.id)) ||
      Number(b.id === curProv) - Number(a.id === curProv) ||
      a.id.localeCompare(b.id));

    const st = { group: curProv || (recent.length ? "recent" : (providers[0] || {}).id || ""), query: "", cursor: 0, rows: [] };

    const search = el("input.pp-search", { type: "search", placeholder: "Search providers and models…", "aria-label": "Search models", autocomplete: "off", spellcheck: false });
    const groups = el("div.pp-providers", { role: "listbox", "aria-label": "Providers" });
    const list = el("div.pp-models", { role: "listbox", "aria-label": "Models" });
    const detail = el("div.pp-detail");
    const levels = el("div.picker-levels", { role: "group", "aria-label": "Effort levels" });
    const feedback = el("p.picker-feedback", { role: "status" });
    const panel = el("div.composer-picker.picker-wide", { id: "composer-picker", role: "dialog", "aria-label": "Model and effort" },
      search,
      el("div.pp-cols", null,
        el("div.pp-col", null, el("div.picker-heading", { text: "Provider" }), groups),
        el("div.pp-col.pp-col-models", null, el("div.picker-heading", { text: "Model" }), list, detail)),
      el("div.picker-effort", null, el("div.picker-heading", { text: "Effort" }), levels),
      feedback);
    let busy = false;

    function position() {
      const r = anchor.getBoundingClientRect();
      panel.style.left = Math.max(8, Math.min(r.left, window.innerWidth - panel.offsetWidth - 8)) + "px";
      // Grow upwards from the anchor, but never past the top of the window.
      let below = window.innerHeight - r.top + 8;
      panel.style.bottom = Math.max(8, below) + "px";
      panel.style.maxHeight = Math.max(160, window.innerHeight - Math.max(8, below) - 8) + "px";
    }
    function close(restore) {
      panel.remove();
      OMP.providerPicker = null;
      anchor.setAttribute("aria-expanded", "false");
      document.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("resize", position);
      if (restore && !anchor.disabled) anchor.focus();
    }
    function outside(e) { if (!panel.contains(e.target) && !anchor.contains(e.target)) close(); }

    const allModels = recent.slice().concat(...providers.map((p) => p.models)).filter((m, i, all) => all.indexOf(m) === i);
    function groupRows() {
      const out = [];
      if (recent.length) out.push({ id: "recent", name: "Recent", n: recent.length });
      for (const p of providers) out.push({ id: p.id, name: p.id, n: p.models.length });
      return out;
    }
    function rowsFor() {
      if (!st.query) return st.group === "recent" ? recent : ((providers.find((p) => p.id === st.group) || {}).models || []);
      // A query searches every provider (and matches provider names too), so
      // the model is found whichever provider is selected on the left.
      let q = st.query.trim().toLowerCase();
      return allModels.map((m) => [Math.max(score(key(m), st.query), score(label(m), st.query), m.provider.toLowerCase().includes(q) ? 0 : -1), m])
        .filter((pair) => pair[0] >= 0).sort((a, b) => b[0] - a[0]).map((pair) => pair[1]);
    }
    function renderGroups() {
      const rows = groupRows();
      const q = st.query.trim().toLowerCase();
      groups.replaceChildren(...rows.map((g) => el("button.picker-option.pp-provider" + (st.group === g.id ? ".sel" : ""), {
        type: "button", role: "option", "aria-selected": String(st.group === g.id), title: g.name,
        onclick: () => { st.group = g.id; st.cursor = 0; render(); },
      }, el("span.ellipsis", { text: g.name }), el("span.pp-n", { text: String(q ? rowsForGroup(g.id).length : g.n) }))));
      const sel = groups.querySelector(".sel");
      if (sel) sel.scrollIntoView({ block: "nearest" });
    }
    function rowsForGroup(id) {
      const rows = id === "recent" ? recent : ((providers.find((p) => p.id === id) || {}).models || []);
      if (!st.query) return rows;
      return rows.filter((m) => Math.max(score(key(m), st.query), score(label(m), st.query)) >= 0 || m.provider.toLowerCase().includes(st.query.trim().toLowerCase()));
    }
    function renderDetail() {
      const m = st.rows[st.cursor];
      if (!m) { detail.replaceChildren(el("span.faint", { text: "No matching models" })); return; }
      const c = m.cost || {};
      const bits = [
        fmt(m.contextWindow) ? fmt(m.contextWindow) + " context" : "",
        fmt(m.maxTokens) ? fmt(m.maxTokens) + " max out" : "",
        c.input != null || c.output != null ? "$" + (+Number(c.input || 0)).toFixed(2) + " / $" + (+Number(c.output || 0)).toFixed(2) + " /M" : "",
        m.reasoning ? "reasoning" : "",
        Array.isArray(m.input) && m.input.includes("image") ? "vision" : "",
      ].filter(Boolean);
      detail.replaceChildren(el("b", { text: label(m) }), el("code", { text: key(m) }), el("span.muted", { text: bits.join(" · ") }));
    }
    function paintCursor() {
      Array.from(list.children).forEach((n, k) => { n.classList.toggle("sel", k === st.cursor); n.setAttribute("aria-selected", String(k === st.cursor)); });
      const sel = list.children[st.cursor];
      if (sel) sel.scrollIntoView({ block: "nearest" });
      renderDetail();
    }
    function render() {
      renderGroups();
      st.rows = rowsFor();
      st.cursor = Math.max(0, Math.min(st.cursor, st.rows.length - 1));
      const showProv = st.group === "recent" || !!st.query.trim();
      list.replaceChildren(...st.rows.slice(0, LIST_CAP).map((m) => el("button.picker-option.pp-model" + (key(m) === curKey ? ".current" : ""), {
        type: "button", role: "option", title: key(m),
        onclick: () => { st.cursor = st.rows.indexOf(m); paintCursor(); choose(); },
        onmousemove: () => { const k = st.rows.indexOf(m); if (st.cursor !== k) { st.cursor = k; paintCursor(); } },
      },
        el("span.pp-model-main", null, el("span.pp-model-name", { text: label(m) }), showProv ? el("span.pp-model-id", { text: m.provider }) : null),
        key(m) === curKey ? el("span.picker-check", { text: "✓", "aria-hidden": "true" }) : null,
        m.reasoning ? el("span.pp-tag", { text: "think", title: "reasoning" }) : null)));
      if (!st.rows.length) list.append(el("p.picker-feedback", { text: st.query ? "No matching models" : "No models from this provider" }));
      if (st.rows.length > LIST_CAP) list.append(el("p.picker-feedback.pp-more", { text: "… " + (st.rows.length - LIST_CAP) + " more — refine the search" }));
      paintCursor();
    }
    function choose() {
      const m = st.rows[st.cursor];
      if (!m) return;
      pushRecent(m);
      if (key(m) === curKey) { close(true); return; }
      run(() => opts.onPick(m));
    }
    async function run(action) {
      if (busy || !panel.isConnected) return;
      busy = true; panel.inert = true;
      try {
        if ((await action()) !== false && panel.isConnected) close(true);
      } catch (e) { feedback.textContent = e.message; }
      finally { busy = false; panel.inert = false; }
    }
    function drawLevels() {
      const names = opts.levels || [];
      const cur = opts.level || "";
      const items = names.map((name) => [name, ""]);
      for (const x of opts.extras || []) items.push(x);
      levels.replaceChildren(...items.map(([name, title]) => el("button.picker-option", { type: "button", title: title || name, "aria-pressed": String(name === cur),
        onclick: () => (name === cur ? close(true) : run(() => opts.onLevel(name))) }, el("span", { text: name }))));
      if (!items.length) levels.append(el("p.picker-feedback", { text: "No effort levels for this model" }));
    }
    function cycleGroup(dir) {
      const ids = groupRows().map((g) => g.id);
      if (!ids.length) return;
      const at = ids.indexOf(st.group);
      st.group = ids[(at + dir + ids.length) % ids.length];
      st.cursor = 0; render();
    }
    search.addEventListener("input", () => { st.query = search.value; st.cursor = 0; render(); });
    panel.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
      else if (e.key === "ArrowDown") { e.preventDefault(); st.cursor = Math.min(st.rows.length - 1, st.cursor + 1); if (st.rows.length) paintCursor(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); st.cursor = Math.max(0, st.cursor - 1); if (st.rows.length) paintCursor(); }
      else if (e.key === "Tab") { e.preventDefault(); cycleGroup(e.shiftKey ? -1 : 1); }
      else if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); choose(); }
    });
    panel.addEventListener("focusout", (e) => {
      if (e.relatedTarget && !busy && !panel.contains(e.relatedTarget) && e.relatedTarget !== anchor) close();
    });

    drawLevels();
    render();
    OMP.providerPicker = { close };
    document.body.append(panel); position();
    anchor.setAttribute("aria-expanded", "true");
    window.addEventListener("resize", position);
    document.addEventListener("pointerdown", outside, true);
    if (opts.focus === "effort") levels.querySelector('[aria-pressed="true"]')?.focus(); else search.focus();
    return { close };
  }

  OMP.providerPicker = null;
  OMP.openProviderPicker = open;
})(window.OMP);
