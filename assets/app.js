/* Progressive enhancement for thepiratelab.com (the site works without it):
 *  - one-click "Copy prompt" with a clipboard fallback
 *  - hardware filtering of the plate index
 *  - a fit guard for the ASCII plates when their text cannot be as small as the layout asks
 *    (a minimum font size in the browser's settings, the 8 px floor of Android WebView)
 */
(function () {
  "use strict";

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return;
      } catch (_) { /* refused (permissions, an unfocused document): try the old way below */ }
    }
    const focused = document.activeElement;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "0";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    let ok = false;
    try {
      ta.select();
      ok = document.execCommand("copy");
    } finally {
      document.body.removeChild(ta);
      // the keyboard stays where it was: on the button that was pressed
      if (focused && focused.focus) focused.focus({ preventScroll: true });
    }
    if (!ok) throw new Error("copy failed");
  }

  document.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-copy-prompt]");
    if (!btn) return;
    const targetId = btn.getAttribute("data-copy-target");
    const target = targetId ? document.getElementById(targetId) : null;
    const text = (target ? target.textContent : btn.getAttribute("data-copy-prompt") || "").trim();
    if (!text) return;

    const label = btn.querySelector("[data-copy-label]") || btn;
    if (!btn.dataset.label) btn.dataset.label = label.textContent;
    let ok = true;
    try {
      await copyText(text);
    } catch (_) {
      ok = false;
    }
    btn.classList.toggle("is-copied", ok);
    label.textContent = ok ? "Copied" : "Copy failed";
    // one announcement for screen readers, through the page's status region; the label changing
    // back is not news
    const status = document.getElementById("copy-status");
    if (status) {
      status.textContent = ok ? "Prompt copied" : "Copy failed";
      // the region has one timer of its own: a button that was pressed earlier must not empty it
      // under the announcement of a later one
      window.clearTimeout(status._timer);
      status._timer = window.setTimeout(() => {
        status.textContent = "";   // emptied in silence, so the next copy is news again
      }, 1800);
    }
    window.clearTimeout(btn._copyTimer);
    btn._copyTimer = window.setTimeout(() => {
      btn.classList.remove("is-copied");
      label.textContent = btn.dataset.label;
    }, 1800);
  });

  // Hardware filter for the index of plates
  const filterBtns = Array.from(document.querySelectorAll("[data-filter]"));
  const rows = Array.from(document.querySelectorAll(".plate-row"));
  const countEl = document.getElementById("visible-count");

  if (filterBtns.length && rows.length) {
    const applyFilter = (btn) => {
      const group = btn.getAttribute("data-filter");
      filterBtns.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      let shown = 0;
      rows.forEach((row) => {
        // data-hw lists every GPU type the plate runs on
        const match = group === "all" || (row.getAttribute("data-hw") || "").split(" ").includes(group);
        row.hidden = !match;
        if (match) shown += 1;
      });
      if (countEl) countEl.textContent = `${shown} plate${shown === 1 ? "" : "s"}`;
      // the key to the dash stands only under a list that shows one
      const key = document.querySelector(".ledger-key");
      if (key) key.hidden = !rows.some((row) => !row.hidden && row.querySelector(".row-stat-none"));
      return group;
    };

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const group = applyFilter(btn);
        // The address keeps the filter (?hw=rtx-5090), so a filtered index can be linked to
        // and survives a reload.
        try {
          const url = new URL(window.location.href);
          if (group === "all") url.searchParams.delete("hw");
          else url.searchParams.set("hw", group);
          window.history.replaceState(null, "", url);
        } catch (_) { /* file:// pages and old browsers: the filter still works */ }
      });
    });

    // The list follows the address: when the page opens, and when Back or Forward moves between two
    // addresses of this same page (a fragment link leaves one behind), which loads nothing.
    const fromAddress = () => {
      const wanted = new URLSearchParams(window.location.search).get("hw");
      const btn = filterBtns.find((b) => b.getAttribute("data-filter") === wanted)
        || filterBtns.find((b) => b.getAttribute("data-filter") === "all");
      // (a fragment link fires popstate too: nothing is rewritten when the filter is already the one asked for)
      if (btn && btn.getAttribute("aria-pressed") !== "true") applyFilter(btn);
    };
    fromAddress();
    window.addEventListener("popstate", fromAddress);
  }

  // If the art cannot shrink to its container (minimum font-size settings), scale it instead.
  // The frame is as wide and as high as the text really drawn (style.css), and it is centred on
  // its stage even when it is wider, so scaling it about its top centre puts it where it belongs.
  function fitPlates() {
    document.querySelectorAll(".ascii-stage").forEach((stage) => {
      const avail = stage.clientWidth;
      stage.querySelectorAll(".ascii-frame").forEach((frame) => {
        frame.style.transform = "";
        frame.style.marginBottom = "";
        const w = frame.offsetWidth;
        if (!w || w <= avail + 1) return;
        const k = avail / w;
        frame.style.transform = `scale(${k})`;
        frame.style.marginBottom = `${-(1 - k) * frame.offsetHeight}px`;
      });
    });
  }

  if (document.querySelector(".ascii-frame")) {
    fitPlates();
    window.addEventListener("resize", fitPlates, { passive: true });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(fitPlates);
    // a typeface that arrives late changes the width of every cell
    if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener("loadingdone", fitPlates);
  }

  // Home page: the top-bar wordmark appears once the hero title has scrolled away.
  const heroTitle = document.getElementById("hero-title");
  if (heroTitle && "IntersectionObserver" in window) {
    new IntersectionObserver(
      ([entry]) => document.documentElement.classList.toggle("past-hero", !entry.isIntersecting),
      { rootMargin: "-56px 0px 0px 0px" }
    ).observe(heroTitle);
  } else {
    document.documentElement.classList.add("past-hero");
  }

  // Reveal the lithograph once its typeface is ready (the inline head script is the failsafe).
  const reveal = () => document.documentElement.classList.add("plates-ready");
  if (document.fonts && document.fonts.load) {
    const timeout = new Promise((resolve) => window.setTimeout(resolve, 1400));
    Promise.race([document.fonts.load('500 10px "IBM Plex Mono"'), timeout]).then(reveal, reveal);
  } else {
    reveal();
  }
})();
