/* Progressive enhancement for thepiratelab.com (the site works without it):
 *  - one-click "Copy prompt" with a clipboard fallback
 *  - hardware filtering of the plate index
 *  - a fit guard for the ASCII plates when a browser enforces a minimum font size
 */
(function () {
  "use strict";

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return;
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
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
    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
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
      });
    });
  }

  // If the art cannot shrink to its container (minimum font-size settings), scale it instead.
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
