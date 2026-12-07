/* Lightweight progressive enhancement for thepiratelab.com:
 *  - 1-click Copy Agent Prompt (with accessible clipboard fallback)
 *  - Hardware plate filtering on index.html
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
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }

  document.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-copy-prompt]");
    if (!btn) return;
    const targetId = btn.getAttribute("data-copy-target");
    const text = targetId
      ? (document.getElementById(targetId)?.textContent || "").trim()
      : (btn.getAttribute("data-copy-prompt") || "").trim();
    if (!text) return;

    const orig = btn.textContent;
    try {
      await copyText(text);
      btn.classList.add("copied");
      btn.textContent = "COPIED \u2713";
      window.setTimeout(() => {
        btn.classList.remove("copied");
        btn.textContent = orig;
      }, 1800);
    } catch (_) {
      btn.textContent = "COPY FAILED";
      window.setTimeout(() => { btn.textContent = orig; }, 1800);
    }
  });

  // Hardware filter bar on index.html
  const filterBtns = Array.from(document.querySelectorAll("[data-filter]"));
  const cards = Array.from(document.querySelectorAll(".recipe-card"));
  const countEl = document.getElementById("visible-count");

  if (filterBtns.length && cards.length) {
    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const group = btn.getAttribute("data-filter");
        filterBtns.forEach((b) => b.classList.toggle("active", b === btn));
        let shown = 0;
        cards.forEach((card) => {
          const match = group === "all" || card.getAttribute("data-hw") === group;
          card.classList.toggle("hidden", !match);
          if (match) shown += 1;
        });
        if (countEl) {
          countEl.textContent = `${shown} plate${shown === 1 ? "" : "s"} shown`;
        }
      });
    });
  }
})();
