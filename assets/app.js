/* Lightweight progressive enhancement for thepiratelab.com:
 *  - 1-click Copy Agent Prompt (with accessible clipboard fallback)
 *  - Multi-silicon platform (CUDA / Apple Silicon / Intel) + hardware filtering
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

  // Two-level platform + hardware filtering on index.html
  const platformBtns = Array.from(document.querySelectorAll("[data-platform-filter]"));
  const hwBtns = Array.from(document.querySelectorAll("[data-hw-filter]"));
  const cards = Array.from(document.querySelectorAll(".recipe-card"));
  const countEl = document.getElementById("visible-count");
  const emptyEl = document.getElementById("empty-plate");
  const emptyTitle = document.getElementById("empty-plate-title");
  const emptyDesc = document.getElementById("empty-plate-desc");

  const EMPTY_COPY = {
    mac: [
      "Apple Silicon (Metal) Plates — In Field Preparation",
      "Standalone Metal engines, unified-memory MoE packs, and trellis-coded KV recipes for Mac Studio & Apple Silicon are being certified before publication."
    ],
    intel: [
      "Intel Plates — In Field Preparation",
      "Bare-metal Intel (AMX / Arc / XPU) inference stacks and verified agent runbooks are being benchmarked and will dock here once silicon-gated."
    ],
  };

  let curPlatform = "all";
  let curHw = "all";

  function applyFilters() {
    let shown = 0;
    cards.forEach((card) => {
      const p = card.getAttribute("data-platform") || "cuda";
      const hw = card.getAttribute("data-hw") || "";
      const matchP = curPlatform === "all" || p === curPlatform;
      const matchH = curHw === "all" || hw === curHw;
      const ok = matchP && matchH;
      card.classList.toggle("hidden", !ok);
      if (ok) shown += 1;
    });

    if (countEl) {
      countEl.textContent = `${shown} plate${shown === 1 ? "" : "s"} shown`;
    }
    if (emptyEl) {
      if (shown === 0 && EMPTY_COPY[curPlatform]) {
        emptyTitle.textContent = EMPTY_COPY[curPlatform][0];
        emptyDesc.textContent = EMPTY_COPY[curPlatform][1];
        emptyEl.classList.add("visible");
      } else {
        emptyEl.classList.remove("visible");
      }
    }
  }

  if (platformBtns.length && cards.length) {
    platformBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        curPlatform = btn.getAttribute("data-platform-filter") || "all";
        curHw = "all";
        platformBtns.forEach((b) => b.classList.toggle("active", b === btn));
        hwBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-hw-filter") === "all"));
        applyFilters();
      });
    });

    hwBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        curHw = btn.getAttribute("data-hw-filter") || "all";
        if (curHw !== "all") {
          curPlatform = "cuda";
          platformBtns.forEach((b) => b.classList.toggle("active", b.getAttribute("data-platform-filter") === "cuda"));
        }
        hwBtns.forEach((b) => b.classList.toggle("active", b === btn));
        applyFilters();
      });
    });
  }
})();
