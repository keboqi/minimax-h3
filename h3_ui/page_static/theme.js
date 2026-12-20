// Run synchronously in the head, before Gradio or the page styles can paint.
(() => {
  const root = document.documentElement;
  const studio = document.currentScript.hasAttribute("data-studio");
  const key = "h3_studio_theme";
  const valid = value => value === "light" || value === "dark";
  let parentRoot;
  try {
    if (!studio && window.parent !== window) parentRoot = window.parent.document.documentElement;
  } catch { /* Cross-origin frames use their own preference. */ }

  function sync() {
    let theme = parentRoot?.dataset.theme;
    if (!valid(theme)) theme = new URLSearchParams(location.search).get("__theme");
    if (!valid(theme)) {
      try { theme = localStorage.getItem(key); } catch { /* Storage disabled. */ }
    }
    root.dataset.theme = valid(theme) ? theme : "dark";
    root.classList.toggle("dark", root.dataset.theme === "dark");
  }
  sync();
  if (studio) {
    // Gradio can reapply the OS preference while mounting. Keep the body in
    // sync with the studio choice, including before the toggle is mounted.
    const observer = new MutationObserver(() => {
      if (!document.body) return;
      observer.disconnect();
      const syncBody = () => document.body.classList.toggle("dark", root.dataset.theme === "dark");
      syncBody();
      new MutationObserver(syncBody).observe(document.body, {attributes: true, attributeFilter: ["class"]});
    });
    observer.observe(root, {childList: true});
  } else {
    if (parentRoot) new MutationObserver(sync).observe(parentRoot, {attributes: true, attributeFilter: ["data-theme"]});
    window.addEventListener("storage", event => {
      if (!event.key || event.key === key) sync();
    });
  }
})();
