const DEFAULT_IDLE_MS = 2500;
const DEFAULT_CHROME_SELECTOR = ".player-head, .stage-controls";

export function bindFullscreen(view, button, reportError, signal, options = {}) {
  if (!button || !document.fullscreenEnabled || !view?.requestFullscreen) return null;
  const idleMs = Number.isFinite(options.idleMs) && options.idleMs >= 0 ? options.idleMs : DEFAULT_IDLE_MS;
  const chromeSelector = options.chromeSelector ?? DEFAULT_CHROME_SELECTOR;
  const active = () => document.fullscreenElement === view;
  let idleTimer = null;
  let idle = false;
  let overChrome = false;
  let draggingChrome = false;
  let lastX = null;
  let lastY = null;

  const clearIdleTimer = () => {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  };

  const setIdle = (next) => {
    const value = Boolean(next) && active();
    if (idle === value) return;
    idle = value;
    view.classList?.toggle?.("is-fs-idle", value);
  };

  const isOverChrome = (target) => Boolean(chromeSelector && target?.closest?.(chromeSelector));
  const isHoverPointer = (event) => event?.pointerType !== "touch";

  const isChromeKeyboardFocused = () => {
    const el = document.activeElement;
    if (!el || !isOverChrome(el)) return false;
    try {
      return Boolean(el.matches?.(":focus-visible"));
    } catch {
      return false;
    }
  };

  const scheduleIdle = () => {
    clearIdleTimer();
    if (!active() || overChrome || draggingChrome || isChromeKeyboardFocused()) return;
    idleTimer = setTimeout(() => {
      idleTimer = null;
      if (!active() || overChrome || draggingChrome || isChromeKeyboardFocused()) return;
      setIdle(true);
    }, idleMs);
    idleTimer?.unref?.();
  };

  const wake = ({schedule = true} = {}) => {
    if (!active()) return;
    setIdle(false);
    if (schedule) scheduleIdle();
    else clearIdleTimer();
  };

  const update = () => {
    const isFs = active();
    button.textContent = isFs ? "Exit fullscreen" : "Fullscreen";
    clearIdleTimer();
    overChrome = false;
    draggingChrome = false;
    lastX = null;
    lastY = null;
    idle = false;
    view.classList?.toggle?.("is-fs-idle", false);
    if (isFs) scheduleIdle();
  };

  const onPointerMove = (event) => {
    if (!active()) return;
    const hasCoords = typeof event?.clientX === "number" && typeof event?.clientY === "number";
    if (hasCoords && lastX !== null && lastY !== null) {
      const dx = event.clientX - lastX;
      const dy = event.clientY - lastY;
      const minMove = idle ? 2 : 0.5;
      if (Math.hypot(dx, dy) < minMove) return;
    }
    if (hasCoords) {
      lastX = event.clientX;
      lastY = event.clientY;
    }
    overChrome = isHoverPointer(event) && isOverChrome(event?.target);
    wake();
  };

  const onPointerDown = (event) => {
    if (!active()) return;
    if (typeof event?.clientX === "number" && typeof event?.clientY === "number") {
      lastX = event.clientX;
      lastY = event.clientY;
    }
    const inChrome = isOverChrome(event?.target);
    overChrome = isHoverPointer(event) && inChrome;
    if (inChrome) {
      draggingChrome = true;
      wake({schedule: false});
    } else {
      wake();
    }
  };

  const onPointerUp = (event) => {
    if (!active() || !draggingChrome) return;
    draggingChrome = false;
    overChrome = isHoverPointer(event) && isOverChrome(event?.target);
    scheduleIdle();
  };

  const onPointerLeave = () => {
    if (!active() || draggingChrome) return;
    overChrome = false;
    scheduleIdle();
  };

  const onFocusIn = (event) => {
    if (!active()) return;
    if (isOverChrome(event?.target) && isChromeKeyboardFocused()) {
      wake({schedule: false});
    }
  };

  const onFocusOut = (event) => {
    if (!active()) return;
    if (isOverChrome(event?.relatedTarget)) return;
    clearIdleTimer();
    queueMicrotask(() => { if (active()) scheduleIdle(); });
  };

  const onKeyDown = () => {
    if (!active()) return;
    wake();
  };

  const change = async (enter) => {
    try {
      if (enter) await view.requestFullscreen();
      else if (active()) await document.exitFullscreen();
    } catch {
      reportError("Could not change fullscreen mode.");
    }
  };

  button.hidden = false;
  update();
  view.addEventListener("fullscreenchange", update, {signal});
  view.addEventListener("pointermove", onPointerMove, {signal});
  view.addEventListener("mousemove", onPointerMove, {signal});
  view.addEventListener("pointerdown", onPointerDown, {signal});
  view.addEventListener("pointerleave", onPointerLeave, {signal});
  view.addEventListener("mouseleave", onPointerLeave, {signal});
  view.addEventListener("focusin", onFocusIn, {signal});
  view.addEventListener("focusout", onFocusOut, {signal});
  if (typeof window !== "undefined") {
    window.addEventListener?.("pointerup", onPointerUp, {signal});
    window.addEventListener?.("pointercancel", onPointerUp, {signal});
  }
  document.addEventListener?.("keydown", onKeyDown, {signal});
  signal?.addEventListener?.("abort", clearIdleTimer, {once: true});
  button.addEventListener("click", () => change(!active()), {signal});
  return {exit: () => change(false)};
}
