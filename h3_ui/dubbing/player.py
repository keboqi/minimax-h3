"""Dubbing's result player: the dub with original or translated subtitles, either voice, music on or off.

The voice track is the clock; the muted picture and the background music follow it,
so switching the voice or the music never interrupts playback. Subtitles come from
the dub's own lines: each line's original timing, and the translated timing that
stays up while its dubbed take is still being spoken. Lines the aligner timed light word
by word, in the list and the captions. Clicking a line seeks to it.
"""

from __future__ import annotations

from html import escape
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

from h3_app.dubbing.results import Player
from h3_app.dubbing.segments import format_time
from h3_ui.player_fullscreen import BIND_FULLSCREEN_JS, FULLSCREEN_BUTTON
from h3_ui.subtitle_words import word_spans_html

ELEM_CLASS = "h3-dub-player-panel"

PLAYER_JS = BIND_FULLSCREEN_JS + """
// Gradio patches a new value into the existing DOM, so a regenerated result can reuse the old root:
// its listeners are dropped through the AbortController before it is bound again.
const players = new Map();
const fmt = (seconds) => {
  const whole = Math.max(0, Math.floor(seconds || 0));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
};
const bind = (root) => {
  // The patch may have swapped the media elements too; the detached old ones would play on, out of reach.
  const old = players.get(root);
  old?.controller.abort();
  old?.media.forEach((media) => { if (!media.isConnected) media.pause(); });
  const controller = new AbortController(), signal = controller.signal;
  root.dataset.bound = "true";
  const voice = root.querySelector("[data-voice]");
  const picture = root.querySelector("[data-picture]"), music = root.querySelector("[data-music]");
  const followers = [picture, music].filter(Boolean);
  const play = root.querySelector("[data-play]"), seek = root.querySelector("[data-seek]");
  const clock = root.querySelector("[data-time]"), state = root.querySelector("[data-state]");
  const fullscreen = root.querySelector("[data-fullscreen]");
  bindFullscreen(root, fullscreen, (message) => { state.textContent = message; }, signal);
  const subtitles = root.querySelector("[data-subtitles]"), musicToggle = root.querySelector("[data-music-toggle]");
  const captionBox = root.querySelector(".h3-dub-player-caption");
  const captionTranslation = root.querySelector("[data-caption-translation]");
  const captionSource = root.querySelector("[data-caption-source]");
  const screenEl = root.querySelector(".h3-dub-player-screen");
  const list = root.querySelector("[data-cues]"), cues = [...root.querySelectorAll("[data-cues] li")];
  const duration = Number(root.dataset.duration) || 0;
  let dragging = false, lit = null;

  // Unified rich subtitle canvas overlay (when `/page-common/rich_subtitles.js` is loaded).
  let richCues = [];
  const cuesData = root.querySelector("[data-subtitle-cues]");
  if (cuesData) {
    try { richCues = JSON.parse(cuesData.textContent || "[]"); } catch (_) { richCues = []; }
  }
  let richOptions = window.H3RichSubtitles?.videoSubtitleOptions({ bilingual_order: "translation_first" }) || {};
  let richLinesSig = null;
  let richLines = [];
  const richOverlay = (window.H3RichSubtitles && screenEl)
    ? window.H3RichSubtitles.createRichSubtitleOverlay({ container: screenEl, avatarApiBase: "/avatar/api", linger: 0 })
    : null;
  if (richOverlay && captionBox) captionBox.style.display = "none";
  root.__h3SetSubtitleOptions = (next) => {
    richOptions = { ...richOptions, ...(next || {}) };
    render();
  };
  root.__h3GetSubtitleOptions = () => ({ ...richOptions });
  root.__h3SubtitleSpeakers = () => richCues.map(c => c.speaker);
  players.set(root, { controller, media: [voice, ...followers], revision: root.dataset.revision, fullscreen, richOverlay });
  const on = (target, name, handler, options) => target?.addEventListener(name, handler, { ...options, signal });

  // Keep picture tightly locked for lip-sync (~90 ms threshold via gentle rate nudge, hard seek > 350 ms).
  const align = (force) => {
    for (const media of followers) {
      if (media.seeking && !force) continue;
      const end = Number.isFinite(media.duration) ? media.duration : Infinity;
      const target = Math.min(voice.currentTime, end);
      const diff = target - media.currentTime;
      const absDiff = Math.abs(diff);
      const isPicture = media.hasAttribute("data-picture");
      if (force || absDiff > (isPicture ? 0.32 : 0.45)) {
        if (media.playbackRate !== 1) media.playbackRate = 1;
        try { media.currentTime = target; } catch (_) { /* metadata not loaded yet */ }
      } else if (isPicture && !voice.paused && absDiff > 0.085) {
        media.playbackRate = diff > 0 ? 1.04 : 0.96;
      } else if (media.playbackRate !== 1) {
        media.playbackRate = 1;
      }
      if (!voice.paused && media.paused && target < end - 0.05) media.play().catch(() => {});
    }
  };
  // The translated subtitle follows the dub, which Smart timing may start a little earlier or later.
  const shown = (cue, mode) => {
    const time = voice.currentTime, start = Number(cue.dataset.start), end = Number(cue.dataset.end);
    const translatedStart = Number(cue.dataset.shownStart), translatedEnd = Number(cue.dataset.shownEnd);
    const translation = time >= translatedStart && time < translatedEnd, source = time >= start && time < end;
    return mode === "translation" ? translation : mode === "source" ? source : translation || source;
  };
  // Timed words light as they are said, each against its own track's timing. Said words stay lit
  // while the line is still active for the other track, so they do not dim back mid-line.
  const light = (cue, field, on, active, time) => {
    for (const word of cue.querySelectorAll(`${field} .h3-word`)) {
      const start = Number(word.dataset.start), end = Number(word.dataset.end);
      word.classList.toggle("spoken", (on || active) && start <= time);
      word.classList.toggle("current", on && start <= time && time < end + 0.08);
    }
  };
  // Captions copy the shown lines' word spans, so they light along with the list. They are copied
  // again only when the shown lines change; otherwise the copies take the words' classes, so
  // their colour transitions play.
  const captionParts = new Map();
  const caption = (target, field, cueMode, wanted) => {
    const parts = wanted ? cues.filter((cue) => shown(cue, cueMode)).map((cue) => cue.querySelector(field))
      .filter((part) => part?.textContent) : [];
    const before = captionParts.get(target) || [];
    if (parts.length === before.length && parts.every((part, index) => part === before[index])) {
      const copies = target.querySelectorAll(".h3-word");
      parts.flatMap((part) => [...part.querySelectorAll(".h3-word")]).forEach((word, index) => {
        if (copies[index] && copies[index].className !== word.className) copies[index].className = word.className;
      });
      return;
    }
    captionParts.set(target, parts);
    target.replaceChildren(...parts.flatMap((part, index) => [
      ...(index ? [document.createTextNode("\\n")] : []), ...[...part.childNodes].map((node) => node.cloneNode(true))]));
  };
  const render = () => {
    const time = voice.currentTime, mode = subtitles.value;
    if (!dragging) seek.value = String(time);
    const nextClock = `${fmt(time)} / ${fmt(duration || voice.duration)}`;
    if (clock.textContent !== nextClock) clock.textContent = nextClock;
    const active = cues.filter((cue) => shown(cue, mode === "off" ? "both" : mode));
    for (const cue of cues) {
      const isActive = active.includes(cue);
      light(cue, ".h3-dub-cue-translation", shown(cue, "translation"), isActive, time);
      light(cue, ".h3-dub-cue-source", shown(cue, "source"), isActive, time);
    }
    if (richOverlay && window.H3RichSubtitles) {
      const portrait = (screenEl?.clientHeight || 0) > (screenEl?.clientWidth || 0);
      const nextSig = `${mode}|${richOptions.bilingual_order || "translation_first"}|${richOptions.auto_split !== false}|${richOptions.style || "classic"}|${portrait}`;
      if (richLinesSig !== nextSig) {
        richLinesSig = nextSig;
        richLines = window.H3RichSubtitles.buildDubLines(richCues, mode, {
          ...richOptions,
          portrait,
        });
      }
      richOverlay.sync({
        container: screenEl,
        visible: mode !== "off" && richLines.length > 0,
        time,
        playing: !voice.paused && !voice.ended,
        lines: richLines,
        options: richOptions,
      });
    } else {
      caption(captionTranslation, ".h3-dub-cue-translation", "translation", mode === "translation" || mode === "both");
      caption(captionSource, ".h3-dub-cue-source", "source", mode === "source" || mode === "both");
    }
    for (const cue of cues) {
      cue.classList.toggle("active", active.includes(cue));
      cue.classList.toggle("past", !active.includes(cue)
        && time >= Math.max(Number(cue.dataset.end), Number(cue.dataset.shownEnd)));
    }
    const current = active.at(-1) || null;
    // The Dubbing page's Follow playback switch sets data-follow="off" to scroll the lines freely.
    if (current && current !== lit && !voice.paused && root.dataset.follow !== "off") {
      // Measured against the list itself: offsetTop is relative to whichever ancestor is positioned.
      const offset = current.getBoundingClientRect().top - list.getBoundingClientRect().top + list.scrollTop;
      list.scrollTo({ top: offset - (list.clientHeight - current.offsetHeight) / 2, behavior: "smooth" });
    }
    lit = current;
  };
  const jump = (time) => {
    voice.currentTime = Math.max(0, time);
    align(true);
    render();
  };
  const label = (playing) => {
    play.textContent = playing ? "Pause" : "Play";
    play.setAttribute("aria-pressed", playing ? "true" : "false");
  };
  // timeupdate fires only a few times a second, too coarse for words: while playing, render every frame.
  let frame = 0;
  const follow = () => {
    cancelAnimationFrame(frame);
    if (voice.paused || signal.aborted) return;
    render();
    frame = requestAnimationFrame(follow);
  };
  // Starting playback brings the current line into view even if it was already lit while paused.
  on(voice, "play", () => { align(true); label(true); lit = null; render(); follow(); });
  for (const name of ["pause", "ended"]) {
    on(voice, name, () => { followers.forEach((media) => media.pause()); label(false); render(); });
  }
  // While the voice waits for data the picture and music wait with it, then catch up.
  on(voice, "waiting", () => followers.forEach((media) => media.pause()));
  on(voice, "playing", () => align(false));
  on(voice, "seeked", () => { align(true); render(); });
  on(voice, "timeupdate", () => { if (!voice.paused) align(false); render(); });
  on(voice, "loadedmetadata", render);
  on(play, "click", () => {
    if (!voice.paused) { voice.pause(); return; }
    // Phones allow audio to start only inside the tap itself, so the music starts here too.
    if (music) music.play().catch(() => {});
    voice.play().then(() => { state.textContent = ""; })
      .catch(() => { state.textContent = "Playback unavailable. Check browser codec support."; });
  });
  on(picture, "click", () => play.click());
  on(seek, "pointerdown", () => { dragging = true; });
  on(seek, "change", () => { dragging = false; });
  on(seek, "input", () => jump(Number(seek.value)));
  on(musicToggle, "change", () => { if (music) music.muted = !musicToggle.checked; });
  on(subtitles, "change", () => {
    root.dataset.subtitles = subtitles.value;
    render();
  });
  for (const choice of root.querySelectorAll("[data-voice-choice]")) {
    on(choice, "change", () => {
      if (!choice.checked) return;
      const time = voice.currentTime, playing = !voice.paused;
      on(voice, "loadedmetadata", () => {
        voice.currentTime = time;
        if (playing) voice.play().catch(() => {});
        align(true);
        render();
      }, { once: true });
      voice.src = choice.value;
    });
  }
  on(list, "click", (event) => {
    const cue = event.target.closest("li");
    if (cue) jump(Math.min(Number(cue.dataset.start), Number(cue.dataset.shownStart)));
  });
  render();
};
const setup = () => {
  // A new result replaces the old player; a detached element would keep playing.
  for (const [root, player] of [...players]) {
    if (!root.isConnected) {
      player.controller.abort();
      player.richOverlay?.destroy();
      player.media.forEach((media) => media.pause());
      players.delete(root);
    }
  }
  for (const root of element.querySelectorAll(".h3-dub-player")) {
    if (!root.isConnected) continue;
    const previous = players.get(root);
    // Gradio can patch a repaired player's children while retaining its root and
    // data-bound attribute. Rebind to the new media/cues instead of keeping stale nodes.
    if (!previous || previous.revision !== root.dataset.revision
        || previous.media[0] !== root.querySelector("[data-voice]")
        || previous.fullscreen !== root.querySelector("[data-fullscreen]")) bind(root);
  }
};
const observer = new MutationObserver(setup);
observer.observe(element, { childList: true, subtree: true,
  attributes: true, attributeFilter: ["data-revision"] });
element.__h3SyncPlayers = setup;
element.__h3TeardownPlayers = () => {
  observer.disconnect();
  for (const [root, player] of [...players]) {
    player.controller.abort();
    player.richOverlay?.destroy();
    player.media.forEach((media) => media.pause());
    players.delete(root);
  }
};
setup();
"""


def file_url(path: Path) -> str:
    """The served URL, versioned by mtime so a regenerated file at the same path is not served from cache."""
    path = Path(path).resolve()
    try:
        version = f"?v={path.stat().st_mtime_ns}"
    except OSError:
        version = ""
    return "/gradio_api/file=" + quote(str(path).replace("\\", "/"), safe="/:=") + version


def _speaker(speaker: str) -> str:
    """``speaker2`` → ``Speaker 2``; a named speaker stays as named."""
    found = re.fullmatch(r"speaker(\d+)", str(speaker or ""))
    return f"Speaker {found.group(1)}" if found else str(speaker or "")


def _language(name: str, fallback: str) -> str:
    return escape(name or fallback)


def _word_timing_note(cue: dict, enabled: bool) -> str:
    if not enabled:
        return ""
    missing = [label for field, label in (("source", "original"), ("translation", "translated"))
               if cue[field].strip() and not cue.get(f"{field}_words")
               and (field == "source" or cue.get("translation_spoken", True))]
    if not missing:
        return ""
    return ('<small class="h3-dub-player-note">Word timing unavailable: '
            + " and ".join(missing) + '. Plain subtitles shown.</small>')


def _take_note(cue: dict) -> str:
    problem = cue.get("take_problem")
    if problem:
        return ('<small class="h3-dub-take-warning"><strong>Dub failed — original voice kept.</strong> '
                + escape(problem) + '</small>')
    if cue.get("translation_spoken") is False:
        return '<small class="h3-dub-player-note">Original voice kept — this line was not dubbed.</small>'
    return ""


def _take_warning(lines: list[dict]) -> str:
    failed = [escape(str(cue.get("line_number", index + 1))) for index, cue in enumerate(lines)
              if cue.get("take_problem")]
    if not failed:
        return ""
    return ('<div class="h3-dub-take-warning" role="alert"><strong>Incomplete dub: '
            f'{len(failed)} line(s) failed and kept their original voice.</strong> '
            f'Lines {", ".join(failed)}. Retry these lines in Review lines, then generate the dub again.</div>')


def player_html(player: Player, *, key: str, url=file_url, viewer: bool = False) -> str:
    """The player for one dub; ``key`` keeps its radio group apart from earlier players on the page.

    ``url`` gives a track's address. ``viewer`` is the shared page, which leaves out what only
    the dub's editor can act on: failed takes, missing word timing and vocal separation.
    """
    dub, original = url(player.dub), url(player.original)
    target = _language(player.target_language, "translated")
    source = _language(player.source_language, "original")
    if player.video is not None:
        screen = (f'<video data-picture muted playsinline preload="metadata" '
                  f'src="{escape(url(player.video), quote=True)}"></video>')
        fullscreen = FULLSCREEN_BUTTON
    else:
        screen = '<div class="h3-dub-player-poster" aria-hidden="true">Audio</div>'
        fullscreen = ""
    music = (f'<audio data-music preload="metadata" src="{escape(url(player.music), quote=True)}"></audio>'
             if player.music is not None else "")
    toggle = ('<label class="h3-dub-player-check"><input type="checkbox" data-music-toggle checked> '
              'Background music</label>' if player.music is not None else
              '<label class="h3-dub-player-check"><input type="checkbox" checked disabled> '
              'Background music <span>(needs vocal separation)</span></label>')
    if viewer and player.music is None:
        toggle = ""
    speakers = len({cue["speaker"] for cue in player.lines}) > 1
    cues = "".join(
        f'<li data-start="{cue["start"]:.3f}" data-end="{cue["end"]:.3f}" '
        f'data-shown-start="{cue["shown_start"]:.3f}" data-shown-end="{cue["shown_end"]:.3f}">'
        f'<span class="h3-dub-cue-time">{format_time(cue["start"])[:-4]}</span>'
        + (f'<span class="h3-dub-cue-speaker">{escape(_speaker(cue["speaker"]))}</span>' if speakers else "")
        + f'<span class="h3-dub-cue-text"><span class="h3-dub-cue-translation">'
        f'{word_spans_html(cue["translation"], cue.get("translation_words"))}</span>'
        f'<span class="h3-dub-cue-source">{word_spans_html(cue["source"], cue.get("source_words"))}</span>'
        + ("" if viewer else _take_note(cue) + _word_timing_note(cue, player.word_timing)) + '</span></li>'
        for cue in player.lines)
    group = escape(f"h3-dub-voice-{key}", quote=True)
    note = ("" if viewer or player.music is not None else
            '<p class="h3-dub-player-note">This source was analyzed without vocal separation, so the dub plays '
            "as one mix with its background.</p>")
    cues_json = json.dumps(
        [
            {
                "speaker": _speaker(cue.get("speaker") or ""),
                "start": round(float(cue["start"]), 3),
                "end": round(float(cue["end"]), 3),
                "shown_start": round(float(cue.get("shown_start", cue["start"])), 3),
                "shown_end": round(float(cue.get("shown_end", cue["end"])), 3),
                "source": str(cue.get("source") or ""),
                "source_words": cue.get("source_words") or [],
                "translation": str(cue.get("translation") or ""),
                "translation_words": cue.get("translation_words") or [],
            }
            for cue in player.lines
        ],
        ensure_ascii=False,
    )
    revision = hashlib.sha256(cues.encode()).hexdigest()[:16]
    return (
        f'<div class="h3-dub-player" data-dub-fullscreen data-revision="{revision}" data-duration="{player.duration:.3f}" data-subtitles="translation">'
        f'<div hidden data-subtitle-cues>{escape(cues_json, quote=False)}</div>'
        f'{"" if viewer else _take_warning(player.lines)}'
        f'<div class="h3-dub-player-screen">{screen}<div class="h3-dub-player-caption" aria-hidden="true">'
        '<span data-caption-translation></span><span data-caption-source></span></div></div>'
        f'<audio data-voice preload="metadata" src="{escape(dub, quote=True)}"></audio>{music}'
        '<div class="h3-dub-player-transport">'
        '<button type="button" data-play aria-pressed="false">Play</button>'
        f'<input type="range" data-seek min="0" max="{player.duration:.3f}" step="0.01" value="0" '
        'aria-label="Position">'
        f'<span data-time class="h3-dub-player-time">0:00</span>{fullscreen}</div>'
        '<div class="h3-dub-player-options">'
        f'<fieldset><legend>Voice</legend>'
        f'<label><input type="radio" name="{group}" data-voice-choice value="{escape(dub, quote=True)}" checked> '
        f'Dub ({target})</label>'
        f'<label><input type="radio" name="{group}" data-voice-choice value="{escape(original, quote=True)}"> '
        f'Original ({source})</label></fieldset>'
        f'{toggle}'
        '<label class="h3-dub-player-select">Subtitles <select data-subtitles>'
        f'<option value="translation" selected>{target}</option><option value="source">{source}</option>'
        '<option value="both">Both</option><option value="off">Off</option></select></label></div>'
        f'{note}<p data-state class="h3-dub-player-note" role="status" aria-live="polite"></p>'
        f'<ol data-cues class="h3-dub-player-cues" aria-label="Lines">{cues}</ol></div>'
    )
