// Library view and local controls for Soundstage.
export function createLibrary({state, $, h, API, api, castAnswered, loadLibrary, renderSlotEditor, field, toast, poller, useSaved = null, applySavedMusic = null}) {
  const libraryState = {tab: "speakers", group: "Global", data: null, picked: null, pickedMusic: null, takes: null, drafts: new Map(), musicDrafts: new Map(), query: "", soundQuery: "", musicQuery: "", clipVersion: 1};

  function restoreSearchFocus(selStart, selEnd) {
    const input = $("library-body")?.querySelector?.(".library-search");
    if (!input || typeof input.focus !== "function") return;
    input.focus();
    if (typeof selStart === "number" && typeof input.setSelectionRange === "function") {
      try { input.setSelectionRange(selStart, selEnd ?? selStart); } catch { /* Not supported on search in some mocks. */ }
    }
  }

  function updateDraft(key, fields) {
    libraryState.drafts.set(key, {...libraryState.drafts.get(key), ...fields});
  }

  function acknowledgeDraft(body, savedKey) {
    // A save acknowledges only submitted values; typing while it ran remains a draft.
    const draft = {...libraryState.drafts.get(body.key)};
    for (const field of ["name", "description", "transcript"]) {
      if (draft[field] === body[field]) delete draft[field];
    }
    libraryState.drafts.delete(body.key);
    if (Object.keys(draft).length) libraryState.drafts.set(savedKey, draft);
  }

  async function openLibrary(initialTab = null) {
    libraryState.group = state.project.cast_settings.speaker_group || "Global";
    if (initialTab && ["speakers", "sounds", "music"].includes(initialTab)) {
      libraryState.tab = initialTab;
    }
    libraryState.picked = null;
    libraryState.pickedMusic = null;
    libraryState.takes = null;
    libraryState.clipVersion += 1;
    $("library-dialog").showModal();
    await refreshLibrary();
  }

  async function refreshLibrary() {
    try {
      libraryState.data = await api(`/library/manage?group=${encodeURIComponent(libraryState.group)}`);
    } catch (error) {
      libraryState.data = {groups: ["Global"], speakers: [], sounds: [], music: [], error: error.message};
    }
    if (libraryState.picked && !libraryState.data.speakers.some((speaker) => speaker.key === libraryState.picked)) {
      libraryState.picked = null;
    }
    if (libraryState.pickedMusic && !(libraryState.data.music || []).some((m) => m.name === libraryState.pickedMusic)) {
      libraryState.pickedMusic = null;
    }
    renderLibrary();
  }

  const notifySharedLibrary = () => {
    try {
      const ch = new BroadcastChannel("h3_voice_library");
      ch.postMessage({type: "changed", source: "soundstage", at: Date.now()});
      ch.close();
    } catch { /* BroadcastChannel unavailable */ }
  };

  const notifyMusicLibrary = () => {
    try {
      const ch = new BroadcastChannel("h3_music_library");
      ch.postMessage({type: "changed", source: "soundstage", at: Date.now()});
      ch.close();
    } catch { /* BroadcastChannel unavailable */ }
  };

  /** A library change also changed the project when it used that voice: show both. */
  async function libraryCall(path, body) {
    try {
      const data = await api(path, {method: "POST", body: {...body, project: state.project.name}});
      if (path === "/library/speaker/update") acknowledgeDraft(body, data.key ?? body.key);
      if (path === "/library/speaker/delete") libraryState.drafts.delete(body.key);
      if (path === "/library/speaker/use-take" || path === "/library/speaker/update" || path === "/library/music/update") libraryState.clipVersion += 1;
      if (path === "/library/music/update") {
        libraryState.musicDrafts.delete(body.old_name);
        if (data.music_name) libraryState.pickedMusic = data.music_name;
      }
      if (path === "/library/music/delete") libraryState.musicDrafts.delete(body.name);
      if (data.project) castAnswered(data.project, {editor: true});
      if (data.key !== undefined) libraryState.picked = data.key;
      if (data.message) toast(data.message);
      await loadLibrary(state.project.cast_settings.speaker_group);
      await refreshLibrary();
      if (state.screen === "cast") renderSlotEditor(true);
      notifySharedLibrary();
      if (path.startsWith("/library/music/")) notifyMusicLibrary();
      return data;
    } catch (error) {
      toast(error.message);
      return null;
    }
  }

  function renderLibrary() {
    const data = libraryState.data;
    const tabs = [["speakers", "Saved speakers"], ["sounds", "Saved sounds"], ["music", "Background music"]];
    $("library-tabs").replaceChildren(...tabs.map(([id, label]) =>
      h("button", {type: "button", "aria-pressed": String(libraryState.tab === id),
                   onclick: () => { libraryState.tab = id; renderLibrary(); }}, label)));
    const body = $("library-body");
    if (!data) { body.replaceChildren(h("p", {class: "muted"}, "Loading…")); return; }
    if (data.error) { body.replaceChildren(h("p", {class: "slot-note error"}, data.error)); return; }
    if (libraryState.tab === "speakers") body.replaceChildren(...speakerLibrary(data));
    else if (libraryState.tab === "sounds") body.replaceChildren(...soundLibrary(data));
    else body.replaceChildren(...musicLibrary(data));
  }

  function speakerLibrary(data) {
    const query = (libraryState.query || "").trim().toLowerCase();
    const filtered = query
      ? data.speakers.filter((s) => `${s.name} ${s.description || ""}`.toLowerCase().includes(query))
      : data.speakers;
    const picked = filtered.find((speaker) => speaker.key === libraryState.picked)
      || data.speakers.find((speaker) => speaker.key === libraryState.picked);
    const list = h("div", {class: "library-list"},
      h("label", {class: "field"}, h("span", {class: "label"}, "Group"),
        h("select", {onchange: (event) => { libraryState.group = event.target.value; libraryState.picked = null; refreshLibrary(); }},
          data.groups.map((group) => h("option", {selected: group === libraryState.group}, group)))),
      h("input", {type: "search", class: "library-search", placeholder: "Filter speakers…", "aria-label": "Filter saved speakers",
        value: libraryState.query || "", oninput: (event) => {
          const {selectionStart, selectionEnd} = event.target;
          libraryState.query = event.target.value;
          renderLibrary();
          restoreSearchFocus(selectionStart, selectionEnd);
        }}),
      filtered.length ? h("ul", {}, filtered.map((speaker) => h("li", {},
        h("button", {type: "button", class: "library-item", "aria-pressed": String(speaker.key === libraryState.picked),
                     onclick: () => { libraryState.picked = speaker.key; libraryState.takes = null; renderLibrary(); }},
          h("strong", {}, speaker.name,
            libraryState.drafts.has(speaker.key) ? h("span", {class: "library-dirty-badge"}, "Unsaved") : null),
          h("span", {}, speaker.description || "No description")))))
        : h("p", {class: "muted small"}, query ? `No speakers matching “${libraryState.query}”.` : `No saved speakers in ${libraryState.group}.`),
      libraryState.group !== "Global" ? h("button", {type: "button", class: "btn btn-small danger", onclick: () => {
        if (confirm(`Delete the group “${libraryState.group}” and all ${data.speakers.length} of its saved speakers? This can't be undone.`)) {
          const group = libraryState.group;
          libraryState.group = "Global";
          libraryCall("/library/group/delete", {group}).then((reply) => {
            if (!reply) { libraryState.group = group; renderLibrary(); }
          });
        }
      }}, "Delete this group") : null);
    if (!picked) {
      return [list, h("div", {class: "library-detail"}, h("p", {class: "muted"},
        "Pick a saved speaker to hear it, edit it, copy it to another group or try new voices for it."))];
    }
    const draft = libraryState.drafts.get(picked.key) || {};
    const edit = (field) => (event) => updateDraft(picked.key, {[field]: event.target.value});
    const name = h("input", {value: draft.name ?? picked.name, oninput: edit("name")});
    const description = h("textarea", {rows: 3, value: draft.description ?? picked.description, oninput: edit("description")});
    const transcript = h("textarea", {rows: 3, value: draft.transcript ?? picked.transcript, oninput: edit("transcript")});
    const destination = h("select", {}, data.groups.filter((group) => group !== picked.group).map((group) => h("option", {}, group)));
    const count = h("select", {"aria-label": "How many voices"}, [1, 2, 3, 4].map((n) => h("option", {value: n}, `${n} voice${n > 1 ? "s" : ""}`)));
    const takes = libraryState.takes;
    const working = takes?.active;
    return [list, h("div", {class: "library-detail"},
      h("audio", {controls: true, preload: "none", src: `${API}/library/clip?kind=voice&key=${encodeURIComponent(picked.key)}&v=${libraryState.clipVersion}`}),
      field("Name", name), field("Voice description", description), field("Exact clip transcript", transcript),
      h("div", {class: "row-buttons"},
        useSaved && state.castPick?.kind === "voice" ? h("button", {type: "button", class: "btn btn-primary btn-small", onclick: () => {
          useSaved("voice", state.castPick.slot, picked.key);
          $("library-dialog").close();
        }}, `Use for selected speaker`) : null,
        h("button", {type: "button", class: useSaved && state.castPick?.kind === "voice" ? "btn btn-small" : "btn btn-primary btn-small", onclick: () => libraryCall("/library/speaker/update", {
          key: picked.key, name: name.value, description: description.value, transcript: transcript.value})}, "Save changes"),
        h("button", {type: "button", class: "btn btn-small danger", onclick: () => {
          if (confirm(`Delete the saved speaker “${picked.name}” from ${picked.group}? Speakers using it lose their voice. This can't be undone.`)) {
            libraryCall("/library/speaker/delete", {key: picked.key});
          }
        }}, "Delete")),
      destination.children.length ? h("div", {class: "row-buttons"}, destination,
        h("button", {type: "button", class: "btn btn-small", onclick: () => libraryCall("/library/speaker/copy", {key: picked.key, group: destination.value})},
          "Copy to group")) : null,
      h("div", {class: "library-section"},
        h("h2", {}, "Try new voices"),
        h("p", {class: "muted small"}, "Designs new voices from this description and transcript with the Cast's voice generator. "
          + "The saved clip stays until you keep one."),
        h("div", {class: "row-buttons"}, count,
          working ? h("button", {type: "button", class: "btn btn-small", onclick: () => api("/library/takes/interrupt", {method: "POST", body: {run: takes.id}}).then((reply) => toast(reply.message), (error) => toast(error.message))}, "Interrupt")
            : h("button", {type: "button", class: "btn btn-small", "data-gpu": true, onclick: () => tryVoices(picked, Number(count.value), description.value, transcript.value)},
                "Generate new voices")),
        takes && takes.key === picked.key ? h("p", {class: `slot-note${takes.error ? " error" : ""}`}, takes.error || takes.status) : null,
        takes && takes.key === picked.key ? h("div", {class: "takes"}, takes.takes.map((url, index) => url ? h("div", {class: "take-row"},
          h("span", {class: "small"}, `Voice ${index + 1}`), h("audio", {controls: true, preload: "none", src: url}),
          h("button", {type: "button", class: "btn btn-small", disabled: working,
                       onclick: () => libraryCall("/library/speaker/use-take", {run: takes.id, index}).then((reply) => {
                         if (reply) { libraryState.takes = null; renderLibrary(); }
                       })},
            "Keep this voice")) : null)) : null))];
  }

  function soundLibrary(data) {
    if (!data.sounds.length) {
      return [h("p", {class: "muted"}, "No saved sounds yet. Save a sound's clip on Cast & sounds to reuse it.")];
    }
    const q = (libraryState.soundQuery || "").trim().toLowerCase();
    const list = q
      ? data.sounds.filter((s) => `${s.name} ${s.description || ""}`.toLowerCase().includes(q))
      : data.sounds;
    return [h("div", {class: "library-detail"},
      h("input", {type: "search", class: "library-search", placeholder: "Filter saved sounds…", "aria-label": "Filter saved sounds",
        value: libraryState.soundQuery || "", oninput: (event) => {
          const {selectionStart, selectionEnd} = event.target;
          libraryState.soundQuery = event.target.value;
          renderLibrary();
          restoreSearchFocus(selectionStart, selectionEnd);
        }}),
      list.length ? list.map((sound) => h("div", {class: "sound-row"},
        h("div", {}, h("strong", {}, sound.name), h("p", {class: "muted small"}, `${sound.duration} s · ${sound.description || "No description"}`)),
        h("audio", {controls: true, preload: "none", src: `${API}/library/clip?kind=sound&key=${encodeURIComponent(sound.name)}`}),
        useSaved && state.castPick?.kind === "sound" ? h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => {
          useSaved("sound", state.castPick.slot, sound.name);
          $("library-dialog").close();
        }}, "Use") : null,
        h("button", {type: "button", class: "btn btn-small danger", onclick: () => {
          if (confirm(`Delete the saved sound “${sound.name}”? This can't be undone.`)) libraryCall("/library/sound/delete", {name: sound.name});
        }}, "Delete"))) : h("p", {class: "muted small"}, `No sounds matching “${libraryState.soundQuery}”.`))];
  }

  function musicLibrary(data) {
    const items = data.music || [];
    const q = (libraryState.musicQuery || "").trim().toLowerCase();
    const filtered = q
      ? items.filter((m) => `${m.name} ${m.description || ""} ${m.model || ""}`.toLowerCase().includes(q))
      : items;
    const picked = filtered.find((m) => m.name === libraryState.pickedMusic)
      || items.find((m) => m.name === libraryState.pickedMusic);
    const modelLabel = (id) => {
      if (id === "upload") return "Uploaded";
      const found = (state.boot?.music_models || []).find((m) => m.id === id);
      return found ? found.label : (id || "Music");
    };
    const fileInput = h("input", {
      type: "file",
      accept: ".wav,.mp3,.m4a,.flac,.ogg,.aac,.opus,.webm",
      hidden: true,
      onchange: async (event) => {
        const file = event.target.files?.[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("name", file.name.replace(/\.[^.]+$/, ""));
        fd.append("description", "");
        fd.append("file", file);
        try {
          const resp = await fetch(`${API}/library/music/upload`, {method: "POST", credentials: "same-origin", body: fd});
          const reply = await resp.json();
          if (!resp.ok) throw new Error(reply.error || reply.detail || "Upload failed");
          libraryState.pickedMusic = reply.saved?.name || null;
          libraryState.clipVersion += 1;
          notifyMusicLibrary();
          toast(reply.message || "Saved to background music library.");
          await refreshLibrary();
        } catch (error) {
          toast(error.message);
        } finally {
          event.target.value = "";
        }
      },
    });
    const list = h("div", {class: "library-list"},
      h("input", {type: "search", class: "library-search", placeholder: "Filter background music…", "aria-label": "Filter saved background music",
        value: libraryState.musicQuery || "", oninput: (event) => {
          const {selectionStart, selectionEnd} = event.target;
          libraryState.musicQuery = event.target.value;
          renderLibrary();
          restoreSearchFocus(selectionStart, selectionEnd);
        }}),
      fileInput,
      h("button", {type: "button", class: "btn btn-small", onclick: () => fileInput.click()}, "Upload track to library"),
      filtered.length ? h("ul", {}, filtered.map((track) => h("li", {},
        h("button", {type: "button", class: "library-item", "aria-pressed": String(track.name === libraryState.pickedMusic),
                     onclick: () => { libraryState.pickedMusic = track.name; renderLibrary(); }},
          h("strong", {}, track.name),
          h("span", {}, `${modelLabel(track.model)}${track.duration > 0 ? ` · ${Math.round(track.duration)} s` : ""}`)))))
        : h("p", {class: "muted small"}, q ? `No background music matching “${libraryState.musicQuery}”.` : "No saved background music yet. Shared with Podcast Studio."));
    if (!picked) {
      return [list, h("div", {class: "library-detail"}, h("p", {class: "muted"},
        "Pick a saved background music track to audition, apply to this project, rename, or delete. Tracks saved here are shared across Soundstage and Podcast Studio."))];
    }
    const draft = libraryState.musicDrafts.get(picked.name) || {};
    const updateMusicDraft = (fields) => libraryState.musicDrafts.set(picked.name, {...libraryState.musicDrafts.get(picked.name), ...fields});
    const nameInput = h("input", {value: draft.name ?? picked.name, maxlength: 64, oninput: (e) => updateMusicDraft({name: e.target.value})});
    const descInput = h("textarea", {rows: 3, value: draft.description ?? picked.description, oninput: (e) => updateMusicDraft({description: e.target.value})});
    return [list, h("div", {class: "library-detail"},
      h("p", {class: "muted small"}, `${modelLabel(picked.model)}${picked.duration > 0 ? ` · ${Math.round(picked.duration)} s` : ""} · ${picked.source === "uploaded" ? "Uploaded" : "Generated"}`),
      h("audio", {controls: true, preload: "none", src: `${API}/library/clip?kind=music&key=${encodeURIComponent(picked.name)}&v=${libraryState.clipVersion}`}),
      field("Name", nameInput),
      field("Description / mood notes", descInput),
      h("div", {class: "row-buttons"},
        applySavedMusic ? h("button", {type: "button", class: "btn btn-primary btn-small", onclick: async () => {
          await applySavedMusic(picked.name);
          $("library-dialog").close();
        }}, "Use for project") : null,
        h("button", {type: "button", class: applySavedMusic ? "btn btn-small" : "btn btn-primary btn-small", onclick: () => libraryCall("/library/music/update", {
          old_name: picked.name, name: nameInput.value, description: descInput.value,
        })}, "Save changes"),
        h("button", {type: "button", class: "btn btn-small danger", onclick: () => {
          if (confirm(`Delete the saved background music “${picked.name}” from the shared library? This can't be undone.`)) {
            libraryCall("/library/music/delete", {name: picked.name});
          }
        }}, "Delete")))];
  }

  async function tryVoices(picked, count, description, transcript) {
    updateDraft(picked.key, {description, transcript});
    try {
      const data = await api("/library/speaker/takes", {method: "POST", body: {
        key: picked.key, count, description, transcript, project: state.project.name}});
      libraryState.takes = data.takes_run;
      renderLibrary();
      pollTakes();
    } catch (error) {
      toast(error.message);
    }
  }

  const pollTakes = poller(async (again) => {
    const run = libraryState.takes;
    if (!run) return;
    const data = await api(`/library/takes?run=${encodeURIComponent(run.id)}`);
    libraryState.takes = data.takes_run;
    if ($("library-dialog").open) renderLibrary();
    if (data.takes_run.active) again();
  }, {retry: false});

  return {openLibrary, refreshLibrary, libraryCall, renderLibrary, speakerLibrary, soundLibrary, musicLibrary, tryVoices, libraryState, pollTakes, notifyMusicLibrary};
}
