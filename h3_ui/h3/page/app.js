"use strict";
// The MiniMax H3 page. The server owns every setting and its policy; this draws what it answers.
(() => {
  const API = "/h3/api";
  const {$, h, createClient, createToast, seg, openStudio, activeLlmBanner, watchGlobalLlm, decisionScoreChips, decisionScoreRadar, llmReviewNodes, copyToClipboard} = globalThis.H3PageCommon;
  const {request, post} = createClient(API);
  const {toast, guard} = createToast();

  const app = {boot: null, s: null, runs: {}, progress: [], files: [], take: 0, suggestion: null, previous: null,
               enhanceContext: null, polling: false, picking: null, reviewModel: "", reviewAdvice: new Map(),
               input: {slots: [], preset: "1920 × 1920", width: 1920, height: 1920, model: "", seed: -1, force_offload: false}};

  const completedEnhancements = new Set();
  const take = (answer) => {
    if (!answer) return;
    if (answer.state) {
      app.s = answer.state;
      if (!promptDirty) app.saved = answer.state.prompt;
    }
    if (answer.runs) app.runs = answer.runs;
    if (answer.progress) app.progress = answer.progress;
    if (answer.files) app.files = answer.files;
    // Any response can report completion, including settings edits between polls.
    const enhanced = answer.runs?.enhance;
    if (enhanced && !enhanced.active && !completedEnhancements.has(enhanced.id)) {
      completedEnhancements.add(enhanced.id);
      enhanceFinished(enhanced);
    }
    render();
    if (Object.values(app.runs).some((run) => run?.active)) poll();
  };
  const change = guard(async (action, changes = {}, size) => take(await post("/settings", {action, changes, size})));
  const changeBackend = guard(async (mode) => take(await post("/backend", {mode})));
  const changeWriter = guard(async (changes) => take(await post("/writer", {changes})));
  const saveUi = (patch) => {
    app.s.ui = {...app.s.ui, ...patch};
    post("/ui", {ui: app.s.ui}).catch(() => { /* Remembering the open group is a convenience. */ });
  };

  // Controls ----------------------------------------------------------------
  const number = (value, commit, {disabled = false, label} = {}) => h("input", {
    class: "field num mono", type: "text", inputMode: "decimal", value: String(value), disabled, "aria-label": label,
    onchange: (event) => {
      const parsed = Number(event.target.value);
      if (event.target.value.trim() === "" || Number.isNaN(parsed)) { toast(`${label} must be a number.`, true); render(); return; }
      commit(parsed);
    },
  });

  // Fine-tune ---------------------------------------------------------------
  const GROUPS = [
    ["Model & sampling", "Which checkpoint runs, Normal or Turbo, and how many steps it samples."],
    ["Size & seed", "Exact width and height, the start-frame size cap and a fixed seed."],
    ["Prompt writer", "The service Generate / enhance prompt uses, with its model and keys."],
    ["Speed & attention", "Attention backend and sampling acceleration. The defaults suit most jobs."],
    ["Memory & decoding", "Text encoder, model offloading, input reuse, and the video encoder and decoder."],
    ["Upscale & finish", "Raise resolution during sampling, or run an upscaling pass after generation."],
    ["Input upscaling", "Upscale uploaded frames or reference pictures before generating."],
  ];
  // The Next run card names the groups as the settings policy knows them.
  const GROUP_KEYS = ["Model & sampling", "Size, seed & canvas", "Prompt writer", "Speed & attention", "Memory & decoding", "Upscale & finish", "Input upscaling"];
  const v = (key) => app.s.values[key];
  const w = (key) => app.s.writer[key];
  const is = (key, ...values) => () => values.includes(v(key));
  const writerIs = (name) => () => w("prompt_writer_backend") === name;
  const post_ = () => v("postprocess");
  const inputFitsFrame = () => !app.boot.input_kandinsky_models.includes(app.input.model);
  const LOCAL = "Local MiniMax-H3 8B";
  // [group, key, label, kind, extras]. Kinds: choice, bool, num, text, password, head, button, multi.
  const FIELDS = [
    [0, "model_profile", "Base model", "choice", {hint: "Speed uses the rebuilt single-pass NVFP4 files. Quality uses the mixed NVFP4/FP8/INT8 ConvRot files (preloaded for Balanced). Original uses the official BF16 files. Singularity uses the fine-tuned pruned v1.3 INT8 checkpoint. Singularity V3 LoRA pairs the rank 32 adapter with a separate INT8 base in Reference media mode only. 10Eros v1.0 automatically uses Ref2VA Orthfix INT8 (20.20 GB) for Reference media and hybrid INT8 HQ (22.89 GB) for text or frames. Both have 8-step Turbo built in. Non-preloaded profiles download when first selected."}],
    [0, "generation_mode", "Generation", "choice", {hint: "Turbo uses the Turbo implementation below. LightX2V uses the matching reference adapter; Larry reference mode is experimental."}],
    [0, "turbo_variant", "Turbo implementation", "choice", {when: is("generation_mode", "Turbo"), hint: "Each variant supplies its trained step count; steps remain adjustable except Pika H3 Flex's fixed six-step LCM schedule. Adapters download on first use. LightX2V Turbo Fusion v1.0 (4/8-step Full) uses Euler with video/audio shifts 12/3 across T2VA, I2VA, and Ref2VA. Built-in Turbo (no LoRA) runs fused Turbo bases such as 10Eros v1.0 at 6–12 steps with Euler and shifts 12/3. PDMD and DMAD 4-step adapters are experimental."}],
    [0, "steps", "Steps", "num", {range: "4 – 30"}],
    [0, "scheduler", "Scheduler", "choice", {hint: "Controls how sampling steps are distributed across denoising."}],
    [0, "semantic_bridge", "Semantic Bridge (experimental)", "bool", {hint: "May improve prompt adherence. Downloads an 11 MB adapter on first use. FL2VA only; disabled for reference media."}],
    [0, "semantic_bridge_alpha", "Semantic Bridge strength", "num", {range: "0 – 1", when: () => v("semantic_bridge") && !("semantic_bridge" in app.s.locked), hint: "Start at 0.10; try 0.15 for a stronger effect. Higher values can reduce quality."}],

    [1, "width", "Width", "num", {hint: "Follows Aspect ratio and Size in Compose. Typing here switches them to Custom and Exact dimensions."}],
    [1, "height", "Height", "num", {}],
    [1, "auto_megapixels", "Start-frame auto cap", "choice", {hint: "Caps the automatic video size taken from a first frame."}],
    [1, "seed", "Seed", "num", {hint: "-1 chooses a random seed. Multiple videos always use independent seeds."}],

    [2, "local_prompt_base_model", "Local base model", "choice", {store: "writer", when: writerIs(LOCAL), hint: "BF16 is the default full-precision checkpoint. FP8 is available as the lower-memory alternative."}],
    [2, "local_prompt_greedy", "Greedy decoding", "bool", {store: "writer", when: writerIs(LOCAL)}],
    [2, "local_prompt_max_tokens", "Max new tokens", "num", {store: "writer", when: writerIs(LOCAL), range: "256 – 8192"}],
    [2, "local_prompt_temperature", "Temperature (sampling)", "num", {store: "writer", when: writerIs(LOCAL), range: "0.1 – 2.0"}],
    [2, "local_prompt_top_p", "Top-p (sampling)", "num", {store: "writer", when: writerIs(LOCAL), range: "0.05 – 1.0"}],
    [2, "local_prompt_seed", "Seed", "num", {store: "writer", when: writerIs(LOCAL)}],
    [2, null, "Result review", "head"],
    [2, "review", "Score videos and tag them", "bool", {store: "writer", hint: "After each video is saved, Gemini Decision scores how well it fits the prompt and adds Media library tags, in the background. Uses the session Gemini API key from System, or server GEMINI_API_KEY."}],

    [3, "attention_mode", "Attention", "choice", {locked: () => app.boot.attention_locked, hint: () => app.boot.uses_pytorch_attention ? "This GPU uses SLA sparse attention or PyTorch dense attention. Auto uses PyTorch." : "SLA is the default: block-sparse, audio-safe, and dense for short sequences. Veda is experimental learned sparse attention. Auto enables Sol-Attn for Reference mode or large jobs and uses Kitchen for smaller ones. Sage 2 applies the pinned KJNodes override."}],
    [3, "sla_preset", "SLA / Veda preset", "choice", {when: is("attention_mode", "SLA", "Veda"), hint: "Fast uses validated 0.90 sparsity. Balanced uses the LoRA-distilled 0.85 sparsity. Quality also runs the final sampling step dense to recover fine detail."}],
    [3, "sol_tau", "Sol-Attn tau", "num", {when: () => !app.boot.uses_pytorch_attention && ["Sol-Attn", "Auto"].includes(v("attention_mode")), range: "0.5 – 1.5"}],
    [3, "sol_thresh_type", "Sol threshold", "choice", {when: () => !app.boot.uses_pytorch_attention && ["Sol-Attn", "Auto"].includes(v("attention_mode")), hint: "diag is faster; exact calculates a more precise routing threshold."}],
    [3, "sol_exact_mode", "Exact H3 prefix mode", "choice", {when: () => !app.boot.uses_pytorch_attention && ["Sol-Attn", "Auto"].includes(v("attention_mode")), hint: "exact_kv preserves text/condition/reference/audio KV rows at low cost. exact_kv_and_rows also keeps prefix query rows dense for maximum audio/conditioning fidelity."}],
    [3, "sol_dense_steps", "Dense final transformer blocks", "num", {when: () => !app.boot.uses_pytorch_attention && ["Sol-Attn", "Auto"].includes(v("attention_mode")), range: "0 – 4", hint: "Keep the final N H3 transformer blocks dense. The final block is the most approximation-sensitive."}],
    [3, null, "Sampling acceleration", "head"],
    [3, "cache_mode", "Acceleration mode", "choice", {hint: "Accelerator (MiniMax H3 Accelerator) is the default: supports 8-step Turbo, >15 s context windows, and Stage 1 of native latent upscale (plus Stage 2 at ≥3 refine steps). Spectrum, FirstBlockCache, EasyCache, and experimental ForecastCache remain available as alternatives."}],
    [3, "accelerator_preset", "Accelerator preset", "choice", {when: is("cache_mode", "Accelerator"), hint: "Balanced skips selected steps and caches large references with a halfway refresh. Max Speed skips more steps and omits the refresh. Reference Cache Only keeps every step and reuses large reference tokens."}],
    [3, "fbcache_preset", "FirstBlockCache preset", "choice", {when: is("cache_mode", "FirstBlockCache"), hint: "Fast is the recommended default. Named presets use a protected 10–95% denoising window and at most two consecutive cache hits."}],
    [3, "fbcache_threshold", "FirstBlock threshold", "num", {when: is("cache_mode", "FirstBlockCache"), range: "0 – 0.25", locked: () => v("fbcache_preset") !== "Custom"}],
    [3, "fbcache_max_hits", "Max consecutive cache hits", "num", {when: is("cache_mode", "FirstBlockCache"), range: "1 – 8", locked: () => v("fbcache_preset") !== "Custom"}],
    [3, "fbcache_start", "Cache start percent", "num", {when: is("cache_mode", "FirstBlockCache"), range: "0 – 0.90", locked: () => v("fbcache_preset") !== "Custom"}],
    [3, "fbcache_end", "Cache end percent", "num", {when: is("cache_mode", "FirstBlockCache"), range: "0.10 – 1.0", locked: () => v("fbcache_preset") !== "Custom"}],
    [3, "fbcache_temporal_guard", "Temporal frame guard", "bool", {when: is("cache_mode", "FirstBlockCache"), hint: "Checks the most-changed target-video latent frame in addition to the global residual average."}],
    [3, "easycache_threshold", "Reuse threshold", "num", {when: () => ["EasyCache", "ForecastCache"].includes(v("cache_mode")), range: "0 – 0.5", hint: "Higher skips more steps. Start at 0.10 for H3; ComfyUI's generic default is 0.20."}],
    [3, "easycache_start", "Start percent", "num", {when: () => ["EasyCache", "ForecastCache"].includes(v("cache_mode")), range: "0 – 0.9"}],
    [3, "easycache_end", "End percent", "num", {when: () => ["EasyCache", "ForecastCache"].includes(v("cache_mode")), range: "0.1 – 1.0"}],
    [3, "easycache_verbose", "Log EasyCache decisions", "bool", {when: is("cache_mode", "EasyCache"), hint: "Logs skipped-step counts and estimated speedup in ComfyUI."}],
    [3, null, "Reference token pruning (CodecOPSD)", "head", {when: is("mode", "Reference media")}],
    [3, "codecopsd", "CodecOPSD reference pruning", "bool", {when: is("mode", "Reference media"), hint: "Prunes ~66–70% of redundant reference tokens with a video codec and applies the rank-128 reference-row LoRA (~2.6 GB, downloaded on first use). Reference media with a 32B text encoder only."}],
    [3, "codecopsd_pruning", "CodecOPSD pruning mode", "choice", {when: () => v("mode") === "Reference media" && v("codecopsd") && !("codecopsd" in app.s.locked), hint: "default drops 66% at 480p (70% at 768p) or more where redundant. priority drops the exact drop rate below. threshold uses only codec thresholds."}],
    [3, "codecopsd_drop_rate", "CodecOPSD video drop rate (%)", "num", {range: "5 – 95", when: () => v("mode") === "Reference media" && v("codecopsd") && !("codecopsd" in app.s.locked) && v("codecopsd_pruning") === "priority", hint: "Exact percentage of reference video tokens dropped in priority mode."}],
    [3, "codecopsd_vlm_drop", "Prune VLM reference tokens", "bool", {when: () => v("mode") === "Reference media" && v("codecopsd") && !("codecopsd" in app.s.locked), hint: "Let Qwen3-VL 32B read only kept reference tokens (as trained) in BF16."}],

    [4, "text_encoder", "Text encoder", "choice", {hint: "32B BF16 is 51.5 GB. Qwen3.5 9B encodes text and static images. Its encoder and H3 adapters download on first use."}],
    [4, "stage_model_offload", "Offload models between H3 stages", "bool", {hint: "Unload resident models between text encoding, diffusion, latent upscaling, and VAE decoding. Required by the BF16 encoder."}],
    [4, "reuse_unchanged_inputs", "Reuse unchanged prompt and media", "bool", {hint: "Reuse matching prompt/media encoding and unchanged workflow nodes. Off forces fresh conditioning at every stage, including refinement. Sampling still reruns when the seed changes."}],
    [4, "encoder_small_input", "Qwen small input attention", "bool", {hint: "On: upstream PyTorch/basic attention. Off: the server attention backend. Applies to Qwen text and vision encoding. Changing this rebuilds conditioning on the next generation."}],
    [4, "video_encoder", "Video encoder", "choice", {hint: "LightVAE downloads on first use. First/last-frame encoding is experimental; compare keyframe and reference fidelity."}],
    [4, "video_decoder", "Video decoder", "decoder", {hint: "Sol INT8 decodes whole clips with more VRAM and may change fine detail. CrispVAE INT8 enhances fine detail and loads in BF16. TensorRT prepares a local engine when needed."}],
    [4, "compile", "TensorRT engine", "button", {text: "Compile TensorRT VAE engine", run: () => startRun("/compile-trt"), status: () => app.runs.compile}],

    [5, null, "Temporal latent upscale (before spatial)", "head"],
    [5, "temporal_latent_upscale", "Temporal latent upscale (de-smear fast motion)", "bool", {hint: "Optional pass before 2x spatial latent upscaling (or standalone). Detects fast-motion 17-frame blocks in latent space, slows them down up to 4x with the V3-A temporal upscaler (661 MiB, downloaded on first use, V2 fallback available), repairs only the active burst, and recovers exact 24 fps frames while keeping original audio locked. Calm clips auto-skip in 0 steps. Single-window videos up to 15 s."}],
    [5, "temporal_latent_upscale_mode", "Temporal dilation mode", "choice", {when: () => v("temporal_latent_upscale") && !("temporal_latent_upscale" in app.s.locked), hint: "Adaptive 4x leaves calm blocks at 1x and scales bursts 2x/3x/4x automatically. Full clip 2x/4x dilates every frame for rapid global camera pans."}],
    [5, "temporal_latent_upscale_steps", "Temporal repair steps", "num", {when: () => v("temporal_latent_upscale") && !("temporal_latent_upscale" in app.s.locked), range: "1 – 3", hint: "Turbo runs 1–3 step DMAD re-noise repair (2 recommended). Normal runs a matching tail of the base scheduler. Calm clips auto-skip in 0 steps."}],
    [5, null, "Native latent upscale", "head"],
    [5, "latent_upscale", "Generate at half resolution, then latent upscale 2x", "bool", {hint: "Runs inside H3 sampling, not after video generation. Width and height remain the H3 output resolution and must both be divisible by 64. Only the video latent is upscaled; H3 audio is preserved."}],
    [5, "latent_upscaler_model", "Latent upscaler model", "choice", {when: () => v("latent_upscale"), hint: "Balanced uses BF16 and is the default. Fast uses FP16; Quality uses FP32 and needs more memory. Downloaded on first use."}],
    [5, "latent_upscale_refine_steps", "High-resolution refinement steps", "num", {when: () => v("latent_upscale"), range: "1 – 6", locked: () => app.boot.postprocess_kinds.regenerate.includes(v("latent_upscale_method")), hint: "The clean 2x latent is lightly re-noised and refined. Two expensive high-resolution steps is the default."}],
    [5, "latent_upscale_refine_lora", "High-resolution refinement LoRA", "choice", {when: () => v("latent_upscale"), locked: () => app.boot.postprocess_kinds.regenerate.includes(v("latent_upscale_method")), hint: "Same as generation preserves the generation LoRA. Choose a different LoRA for just the high-resolution pass; downloaded on first use."}],
    [5, "latent_upscale_method", "High-resolution refinement method", "choice", {when: () => v("latent_upscale"), hint: "Full-frame is the normal path. Regenerate rank 16/384 uses a dedicated refiner plus LightX2V with three Euler steps, overriding refinement steps and LoRA above. Rank 16 downloads 155 MB; rank 384 downloads 5.87 GB."}],
    [5, null, "After generation", "head"],
    [5, "postprocess", "After generation", "choice", {hint: "ReCaVSR upscales the generated video by the selected factor. Select None to skip the finishing pass. The source video remains in the gallery."}],
    [5, "upscale_resolution", "Output resolution", "choice", {when: () => app.boot.postprocess_kinds.ai.includes(post_()) && !app.boot.postprocess_kinds.fixed_scale.includes(post_()), hint: "Fits the source inside the selected square while preserving aspect ratio."}],
    [5, "seedvr2_model", "SeedVR2 model", "choice", {when: () => post_() === app.boot.postprocess_kinds.seedvr2, hint: "Downloaded on first use. 7B INT8 is the default quality/VRAM balance; FP16 favors fidelity, 7B Sharp favors stronger detail, and MXFP8/NVFP4 are experimental speed options."}],
    [5, "ltx25_model", "Generation finishing LTX model", "choice", {when: () => app.boot.postprocess_kinds.ltx.includes(post_()), hint: "Used for H3 finishing independently of the LTX generation workspace, with the H3 generation prompt. The gated 2x IC-LoRA downloads on first use."}],
    [5, "upscale_force_offload", "Unload H3 models before upscaling", "bool", {when: () => app.boot.postprocess_kinds.ai.includes(post_()), hint: "Reduces peak VRAM at the cost of reloading H3 for the next generation."}],
    [5, null, "Face refine", "head"],
    [5, "face_refine", "Refine small faces after generation", "bool", {hint: "Turn on for wide shots with distant faces. Re-renders the largest face up close and blends it back before any upscaling, adding an extra pass with the selected H3 sampler and LoRA. The face detector downloads on first use."}],
    [5, "face_refine_strength", "Face refine strength", "num", {when: () => v("face_refine"), range: () => app.boot.limits.face_refine_strength.join(" – "), hint: "How much of the face H3 may redraw. Higher fixes more but can drift from the original face."}],

    [6, "slots", "Images to upscale", "multi", {store: "input", options: () => app.boot.choices.input_slots}],
    [6, "model", "Input upscaler", "choice", {store: "input", options: () => app.boot.choices.input_model, hint: "Kandinsky uses a fixed scale. SeedVR2 models fit images into a target frame while preserving aspect ratio."}],
    [6, "preset", "Target frame preset", "choice", {store: "input", when: inputFitsFrame, options: () => app.boot.choices.input_preset}],
    [6, "width", "Frame width", "num", {store: "input", when: () => inputFitsFrame() && app.input.preset === "Custom"}],
    [6, "height", "Frame height", "num", {store: "input", when: () => inputFitsFrame() && app.input.preset === "Custom"}],
    [6, "seed", "Seed (-1 random)", "num", {store: "input", when: inputFitsFrame}],
    [6, "force_offload", "Unload resident models before input upscaling", "bool", {store: "input", hint: "Useful when H3 or another large model is already resident in VRAM."}],
    [6, "run", "Upscale", "button", {text: "Upscale selected inputs", run: () => startRun("/input-upscale", app.input), status: () => app.runs["input-upscale"], files: true}],
  ];

  const fieldValue = (key, store) => store === "writer" ? w(key) : store === "input" ? app.input[key] : v(key);
  const fieldCommit = (key, store) => (value) => {
    if (store === "writer") return changeWriter({[key]: value});
    if (store === "input") {
      app.input[key] = value;
      if (key === "preset" && app.boot.input_presets[value]) [app.input.width, app.input.height] = app.boot.input_presets[value];
      return render();
    }
    if (key === "width" || key === "height") saveUi({aspect: "Custom", tier: "custom"});
    return change(key, {[key]: value});
  };

  const fineRow = ([, key, label, kind, extra = {}]) => {
    if (kind === "head") return h("h4", {class: "fine-head", text: label});
    const store = extra.store;
    const lockedValue = !store && key in app.s.locked ? app.s.locked[key] : undefined;
    const disabled = lockedValue !== undefined || Boolean(extra.locked?.());
    const value = lockedValue !== undefined ? lockedValue : kind === "decoder" ? app.s.decoder : fieldValue(key, store);
    const commit = fieldCommit(key, store);
    const before = !store && app.s.differences[key];
    const overrideNote = !store && app.s.backend_routing?.effective?.field_overrides?.[key];
    const control = h("div", {class: "control"});
    if (kind === "choice" || kind === "decoder") {
      const options = extra.options?.() ?? app.boot.choices[key] ?? [];
      const pick = kind === "decoder" ? (chosen) => change(`decoder:${chosen}`) : commit;
      control.append(seg(h("div", {class: "seg", role: "group", "aria-label": label}), options, value, pick, {disabled}));
    } else if (kind === "bool") {
      control.append(seg(h("div", {class: "seg", role: "group", "aria-label": label}), [["Off", false], ["On", true]], Boolean(value), commit, {disabled}));
    } else if (kind === "multi") {
      control.append(seg(h("div", {class: "seg", role: "group", "aria-label": label}), extra.options(), value,
        (chosen, on) => commit(on ? value.filter((item) => item !== chosen) : [...value, chosen]), {multi: true}));
    } else if (kind === "num") {
      const range = typeof extra.range === "function" ? extra.range() : extra.range;
      control.append(number(value, commit, {disabled, label}), range ? h("span", {class: "small muted", text: range}) : null);
    } else if (kind === "text" || kind === "password") {
      control.append(h("input", {class: "field text", type: kind, value: value ?? "", placeholder: extra.placeholder, autocomplete: "off",
                                 "aria-label": label, onchange: (event) => commit(event.target.value)}));
    } else if (kind === "button") {
      const run = extra.status();
      control.append(h("button", {type: "button", class: "btn", text: extra.text, disabled: !app.boot.gpu || Boolean(run?.active), onclick: extra.run}),
        run?.active && key === "run" ? h("button", {type: "button", class: "btn", text: "Interrupt", onclick: () => interrupt("input-upscale")}) : null,
        run ? h("span", {class: "small muted", role: "status", text: run.error || run.status}) : null);
      if (extra.files && app.files.length) {
        control.append(h("div", {class: "files"}, app.files.map((file) => h("a", {href: file.url, download: file.name, text: file.name}))));
      }
    }
    if (overrideNote) {
      control.append(h("div", {
        class: "override-note small",
        text: `⚡ ${overrideNote} (switch Execution backend to ComfyUI to use this setting directly).`,
      }));
    }
    return h("div", {class: `fine-row${overrideNote ? " is-overridden" : ""}`},
      h("div", {class: "about"},
        h("span", {class: "label"}, label,
          before ? h("span", {class: "chip warn", text: `recipe: ${before[0]}`}) : null,
          overrideNote ? h("span", {class: "chip warn", text: `⚡ ${overrideNote}`, title: "Overridden at runtime by the active execution backend"}) : null,
          lockedValue !== undefined ? h("span", {class: "chip", text: "set automatically"}) : null),
        extra.hint ? h("span", {class: "hint", text: typeof extra.hint === "function" ? extra.hint() : extra.hint}) : null),
      control);
  };

  const openGroup = (index) => {
    saveUi({fine: true, group: index});
    render();
    $("fine").scrollIntoView({block: "nearest", behavior: "smooth"});
  };

  const renderFine = () => {
    const open = Boolean(app.s.ui.fine);
    const group = Math.min(GROUPS.length - 1, Math.max(0, Number(app.s.ui.group) || 0));
    let counts = {};
    try { counts = JSON.parse($("summary").querySelector("[data-changed-tabs]")?.dataset.changedTabs || "{}"); } catch { /* No card, no counts. */ }
    const total = Object.values(counts).reduce((sum, count) => sum + count, 0);
    $("fine-count").hidden = !total;
    $("fine-count").textContent = `${total} changed`;
    $("fine-toggle").setAttribute("aria-expanded", String(open));
    $("fine").hidden = !open;
    if (!open) return;
    $("fine-nav").replaceChildren(...GROUPS.map(([label], index) => h("button", {
      type: "button", "aria-pressed": String(index === group), onclick: () => { saveUi({group: index}); render(); },
    }, label, counts[GROUP_KEYS[index]] ? h("span", {class: "chip warn", "aria-hidden": "true", text: String(counts[GROUP_KEYS[index]])}) : null)));
    $("fine-title").textContent = GROUPS[group][0];
    $("fine-detail").textContent = GROUPS[group][1];
    // A field keeps focus across a redraw only if its row is rebuilt after its change committed.
    const rows = [];
    if (group === 2) {
      const usingLocal8b = w("prompt_writer_backend") === LOCAL;
      const modeRow = h("div", {class: "fine-row"},
        h("div", {class: "about"},
          h("span", {class: "label", text: "Prompt writer"}),
          h("span", {class: "hint", text: "Global LLM uses the model configured in System (Gemini, Local Basalt, or OpenAI-compatible). Local MiniMax-H3 8B is the specialized 8B LoRA for T2VA/I2VA/L2VA/FL2VA."})),
        h("div", {class: "control"},
          seg(h("div", {class: "seg", role: "group", "aria-label": "Prompt writer"}),
            [["Global LLM (System)", "global"], [LOCAL, LOCAL]],
            usingLocal8b ? LOCAL : "global",
            (next) => changeWriter({prompt_writer_backend: next}))));
      rows.push(modeRow);
      if (!usingLocal8b) {
        rows.push(activeLlmBanner(app.s.global_llm, {
          note: "Switch between Local Basalt (Qwen4-35B-A3B), Gemini, or OpenAI-compatible in System.",
          onFallback: toast,
        }));
      }
    }
    rows.push(...FIELDS.filter((field) => field[0] === group && (!field[4]?.when || field[4].when())).map(fineRow));
    $("fine-rows").replaceChildren(...rows);
  };

  // Media -------------------------------------------------------------------
  const KINDS = [["Picture", "ref_image", 9, "image/*"], ["Video", "ref_video", 3, "video/*"], ["Audio", "ref_audio", 3, "audio/*"]];
  const acceptOf = (slot) => slot.includes("audio") ? "audio/*" : slot.includes("video") ? "video/*" : "image/*";
  const upload = guard(async (slot, file) => {
    const form = new FormData();
    form.append("file", file);
    take(await post(`/media/upload?slot=${encodeURIComponent(slot)}`, form, {form: true}));
  });
  const pickFile = (slot) => {
    app.picking = slot;
    $("file-input").accept = acceptOf(slot);
    $("file-input").value = "";
    $("file-input").click();
  };
  const clearSlot = guard(async (slot) => {
    clearTimeout(promptTimer);
    await savePrompt();
    take(await post("/media/clear", {slot}));
  });
  const openLibrary = guard(async (slot) => {
    const dialog = $("library");
    const grid = h("div", {class: "library-grid"});
    const load = guard(async (query) => {
      const {items} = await request("GET", `/library?query=${encodeURIComponent(query)}&limit=60`);
      grid.replaceChildren(...items.map((item) => h("button", {type: "button", title: item.caption, onclick: guard(async () => {
        dialog.close();
        take(await post("/media/library", {slot, source: item.path}));
      })}, h("img", {src: item.thumb, alt: item.caption, loading: "lazy"}))));
      if (!items.length) grid.replaceChildren(h("p", {class: "small muted", text: "No pictures match."}));
    });
    dialog.replaceChildren(
      h("div", {class: "row between"}, h("h2", {text: "Media library"}), h("button", {type: "button", class: "btn quiet", text: "Close", onclick: () => dialog.close()})),
      h("input", {class: "field", type: "search", placeholder: "Search pictures", "aria-label": "Search pictures", oninput: (event) => load(event.target.value)}),
      grid);
    dialog.showModal();
    await load("");
  });
  const insertTag = (tag) => {
    const area = $("prompt");
    const start = area.selectionStart ?? area.value.length, end = area.selectionEnd ?? area.value.length;
    const before = area.value.slice(0, start), after = area.value.slice(end);
    const text = (before && !/\s$/.test(before) ? " " : "") + tag + (/^\s/.test(after) ? "" : " ");
    area.focus();
    area.setRangeText(text, start, end, "end");
    promptEdited();
  };
  const dropTarget = (node, slotFor) => {
    node.addEventListener("dragover", (event) => { event.preventDefault(); node.classList.add("over"); });
    node.addEventListener("dragleave", () => node.classList.remove("over"));
    node.addEventListener("drop", (event) => {
      event.preventDefault();
      node.classList.remove("over");
      const file = event.dataTransfer?.files?.[0];
      const slot = file && slotFor(file);
      if (slot) upload(slot, file); else if (file) toast("That file doesn't fit here.", true);
    });
    return node;
  };
  const openMediaPreview = (item, label) => {
    const dialog = $("media-preview");
    if (!dialog || !item?.url) return;
    if (!dialog.dataset.wired) {
      dialog.dataset.wired = "1";
      dialog.addEventListener("click", (event) => {
        if (event.target === dialog) dialog.close();
      });
      dialog.addEventListener("close", () => {
        const vid = dialog.querySelector("video");
        if (vid) { vid.pause(); vid.removeAttribute("src"); vid.load(); }
        dialog.replaceChildren();
      });
    }
    const mediaNode = item.kind === "Video"
      ? h("video", {src: item.url, controls: true, autoplay: true, loop: true, playsInline: true, "aria-label": label})
      : h("img", {src: item.url, alt: label});
    dialog.replaceChildren(
      h("div", {class: "row between"},
        h("div", {class: "row tightrow"},
          h("strong", {text: label}),
          item.detail ? h("span", {class: "small muted", text: item.detail}) : null),
        h("button", {type: "button", class: "btn compact", text: "Close", onclick: () => dialog.close()})),
      h("div", {class: "media-preview-stage"}, mediaNode)
    );
    dialog.showModal();
  };
  const thumb = (item, label) => {
    if (item?.kind === "Picture") {
      return h("button", {type: "button", class: "thumb thumb-btn", title: `Preview ${label}`, onclick: () => openMediaPreview(item, label)},
        h("img", {src: item.url, alt: label}));
    }
    if (item?.kind === "Video") {
      const video = h("video", {src: `${item.url}#t=0.1`, muted: true, playsInline: true, preload: "metadata", "aria-hidden": "true"});
      video.muted = true;
      return h("button", {type: "button", class: "thumb thumb-btn", title: `Preview ${label}`, onclick: () => openMediaPreview(item, label)},
        video,
        h("span", {class: "thumb-play", "aria-hidden": "true", text: "▶"}));
    }
    return h("span", {class: "thumb", "aria-hidden": "true", text: item?.kind || label});
  };
  const nextSlot = (prefix, limit) => {
    for (let index = 1; index <= limit; index += 1) if (!app.s.media[`${prefix}_${index}`]) return `${prefix}_${index}`;
    return null;
  };

  const mediaCard = (slot, title, {tag, library = false} = {}) => {
    const item = app.s.media[slot];
    const binding = tag ? app.s.references.find((reference) => reference.tag === tag && reference.active) : null;
    const used = tag ? app.s.prompt.includes(tag) : false;
    const chip = !tag ? null : binding?.unresolved ? h("span", {class: "chip warn", text: "replaced · confirm"})
      : h("span", {class: used ? "chip good" : "chip warn", text: used ? "in prompt" : "not in prompt yet"});
    const itemName = item.name || String(item.path || "").split(/[\\/]/).pop() || String(item.detail || "").split(" · ")[0];
    const guideInfo = slot.startsWith("ref_video_") && window.MotionGuideKit?.registry
      ? window.MotionGuideKit.registry.get(itemName)
      : null;
    const videoIndexMatch = slot.match(/^ref_video_(\d+)$/);
    const videoIndex = videoIndexMatch ? Number(videoIndexMatch[1]) : null;
    return dropTarget(h("div", {class: "pic"}, thumb(item, title),
      h("div", {class: "body"},
        h("div", {class: "row tightrow"}, h("strong", {class: "small", text: title}), chip,
          guideInfo ? h("span", {class: "mg-guide-badge", text: "3D GUIDE"}) : null,
          binding ? h("span", {class: "small muted mono", text: `engine ${binding.engine}`}) : null),
        h("span", {class: "small muted detail", text: item.detail}),
        h("div", {class: "row tightrow"},
          tag ? h("button", {type: "button", class: "btn compact tag", text: `+ ${tag}`, title: "Add this tag to the prompt", disabled: Boolean(binding?.unresolved), onclick: () => insertTag(tag)}) : null,
          guideInfo ? h("button", {type: "button", class: "btn compact", text: "Edit 3D", onclick: () => openMotionGuide({editSlotIndex: videoIndex, scriptId: guideInfo.scriptId})}) : null,
          h("button", {type: "button", class: "btn compact", text: "Replace", onclick: () => pickFile(slot)}),
          library ? h("button", {type: "button", class: "btn compact", text: "Media library", onclick: () => openLibrary(slot)}) : null,
          h("button", {type: "button", class: "btn compact quiet", text: "Remove", onclick: () => clearSlot(slot)})))),
      () => slot);
  };

  const openMotionGuide = ({editSlotIndex = null, scriptId = null, initialTab = "studio"} = {}) => {
    if (!window.MotionGuideKit) return toast("3D Motion Guide kit is not loaded.", true);
    const existingVideos = [];
    for (let i = 1; i <= 3; i += 1) {
      const m = app.s?.media?.[`ref_video_${i}`];
      if (m) {
        const mName = m.name || String(m.path || "").split(/[\\/]/).pop() || String(m.detail || "").split(" · ")[0];
        existingVideos.push({index: i, slot: `ref_video_${i}`, tag: `<Video ${i}>`, name: mName, path: m.path});
      }
    }
    const originalPrompt = $("prompt").value;
    window.MotionGuideKit.open({
      host: "h3",
      contextLabel: "MiniMax H3",
      prompt: originalPrompt,
      duration: Number(v("duration")) || 6.0,
      width: Number(v("width")) || 832,
      height: Number(v("height")) || 480,
      mode: v("mode"),
      existingVideos,
      editSlotIndex,
      scriptId,
      initialTab,
      onApply: async ({videoBlob, filename, targetSlot, videoTag, updatedPrompt, linkMedia}) => {
        await savePrompt();
        const form = new FormData();
        form.append("file", videoBlob, filename);
        form.append("guide", "true");
        form.append("expected_path", existingVideos.find((v) => v.slot === targetSlot)?.path || "");
        if (updatedPrompt) {
          form.append("expected_prompt", originalPrompt);
          form.append("prompt", updatedPrompt);
        }
        const answer = await post(`/media/upload?slot=${encodeURIComponent(targetSlot)}`, form, {form: true});
        linkMedia(answer.state.media[targetSlot]?.path || filename);
        if (updatedPrompt) {
          app.previous = originalPrompt;
          $("prompt").value = updatedPrompt;
          syncPromptMirror();
          app.enhanceNote = `3D Motion Guide attached to ${videoTag} and prompt adapted.`;
        }
        take(answer);
        toast(`3D Motion Guide attached to ${videoTag}${updatedPrompt ? " and prompt updated" : ""}.`);
      },
    });
  };

  const renderReferences = () => {
    const cards = [], adders = [];
    let count = 0;
    for (const [kind, prefix, limit] of KINDS) {
      let filled = 0;
      for (let index = 1; index <= limit; index += 1) {
        const slot = `${prefix}_${index}`;
        if (!app.s.media[slot]) continue;
        filled += 1;
        cards.push(mediaCard(slot, `${kind} ${index}`, {tag: `<${kind} ${index}>`, library: kind === "Picture"}));
      }
      count += filled;
      const free = nextSlot(prefix, limit);
      adders.push(h("button", {type: "button", class: "empty-slot", disabled: !free, text: `+ ${kind} · ${filled} of ${limit}`, onclick: () => pickFile(free)}));
      if (kind === "Picture") adders.push(h("button", {type: "button", class: "empty-slot", disabled: !free, text: "+ From Media library", onclick: () => openLibrary(free)}));
      if (kind === "Video") adders.push(h("button", {type: "button", class: "empty-slot", text: "+ 3D Motion Guide", onclick: () => openMotionGuide()}));
    }
    $("reference-count").textContent = count ? `${count} added` : "";
    $("reference-list").replaceChildren(...cards);
    $("reference-add").replaceChildren(...adders);
    const waiting = app.s.references.filter((reference) => reference.unresolved && (reference.active || app.s.prompt.includes(reference.tag)));
    const replaced = waiting.filter((reference) => reference.active);
    const removed = waiting.filter((reference) => !reference.active);
    $("reference-confirm").hidden = !waiting.length;
    $("confirm-references").hidden = !waiting.length;
    $("confirm-references").textContent = removed.length ? "Clear missing references" : "Confirm replaced references";
    $("reference-confirm-line").textContent = [
      removed.length ? `${removed.map((reference) => reference.tag).join(", ")} ${removed.length > 1 ? "have" : "has"} no attached media. Add a replacement or remove ${removed.length > 1 ? "these tags" : "this tag"} from the prompt.` : "",
      replaced.length ? `${replaced.map((reference) => reference.tag).join(", ")} ${replaced.length > 1 ? "were" : "was"} replaced. Confirm before using ${replaced.length > 1 ? "these tags" : "this tag"}.` : "",
    ].filter(Boolean).join(" ");
    seg($("ref-size"), app.boot.choices.ref_image_size, v("ref_image_size"), (value) => change("ref_image_size", {ref_image_size: value}));
  };

  const frameTile = (slot, title, note) => {
    const item = app.s.media[slot];
    if (!item) {
      return dropTarget(h("div", {class: "frame empty-slot"}, h("strong", {text: title}), h("span", {text: "Drop a picture"}),
        h("div", {class: "row tightrow"},
          h("button", {type: "button", class: "btn compact", text: "Upload", onclick: () => pickFile(slot)}),
          h("button", {type: "button", class: "btn compact", text: "Media library", onclick: () => openLibrary(slot)}))), () => slot);
    }
    return dropTarget(h("div", {class: "frame"}, h("img", {src: item.url, alt: title}),
      h("div", {class: "row tightrow between"}, h("strong", {class: "small", text: title}), note ? h("span", {class: "chip good", text: note}) : null),
      h("span", {class: "small muted detail", text: item.detail}),
      h("div", {class: "row tightrow"},
        h("button", {type: "button", class: "btn compact", text: "Replace", onclick: () => pickFile(slot)}),
        h("button", {type: "button", class: "btn compact", text: "Media library", onclick: () => openLibrary(slot)}),
        h("button", {type: "button", class: "btn compact quiet", text: "Remove", onclick: () => clearSlot(slot)}))), () => slot);
  };

  const renderFrames = () => {
    $("frame-list").replaceChildren(frameTile("first_image", "First frame", "auto resolution"), frameTile("last_image", "Last frame"));
    const voices = [1, 2, 3].map((index) => {
      const slot = `fl2va_audio_${index}`;
      const title = `Voice ${index} · <Audio ${index}>`;
      return app.s.media[slot] ? mediaCard(slot, title)
        : dropTarget(h("button", {type: "button", class: "empty-slot", text: `+ ${title}`, onclick: () => pickFile(slot)}), () => slot);
    });
    $("voice-list").replaceChildren(...voices);
    const filled = [1, 2, 3].filter((index) => app.s.media[`fl2va_audio_${index}`]).length;
    $("voice-count").textContent = `· ${filled} of 3`;
  };

  // Output ------------------------------------------------------------------
  const TIERS = [["768p", "draft"], ["1080p", "fast"], ["2K", "large"], ["Exact dimensions", "custom"]];
  const ratioOf = (name) => name.split("·", 1)[0].trim();
  const sizeChoice = () => {
    const {aspect, tier} = app.s.ui;
    if (aspect === "Custom" || tier === "custom") return {aspect: "Custom", tier: "custom"};
    // A remembered choice holds while the size is still its own, give or take the latent-upscale grid.
    const named = aspect && tier && (app.boot.resolutions[tier] || []).find((candidate) => ratioOf(candidate) === aspect);
    const [nameWidth, nameHeight] = named ? named.split("·").pop().trim().split("×").map(Number) : [];
    if (named && Math.abs(nameWidth - v("width")) < 64 && Math.abs(nameHeight - v("height")) < 64) return {aspect, tier};
    const sought = `${v("width")}×${v("height")}`;
    for (const [, key] of TIERS) {
      const name = (app.boot.resolutions[key] || []).find((candidate) => candidate.endsWith(sought));
      if (name) return {aspect: ratioOf(name), tier: key};
    }
    return {aspect: "Custom", tier: "custom"};
  };
  const pickSize = (aspect, tier) => {
    if (aspect === "Custom" || tier === "custom") {
      saveUi({aspect: "Custom", tier: "custom", fine: true, group: 1});
      return render();
    }
    const name = app.boot.resolutions[tier].find((candidate) => ratioOf(candidate) === aspect);
    if (!name) return toast(`${aspect} has no ${tier} size.`, true);
    saveUi({aspect, tier});
    return change("resolution", {}, {tier, name});
  };
  const updateDurationDisplay = (raw) => {
    const seconds = Number(raw);
    const singleMax = Number(app.boot?.limits?.single_window_max || 15);
    $("duration-value").textContent = `${seconds.toFixed(1)} s`;
    const note = $("duration-note");
    if (note) {
      note.hidden = !(seconds > singleMax);
      note.textContent = seconds > singleMax
        ? `Over ${singleMax} s: sampled with sequential context windows and joint finish (sampling cache acceleration is turned off).`
        : "";
    }
  };
  const renderOutput = () => {
    const busy = false;
    $("preset").replaceChildren(...app.boot.choices.preset.map((name) => h("button", {
      type: "button", "aria-pressed": String(name === v("preset")), text: name, disabled: busy, onclick: () => change("preset", {preset: name}),
    })));
    const [durLow, durHigh] = app.boot.limits.duration || [2, 60];
    $("duration").min = String(durLow);
    $("duration").max = String(durHigh);
    if (document.activeElement !== $("duration")) $("duration").value = v("duration");
    updateDurationDisplay($("duration").value);
    const [low, high] = app.boot.limits.batch;
    seg($("batch"), Array.from({length: high - low + 1}, (_, index) => low + index), v("batch_count"), (value) => change("batch_count", {batch_count: value}));
    const chosen = sizeChoice();
    const ratios = [...new Set(Object.values(app.boot.resolutions).flat().map(ratioOf))];
    seg($("aspect"), [...ratios, "Custom"], chosen.aspect, (value) => pickSize(value, chosen.tier === "custom" ? "draft" : chosen.tier));
    seg($("tier"), TIERS, chosen.tier, (value) => pickSize(chosen.aspect === "Custom" ? "16:9" : chosen.aspect, value));
    const silentLocked = "silent_acting" in app.s.locked;
    const silentOn = Boolean(silentLocked ? app.s.locked.silent_acting : v("silent_acting"));
    $("silent-acting").checked = silentOn;
    $("silent-acting").disabled = busy || silentLocked;
    const [saLow, saHigh] = app.boot.limits.silent_acting_strength || [0, 2];
    const saInput = $("silent-acting-strength");
    saInput.min = String(saLow);
    saInput.max = String(saHigh);
    if (document.activeElement !== saInput) saInput.value = String(v("silent_acting_strength") ?? 0.5);
    $("silent-acting-strength-value").textContent = Number(saInput.value).toFixed(2);
    $("silent-acting-strength-row").hidden = !silentOn;
    $("silent-acting-reset").disabled = busy || silentLocked;
    const auto = v("mode") === "First / last frame" && app.s.media.first_image;
    $("resolution").replaceChildren(h("span", {class: "mono", text: `${v("width")} × ${v("height")}`}),
      h("span", {class: "muted", text: ` · ${auto ? "from the first frame's ratio and the start-frame cap · " : ""}${app.s.resolution.replace(/\d+×\d+ · /, "")}`}));
    renderBackendRouting(busy);
  };

  const renderBackendRouting = (busy = false) => {
    const box = $("backend-box");
    if (!box) return;
    const routing = app.s.backend_routing || {};
    const choices = app.boot.choices.h3_backend || [["Auto", "auto"], ["Tela", "tela"], ["ComfyUI", "comfyui"]];
    seg($("h3-backend"), choices, routing.mode || "auto", (chosen) => changeBackend(chosen), {disabled: busy});
    const isTela = routing.active_backend === "tela" && !routing.blocked;
    const pillClass = routing.blocked ? "chip warn" : isTela ? "chip good" : "chip";
    const pillText = routing.blocked
      ? "⚠ Tela blocked"
      : isTela
        ? "⚡ Tela sidecar"
        : "🧩 ComfyUI";
    $("backend-routing").replaceChildren(
      h("span", {class: pillClass, text: pillText}),
      h("span", {class: "small muted", text: routing.reason || routing.headline || ""}),
    );
    const actualBox = $("backend-actual");
    const eff = routing.effective;
    if (actualBox) {
      if (eff && !routing.blocked) {
        const loras = Array.isArray(eff.loras) ? eff.loras : [];
        const loraLine = loras.length
          ? loras.flatMap((item, idx) => [
              idx > 0 ? h("span", {class: "muted", text: " + "}) : null,
              h("span", {
                class: item.overridden ? "actual-override" : "",
                title: item.file || "",
                text: item.label || item.file || "",
              }),
              item.file ? h("span", {class: "mono muted actual-file", text: ` (${item.file})`}) : null,
              item.overridden ? h("span", {class: "chip warn", text: "override"}) : null,
            ])
          : [h("span", {class: "muted", text: eff.turbo_variant === "Built-in Turbo (no LoRA)" ? "None (built-in Turbo)" : "None"})];
        actualBox.hidden = false;
        actualBox.replaceChildren(
          h("div", {class: "backend-actual-row"},
            h("span", {class: "muted actual-key", text: "Actual model:"}),
            h("span", {class: eff.model_overridden ? "actual-override" : "", text: eff.model_label || ""}),
            eff.model_file ? h("span", {class: "mono muted actual-file", text: ` (${eff.model_file})`}) : null,
            eff.model_overridden ? h("span", {class: "chip warn", text: "override"}) : null,
          ),
          h("div", {class: "backend-actual-row"},
            h("span", {class: "muted actual-key", text: loras.length > 1 ? "Actual LoRAs:" : "Actual LoRA:"}),
            ...loraLine,
          ),
        );
      } else {
        actualBox.hidden = true;
        actualBox.replaceChildren();
      }
    }
    const caps = routing.capabilities || app.boot.tela_capabilities;
    const capsBody = $("backend-caps-body");
    if (caps && capsBody && !capsBody.dataset.ready) {
      capsBody.dataset.ready = "1";
      const makeList = (title, items) => h("div", {class: "backend-caps-group"},
        h("strong", {class: "small", text: title}),
        h("ul", {class: "small muted"}, (items || []).map((line) => h("li", {text: line}))));
      capsBody.replaceChildren(
        makeList("⚡ Supported on Tela (RTX PRO 6000 · ~2.5×–2.8× faster)", caps.supported),
        makeList("🧩 Runs on ComfyUI (auto fallback in Auto mode)", caps.comfyui_only),
      );
    }
  };

  // Prompt ------------------------------------------------------------------
  const escapeHtml = (text) => String(text ?? "").replace(/[&<>"]/g, (ch) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[ch]);
  const PROMPT_TOKEN = /(<d\b[^>]*>[\s\S]*?<\/d>|<\/?d\b[^>]*>)|(^[\t ]*[^\s:：<>[\]{}|][^:：<>[\]{}|\n]{0,47}?[\t ]*[:：])|(<(?:Picture|Video)\s+\d+>)|(<Audio\s+\d+>)|(<\|[^|]*\|>|<[^>\n]*>)|(\[[^\]\n]*\])|(\{[^{}\n]*\})/gim;
  const highlightPrompt = (text) => {
    const source = String(text ?? "");
    let out = "";
    let cursor = 0;
    for (const match of source.matchAll(PROMPT_TOKEN)) {
      out += escapeHtml(source.slice(cursor, match.index));
      const raw = match[0];
      if (match[1]) {
        const inner = escapeHtml(raw).replace(/(\[[^\]\n]*\])/g, '<span class="tok-cue">$1</span>');
        out += `<span class="tok-dialogue">${inner}</span>`;
      } else if (match[2]) {
        const lead = raw.match(/^[\t ]*/)[0];
        out += `${escapeHtml(lead)}<span class="tok-key">${escapeHtml(raw.slice(lead.length))}</span>`;
      } else if (match[3]) {
        out += `<span class="tok-ref">${escapeHtml(raw)}</span>`;
      } else if (match[4]) {
        out += `<span class="tok-effect">${escapeHtml(raw)}</span>`;
      } else if (match[5]) {
        out += `<span class="tok-tag">${escapeHtml(raw)}</span>`;
      } else if (match[6]) {
        out += `<span class="tok-cue">${escapeHtml(raw)}</span>`;
      } else {
        out += `<span class="tok-effect">${escapeHtml(raw)}</span>`;
      }
      cursor = match.index + raw.length;
    }
    return out + escapeHtml(source.slice(cursor)) + "\n";
  };
  const syncPromptMirror = (textarea = $("prompt")) => {
    const mirror = $("prompt-mirror");
    if (!mirror || !textarea) return;
    mirror.innerHTML = highlightPrompt(textarea.value ?? "");
    if (typeof textarea.scrollTop === "number") mirror.scrollTop = textarea.scrollTop;
    if (typeof textarea.scrollLeft === "number") mirror.scrollLeft = textarea.scrollLeft;
  };
  const insertSyntaxSnippet = (snippet) => {
    const area = $("prompt");
    if (!area) return;
    const start = area.selectionStart ?? area.value.length;
    const end = area.selectionEnd ?? area.value.length;
    const before = area.value.slice(0, start);
    const selected = area.value.slice(start, end);
    const after = area.value.slice(end);
    const padBefore = before.length && !/\s$/.test(before) ? " " : "";
    const padAfter = after.length && !/^\s|^[.,;!?]/.test(after) ? " " : "";
    let body = snippet;
    let caretOffset = snippet.length;
    if (snippet === "<d></d>") {
      body = `<d>${selected}</d>`;
      caretOffset = 3 + selected.length;
    } else if (snippet === "[]") {
      body = `[${selected}]`;
      caretOffset = 1 + selected.length;
    } else if (snippet === "{}") {
      body = `{${selected}}`;
      caretOffset = 1 + selected.length;
    }
    const next = `${before}${padBefore}${body}${padAfter}${after}`;
    area.focus();
    area.value = next;
    const pos = before.length + padBefore.length + caretOffset;
    if (typeof area.setSelectionRange === "function") area.setSelectionRange(pos, pos);
    promptEdited();
  };
  let promptTimer;
  let promptDirty = false;
  let pendingSave = Promise.resolve();
  const savePrompt = async () => {
    const hadTimer = Boolean(promptTimer);
    clearTimeout(promptTimer);
    promptTimer = null;
    const sent = $("prompt").value;
    if (!promptDirty && !hadTimer && app.s && sent === app.saved) return pendingSave;
    promptDirty = false;
    const save = pendingSave.then(async () => {
      const answer = await post("/prompt", {prompt: sent});
      app.saved = sent;
      // Typing may have gone on while the save was in flight; the newer text stays.
      if ($("prompt").value === sent) take(answer);
    });
    pendingSave = save.catch(() => {});
    await save;
  };
  const promptEdited = () => {
    app.s.prompt = $("prompt").value;
    syncPromptMirror();
    promptDirty = true;
    clearTimeout(promptTimer);
    promptTimer = setTimeout(guard(savePrompt), 500);
    renderReadiness();
    if (v("mode") === "Reference media") renderReferences();
  };
  const renderPrompt = () => {
    const prompt = $("prompt");
    if (document.activeElement !== prompt && prompt.value !== app.s.prompt) prompt.value = app.s.prompt;
    syncPromptMirror(prompt);
    prompt.dataset.defaultPlaceholder ??= prompt.placeholder;
    prompt.placeholder = app.s.storyboard_edit
      ? "Describe what to change in <Video 1> and what to keep."
      : prompt.dataset.defaultPlaceholder;
    app.saved ??= app.s.prompt;
    const run = app.runs.enhance;
    $("writer-line").textContent = w("prompt_writer_backend") === LOCAL
      ? LOCAL
      : (app.s.global_llm?.summary || "Global LLM (System)");
    $("enhance").disabled = Boolean(run?.active);
    $("enhance").textContent = run?.active ? "Writing…" : "Generate / enhance prompt";
    $("enhance-status").textContent = app.enhanceNote || run?.error || (run ? run.status : "Drafts a prompt from your idea and media, or enhances the one above. You review the suggestion before it replaces your prompt.");
    $("suggestion-box").hidden = !app.suggestion;
    $("suggestion").innerHTML = app.suggestion?.text ? highlightPrompt(app.suggestion.text) : "";
    $("undo").hidden = app.previous === null;
  };

  // Runs --------------------------------------------------------------------
  const startRun = guard(async (path, body) => {
    await savePrompt();
    take(await post(path, body));
  });
  const interrupt = guard(async (kind) => {
    const answer = await post("/interrupt", {kind});
    if (answer.message) toast(answer.message);
    take(answer);
  });
  const poll = async () => {
    if (app.polling) return;
    app.polling = true;
    try {
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const before = app.runs;
        const answer = await request("GET", "/run");
        const generateSettled = Boolean(before.generate?.active && !answer.runs.generate?.active);
        const settled = ["generate", "input-upscale", "review", "score"].some((kind) => before[kind]?.active && !answer.runs[kind]?.active);
        take(settled ? await request("GET", "/run?state=true") : answer);
        if (generateSettled && app.runs.generate && !app.runs.generate.error) app.take = 0;
        if (!Object.values(app.runs).some((run) => run?.active)) break;
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      app.polling = false;
    }
  };
  const enhanceFinished = (run) => {
    if (app.enhanceContext === null) return;
    app.enhanceNote = "";
    if (run?.suggestion) app.suggestion = {text: run.suggestion, original: run.original, context: app.enhanceContext};
  };
  const promptContext = () => {
    const mode = v("mode");
    const media = Object.entries(app.s.media).filter(([slot]) => mode === "Reference media" ? slot.startsWith("ref_")
      : mode === "First / last frame" && (slot === "first_image" || slot === "last_image" || slot.startsWith("fl2va_audio_")))
      .map(([slot, item]) => [slot, item.path]).sort(([a], [b]) => a.localeCompare(b));
    return JSON.stringify([mode, v("width"), v("height"), v("duration"),
      mode === "Reference media" ? app.s.reference_version : null, media]);
  };

  const renderReadiness = () => {
    const mode = v("mode");
    const hasPrompt = app.s.prompt.trim().length > 0;
    const hasMedia = mode === "Text to video" ? null
      : mode === "First / last frame" ? Boolean(app.s.media.first_image || app.s.media.last_image)
      : Object.keys(app.s.media).some((slot) => slot.startsWith("ref_"));
    const steps = [["Prompt", hasPrompt ? "done" : "now"], ["Media", hasMedia === null ? "" : hasMedia ? "done" : "now"],
                   ["Settings", app.s.issues.length ? "now" : "done"]];
    $("steps").replaceChildren(...steps.map(([label, state]) => h("span", {class: `step ${state}`}, h("span", {class: "dot", "aria-hidden": "true"}), label)));
    const run = app.runs.generate;
    const waiting = mode === "Reference media"
      ? app.s.references.filter((reference) => reference.unresolved && app.s.prompt.includes(reference.tag)) : [];
    const missing = waiting.find((reference) => !reference.active);
    const ready = app.s.readiness.ready && hasPrompt && hasMedia !== false && !waiting.length;
    $("readiness").textContent = run?.active ? "Generating. You can keep editing the next run."
      : !hasPrompt ? "Before generating: write a prompt."
      : missing ? `No media attached for ${missing.tag}. Add a replacement or remove the tag from the prompt.`
      : waiting.length ? `Confirm the replaced reference ${waiting[0].tag} first.`
      : app.s.readiness.message;
    $("run").disabled = !app.boot.gpu || !ready || Boolean(run?.active);
    $("stop").hidden = !run?.active;
    const status = $("run-status");
    status.hidden = !run || (!run.active && !run.error && !run.message);
    status.className = run?.error ? "status error" : "status";
    status.textContent = run?.error || run?.status || "";
  };


  // The result's Gemini Decision score, tags, and Gemini LLM take review.
  let reviewTimer = null;
  const renderReview = (current) => {
    const box = $("result-review");
    const review = current?.review;
    const scoreRun = app.runs.score;
    const scoringCurrent = Boolean(current && scoreRun?.active && scoreRun.target_path === current.path);
    box.hidden = !review && !scoringCurrent;
    clearTimeout(reviewTimer);
    // Every result of a batch is scored on its own; keep asking while any of them is pending.
    if (current && app.s.results.videos.some((item) => item.review?.status === "pending")) {
      reviewTimer = setTimeout(guard(async () => take(await request("GET", "/run?state=true"))), 4000);
    }
    if (scoringCurrent) {
      box.replaceChildren(h("span", {class: "muted", text: scoreRun.status || "Scoring take with Gemini Decision…"}));
      return;
    }
    if (!review) return;
    if (review.status === "pending") {
      box.replaceChildren(h("span", {class: "muted", text: "Scoring the take with Gemini Decision…"}));
    } else if (review.status === "done") {
      const radar = decisionScoreRadar?.(review, {chipClass: "chip", includeTags: true, includeHeadline: true});
      box.replaceChildren(...(radar ? [radar] : decisionScoreChips(review, {chipClass: "chip", includeTags: true})));
    } else {
      box.replaceChildren(h("span", {class: "muted", title: review.error || "", text: "No score: the Decision review failed."}));
    }
  };

  const applyFinetunedPrompt = guard(async (text) => {
    if (!text) return;
    app.previous = $("prompt").value;
    app.suggestion = null;
    app.enhanceNote = "Finetuned prompt from Gemini review applied.";
    $("prompt").value = text;
    syncPromptMirror();
    app.s.prompt = text;
    await savePrompt();
    toast("Finetuned prompt applied. Generate again or Undo.");
  });

  const renderTakeReview = (current) => {
    const panel = $("take-review");
    const show = Boolean(current && !app.runs.generate?.active);
    panel.hidden = !show;
    if (!show) return;
    const models = app.boot.choices.gemini_prompt_model || [];
    const modelSelect = $("review-model");
    if (!app.reviewModel || !models.includes(app.reviewModel)) {
      app.reviewModel = models.includes(w("gemini_prompt_model")) ? w("gemini_prompt_model") : (models[0] || "");
    }
    if (modelSelect.options.length !== models.length) {
      modelSelect.replaceChildren(...models.map((name) => h("option", {value: name, text: name})));
    }
    if (modelSelect.value !== app.reviewModel) modelSelect.value = app.reviewModel;

    const adviceBox = $("review-advice");
    if (adviceBox.dataset.path !== current.path) {
      adviceBox.dataset.path = current.path;
      adviceBox.value = app.reviewAdvice.get(current.path) || "";
    }

    const reviewRun = app.runs.review;
    const scoreRun = app.runs.score;
    const reviewing = Boolean(reviewRun?.active);
    const scoring = Boolean(scoreRun?.active);
    $("review-take").disabled = reviewing;
    $("review-take").textContent = reviewing ? "Reviewing…" : "Review & finetune prompt";
    $("score-take").disabled = scoring;
    $("score-take").textContent = scoring ? "Scoring…" : "Score take";

    const refs = Number(current.ref_count || 0);
    $("take-review-hint").textContent = refs
      ? `Uses this take, its prompt, ${refs} reference${refs === 1 ? "" : "s"}, and optional advice.`
      : "Uses this take, its prompt, and optional advice.";

    const status = $("take-review-status");
    const activeMsg = (reviewRun?.target_path === current.path && (reviewRun.error || (reviewRun.active ? reviewRun.status : "")))
      || (scoreRun?.target_path === current.path && (scoreRun.error || (scoreRun.active ? scoreRun.status : "")))
      || "";
    status.hidden = !activeMsg;
    status.className = (reviewRun?.error && reviewRun?.target_path === current.path) || (scoreRun?.error && scoreRun?.target_path === current.path)
      ? "status error" : "small muted";
    status.textContent = activeMsg;

    const llmBox = $("take-llm-review");
    const llm = current.llm_review;
    llmBox.hidden = !llm;
    if (!llm) {
      if (llmBox.dataset.key) {
        delete llmBox.dataset.key;
        llmBox.replaceChildren();
      }
      return;
    }
    const llmKey = JSON.stringify([current.path, llm.finished || 0, llm.model || "", llm.finetuned_prompt?.length || 0]);
    if (llmBox.dataset.key === llmKey) return;
    llmBox.dataset.key = llmKey;
    llmBox.replaceChildren(...llmReviewNodes(llm, {
      onApply: applyFinetunedPrompt,
      onCopy: (text) => copyToClipboard(text, toast),
    }));
  };

  const renderViewer = () => {
    const run = app.runs.generate;
    const videos = run?.active || (run && app.progress.length && !app.s.results.videos.length) ? app.progress : app.s.results.videos;
    const expected = run?.active ? v("batch_count") : videos.length;
    app.take = Math.min(app.take, Math.max(0, expected - 1));
    seg($("takes"), Array.from({length: Math.max(1, expected)}, (_, index) => [`Video ${index + 1}`, index]), app.take, (index) => { app.take = index; render(); });
    const current = videos.find((video, index) => (video.index ?? index) === app.take);
    const player = $("result-video");
    if (current) {
      if (player.dataset.path !== current.path) { player.src = current.url; player.dataset.path = current.path; }
    } else if (player.dataset.path) {
      player.removeAttribute("src");
      delete player.dataset.path;
      player.load();
    }
    player.hidden = !current;
    $("stage-empty").hidden = Boolean(current);
    $("empty-title").textContent = run?.active ? `Rendering video ${app.take + 1}` : "Nothing generated yet";
    $("empty-line").textContent = run?.active ? run.status : "Write a prompt on the right, then press Generate video.";
    $("viewer-line").textContent = current ? `${videos.length} ${videos.length === 1 ? "video" : "videos"}` : "No result yet";
    $("result-name").textContent = current?.name || "";
    const edit = app.s.storyboard_edit;
    const back = $("back-to-storyboard");
    back.hidden = !edit;
    if (edit) back.href = `/storyboard/?${new URLSearchParams({board: edit.board, scene: edit.scene})}`;
    renderReview(run?.active ? null : current);
    renderTakeReview(run?.active ? null : current);
    $("download").hidden = !current;
    if (current) { $("download").href = `${current.url}&download=true`; $("download").download = current.name; }
    const used = app.s.results.settings || "Settings used will appear with the generated result.";
    if ($("settings-used").dataset.html !== used) { $("settings-used").innerHTML = used; $("settings-used").dataset.html = used; }
  };

  const VIDEO_ENGINES = [["MiniMax H3", "h3"], ["LTX 2.5", "ltx"]];
  const switchEngine = guard(async (value) => {
    if (value === "h3") return;
    await savePrompt();
    const item = (app.boot?.engines || []).find((candidate) => candidate.id === value);
    const label = item?.label || (value === "ltx" ? "LTX 2.5" : value);
    const route = value === "ltx" ? "/ltx/" : `/${value}/`;
    openStudio("Video", label, () => window.location.assign(route));
  });
  const render = () => {
    if (!app.s) return;
    const mode = v("mode");
    seg($("mode"), app.boot.choices.mode, mode, (value) => change("mode", {mode: value}));
    const engines = (app.boot.engines || []).length
      ? app.boot.engines.map((item) => [item.label, item.id])
      : VIDEO_ENGINES;
    seg($("models"), engines, "h3", switchEngine);
    $("references").hidden = mode !== "Reference media";
    $("frames").hidden = mode !== "First / last frame";
    if (mode === "Reference media") renderReferences();
    if (mode === "First / last frame") renderFrames();
    // The card is the settings policy's own rendering, so the two can't disagree.
    const summary = app.s.summary.replaceAll("Size, seed &amp; canvas", "Size &amp; seed");
    if ($("summary").dataset.html !== summary) { $("summary").innerHTML = summary; $("summary").dataset.html = summary; }
    renderPrompt();
    renderOutput();
    renderReadiness();
    renderViewer();
    // Typing in a Fine-tune box must not lose the box to a redraw from another answer.
    if (!$("fine-rows").contains(document.activeElement) || document.activeElement.tagName !== "INPUT") renderFine();
    queueFit();
  };

  const COMPOSE_STORAGE_KEY = "h3-compose-width";
  const COMPOSE_DEFAULT_WIDTH = 480;
  const COMPOSE_MIN_WIDTH = 340;
  const COMPOSE_MAX_WIDTH = 760;
  const readStoredComposeWidth = () => {
    try {
      const parsed = Number(localStorage.getItem(COMPOSE_STORAGE_KEY));
      if (Number.isFinite(parsed) && parsed >= COMPOSE_MIN_WIDTH) return parsed;
    } catch { /* Storage unavailable. */ }
    return COMPOSE_DEFAULT_WIDTH;
  };
  let composeWidth = readStoredComposeWidth();
  const clampComposeWidth = (px) => {
    const work = $("workarea");
    const avail = work?.clientWidth || window.innerWidth || 1280;
    const maxW = Math.min(COMPOSE_MAX_WIDTH, Math.max(440, Math.floor(avail * 0.62)));
    return Math.min(maxW, Math.max(COMPOSE_MIN_WIDTH, Math.round(px)));
  };
  const applyComposeWidth = (px, {save = false} = {}) => {
    const width = clampComposeWidth(px ?? composeWidth);
    composeWidth = width;
    const work = $("workarea");
    if (work) work.style.setProperty("--inspector-width", `${width}px`);
    const tier = width >= 560 ? "Wide" : width < 420 ? "Compact" : "Balanced";
    if ($("inspector-pin-label")) $("inspector-pin-label").textContent = `Compose · ${tier}`;
    if ($("inspector-width-readout")) $("inspector-width-readout").textContent = `${width}px`;
    const resizer = $("workarea-resizer");
    if (resizer) resizer.setAttribute("aria-valuenow", String(width));
    const activePreset = width >= 560 ? "wide" : width < 420 ? "compact" : "balanced";
    for (const btn of $("inspector-width-presets")?.querySelectorAll("button[data-width-preset]") || []) {
      btn.setAttribute("aria-pressed", String(btn.dataset.widthPreset === activePreset));
    }
    if (save) {
      try { localStorage.setItem(COMPOSE_STORAGE_KEY, String(width)); } catch { /* Storage unavailable. */ }
    }
  };
  const initComposeResizer = () => {
    applyComposeWidth(composeWidth, {save: false});
    $("inspector-width-presets")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-width-preset]");
      if (!btn) return;
      const preset = btn.dataset.widthPreset;
      const target = preset === "compact" ? 360 : preset === "wide" ? 660 : COMPOSE_DEFAULT_WIDTH;
      applyComposeWidth(target, {save: true});
    });
    const resizer = $("workarea-resizer");
    if (!resizer || resizer.dataset.bound) return;
    resizer.dataset.bound = "true";
    let drag = null;
    resizer.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      drag = {startX: event.clientX, startW: composeWidth};
      $("workarea")?.classList.add("is-resizing");
      if (resizer.setPointerCapture) resizer.setPointerCapture(event.pointerId);
    });
    resizer.addEventListener("pointermove", (event) => {
      if (!drag) return;
      applyComposeWidth(drag.startW + (drag.startX - event.clientX), {save: false});
    });
    const finishResize = (event) => {
      if (!drag) return;
      drag = null;
      $("workarea")?.classList.remove("is-resizing");
      if (resizer.hasPointerCapture?.(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
      applyComposeWidth(composeWidth, {save: true});
    };
    resizer.addEventListener("pointerup", finishResize);
    resizer.addEventListener("pointercancel", finishResize);
    resizer.addEventListener("dblclick", (event) => {
      event.preventDefault();
      applyComposeWidth(COMPOSE_DEFAULT_WIDTH, {save: true});
    });
    resizer.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") { event.preventDefault(); applyComposeWidth(composeWidth + 24, {save: true}); }
      else if (event.key === "ArrowRight") { event.preventDefault(); applyComposeWidth(composeWidth - 24, {save: true}); }
      else if (event.key === "Home") { event.preventDefault(); applyComposeWidth(360, {save: true}); }
      else if (event.key === "End") { event.preventDefault(); applyComposeWidth(660, {save: true}); }
    });
  };

  // Frame height, as on the other pages ----------------------------------
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    if (window.innerWidth > 920) {
      try {
        const parentWin = window.parent;
        const rect = frame.getBoundingClientRect();
        const topOffset = rect.top > 0 && rect.top < parentWin.innerHeight - 300 ? rect.top : 72;
        const targetH = Math.max(660, Math.floor(parentWin.innerHeight - topOffset - 12));
        if (Math.abs(frame.offsetHeight - targetH) > 4) frame.style.height = `${targetH}px`;
        return;
      } catch { /* Cross-origin parent fallback. */ }
    }
    const height = Math.max(860, document.body.scrollHeight + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };

  const bind = () => {
    $("file-input").addEventListener("change", (event) => {
      const file = event.target.files?.[0];
      if (file && app.picking) upload(app.picking, file);
    });
    $("prompt").addEventListener("input", promptEdited);
    $("empty").addEventListener("click", guard(async () => {
      clearTimeout(promptTimer);
      await pendingSave;
      const answer = await post("/empty");
      app.suggestion = null;
      app.previous = null;
      app.enhanceContext = null;
      app.enhanceNote = "";
      $("prompt").value = "";
      syncPromptMirror();
      $("file-input").value = "";
      take(answer);
    }));
    $("prompt").addEventListener("scroll", (event) => {
      const mirror = $("prompt-mirror");
      if (!mirror) return;
      mirror.scrollTop = event.target.scrollTop;
      mirror.scrollLeft = event.target.scrollLeft;
    });
    document.querySelectorAll(".syntax-chip[data-snippet]").forEach((btn) => {
      btn.addEventListener("click", () => insertSyntaxSnippet(btn.dataset.snippet || ""));
    });
    $("prompt").addEventListener("blur", guard(savePrompt));
    $("duration").addEventListener("input", () => { updateDurationDisplay($("duration").value); });
    $("duration").addEventListener("change", () => change("duration", {duration: Number($("duration").value)}));
    $("silent-acting").addEventListener("change", () => change("silent_acting", {silent_acting: $("silent-acting").checked}));
    $("silent-acting-reset").addEventListener("click", () => change("silent_acting_strength", {silent_acting_strength: 0.5}));
    $("silent-acting-strength").addEventListener("input", () => {
      $("silent-acting-strength-value").textContent = Number($("silent-acting-strength").value).toFixed(2);
    });
    $("silent-acting-strength").addEventListener("change", () => change("silent_acting_strength", {silent_acting_strength: Number($("silent-acting-strength").value)}));
    $("run").addEventListener("click", () => { app.progress = []; app.take = 0; startRun("/generate"); });
    $("stop").addEventListener("click", () => interrupt("generate"));
    $("refresh").addEventListener("click", guard(async () => { take(await request("GET", "/run?state=true")); toast("Status refreshed."); }));
    $("back-to-storyboard").addEventListener("click", guard(async (event) => {
      event.preventDefault();
      const url = event.currentTarget.href;
      await savePrompt();
      openStudio("Storyboard", "", () => window.location.assign(url), url);
    }));
    $("restore").addEventListener("click", () => change("restore"));
    $("fine-toggle").addEventListener("click", () => {
      const opening = !app.s.ui.fine;
      saveUi({fine: opening});
      render();
      if (opening) $("fine").scrollIntoView({block: "nearest", behavior: "smooth"});
    });
    $("fine-close").addEventListener("click", () => { saveUi({fine: false}); render(); });
    $("open-writer").addEventListener("click", () => openGroup(2));
    $("open-model").addEventListener("click", () => openGroup(0));
    $("open-size").addEventListener("click", () => openGroup(1));
    $("confirm-references").addEventListener("click", guard(async () => {
      await savePrompt();
      take(await post("/references/confirm"));
    }));
    $("review-model").addEventListener("change", (event) => { app.reviewModel = event.target.value; });
    $("review-advice").addEventListener("input", (event) => {
      const path = event.target.dataset.path;
      if (path) app.reviewAdvice.set(path, event.target.value);
    });
    const currentResultVideo = () => app.s?.results?.videos?.find((video, index) => (video.index ?? index) === app.take) || null;
    $("review-take").addEventListener("click", guard(async () => {
      const current = currentResultVideo();
      if (!current) return toast("Generate a video before reviewing it.", true);
      const advice = $("review-advice").value.trim();
      app.reviewAdvice.set(current.path, $("review-advice").value);
      take(await post("/take/review", {path: current.path, advice, model: app.reviewModel}));
    }));
    $("score-take").addEventListener("click", guard(async () => {
      const current = currentResultVideo();
      if (!current) return toast("Generate a video before scoring it.", true);
      const advice = $("review-advice").value.trim();
      app.reviewAdvice.set(current.path, $("review-advice").value);
      take(await post("/take/score", {path: current.path, advice}));
    }));
    $("enhance").addEventListener("click", guard(async () => {
      app.suggestion = null;
      app.enhanceNote = "";
      await savePrompt();
      app.enhanceContext = promptContext();
      take(await post("/enhance"));
    }));
    $("motion-guide")?.addEventListener("click", () => openMotionGuide());
    $("accept").addEventListener("click", guard(async () => {
      const proposal = app.suggestion;
      app.suggestion = null;
      if ($("prompt").value !== proposal.original || promptContext() !== proposal.context) {
        app.enhanceNote = "The prompt or input media changed. Enhance the current draft again.";
        return render();
      }
      app.previous = proposal.original;
      app.enhanceNote = "Suggested prompt accepted.";
      $("prompt").value = proposal.text;
      syncPromptMirror();
      app.s.prompt = proposal.text;
      return savePrompt();
    }));
    $("keep").addEventListener("click", () => { app.suggestion = null; app.enhanceNote = "Original prompt kept."; render(); });
    $("undo").addEventListener("click", guard(async () => {
      $("prompt").value = app.previous;
      syncPromptMirror();
      app.s.prompt = app.previous;
      app.previous = null;
      app.enhanceNote = "";
      await savePrompt();
    }));
    watchGlobalLlm((llm) => {
      if (!app.s) return;
      app.s.global_llm = llm;
      renderPrompt();
      renderFine();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey) || event.repeat) return;
      event.preventDefault();
      if (!$("run").disabled) $("run").click();
    });
  };

  const start = async () => {
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    new MutationObserver(queueFit).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"]});
    document.addEventListener("toggle", queueFit, true);
    window.addEventListener("resize", () => {
      applyComposeWidth(composeWidth, {save: false});
      queueFit();
    });
    try {
      const frame = window.frameElement;
      if (frame) {
        if (window.parent && window.parent !== window) {
          window.parent.addEventListener("resize", queueFit);
        }
        let shown = frame.getClientRects().length > 0;
        new window.parent.ResizeObserver(() => {
          const visible = frame.getClientRects().length > 0;
          if (visible && !shown) {
            applyComposeWidth(composeWidth, {save: false});
            queueFit();
          }
          shown = visible;
        }).observe(frame);
      }
    } catch { /* Framed by another origin. */ }
    try {
      app.boot = await request("GET", "/boot");
      app.input.model = app.boot.default_input_model;
      bind();
      initComposeResizer();
      $("workshop-note").hidden = app.boot.gpu;
      $("loading").hidden = true;
      $("editor").hidden = false;
      take(app.boot);
    } catch (error) {
      $("loading").textContent = `MiniMax H3 couldn't open: ${error.message}`;
    }
  };
  start();
})();
