# Soundstage Stock Video Library & Reuse Specification

A curated library of **250 loop-friendly, muted-by-default stock video clips (2100 seconds / 35 minutes total; 6s, 8s, or 10s per clip)** spanning all 16 Soundstage `STYLE_PRESETS` and every HyperFrame video slot (`full`, `split`, `pip`, `inset`).

| Resource | Path |
| --- | --- |
| **Video Folder** | `.agents/skills/soundstage-workshop/assets/stock-videos/<pack>/<filename>.mp4` (**250/250 ready**, `1280×720`, `24 fps`, `H.264`, `2109s` measured) |
| **Machine-Readable Index** | [catalog.json](../assets/stock-videos/catalog.json) |
| **Master Prompt Index** | [prompts.md](../assets/stock-videos/prompts.md) (links all 10 pack files in `assets/stock-videos/prompts/`) |
| **CLI & Python Helper** | [stock_videos.py](../scripts/stock_videos.py) |

---

## 1. The Reuse Gate: When a Shot Meets the Requirement

During shot planning (Workflow A) or post-generation refinement (Workflow B), check the stock library **before** leaving a video slot `state="planned"`. Attach a stock clip as `state="ready"` **only when ALL four criteria pass**:

1. **Verified on disk**: The `.mp4` actually exists in `assets/stock-videos/` (`stock_videos.py search --ready-only`). Never mark a slot `state="ready"` for a clip that has not been generated yet.
2. **No story-specific cast or bespoke action**: The shot needs an atmospheric backdrop, environmental establishing B-roll, thematic metaphor, or stylized motion loop — **not** a specific `@character` face, custom story prop, or exact image-to-video continuation of a drawn still.
3. **Style & contrast compatibility**:
   - The project's `video_style` is listed in the clip's `styles` array (or the clip is a neutral utility plate such as `util_smoke_velvet_dark.mp4` behind a heavy scrim).
   - The clip's `brightness` protects text legibility:
     - `dark` or `medium_dark` → required for `full_video_title` and `kinetic_quote` with light typography.
     - `light` or `medium_light` → best for `Explainers & slides` (`Flat illustration`, `Isometric illustration`, `Minimal vector`, `Editorial illustration`) or bright `split`/`inset` panels.
4. **Clean fit & non-repetition**: The shot does not trigger the clip's `avoid_when` rule, and the same stock clip is not reused on consecutive shots in the same project.

> **Always author a bespoke `video.description` prompt even when attaching a stock clip**: Every shot with a video slot — whether `state="planned"` or pre-filled with a stock clip as `state="ready"` — MUST carry a tailored `video["description"]` prompt and `match_style=True`. That way, if a stock clip does not fit well during review, you can click **Generate video** on that slot immediately without writing a prompt from scratch.

> **When any criterion fails**: Keep `shot["video"] = {"enabled": True, "state": "planned", "description": "...", "match_style": True, ...}` so GPU Studio generates a bespoke MiniMax H3 clip tailored to the shot.

---

## 2. Fast Discovery with `stock_videos.py` (Do Not Load All 250 Entries into Context)

Always query the library through the CLI or Python helper instead of reading the entire `catalog.json` manually:

```powershell
# 1. Check library readiness & verify catalog integrity
python .agents/skills/soundstage-workshop/scripts/stock_videos.py status
python .agents/skills/soundstage-workshop/scripts/stock_videos.py verify

# 2. Find ready clips matching a project's style, slot, brightness, and topic
python .agents/skills/soundstage-workshop/scripts/stock_videos.py search --style "Anime" --slot full --brightness dark --topic romance --ready-only

# 3. Include neutral Pack 10 fallback plates and exclude clips already used in the project
python .agents/skills/soundstage-workshop/scripts/stock_videos.py search --style "Isometric illustration" --slot split --query "workflow data" --include-neutral --ready-only --limit 6 --json

# 4. Export missing prompts as MiniMax H3 T2VA batch JSONL
python .agents/skills/soundstage-workshop/scripts/stock_videos.py export-batch --pack 01_cinematic_atmospheres --missing-only --out pack01.jsonl
```

---

## 3. Pack & Style Coverage Matrix (10 Packs · 250 Clips · 2100s)

Each pack contains **25 clips totaling 210s** (`5 × 6s + 10 × 8s + 10 × 10s`).

| # | Pack ID | Clips | Duration | Primary Soundstage Styles | Best Uses |
| --- | --- | ---: | ---: | --- | --- |
| 01 | `01_cinematic_atmospheres` | 25 | 210s | `Realistic photo`, `Digital painting`, `Oil painting` | Weather, rain, light beams, dusk skies, fire, water mood plates |
| 02 | `02_urban_interiors` | 25 | 210s | `Realistic photo`, `Digital painting` | Subways, neon alleys, diners, libraries, offices, studios, transit |
| 03 | `03_explainers_tech` | 25 | 210s | `Flat illustration`, `Isometric illustration`, `Minimal vector`, `Editorial illustration` | Data streams, isometric conveyors, desk sketching, globes, prisms |
| 04 | `04_science_space_macro` | 25 | 210s | `Realistic photo`, `Digital painting`, `Editorial illustration` | Deep space, planets, aurora, clockwork, ink-in-water, cells, optics |
| 05 | `05_nature_travel` | 25 | 210s | `Realistic photo`, `Digital painting`, `Watercolor` | Forests, mountains, oceans, deserts, canyons, reefs, aerial routes |
| 06 | `06_history_mystery` | 25 | 210s | `Realistic photo`, `Oil painting`, `Digital painting` | Compasses, vintage projectors, candles, archives, vinyl, lanterns |
| 07 | `07_stylized_painting` | 25 | 210s | `Digital painting`, `Chinese ink painting`, `Watercolor`, `Oil painting`, `American comic` | Genre-matched painted/ink/watercolor/comic story backdrops |
| 08 | `08_anime_manga` | 25 | 210s | `Anime`, `Japanese comic` | Anime skies, powerlines, sakura, shrines, rain puddles, dusk trains |
| 09 | `09_pixel_3d_kids` | 25 | 210s | `Pixel art`, `3D animation`, `Children's book`, `2D cartoon` | Game lore, retro sci-fi, kids bedtime, family adventure, cartoons |
| 10 | `10_utility_transitions` | 25 | 210s | Cross-style (all 16 presets) | Dark smoke, bokeh, radar sweeps, contours, light leaks, silk/caustics |

### Style Group Quick Routing

| Soundstage Style Group | Recommended Primary Packs | Fallback Neutral Pack |
| --- | --- | --- |
| **Drama & fiction** (`Digital painting`, `Realistic photo`, `American comic`, `Oil painting`, `Chinese ink painting`, `Watercolor`) | Packs `01`, `02`, `05`, `06`, `07` | Pack `10` |
| **Anime, manga & games** (`Anime`, `Japanese comic`, `Pixel art`) | Packs `08`, `09` | Packs `07`, `10` |
| **Kids & family** (`Children's book`, `2D cartoon`, `3D animation`) | Pack `09` (+ Watercolor in `07`) | Pack `05`, `10` |
| **Explainers & slides** (`Flat illustration`, `Isometric illustration`, `Minimal vector`, `Editorial illustration`) | Pack `03` (+ `04` for science) | Pack `10` |

---

## 4. Duration, Looping & Layout Rules

- **6s clips (50 clips · 300s)**: Tight focal accents, micro-loops, `pip` / `inset` callouts, and short transition beats.
- **8s clips (100 clips · 800s)**: Standard narration B-roll for `split_chart_video`, `timeline_strip`, `route_map`, and dialogue beats.
- **10s clips (100 clips · 1000s)**: Slow establishing landscapes, `full_video_title` chapter openers, `kinetic_quote` cards, and closing credits.
- **Seamless looping**: Every clip is a single continuous `[Shot 1]` with steady motion so Soundstage HyperFrames wrap `t % (vDur - 0.05)` cleanly across longer shots.
- **Safe framing & safe band**: Every clip keeps key motion inside the central 70% of 16:9 (`1280×720`) so `fit: "cover"` works cleanly across `full`, `split`, `pip`, and `inset`. Keep all non-full video rects inside the **`y = 10%..64%`** subtitle/avatar safe band.
- **Audio**: Always keep `window.muted = True` so Drama 3 dialogue, Foley, and score stay clean.

---

## 5. Attaching a Stock Clip to a Soundstage Project

Use `attach_stock_video(...)` from `scripts/stock_videos.py`. It copies the `.mp4` into `<stills_dir>/videos/<filename>`, **enforces/preserves a bespoke `description` prompt** with `match_style=True` (for one-click MiniMax H3 regeneration if needed), and sets `origin="project"`, `source="upload"`, `state="ready"`, `muted=True` — ensuring `/soundstage/api/video/clip`, `workshop_sync.py push`, and browser MP4 export all work with zero external path dependencies.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".agents/skills/soundstage-workshop/scripts").resolve()))
from stock_videos import match_stock_clips, attach_stock_video

# 1. Always author the bespoke shot-specific video prompt first
video_prompt = (
    "Slow rain-streaked glass at night overlooking warm amber streetlights, "
    "shallow focus on drifting raindrops, moody noir atmosphere, no text or faces."
)

# 2. Find the best ready clip for a shot
matches = match_stock_clips(
    style=style,
    slot="full",
    template="full_video_title",
    brightness="dark",
    topics=["mystery", "urban"],
    ready_only=True,
    limit=3,
)

# 3. Attach it if a ready clip meets the requirement (keeps video_prompt + match_style=True)
if matches:
    attach_stock_video(
        shot,
        matches[0]["filename"],
        stills_dir,
        description=video_prompt,
        preset="full",
        start=0.0,
        end=None,  # fills full shot duration and loops automatically
    )
```

After updating `plan["shots"]`, publish with `save_project_plan(...)` and run `workshop_sync.py validate` to verify everything passes.

---

## 6. Expanding or Updating the Library

1. Place new 16:9 (`1280×720`), 5–10s, single-shot, loop-friendly `.mp4` clips (zero text/logos/faces) in `assets/stock-videos/`.
2. Add matching metadata entries to `assets/stock-videos/catalog.json` (preserving `reuse_criteria` and `avoid_when`) and append the MiniMax H3 `T2VA` prompt to the corresponding `assets/stock-videos/prompts/<pack_id>.md`.
3. Re-run `python .agents/skills/soundstage-workshop/scripts/stock_videos.py status` to verify the updated clip count and total seconds.
