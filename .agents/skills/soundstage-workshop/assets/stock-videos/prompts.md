# Soundstage Stock Video Generation Prompts — Master Index (250 Clips · 2100s)

Generate clips in **MiniMax H3 Text-to-Video (`T2VA`)** mode and save every `.mp4` directly into:

`d:\repo\minimax_h3\.agents\skills\soundstage-workshop\assets\stock-videos\`

## Generation Settings

| Setting | Value | Rationale |
| --- | --- | --- |
| **Mode** | `T2VA` (Text to video) | Every prompt uses H3's exact 3-field T2VA spec (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`). |
| **Aspect Ratio** | `16:9` (`1280×720`) | Covers `full`, `split`, `pip`, and `inset` slots via `object-fit: cover` (central 70% safe framing). |
| **Duration** | `6s`, `8s`, or `10s` per clip | Exact per-clip duration is marked in each pack (`50×6s + 100×8s + 100×10s = 2100s` total / 35 min). |
| **Enhance Prompt** | `Off` (recommended) | Preserves exact single-shot loopability, medium fidelity, and zero-text/zero-face constraints. |

## Batch Export for Automated Generation

Export any pack (or all missing clips) as ready-to-run JSONL (`id`, `filename`, `duration_s`, `aspect_ratio`, `mode`, `prompt`):

```powershell
python .agents/skills/soundstage-workshop/scripts/stock_videos.py status
python .agents/skills/soundstage-workshop/scripts/stock_videos.py export-batch --missing-only --out stock_batch_all.jsonl
python .agents/skills/soundstage-workshop/scripts/stock_videos.py export-batch --pack 01_cinematic_atmospheres --missing-only --out pack01.jsonl
```

## 10 Prompt Packs (25 Clips · 210s Each)

| Pack | File | Clips | Duration | Focus & Primary Styles |
| --- | --- | ---: | ---: | --- |
| **01. Cinematic Atmospheres & Weather** | [`prompts/01_cinematic_atmospheres.md`](./prompts/01_cinematic_atmospheres.md) | 25 | 210s | Realistic photo, Digital painting, Oil painting, Watercolor |
| **02. Urban, Architecture & Interiors** | [`prompts/02_urban_interiors.md`](./prompts/02_urban_interiors.md) | 25 | 210s | Realistic photo, Digital painting, Oil painting, Editorial illustration |
| **03. Explainers, Data, Tech & Business** | [`prompts/03_explainers_tech.md`](./prompts/03_explainers_tech.md) | 25 | 210s | 3D animation, Minimal vector, Realistic photo, Flat illustration |
| **04. Science, Space & Macro** | [`prompts/04_science_space_macro.md`](./prompts/04_science_space_macro.md) | 25 | 210s | Realistic photo, 3D animation, Digital painting, Editorial illustration |
| **05. Nature, Landscapes & Travel** | [`prompts/05_nature_travel.md`](./prompts/05_nature_travel.md) | 25 | 210s | Realistic photo, Oil painting, Watercolor, Digital painting |
| **06. History, Archive, Craft & Mystery** | [`prompts/06_history_mystery.md`](./prompts/06_history_mystery.md) | 25 | 210s | Realistic photo, Oil painting, Editorial illustration, Watercolor |
| **07. Stylized Painting, Ink, Watercolor & Comic** | [`prompts/07_stylized_painting.md`](./prompts/07_stylized_painting.md) | 25 | 210s | Digital painting, Chinese ink painting, Watercolor, Oil painting |
| **08. Anime & Manga Backgrounds** | [`prompts/08_anime_manga.md`](./prompts/08_anime_manga.md) | 25 | 210s | Anime, Japanese comic |
| **09. Pixel Art, 3D Animation & Kids/Family** | [`prompts/09_pixel_3d_kids.md`](./prompts/09_pixel_3d_kids.md) | 25 | 210s | Pixel art, 3D animation, Children's book, 2D cartoon |
| **10. Utility Plates, Textures, HUD & Transitions** | [`prompts/10_utility_transitions.md`](./prompts/10_utility_transitions.md) | 25 | 210s | Realistic photo, Digital painting, Minimal vector, Watercolor |

**Total**: **250 clips · 2100 seconds (35 minutes)** across all 16 Soundstage visual style presets.

For project selection rules, decision criteria, and `/soundstage-workshop` integration, see [`../../references/stock-video-library.md`](../../references/stock-video-library.md).
