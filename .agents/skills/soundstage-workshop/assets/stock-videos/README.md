# Soundstage Stock Video Assets (250 Clips · 2109s Measured / 1.12 GB)

All **250 clips** (`1280×720`, `24 fps`, `H.264`, `50×6s + 100×8s + 100×10s`) are extracted and organized into their 10 pack subfolders under this directory:

```text
assets/stock-videos/
├── catalog.json
├── prompts.md
├── prompts/                     (10 per-pack MiniMax H3 T2VA prompt sheets)
├── 01_cinematic_atmospheres/    (25 clips, 210s)
├── 02_urban_interiors/          (25 clips, 210s)
├── 03_explainers_tech/          (25 clips, 210s)
├── 04_science_space_macro/      (25 clips, 210s)
├── 05_nature_travel/            (25 clips, 210s)
├── 06_history_mystery/          (25 clips, 210s)
├── 07_stylized_painting/        (25 clips, 210s)
├── 08_anime_manga/              (25 clips, 210s)
├── 09_pixel_3d_kids/            (25 clips, 210s)
└── 10_utility_transitions/      (25 clips, 210s)
```

## Quick Commands

```powershell
python .agents/skills/soundstage-workshop/scripts/stock_videos.py status
python .agents/skills/soundstage-workshop/scripts/stock_videos.py search --style "Anime" --slot full --brightness dark --ready-only
```

## 10 Packs Summary (25 Clips · 210s Each = 250 Clips · 2100s)

| # | Pack | Prompt File | Duration | Focus |
| --- | --- | --- | ---: | --- |
| 01 | `01_cinematic_atmospheres` | [`prompts/01_cinematic_atmospheres.md`](./prompts/01_cinematic_atmospheres.md) | 210s | Weather, rain, light beams, dusk skies, fire, water |
| 02 | `02_urban_interiors` | [`prompts/02_urban_interiors.md`](./prompts/02_urban_interiors.md) | 210s | Subways, neon alleys, diners, libraries, offices, transit |
| 03 | `03_explainers_tech` | [`prompts/03_explainers_tech.md`](./prompts/03_explainers_tech.md) | 210s | Data flows, isometric workflows, desk sketching, globes |
| 04 | `04_science_space_macro` | [`prompts/04_science_space_macro.md`](./prompts/04_science_space_macro.md) | 210s | Space, planets, aurora, clockwork, ink, cells, physics |
| 05 | `05_nature_travel` | [`prompts/05_nature_travel.md`](./prompts/05_nature_travel.md) | 210s | Forests, mountains, oceans, deserts, canyons, aerial routes |
| 06 | `06_history_mystery` | [`prompts/06_history_mystery.md`](./prompts/06_history_mystery.md) | 210s | Compasses, projectors, candles, archives, vinyl, lanterns |
| 07 | `07_stylized_painting` | [`prompts/07_stylized_painting.md`](./prompts/07_stylized_painting.md) | 210s | Digital painting, Chinese ink, Watercolor, Oil, American comic |
| 08 | `08_anime_manga` | [`prompts/08_anime_manga.md`](./prompts/08_anime_manga.md) | 210s | Anime & Japanese comic skies, streets, shrines, rain, dusk |
| 09 | `09_pixel_3d_kids` | [`prompts/09_pixel_3d_kids.md`](./prompts/09_pixel_3d_kids.md) | 210s | Pixel art, 3D animation, Children's book gouache, 2D cartoon |
| 10 | `10_utility_transitions` | [`prompts/10_utility_transitions.md`](./prompts/10_utility_transitions.md) | 210s | Dark smoke, bokeh, radar, contours, light leaks, caustics |

Full skill integration & selection rules: [`../../references/stock-video-library.md`](../../references/stock-video-library.md).
