# Prism Studio Workshop Agent API (Vidu S3 Timed Editing & Avatar)

Local and online coding agents can prepare, update, upload media into, and AI-refine timed **Vidu S3-Avatar** and **Vidu S3-Editing (Remake)** projects on **CPU Workshop** (or GPU Studio) with zero manual UI clicks. Saved projects are shared across the workspace, so projects prepared by an agent appear immediately in the browser UI and in GPU Studio.

---

## Authentication

Two modes are supported:

1. **API Key (Recommended for stateless local/online agents):**
   Start Workshop/Studio with `H3_WORKSHOP_API_KEY=<secret>` (or `H3_API_KEY=<secret>`), then send either header on every request:
   - `Authorization: Bearer <secret>`
   - `X-H3-API-Key: <secret>`
   - Optional `X-H3-Agent-Id: my-bot` to namespace temporary uploads.
2. **Browser Cookie Jar (Default when no API key is configured):**
   The first HTTP request auto-issues a signed `h3_workspace_owner` cookie. Reuse a cookie jar (`curl -c cookies.txt -b cookies.txt`, `requests.Session()`, or `httpx.Client()`).

## Discovery

```bash
curl -H "Authorization: Bearer $H3_WORKSHOP_API_KEY" \
  http://127.0.0.1:7860/api/agent/capabilities
```

OpenAPI schema is also published at `/openapi.json` (and `/docs`) under the **`Workshop Agent API`** tag.

---

## 1. Vidu S3-Avatar — Prepare & Refine Timed Beats

### Single-Call Upsert (`POST /avatar/api/projects/{project_id}/prepare`)
Use `project_id = "new"` to create a project, or pass an existing project ID to update it. Supports server file paths **and** pure-JSON inline base64 uploads (`inline_assets`), automatic beat planning (`plan_segments`), and optional AI `generate / rewrite / refine`:

```bash
curl -X POST http://127.0.0.1:7860/avatar/api/projects/new/prepare \
  -H "Authorization: Bearer $H3_WORKSHOP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Product Launch Host",
    "duration": 10.0,
    "variant": "mini",
    "resolution": "512",
    "draft": true,
    "save_checkpoints": true,
    "direction_brief": "Warm studio host introducing the launch; raises <Image1> at 5s.",
    "inline_assets": {
      "portrait": {"filename": "host.png", "base64": "<BASE64_PNG>"},
      "audio": {"filename": "voice.wav", "base64": "<BASE64_WAV>"},
      "references": [
        {"start": 5.0, "files": [{"filename": "product.png", "base64": "<BASE64_PNG>"}]}
      ]
    },
    "plan_segments": true,
    "ai_rewrite": {
      "mode": "generate",
      "writer": {"backend": "global"}
    }
  }'
```

For large files, you can also upload via multipart first:
`POST /avatar/api/projects/{project_id}/upload` (`kind=portrait|audio|reference`, `file=@...`).

### Surgically Refine Selected Beat(s) (`POST /avatar/api/projects/{project_id}/rewrite`)
Refine only Beat 2 (0-indexed `target_indices: [1]`) or Beats 2–3 (`[1, 2]`) while keeping earlier beats untouched and locked via `RecapState`:

```bash
curl -X POST http://127.0.0.1:7860/avatar/api/projects/<PROJECT_ID>/rewrite \
  -H "Authorization: Bearer $H3_WORKSHOP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "refine",
    "target_indices": [1],
    "feedback": "Hold <Image1> closer to chest height and keep camera framing identical to Beat 1.",
    "partial_regen": true,
    "writer": {"backend": "global"}
  }'
```

---

## 2. Vidu S3-Editing (Remake) — Prepare & Refine Timed Segments

### Step 1: Upload Source Video (or pick from Media Library)
```bash
curl -X POST http://127.0.0.1:7860/remake/api/source \
  -H "Authorization: Bearer $H3_WORKSHOP_API_KEY" \
  -F "file=@source.mp4"
# Returns {"path": "...", "duration": 12.0, ...}
```

### Step 2: Single-Call Timed Project Upsert (`POST /remake/api/vidu/projects`)
Persists `vidu_segments` (0–2 reference images per segment, copied into `<project>/pictures/` so GPU Studio opens them directly) and optionally runs AI `generate / rewrite / refine`:

```bash
curl -X POST http://127.0.0.1:7860/remake/api/vidu/projects \
  -H "Authorization: Bearer $H3_WORKSHOP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Streetwear Cut",
    "video": "/path/from/source/upload.mp4",
    "start": 0.0,
    "end": 10.0,
    "vidu_variant": "mini",
    "vidu_resolution": "512",
    "vidu_draft": true,
    "vidu_segments": [
      {
        "time_range": [0.0, 5.0],
        "request": "Replace coat with the red trench coat from <Image1>.",
        "inline_references": [{"filename": "coat.png", "base64": "<BASE64_PNG>"}]
      },
      {
        "time_range": [5.0, 10.0],
        "request": "Shift lighting to warm golden hour sunset, text-only.",
        "references": []
      }
    ],
    "ai_rewrite": {
      "mode": "generate",
      "writer": {"backend": "global"}
    }
  }'
```

### Surgically Refine Selected Segment(s) (`POST /remake/api/vidu/projects` or `POST /remake/api/rewrite`)
Pass `"project": "<KEY>"` and `ai_rewrite: {"mode": "refine", "target_indices": [1], "feedback": "...", "partial_regen": true}` to surgically refine only Segment 2 while preserving Segment 1's prompt and neighbor continuity.

---

## Prompt Modes Reference

| `mode` | Behavior |
| --- | --- |
| `"auto"` | Infers `refine` when existing prompt + `feedback` are present, `rewrite` when existing prompt is present without feedback, else `generate`. |
| `"generate"` | Authors structured 6-section (Editing) or 7-section (Avatar) prompt(s) from scratch. |
| `"rewrite"` | Re-authors selected segment(s) from a new brief while preserving `RecapState` left continuity and right-neighbor exit preview. |
| `"refine"` | Treats the existing prompt(s) as source of truth and applies minimal surgical edits from `feedback` without drifting untouched sections. |
