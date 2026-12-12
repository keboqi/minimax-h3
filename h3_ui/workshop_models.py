"""Workshop model catalog. Only volume operations enter the Gradio queue."""
import json
from pathlib import Path
from uuid import uuid4

import gradio as gr


def build_catalog(tab, manager, groups, presets):
    assets = Path(__file__).with_name("workshop_models")
    families = {key: family for family, keys in groups.items() for key in keys}
    aliases = {}
    for key in families:
        aliases.setdefault(manager.identity(key), []).append(key)
    canonical = {key: keys[0] for keys in aliases.values() for key in keys}
    uses = {key: [] for key in canonical.values()}
    for name, keys in presets.items():
        for key in manager._keys(keys):
            uses[canonical[key]].append(name)

    gr.Markdown(
        "## Models\n"
        "Stop GPU endpoints before changing the shared volume. Restart them afterward to load changes. "
        "For gated models, accept the Hugging Face terms and set HF_TOKEN in your Modal Secret."
    )
    catalog = gr.HTML(
        html_template=(assets / "catalog.html").read_text(encoding="utf-8"),
        css_template=(assets / "catalog.css").read_text(encoding="utf-8"),
        js_on_load=(assets / "catalog.js").read_text(encoding="utf-8"),
        apply_default_css=False,
        elem_id="workshop-models",
    )
    approved = gr.State(None)

    def response(**data):
        # Even identical refreshes must notify the browser that work finished.
        return json.dumps(dict(id=uuid4().hex, **data), ensure_ascii=False)

    def load():
        try:
            return response(rows=manager.refresh(), families=families, canonical=canonical,
                            presets=presets, uses=uses), None
        except Exception as exc:
            return response(error=f"Could not read inventory. {exc}"), None

    def operate(review, event: gr.EventData, progress=gr.Progress(track_tqdm=True)):
        try:
            action = event.action
            keys = manager._keys(event.keys)
            if action == "refresh":
                return load()
            if action == "measure":
                return response(rows=manager.refresh(measure_snapshots=True), message="Local sizes updated."), None
            if not keys:
                return response(error="Select models first."), None
            if action == "review":
                targets, entries = manager.review_removal(keys)
                token = uuid4().hex
                lines = [f"Remove {len(entries)} items ({sum(e[2] for e in entries) / 1024**3:.3f} GiB)?"]
                for key, path, size in entries:
                    names = ", ".join(uses[canonical[key]])
                    lines.append(f"{path} · {size / 1024**3:.3f} GiB" + (f" · Used by {names}" if names else ""))
                return response(review="\n".join(lines), token=token), (token, targets)
            if action == "remove":
                if not review or event.token != review[0]:
                    return response(error="Review removal again before confirming."), None
                result = manager.remove(keys, True, reviewed=review[1])
            elif action == "download":
                result = manager.download(keys, progress)
            else:
                raise ValueError("Unknown model operation.")
            return response(rows=result.rows, message=result.message, failed=result.failed), None
        except Exception as exc:
            return response(error=f"Operation failed. Refresh inventory before retrying. {exc}"), None

    options = dict(outputs=[catalog, approved], concurrency_id="model-volume",
                   concurrency_limit=1, api_name=False)
    tab.select(load, **options)
    catalog.click(operate, inputs=[approved], **options)
