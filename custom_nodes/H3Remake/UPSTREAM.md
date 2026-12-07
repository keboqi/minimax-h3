`nodes.py` is vendored from https://huggingface.co/Viggle/Viggle-Remake at
21665fa7a1e038e0a5312fb15f37b18d0f06f117, `comfyui/ComfyUI-Viggle-Remake/nodes.py`, under Apache-2.0 (`LICENSE-CODE`).

Local changes to `RemakeConditioning`:
- Accepts `-` in `pins` to leave one reference unpinned, because a long Remake pins the frame carried from the previous
  window while other pictures only set the look.
- Raises `frames` max from `345` to `1433` (~59.7 s) and adds an optional `timestamp_frames` input so long Remake
  windows sampled with `MiniMaxH3ContextWindows` emit `<Video 1>` timestamps matching each sliced window length.
- With `refinement_timestamp_frames`, the third output supplies refinement-specific text conditioning and shares
  the encoded source, references and pins with the first pass.

`hold_audio.py` and `hold_frames.py` are local. `hold_frames.py` follows the prefix in Viggle's
`mcp/viggle_remake_mcp/worker.py` at the same revision, using ComfyUI's per-token masks. The model weights are not part of this directory; they stay under the MiniMax H3
Community License, as Viggle's NOTICE states.
