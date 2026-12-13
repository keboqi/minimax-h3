# Virtual host motion

New hosts get motion automatically. In **Avatar Studio → Virtual Hosts**, select an older custom host and click **Upgrade motion** when available. The app rebuilds the puppet from saved images, keeps its ID and refreshes the preview. It uses CPU time and no image generation credits.

The button appears for older hosts with saved core layers and no pending edits. If you have pending edits, the usual **Rebundle .bcpuppet** action applies the new rig when you publish them. Imported packages without source images and built-in presets keep working with their existing layers.

## What changes

| Behavior | Where it works |
| --- | --- |
| Short inhale, longer exhale and small shifts of focus between glances | Shared preview, Mix and Live Studio renderer |
| Iris size responds to surprise, smiles and anger | Hosts with separate iris textures |
| Hanging hair follows head turns while the top edge stays attached | Hosts with back or side hair layers |
| Questions raise the brow toward the other seat, including when mirrored | New or upgraded hosts with two detected brows |
| Gaze travel scales with the visible eye opening and iris | New or upgraded hosts with iris masks |

## Generation and recovery

Portrait and layer generation use private temporary folders for both local and cloud image jobs. Successful builds retain editable sources in the local Virtual Hosts library. Workshop exports include the playable puppet, its metadata and any thumbnail. Source images stay on the machine where the host was built. Older archives that contain sources can still be imported.

After checking the preview and demo speech, select **Clean up sources** in the host library. Confirming removes the selected host’s editable source images, unpublished edits and its matching completed draft. Playback, the thumbnail and **Inspect Cuts** remain available. Keep the sources if you plan to regenerate layers or upgrade the rig later. Cleanup leaves original Media assets and unrelated drafts alone.

Generated and uploaded portraits use the same orientation, aspect-preserving fit and transparency handling. For a clean rig, start with a single front-facing subject, a closed mouth, visible brows and clear space around the silhouette.

The first edit produces a color map of the face and other parts. The builder checks for a yellow face and recognizable cyan iris or dark red lip labels before requesting more edits. A rejected map stops the build early.

After a failed build, use **Retry Build** on the same draft. The builder reuses readable layers when the portrait, model, prompt, dimensions, alignment setting, seed and step count match. If all speech poses fail the movement check, only those poses need to be generated again. Retrying can consume provider credits for new requests. Switching models invalidates earlier samples.

The slicer checks stationary edges outside the face to correct small translations in eye, mouth and expression edits. It cannot undo a changed camera angle or a redrawn face. A static speech pose is omitted and the renderer substitutes another available vowel. Empty expression patches are skipped. The original edits remain available in **Edit Layers**.

## Implementation notes

[Keshin2D's face controls](https://github.com/rotejin/Keshin2D/blob/ff2cfd99816e11b31e4f81f14c95241a310e6765/js/avatar.js) separate brow, gaze and iris channels. Here the existing speech, punctuation and reaction signals drive those channels. A single brow texture carries a split coordinate in model pixels. The slicer replaces only the covered brow pixels on the underlying face, and the renderer draws the two halves under expression patches.

[Live2D Forge's acting director](https://github.com/pengx17/live2d-forge/blob/9eb9e81e11edf652daaf96eea818f60cf5421a24/stage/k2d/acting_director.js) separates small focus adjustments from larger changes of attention. Its [hair simulation](https://github.com/pengx17/live2d-forge/blob/9eb9e81e11edf652daaf96eea818f60cf5421a24/stage/k2d/hair_inertia_k2d.js) also distinguishes attached and free regions. The Canvas2D implementation uses the existing spring state and a bounded shear, so it needs no mesh editor or additional runtime.

The saved source directory records `rig_version` in `meta.json`. Missing versions count as version 1. The BaoCut package format stays at version 1. Upgrade checks run under the source lock before replacing the package, including checks for missing expression and mouth files used by the current host.
