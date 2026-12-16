# Soundstage 3D Look and focus review

## Implementation update

The review below records the original baseline. The runtime now resolves interrupted
speaker cues from the current focus distance, keeps ordinary rack pulls independent
of framing, and shares the still's projection with atmospheric planes. The cached
background pass rejects distant depth outliers during filling and preserves color
edges during smoothing. The lens gathers signed foreground coverage in 2×2
neighborhoods and scales its blur radius through UHD.

The focused Node suite passed 11/11. The browser renderer checks and headless
depth and focus exports passed on synthetic shots. Physical GPU frame times and
4K image quality remain unmeasured. Optional LaMa plates are now available per
still in Studio. They supply masked color during the final GPU background pass
and retain the propagated depth. Speaker overrides and tile-based half-resolution
blur remain optional experiments.

## Original assessment

**Recommendation** — Keep MoGe, SAM and the WebGPU renderer. Fix interrupted dialogue pulls first. For stronger 3D Look, test a second background surface on difficult silhouettes before increasing camera travel. A single visible depth map cannot tell us what was behind the actor.

This review covers effects on stills, including the still beneath a hybrid overlay. It includes JS measurements and shader inspection. GPU image quality and timing remain unmeasured.

## What ships today

| Stage | Existing behavior | Implication |
|---|---|---|
| [Depth policy](../../h3_app/soundstage/geometry/depth.py#L134) | Automatic depth strength, style gating, 0.65 parallax scale for selected stylized art and a minimum separation heuristic for rack focus | Preserve the ability to suppress unreliable depth. |
| [GPU preparation](../../h3_ui/soundstage/page/effects_webgpu.js#L695) | Caches refined depth, normals and ambient occlusion. Prepares a background lazily for motion. | There is already a place to supply a better background without adding per-frame inference. |
| [View synthesis](../../h3_ui/soundstage/page/effects_shaders.js#L689) | Inverse-depth ray search with 8–24 steps, edge refinement, bounded displacement and background lookup for newly exposed pixels | More ray steps can refine intersections. They cannot reconstruct hidden lettering or railings. |
| [Focus animation](../../h3_ui/soundstage/page/effects.js#L386) | Authored region pulls take precedence over automatic speaker cues. Interpolation uses reciprocal metres (diopters). | Preserve that interpolation and deterministic seeking. |
| [Lens](../../h3_ui/soundstage/page/effects_shaders.js#L956) and [compositing](../../h3_ui/soundstage/page/effects_shaders.js#L3700) | Scene-relative circle of confusion (CoC), signed near/far radius, linear-light gather, separate foreground coverage and highlight weighting | The lens already models occlusion. The next questions are coverage at thin edges and blur consistency across resolutions. |

## 1. Keep focus continuous through short lines

[Cue generation](../../h3_ui/soundstage/page_video.py#L228) limits the first switch and the end of the shot but allows consecutive switches less than 0.85 seconds apart. [The resolver](../../h3_ui/soundstage/page/effects.js#L501) starts each new pull from the previous **target**. That target may still be several metres away from the current lens position.

Reproduced in Node with targets 2 m at 0 s, 8 m at 1 s, then 2 m at 1.3 s.

| Shot time | Current focus | Desired behavior |
|---|---:|---|
| 1.2999 s | 2.438065 m | Continue toward the far speaker |
| 1.3000 s | 8 m | Reverse from about 2.44 m |
| 1.3001 s | 8 m | Ease back toward 2 m |

Precompute an effective start diopter for each cue when preparing the shot. Evaluate the preceding segment at the new cue time, using its own effective start and the existing smootherstep. Store that result as the next start. Keep binary search for playback and avoid dependence on the previous rendered frame. This fixes position continuity. If frequent reversals still look distracting, compare a short-turn hold against the continuous version.

Add a regression in [the effects tests](../../tests/soundstage_effects.test.mjs#L526) for this example, three consecutive interruptions, repeated timestamps and out-of-order seeks. Require less than 0.001 diopter difference across a 0.2 ms window around the switch, unchanged isolated pulls and identical results on seeks.

Separately, verify the selected person. The backend takes the nearest N people before applying speaker pan or first-speaking order. A silent foreground extra can displace a speaking actor. Offer per-shot speaker-to-region overrides and a preview of the chosen masks. Skip uncertain automatic switches when the mapping is ambiguous.

## 2. Give focus and camera motion separate controls

In a JS probe with two region centres at x = 0.2 and 0.8, an authored rack pull changed subject_uv.x from 0.2 to 0.8. The shader keeps the depth pivot fixed at subjectZ, but uses [subjectUv for framing](../../h3_ui/soundstage/page/effects_shaders.js#L655), radial displacement and some light anchors. Thus a focus change can also steer a concurrent zoom or an unanchored effect. A static shot without those inputs need not move.

Keep the shot's original subject centre for ordinary rack focus. Carry the selected focus centre separately. Retain tracking for dolly_focus, which [existing tests explicitly expect](../../tests/soundstage_effects.test.mjs#L953), and preserve legacy behavior for saved stacks. Test by freezing camera parameters at a non-unit zoom and varying only the focus time. Compare the cached UV and depth buffers, since the final RGB should change.

For **3D Look**, first compare an anchored effect against a feature on the same depth plane. [The still](../../h3_ui/soundstage/page/effects_shaders.js#L706) and [procedural planes](../../h3_ui/soundstage/page/effects_shaders.js#L930) use different orbit gains, aspect compensation and displacement limits. At unit strength and focal gain, pure horizontal orbit of 1 and relative inverse depth of 0.5, the uncapped gain difference alone amounts to 1.63 px at 1920 px width. This is a calculation, not a measured render error. Share projection math for attached effects if the test shows drift. Keep artistic offsets for free-floating particles.

## 3. Reveal a better background

Start with a portrait against a tiled wall and a foreground railing over text. Sweep left, right and diagonally, then reverse. Capture the raw depth, refined depth, background, disocclusion mask and final output at matching times.

1. Estimate the reveal width from the maximum supported camera shift times the local normalized inverse-depth jump. Include manual pointer travel and a small edge margin. Restrict the repair mask to the hidden side of high-confidence foreground boundaries.
2. In an offline experiment, fill the masked RGB once. Extend **background depth** from the far side separately. Preserve the foreground matte and keep the original still untouched. Reject inconsistent depth or low-confidence fills and fall back to the current GPU path.
3. Cache by still, depth, masks, travel envelope and fill version. Feed the result through the existing background lookup, respecting its [packed inverse-depth alpha](../../h3_ui/soundstage/page/effects_shaders.js#L4290). A full RGBA8 plate costs about 7.9 MiB at 1080p or 31.6 MiB at 4K before mipmaps. Reuse the existing slot where possible.
4. Compare against the current fill at **identical travel**. Only widen motion after checking face contours, edge flicker, repeated patterns and invented text. For signage, use an artist-provided plate or reduce travel. Multiple overlapping fences may need more than two surfaces.

## 4. Improve lens quality selectively

[fsLens](../../h3_ui/soundstage/page/effects_shaders.js#L3738) probes eight locations for nearby foreground blur and gathers up to 32 samples plus edge corrections at normal sizes. A thin strand can fall between probes. Peak radius is 15 px at 1920 width and capped at 18 px at 3840 width. A 4K image downsampled to 1080p therefore has at most 9 px of effective blur versus 15 px natively, assuming the same normalized CoC and landscape framing.

First compare matched 1080p and 4K exports with a point light behind hair. Decide whether to preserve relative blur diameter across exports. If so, expose a shot-level aperture multiplier independent of pull timing and keep an explicit performance cap. The current scene-normalized curve is an artistic control, so avoid labelling it with physical f-stops.

For large blur, prototype tile min/max signed CoC, dilation by actual reach, separate half-resolution near/far gathers and full-resolution composition. Preserve small-radius detail and the current lightweight path. Test against bright pin lights, dark shoulders, letterbox bars and slowly moving thin edges. Measure the extra passes and memory on an integrated GPU before switching defaults.

## Open-source shortlist

| Reference | Useful experiment | Integration boundary |
|---|---|---|
| [AMD FidelityFX Depth of Field](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/depth-of-field/) | Tile dilation, classification and mixed-resolution composition | Prototype the algorithm in WGSL. Soundstage already generates signed CoC. Check sign conventions and radius units before comparing. |
| [3D Photo Inpainting](https://github.com/vt-vl-lab/3d-photo-inpainting) | Compare layered color **and depth** completion on a railing | Use as an offline reference for hidden surfaces. Review the [component notices](https://github.com/vt-vl-lab/3d-photo-inpainting/blob/master/LICENSE) and model terms before reuse. |
| [LaMa](https://github.com/advimman/lama) | Fill background RGB behind a SAM silhouette once per still | [Apache-2.0 repository](https://github.com/advimman/lama/blob/main/LICENSE). Check the chosen checkpoint separately. Supply depth and masks in Soundstage. |
| [DepthFlow](https://github.com/BrokenSource/DepthFlow) | Compare camera paths and perceived depth on identical source art | Use as a standalone visual benchmark. The project lists AGPL-3.0. Review licensing before incorporating code. |

## Verification baseline

The focused Node run passed 9/9. Running the whole effects test file passed 49/51. The two failures concerned a prompt assertion for “baked lighting” and a transform mock missing scaleSelf. No production code changed during this review.

~~~sh
node --test --test-name-pattern="focus|parallax|3D Look|optical DoF" tests/soundstage_effects.test.mjs
~~~

Extend the [browser probes](../../tests/browser_soundstage_effects.py#L461) with a reversible camera path, fast dialogue and a synthetic foreground with known hidden background. Record silhouette error against ground truth, frame-to-frame edge shimmer, focus sharpness at each target, cold preparation time and warm p95 frame time. Compare preview and export at matching timestamps with pointer motion disabled. Check static cache reuse, crossfades, Focus off and missing depth. These browser comparisons are proposed work.
