# SPDX-License-Identifier: Apache-2.0
"""Viggle Remake on ComfyUI's built-in MiniMax H3 support.

Stock ComfyUI already runs the MiniMax-H3 transformer, both VAEs and the Qwen3-VL conditioner. These nodes add the
three things Viggle Remake does differently, each written to reproduce `inference/sample.py`:

RemakeConditioning   the source clip as <Video 1>, each image as <Picture N> and, with `pins`, also as a keyframe at
                     that real frame of the output; a text-only presentation; the source soundtrack held as the
                     clean target audio for the whole denoise
RemakeKeyframeUntil  drops the keyframes once sigma falls below `keyframe_until` (0.9 = the last two of six forwards)
RemakeNoise          draws the starting noise in the reference script's order, so a seed gives the same video

Load the LoRA with the stock LoraLoaderBypassModelOnly. LoraLoaderModelOnly merges it into the bf16 weights,
where rounding drops part of the update and the output comes out softer.
"""

import torch

import comfy.audio
import comfy.ldm.minimax.model
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.utils
import node_helpers

FPS, AUDIO_SR, AUDIO_LATENT_FPS = 24, 32000, 40


def lanczos(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)


def cover(image, width, height):
    # scale to cover the canvas, then centre-crop with (src - dst) // 2
    h, w = image.shape[1], image.shape[2]
    s = max(width / w, height / h)
    sw, sh = max(width, round(w * s)), max(height, round(h * s))
    left, top = (sw - width) // 2, (sh - height) // 2
    return lanczos(image, sw, sh)[:, top:top + height, left:left + width]


def stamps(nf):
    # the conditioner's 2 fps block labels for an nf-frame clip: every 12th frame, merged in pairs, each pair
    # labelled with its mean time ("%.1f" rounds half to even, so the first block is <0.2 seconds>)
    idx, cursor = [], 0.0
    while round(cursor) < nf:
        if not idx or round(cursor) > idx[-1]:
            idx.append(round(cursor))
        cursor += FPS / 2
    t = [i / 2 for i in range(len(idx))]
    t += t[-1:] * (len(t) % 2)
    return [(t[i] + t[i + 1]) / 2 for i in range(0, len(t), 2)]


class RemakeConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "source": ("IMAGE", {"tooltip": "The source clip's frames, at 24 fps. Supplies motion, camera, framing "
                                                "and everything the prompt does not change."}),
                "prompt": ("STRING", {"multiline": True, "tooltip": "The six-section prompt, used verbatim."}),
                "ref_1": ("IMAGE", {"tooltip": "<Picture 1>: usually a frame of the source painted in an image editor."}),
                "pins": ("STRING", {"default": "", "tooltip": "Optional: one output frame per reference image, e.g. "
                                                              "'12, 190'. Each reference is then pinned as a keyframe "
                                                              "at that frame for the first part of the denoise."}),
                "frames": ("INT", {"default": 124, "min": 90, "max": 1433, "step": 17,
                                   "tooltip": "Output length at 24 fps, 17n+5 (over 345 frames uses sequential context windows)."}),
                "short_edge": ("INT", {"default": 480, "min": 480, "max": 736, "step": 32,
                                       "tooltip": "480 (832x480 for 16:9) or 736 (1280x736)."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The soundtrack kept in the output, usually the source's own. "
                                               "Silence when not connected."}),
                "ref_2": ("IMAGE",),
                "ref_3": ("IMAGE",),
                "ref_4": ("IMAGE",),
                "timestamp_frames": ("INT", {"default": 0, "min": 0, "max": 1433, "step": 1,
                                             "tooltip": "Optional: emit <Video 1> timestamp tokens for this frame length "
                                                        "(used with MiniMaxH3ContextWindows so timestamps match each sliced window; "
                                                        "0 uses the full output length)."}),
                "refinement_timestamp_frames": ("INT", {"default": 0, "min": 0, "max": 1433,
                                                       "tooltip": "Timestamp length for refinement. Zero reuses the first pass."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "CONDITIONING")
    RETURN_NAMES = ("positive", "latent", "refinement_positive")
    FUNCTION = "run"
    CATEGORY = "Viggle Remake"

    def run(self, clip, vae, audio_vae, source, prompt, ref_1, pins, frames, short_edge,
            audio=None, ref_2=None, ref_3=None, ref_4=None, timestamp_frames=0, refinement_timestamp_frames=0):
        nf, se = frames, short_edge
        refs = [r[:1, ..., :3] for r in (ref_1, ref_2, ref_3, ref_4) if r is not None]
        # Local change: "-" leaves that reference unpinned.
        pins = [None if p == "-" else int(p) for p in pins.replace(",", " ").split()]
        assert (nf - 5) % 17 == 0, f"frames must be 17n+5, got {nf}"
        assert len(pins) in (0, len(refs)), f"give one pin per reference image or none: {len(pins)} pins, {len(refs)} refs"
        assert all(p is None or 0 <= p < nf for p in pins), f"pins must be in [0, {nf})"

        # the source on its canvas: as is when its short edge is short_edge and both sides are multiples of 32,
        # otherwise cover-cropped onto the 16:9-class canvas (832x480, 1280x736)
        source = source[..., :3]
        h, w = source.shape[1], source.shape[2]
        if min(h, w) != se or h % 32 or w % 32:
            long = se * 16 // 9 // 32 * 32
            w, h = (long, se) if w >= h else (se, long)
            source = comfy.utils.common_upscale(source.movedim(-1, 1), w, h, "bicubic", "center").movedim(1, -1)
        source = source[:nf]
        assert source.shape[0] == nf, f"the source has {source.shape[0]} frames, {nf} needed"

        # text only: one label per 2 fps block of the source, one per reference, then the prompt, each tokenized on its own
        # Local change: when sampling a long clip via context windows, match timestamps to the sliced window length.
        stamp_frames = int(timestamp_frames) if timestamp_frames and int(timestamp_frames) > 0 else nf
        def encode_text(length):
            segments = ["<Video 1>: ", *["<%.1f seconds>" % s for s in stamps(length)],
                        *["<Picture %d>: " % (i + 1) for i in range(len(refs))], prompt]
            tokens = {"qwen3vl_32b": [[t for s in segments for t in clip.tokenize(s)["qwen3vl_32b"][0]]]}
            return clip.encode_from_tokens_scheduled(tokens)

        positive = encode_text(stamp_frames)
        refinement = None
        if refinement_timestamp_frames and refinement_timestamp_frames != stamp_frames:
            refinement = encode_text(refinement_timestamp_frames)

        # references: the source, then the images at their own short_edge (rounded to 32, no area cap)
        z = vae.encode(source)
        blocks = [{"kind": "video", "latent_t": z.shape[2], "latent_h": h // 16, "latent_w": w // 16,
                   "ref_audio_t": 0, "latent": z, "audio_latent": None}]
        for r in refs:
            rh, rw = r.shape[1], r.shape[2]
            th = max(32, round(rh * se / min(rh, rw) / 32) * 32)
            tw = max(32, round(rw * se / min(rh, rw) / 32) * 32)
            r = r if (rh, rw) == (th, tw) else lanczos(r, tw, th)
            blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": vae.encode(r)})

        # keyframes on the output canvas: the first stretched, the rest cover-cropped
        keyframes = []
        for i, (r, p) in enumerate(zip(refs, pins)):
            if p is None:
                continue
            if (r.shape[1], r.shape[2]) != (h, w):
                r = lanczos(r, w, h) if i == 0 else cover(r, w, h)
            keyframes.append({"resolved_frame_index": p, "latent": vae.encode(r)})
        values = {"minimax_refs": blocks, "minimax_keyframes": keyframes} if keyframes else {"minimax_refs": blocks}
        positive = node_helpers.conditioning_set_values(positive, values)
        refinement = positive if refinement is None else node_helpers.conditioning_set_values(refinement, values)

        # the soundtrack as clean target audio: nf/24 s, padded to (nf+1)/24 s, encoded, cut to the target's length
        n = round((nf + 1) / FPS * AUDIO_SR)
        wav = torch.zeros(2, n)
        if audio is not None:
            wav, sr = audio["waveform"][0].float(), audio["sample_rate"]
            wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav[:2]
            wav = wav[:, :round(nf / FPS * sr)]
            wav = comfy.audio.resample(wav, sr, AUDIO_SR) if sr != AUDIO_SR else wav
        wav = torch.nn.functional.pad(wav, (0, max(0, n - wav.shape[1])))[:, :n]
        # zero-pad to whole 800-sample latent frames ourselves: VAE.encode would centre-crop instead, shifting the
        # track by up to 400 samples, which moves the latents as far as a different clip would
        wav = torch.nn.functional.pad(wav, (0, -n % 800))
        za = audio_vae.encode(wav[None].movedim(1, -1))[..., :round(nf / FPS * AUDIO_LATENT_FPS)]

        # the target: video to generate, audio held clean (noise_mask 0)
        video = torch.zeros(1, 24, (nf - 5) // 17 * 5 + 2, h // 16, w // 16)
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, za)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((torch.ones_like(video), torch.zeros_like(za)))}
        return (positive, latent, refinement)


class RemakeKeyframeUntil:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "keyframe_until": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01,
                                         "tooltip": "The keyframes condition every forward whose sigma is at least this; "
                                                    "below it they are dropped and the references alone remain."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "Viggle Remake"

    def run(self, model, keyframe_until):
        def release(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
            p = minimax_payload or {}
            if p.get("keyframes") and float(timestep.flatten()[0]) / 1000 < keyframe_until:
                refs = p.get("refs") or []
                # Observers read the layout, and Spectrum's own rebuild of a missing one passes an argument
                # PackedLayout does not take, so build what the native forward would: the same patch-padded signature.
                video, audio = x[0], x[1]
                t, h, w = (-(-size // patch) * patch for size, patch in zip(video.shape[-3:], executor.class_obj.patch_size))
                layout = comfy.ldm.minimax.model.PackedLayout(context.shape[1], t, h, w, audio.shape[-1], refs=refs)
                minimax_payload = dict(p, keyframes=None, layout=layout,
                                       cond_video_latents=[r["latent"] for r in refs if "latent" in r],
                                       cond_audio_latents=[r["audio_latent"] for r in refs if r.get("audio_latent") is not None])
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

        m = model.clone()
        wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        key = "viggle_remake_keyframe_until"
        m.add_wrapper_with_key(wrapper_type, key, release)
        # Resolve conditioning before Spectrum (and other layout observers).
        # Otherwise they cache the keyframe layout while the native forward
        # receives fewer tokens, or forecast without running release at all.
        # ModelPatcher holds them in .wrappers; the sampler merges them, in this order, at run time.
        m.wrappers[wrapper_type] = {
            key: [release],
            **{name: callbacks for name, callbacks in m.wrappers[wrapper_type].items() if name != key},
        }
        return (m,)


class Noise:
    def __init__(self, seed, skip):
        self.seed, self.skip = seed, skip

    def generate_noise(self, input_latent):
        g = torch.Generator().manual_seed(self.seed)
        for shape in self.skip:
            torch.randn(shape, generator=g)
        return comfy.nested_tensor.NestedTensor([torch.randn(t.shape, generator=g) for t in input_latent["samples"].unbind()])


class RemakeNoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }}

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "run"
    CATEGORY = "Viggle Remake"

    def run(self, positive, seed):
        # one CPU generator, drawn once per reference and keyframe latent before the target's noise
        c = positive[0][1]
        skip = [b["latent"].shape for b in c.get("minimax_refs", []) + c.get("minimax_keyframes", []) if "latent" in b]
        return (Noise(seed, skip),)


NODE_CLASS_MAPPINGS = {"RemakeConditioning": RemakeConditioning, "RemakeKeyframeUntil": RemakeKeyframeUntil,
                       "RemakeNoise": RemakeNoise}
NODE_DISPLAY_NAME_MAPPINGS = {"RemakeConditioning": "Viggle Remake Conditioning",
                              "RemakeKeyframeUntil": "Viggle Remake Keyframe Until",
                              "RemakeNoise": "Viggle Remake Noise"}
