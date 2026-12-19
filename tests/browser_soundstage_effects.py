"""Focused browser smoke for clock-driven Illustrate effects, using local fake images."""
import base64
import json
from io import BytesIO
from math import ceil
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from unittest.mock import patch
import wave

from PIL import Image
from PIL import ImageDraw
from PIL import ImageStat
from playwright.sync_api import expect, sync_playwright
import uvicorn

from h3_app.soundstage.visuals import FPS, Shot, render_video
from h3_ui.soundstage import effects_export
from tests.test_soundstage_page_video import API, NAME, PLAN, SoundstagePageVideoTests


def check_webgpu_composite(page):
    sizes = page.evaluate("""async () => {
      const {probeWebGPU, renderWebGPU, ATMO_IDS, LIGHT_IDS} = await import('/soundstage/effects_webgpu.js');
      await probeWebGPU(undefined, {layers: true});
      const host = document.createElement('canvas');
      const probe = document.createElement('div');
      probe.id = 'composite-probe';
      probe.style = 'position: fixed; top: 0; left: 0; z-index: 9999; width: 160px; height: 90px';
      probe.append(host);
      document.body.append(probe);
      async function still(color) {
        const source = document.createElement('canvas');
        source.width = 160;
        source.height = 90;
        const context = source.getContext('2d');
        context.fillStyle = color;
        context.fillRect(0, 0, 160, 90);
        const image = new Image();
        image.src = source.toDataURL();
        await image.decode();
        return image;
      }
      const back = await still('#f00'), front = await still('#0f0');
      renderWebGPU(host, ATMO_IDS.snow, 0, 1, 160, 90, {stillBack: back});
      const canvas = probe.querySelector('.still-effects-gpu');
      const overlay = canvas.width;
      renderWebGPU(host, 0, LIGHT_IDS.flash, 1, 160, 90, {
        stillBack: back, stillFront: front, fading: true, fadeMix: 0.5,
        backLightId: LIGHT_IDS.vignette, cueElapsed: 1,
      });
      return [overlay, canvas.width];
    }""")
    # Both live passes cap the 2x device scale at 1.5x.
    assert sizes == [240, 240], sizes
    frame = Image.open(BytesIO(page.locator("#composite-probe").screenshot())).convert("RGB")
    red, green, blue = frame.getpixel((4, 4))
    assert red < green - 15 and 180 <= green <= 196 and blue == 0, (red, green, blue)
    page.locator("#composite-probe").evaluate("node => node.remove()")


def _encode_split_depth_png(size=(160, 90), z_left=1.5, z_right=25.0):
    img = Image.new("RGB", size)
    inv_min, inv_max = 0.0, 1.0 / 1.2
    half_w = size[0] // 2

    def pack(z):
        u = max(0.0, min(1.0, ((1.0 / z) - inv_min) / (inv_max - inv_min)))
        q = int(round(u * 65535.0))
        return (q >> 8, q & 0xFF, 0)

    px_left, px_right = pack(z_left), pack(z_right)
    pixels = [px_left if x < half_w else px_right for _y in range(size[1]) for x in range(size[0])]
    img.putdata(pixels)
    return img, {
        "inv_min": inv_min, "inv_max": inv_max, "width": size[0], "height": size[1],
        "f_px": float(max(size) * 1.1), "depth_strength": 1.0, "parallax_scale": 1.0,
        "z_p10": z_left, "z_p25": z_left, "z_p50": 4.0, "z_p90": z_right,
        "subject_z": z_left, "subject_uv": [0.25, 0.5], "rack_start_z": z_right,
        "warm_anchor": {"u": 0.5, "v": 0.5, "z": 3.0, "strength": 0.5},
        "sky_dir": {"u": 0.5, "v": 0.1},
    }


def _to_data_url(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _row_contrast(rgb_img, x0, x1, y):
    vals = [sum(rgb_img.getpixel((x, y))) / 3.0 for x in range(x0, x1)]
    return sum(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)) / max(1, len(vals) - 1)


def check_packed_layer_focus(page):
    size = (160, 90)
    depth, meta = _encode_split_depth_png(size, z_left=1.5, z_right=25.0)
    stripes = Image.new("RGB", size)
    stripes.putdata([(235 if x // 3 % 2 else 20,) * 3 for _ in range(90) for x in range(160)])
    near = Image.new("RGBA", size)
    near.paste(stripes.crop((0, 0, 80, 90)))
    prop = Image.new("RGBA", size)
    ImageDraw.Draw(prop).rectangle((66, 24, 94, 66), fill="red")
    urls = list(map(_to_data_url, [depth, Image.new("RGB", size, (0, 255, 255)), stripes, near, prop]))
    for count in (2, 3):
        assert page.evaluate("""async ({urls, meta, count}) => {
          const {probeWebGPU, renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          await probeWebGPU(undefined, {layers: true});
          const [depth, packed, ...planes] = await Promise.all(urls.map(async src => {
            const img = new Image();
            img.src = src;
            await img.decode();
            return img;
          }));
          const host = document.createElement("canvas");
          const box = document.createElement("div");
          box.id = "packed-probe";
          box.style = "position:fixed;top:0;left:0;z-index:9999;width:160px;height:90px";
          box.append(host);
          document.body.append(box);
          const layers = planes.slice(0, count).map(img => ({
            img, src: img.src, dMin: 0, dMax: 1,
          }));
          return renderWebGPULayers(host, [], 0, 160, 90, {
            stillBack: packed, depthImage: depth, depthMeta: {...meta, focus_z: 1.5},
            depthLayers: {depthImg: packed, depthSrc: packed.src, key: String(count), layers},
          });
        }""", {"urls": urls, "meta": meta, "count": count})
        box = page.locator("#packed-probe")
        frame = Image.open(BytesIO(box.screenshot())).convert("RGB")
        w, h = frame.size
        sharp = _row_contrast(frame, w // 8, w * 3 // 8, h // 2)
        soft = _row_contrast(frame, w * 5 // 8, w * 7 // 8, h // 2)
        assert sharp > soft + 8, (count, sharp, soft)
        if count == 3:
            red, green, _ = frame.getpixel((w // 2, h // 2))
            assert red > green + 100, (red, green)
        box.evaluate("box => box.remove()")


def check_webgpu_depth_and_layers(page):
    depth_img, depth_meta = _encode_split_depth_png((160, 90), z_left=1.5, z_right=25.0)
    dark_img = Image.new("RGB", (160, 90), (24, 24, 24))
    stripe_img = Image.new("RGB", (160, 90))
    stripe_img.putdata([
        ((235, 235, 235) if (x // 3) % 2 == 0 else (20, 20, 20))
        for _y in range(90) for x in range(160)
    ])
    left_mask = Image.new("RGBA", (160, 90), (0, 0, 0, 0))
    ImageDraw.Draw(left_mask).rectangle((0, 0, 79, 89), fill=(255, 255, 255, 255))

    urls = {
        "depth": _to_data_url(depth_img),
        "dark": _to_data_url(dark_img),
        "stripe": _to_data_url(stripe_img),
        "mask": _to_data_url(left_mask),
    }
    fog_meta = {**depth_meta, "subject_z": 3.2}
    page.evaluate("""async ({urls}) => {
      const {probeWebGPU} = await import('/soundstage/effects_webgpu.js');
      await probeWebGPU(undefined, {layers: true});
      const probe = document.createElement('div');
      probe.id = 'depth-probe';
      probe.style = 'position: fixed; top: 0; left: 0; z-index: 9999; width: 160px; height: 90px';
      const host = document.createElement('canvas');
      probe.append(host);
      document.body.append(probe);
      async function load(src) {
        const im = new Image();
        im.src = src;
        await im.decode();
        return im;
      }
      window.__depthProbe = {
        host,
        depth: await load(urls.depth),
        dark: await load(urls.dark),
        stripe: await load(urls.stripe),
        mask: await load(urls.mask),
      };
    }""", {"urls": urls})

    # 1) Volumetric Beer-Lambert fog: far right (25m) is noticeably brighter/foggier than near left (1.5m).
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, ATMO_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, ATMO_IDS.fog, 0, 1.5, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta,
      });
    })""", {"meta": fog_meta})
    fog_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    w, h = fog_frame.size
    left_luma = sum(sum(fog_frame.getpixel((x, y))) / 3.0 for x in range(w // 8, w * 3 // 8, 4) for y in range(h // 2, h * 7 // 8, 4))
    right_luma = sum(sum(fog_frame.getpixel((x, y))) / 3.0 for x in range(w * 5 // 8, w * 7 // 8, 4) for y in range(h // 2, h * 7 // 8, 4))
    assert right_luma > left_luma + 50, (left_luma, right_luma)

    def fog_probe(t, layers, cam=None):
        assert page.evaluate("""async ({meta, t, layers, cam}) => {
          const p = window.__depthProbe;
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPULayers(p.host, layers, t, 160, 90, {
            stillBack: p.dark, depthImage: p.depth, depthMeta: meta, cam,
          });
        }""", dict(meta=fog_meta, t=t, layers=layers, cam=cam))
        return Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")

    # A held frame must be stable. Seeking and camera changes start fresh.
    mist = [{"preset": "fog", "intensity": 0.9}]
    first = fog_probe(1.5, mist)
    accumulated = fog_probe(1.54, mist)
    assert accumulated.tobytes() == fog_probe(1.54, mist).tobytes()
    fog_probe(3, mist)
    fresh = fog_probe(1.54, mist)
    assert accumulated.tobytes() != fresh.tobytes()
    assert first.tobytes() == fog_probe(1.5, mist).tobytes()
    moved = {"scale": 1.04, "tx": 1, "ty": 0}
    after_move = fog_probe(1.54, mist, moved)
    fog_probe(3, mist, moved)
    assert after_move.tobytes() == fog_probe(1.54, mist, moved).tobytes()

    # Small moves keep history, a seek to the same pose starts clean.
    pan = {"scale": 1.043, "tx": 1.25, "ty": 0}
    tracked = fog_probe(1.58, mist, pan)
    assert tracked.tobytes() == fog_probe(1.58, mist, pan).tobytes()
    fog_probe(3, mist, pan)
    assert tracked.tobytes() != fog_probe(1.58, mist, pan).tobytes()

    # A lamp in a separate pass should tint the scattering in the fog.
    def lamp_red(layers):
        lamp = {"preset": "warm_glow", "anchor": [0.75, 0.7], "color": "#ff4000"}
        frame = fog_probe(2, [lamp, *layers])
        r, _, b = ImageStat.Stat(frame.crop((w*7//10, h*6//10, w*8//10, h*8//10))).mean
        return r - b

    assert lamp_red(mist) > lamp_red([]) + 10

    # An interior sun should cast shafts downward, leaving only a smooth glow
    # above it. Compare mirrored strips away from the bright central core.
    assert page.evaluate("""() => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [{preset: 'sunbeams', mode: 'full_frame', intensity: 1, anchor: [0.5, 0.54]}];
      return renderWebGPULayers(p.host, layers, 1.5, 160, 90, {stillBack: p.dark, layers});
    })""")
    beams = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    upper = beams.crop((w // 3, h // 8, 2 * w // 3, h // 3))
    lower = beams.crop((w // 3, h - h // 3, 2 * w // 3, h - h // 8))
    glow = ImageStat.Stat(upper.convert("L"))
    shafts = ImageStat.Stat(lower.convert("L"))
    assert shafts.mean[0] > glow.mean[0] + 3, (glow.mean, shafts.mean)
    assert glow.stddev[0] < 3 and shafts.stddev[0] > 6, (glow.stddev, shafts.stddev)

    # 2) Optical thin-lens rack_focus: focus near left (blur=0) keeps left stripes sharper; blur=1 flips focus to far right.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: p.stripe, depthImage: p.depth, depthMeta: meta, rackActive: true,
        cam: {tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0},
      });
    })""", {"meta": depth_meta})
    near_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    near_left_c = _row_contrast(near_frame, w // 6, w * 2 // 5, h // 2)
    near_right_c = _row_contrast(near_frame, w * 3 // 5, w * 5 // 6, h // 2)
    assert near_left_c > near_right_c + 15, (near_left_c, near_right_c)

    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 0.05, 160, 90, {
        stillBack: p.stripe, depthImage: p.depth, depthMeta: meta, rackActive: true,
        cam: {tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 1.0},
      });
    })""", {"meta": depth_meta})
    far_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    far_left_c = _row_contrast(far_frame, w // 6, w * 2 // 5, h // 2)
    far_right_c = _row_contrast(far_frame, w * 3 // 5, w * 5 // 6, h // 2)
    assert far_right_c > far_left_c + 15, (far_left_c, far_right_c)

    # A speaker cue alone must focus the far stripes without moving the camera pivot.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: p.stripe, depthImage: p.depth, depthMeta: {...meta, focus_z: 25},
      });
    })""", {"meta": depth_meta})
    cue_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert (_row_contrast(cue_frame, w * 3 // 5, w * 5 // 6, h // 2)
            > _row_contrast(cue_frame, w // 6, w * 2 // 5, h // 2) + 15)

    # Exercise the focused base, half-size fields and scratch reuse on
    # both sides of a dissolve. A seek must reproduce the same sharp plane.
    def focused_volume(z, fading=False):
        assert page.evaluate("""async ({meta, fading}) => {
          const p = window.__depthProbe;
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          const layers = [{preset: 'fog'}, {preset: 'smoke', intensity: 0.45}];
          return renderWebGPULayers(p.host, layers, 1.2, 160, 90, {
            stillBack: fading ? p.dark : p.stripe, stillFront: p.stripe,
            depthImage: p.depth, depthMeta: meta, fading, fadeMix: 0.5,
            backDepthImage: p.depth, backDepthMeta: {...meta, focus_z: 3},
            backLayers: [{preset: 'smoke'}, {preset: 'warm_glow'}],
          });
        }""", {"meta": {**depth_meta, "focus_z": z}, "fading": fading})
        return Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")

    focused_near = focused_volume(1.5)
    mixed = focused_volume(25, fading=True)
    focused_far = focused_volume(25)
    assert focused_volume(1.5).tobytes() == focused_near.tobytes()
    # Compare each strip against itself. The distant strip has heavier
    # atmospheric attenuation even when the lens is focused on it.
    for sharp, soft, x0, x1 in (
        (focused_near, focused_far, w // 6, w * 2 // 5),
        (focused_far, focused_near, w * 3 // 5, w * 5 // 6),
    ):
        sharp_contrast = _row_contrast(sharp, x0, x1, h // 2)
        soft_contrast = _row_contrast(soft, x0, x1, h // 2)
        assert sharp_contrast > soft_contrast + 8, (sharp_contrast, soft_contrast)
    assert mixed.tobytes() not in (focused_near.tobytes(), focused_far.tobytes())

    # A single bright line should soften in place without displaced replicas.
    line = Image.new("RGB", (160, 90), (24, 24, 24))
    ImageDraw.Draw(line).rectangle((79, 0, 80, 89), fill=(235, 235, 235))
    assert page.evaluate("""async url => {
      const p = window.__depthProbe;
      const still = new Image();
      still.src = url;
      await still.decode();
      const {renderWebGPU} = await import('/soundstage/effects_webgpu.js');
      return renderWebGPU(p.host, 0, 0, 0, 160, 90, {
        stillBack: still, rackActive: true, cam: {scale: 1, blur: 1},
      });
    }""", _to_data_url(line))
    soft = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("L")
    profile = [ImageStat.Stat(soft.crop((x, 0, x + 1, h))).mean[0] for x in range(w)]
    assert 60 < max(profile) < 210, max(profile)
    assert max(profile[:w // 2 - 8] + profile[w // 2 + 8:]) < 28
    assert abs(profile[w // 2 - 3] - profile[w // 2 + 2]) < 5

    # Scanlines must produce alternating brightness even at exact pixel centers.
    assert page.evaluate("""() => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, LIGHT_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, LIGHT_IDS.scanlines, 0, 160, 90, {stillBack: p.stripe});
    })""")
    crt = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("L")
    rows = [ImageStat.Stat(crt.crop((w // 4, y, 3 * w // 4, y + 1))).mean[0]
            for y in range(h // 4, h // 4 + 6)]
    assert max(rows) - min(rows) > 1.5, rows

    # Reuse the base across overlay clocks, then force a second layer to
    # overwrite it. Returning to the same shot must recover the clean still.
    def render_stack(presets, t=1.0, source="stripe"):
        assert page.evaluate("""async ({presets, t, source}) => {
          const p = window.__depthProbe;
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPULayers(p.host, presets, t, 160, 90, {stillBack: p[source]});
        }""", {"presets": presets, "t": t, "source": source})
        return page.locator("#depth-probe").screenshot()

    clean = render_stack([])
    assert render_stack([{"preset": "dream_bloom", "intensity": 0}]) == clean
    assert render_stack([{"preset": "dream_bloom", "mode": "inside"}]) == clean
    assert render_stack([{"preset": "fog"}], 2) != render_stack([{"preset": "fog"}], 4)
    assert render_stack([{"preset": "fog"}, {"preset": "rain"}]) != clean
    assert render_stack([]) == clean
    assert render_stack([], source="dark") != clean
    assert render_stack([]) == clean

    # A reflected ray from the near water crosses the blue wall below the red skyline.
    # With a flat depth map there is no crossing and the shoreline mirror sees red.
    shore = Image.new("RGB", (160, 90), (16, 16, 16))
    ImageDraw.Draw(shore).rectangle((0, 0, 159, 37), fill=(230, 15, 15))
    ImageDraw.Draw(shore).rectangle((0, 38, 159, 61), fill=(15, 15, 230))
    ramp, water_meta = _encode_split_depth_png(z_left=2, z_right=4)
    flat = Image.new("RGB", ramp.size, ramp.getpixel((0, 0)))
    for y in range(90):
        z = 4 if y < 62 else max(1.3, 68 / (y - 45))
        q = round(65535 * 1.2 / z)
        ImageDraw.Draw(ramp).line((0, y, 159, y), fill=(q >> 8, q & 255, 0))

    def water_color(depth):
        assert page.evaluate("""async ({still, depth, meta}) => {
          const load = async src => { const img = new Image(); img.src = src; await img.decode(); return img; };
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPULayers(window.__depthProbe.host,
            [{preset: 'water_reflection', mode: 'full_frame'}], 1, 160, 90,
            {stillBack: await load(still), depthImage: await load(depth), depthMeta: meta});
        }""", {"still": _to_data_url(shore), "depth": _to_data_url(depth), "meta": water_meta})
        frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
        return ImageStat.Stat(frame.crop((w*3//8, h*87//100, w*5//8, h*93//100))).mean

    mirror = water_color(flat)
    traced = water_color(ramp)
    assert traced[2] > mirror[2] + 5, (mirror, traced)

    # At mid-pan the two shots occupy opposite halves. Check both directions
    # to catch reflected copies, or an accidental full-frame dissolve.
    for index in (1, 2):
        assert page.evaluate("""async index => {
          const p = window.__depthProbe;
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPULayers(p.host, [], 1, 160, 90, {
            stillBack: p.dark, stillFront: p.stripe, fading: true,
            fadeMix: 0.5, transition: 'whip_pan', shotIndex: index,
          });
        }""", index)
        pan = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("L")
        left = ImageStat.Stat(pan.crop((0, 0, w // 3, h))).mean[0]
        right = ImageStat.Stat(pan.crop((2 * w // 3, 0, w, h))).mean[0]
        outgoing, incoming = (left, right) if index == 1 else (right, left)
        assert abs(outgoing - 24) < 1 and incoming > 100, (index, left, right)

    # 3) Unified SAM renderWebGPULayers: inside cold_tint on left + behind fog (region_depth_m=3.0).
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [
        {preset: 'cold_tint', mode: 'inside', intensity: 1, feather: 0, maskImages: [p.mask], maskUrls: ['left']},
        {preset: 'fog', mode: 'behind', intensity: 1, feather: 0, region_depth_m: 3.0, maskImages: [p.mask], maskUrls: ['left']},
        {preset: 'fog', mode: 'behind', intensity: 1, feather: 0, region_depth_m: 3.0, maskImages: [p.mask], maskUrls: ['left']},
      ];
      return renderWebGPULayers(p.host, layers, 1.5, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": fog_meta})
    layer_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    lr, _lg, lb = layer_frame.getpixel((w // 4, h // 2))
    rr, rg, rb = layer_frame.getpixel((w * 3 // 4, h * 3 // 4))
    assert lb > lr + 4, (lr, lb)
    assert (rr + rg + rb) / 3.0 > 28, (rr, rg, rb)

    # 4) Emissive screen presets (warm_glow + sunbeams) never darken bright highlights, and thunder-synced lightning respects cue time.
    bright_url = _to_data_url(Image.new("RGB", (160, 90), (235, 235, 235)))
    assert page.evaluate("""async ({brightUrl}) => {
      const {renderWebGPU, ATMO_IDS, LIGHT_IDS} = await import('/soundstage/effects_webgpu.js');
      const p = window.__depthProbe;
      const bright = new Image();
      bright.src = brightUrl;
      await bright.decode();
      p.bright = bright;
      return renderWebGPU(p.host, ATMO_IDS.sunbeams, LIGHT_IDS.warm_glow, 1.0, 160, 90, {stillBack: bright});
    }""", {"brightUrl": bright_url})
    bright_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    br, bg, bb = bright_frame.getpixel((w // 2, h // 2))
    assert br >= 234 and bg >= 234 and bb >= 234, (br, bg, bb)

    assert page.evaluate("""() => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, LIGHT_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, LIGHT_IDS.lightning, 0.12, 160, 90, {
        stillBack: p.dark, lightningCueElapsed: 99,
      });
    })""")
    pre_thunder = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert page.evaluate("""() => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, LIGHT_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, LIGHT_IDS.lightning, 1.8, 160, 90, {
        stillBack: p.dark, lightningCueElapsed: 0.05,
      });
    })""")
    on_thunder = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert sum(pre_thunder.getpixel((w // 2, h // 4))) < 90, pre_thunder.getpixel((w // 2, h // 4))
    assert sum(on_thunder.getpixel((w // 2, h // 4))) > 240, on_thunder.getpixel((w // 2, h // 4))

    # 5) Wavelength-selective underwater absorption: deep water (right, 25m) attenuates red far more than blue.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, ATMO_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, ATMO_IDS.underwater, 0, 1.0, 160, 90, {
        stillBack: p.bright, depthImage: p.depth, depthMeta: meta,
      });
    })""", {"meta": depth_meta})
    uw_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    uw_lr, _uw_lg, uw_lb = uw_frame.getpixel((w // 4, h // 2))
    uw_rr, _uw_rg, uw_rb = uw_frame.getpixel((w * 3 // 4, h // 2))
    assert (uw_rb - uw_rr) > (uw_lb - uw_lr) + 25, ((uw_lr, uw_lb), (uw_rr, uw_rb))

    # 6) Custom layer.anchor repositions warm_glow 3D relighting from left to right.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [{preset: 'warm_glow', mode: 'full_frame', intensity: 1, anchor: [0.18, 0.5]}];
      return renderWebGPULayers(p.host, layers, 1.0, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": depth_meta})
    left_anchor_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [{preset: 'warm_glow', mode: 'full_frame', intensity: 1, anchor: [0.82, 0.5]}];
      return renderWebGPULayers(p.host, layers, 1.0, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": depth_meta})
    right_anchor_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert left_anchor_frame.getpixel((w // 5, h // 2))[0] > left_anchor_frame.getpixel((w * 4 // 5, h // 2))[0] + 15
    assert right_anchor_frame.getpixel((w * 4 // 5, h // 2))[0] > right_anchor_frame.getpixel((w // 5, h // 2))[0] + 15

    # 7) Interactive 3D cursor light probe relights the hovered surface with depth-aware falloff.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta,
        pointer: {u: 0.22, v: 0.5, active: 1, mode: 1, parallaxX: -0.5, parallaxY: 0, depthZ: 1.5},
      });
    })""", {"meta": depth_meta})
    probe_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert probe_frame.getpixel((w // 5, h // 2))[0] > probe_frame.getpixel((w * 4 // 5, h // 2))[0] + 20

    # 8) 2.5D parallax over a sloped depth edge + dark character outline does not drag a dark shadow band across disoccluded background.
    edge_img = Image.new("RGB", (320, 180), (225, 225, 225))
    edge_px = edge_img.load()
    ramp_depth = Image.new("RGB", (320, 180))
    ramp_px = ramp_depth.load()
    near_q = 65535
    far_q = 0
    for y in range(180):
        for x in range(320):
            if x < 156:
                edge_px[x, y] = (70, 130, 210)
            elif x < 160:
                edge_px[x, y] = (12, 12, 16)  # crisp dark character outline at silhouette
            if x <= 156:
                q = near_q
            elif x >= 162:
                q = far_q
            else:
                q = int(near_q * (1.0 - (x - 156) / 6.0))
            ramp_px[x, y] = ((q >> 8) & 0xFF, q & 0xFF, 0)
    edge_url = _to_data_url(edge_img)
    ramp_depth_url = _to_data_url(ramp_depth)
    assert page.evaluate("""async ({edgeUrl, rampDepthUrl, meta}) => {
      const load = (src) => new Promise((ok, bad) => {
        const img = new Image(); img.onload = () => ok(img); img.onerror = bad; img.src = src;
      });
      const [edgeStill, rampDepth] = await Promise.all([load(edgeUrl), load(rampDepthUrl)]);
      const {renderWebGPU} = await import('/soundstage/effects_webgpu.js');
      const p = window.__depthProbe;
      p.edge = (plateImage) => renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        plateImage,
        stillBack: edgeStill, depthImage: rampDepth, depthMeta: meta,
        pointer: {u: 0.95, v: 0.5, active: 1, mode: 0, parallaxX: 1.0, parallaxY: 0, depthZ: 2.0},
      });
      return p.edge(null);
    }""", {"edgeUrl": edge_url, "rampDepthUrl": ramp_depth_url, "meta": depth_meta})
    parallax_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    pw, ph = parallax_frame.size
    mid_y = ph // 2
    dark_edge_pixels = sum(
        1 for x in range(pw // 3, pw * 2 // 3)
        if sum(parallax_frame.getpixel((x, mid_y))) / 3 < 55
    )
    assert dark_edge_pixels <= 4, f"expected crisp non-smeared silhouette edge, found {dark_edge_pixels} dark edge pixels"

    # Late-loading plates invalidate the same still's cached fill. A saturated
    # test plate must affect only the revealed strip and toggle off cleanly.
    assert page.evaluate("""async url => {
      const plate = new Image();
      plate.src = url;
      await plate.decode();
      return window.__depthProbe.edge(plate);
    }""", _to_data_url(Image.new("RGBA", (320, 180), (255, 0, 255, 255))))
    plated = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    changed = [x for x in range(pw) if plated.getpixel((x, mid_y))[1] + 10 < parallax_frame.getpixel((x, mid_y))[1]]
    assert changed and all(abs(x - pw / 2) < pw / 10 for x in changed), changed
    assert page.evaluate("() => window.__depthProbe.edge(null)")
    restored = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    assert restored.tobytes() == parallax_frame.tobytes()

    # Diagonal railing in front of horizontal waves. The plate supplies the
    # average water color but has lost the texture at its lower resolution.
    rail = Image.new("RGB", (640, 360))
    rail_depth = Image.new("RGB", rail.size)
    for y in range(360):
        edge = 320 + (y - 180) // 3
        wave = 230 if y % 24 < 12 else 70
        rail.paste((15, 15, 15), (0, y, edge, y + 1))
        rail.paste((180, wave, 200), (edge, y, 640, y + 1))
        rail_depth.paste((255, 255, 0), (0, y, edge, y + 1))
    assert page.evaluate("""async ({images, meta}) => {
      const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
      const [stillBack, depthImage, plateImage] = await Promise.all(images.map(async src => {
        const img = new Image(); img.src = src; await img.decode(); return img;
      }));
      return renderWebGPULayers(window.__depthProbe.host, [], 1, 160, 90, {
        stillBack, depthImage, plateImage, depthMeta: meta,
        pointer: {active: 1, mode: 0, parallaxX: 1, parallaxY: 0},
      });
    }""", {"images": [_to_data_url(img) for img in (
        rail, rail_depth, Image.new("RGBA", (128, 72), (180, 150, 200, 255)))], "meta": depth_meta})
    waves = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    errors = []
    for y in range(16, ph - 16):
        x0 = next(x for x in range(pw // 4, pw) if waves.getpixel((x, y))[0] > 135)
        reference = waves.getpixel((x0 + 16, y))[1]
        errors.extend(abs(waves.getpixel((x0 + dx, y))[1] - reference) for dx in range(1, 5))
    assert sum(errors) / len(errors) < 24, sum(errors) / len(errors)

    # Two SAM subjects share a deliberately flat depth map. Only independent
    # actor projection can move the near silhouette farther than the far one.
    # Include a thin hair strand whose depth was lost during estimation.
    actors = Image.new("RGB", (320, 180), (238, 210, 160))
    masks = []
    for x in (60, 205):
        matte = Image.new("L", actors.size)
        pen = ImageDraw.Draw(matte)
        pen.rectangle((x, 30, x + 43, 155), fill=255)
        pen.line((x - 15, 60, x, 60), fill=255, width=2)
        actors.paste((16, 20, 28), mask=matte)
        rgba = Image.new("RGBA", actors.size, "white")
        rgba.putalpha(matte)
        masks.append(_to_data_url(rgba))

    def load_actors(depth, mattes, key):
        page.evaluate("""async ({sources, meta, key}) => {
          const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
          const [stillBack, depthImage, plateImage, ...masks] = await Promise.all(sources.map(async src => {
            const image = new Image(); image.src = src; await image.decode(); return image;
          }));
          const p = window.__depthProbe;
          const regionAssets = masks.map((maskImage, i) => ({maskImage, role:'character',
            url:key + i, depth_m: i ? 4 : 1.25}));
          p.actors = ([direction, layerDiagnostic, useAI]) => {
            let status = null;
            const ok = renderWebGPULayers(p.host, [], 1, 160, 90, {
              stillBack, depthImage, depthMeta: meta, regionAssets, layerDiagnostic,
              plateImage: useAI ? plateImage : null,
              onLayerDiagnostic: (count, plate) => { status = [count, plate]; },
              pointer: {active: 1, mode: 0, parallaxX: direction, parallaxY: 0},
            });
            return [ok, status];
          };
        }""", {"meta": {**depth_meta, "subject_z": 10}, "key": key, "sources": [
            _to_data_url(actors), _to_data_url(depth),
            _to_data_url(Image.new("RGBA", actors.size, (238, 210, 160, 255))), *mattes,
        ]})

    load_actors(Image.new("RGB", actors.size, (12, 0, 0)), masks, "actor-")

    def actor_frame(direction, mode=0, ai=True):
        ok, status = page.evaluate("args => window.__depthProbe.actors(args)", [direction, mode, ai])
        assert ok and (not mode or status == [2, ai]), status
        return Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")

    left = actor_frame(1)
    right = actor_frame(-1)
    for frame, direction in ((left, 1), (right, -1)):
        mask = actor_frame(direction, 1)
        for y in (mid_y, ph // 3):
            mismatch = [x for x in range(15, pw - 15)
                        if (frame.getpixel((x, y))[0] < 110) != (mask.getpixel((x, y))[0] > 140)]
            assert len(mismatch) <= 3, (direction, y, mismatch)
    def starts(frame):
        return [next(x for x in range(start, start + pw // 2) if frame.getpixel((x, mid_y))[0] < 100)
                for start in (0, pw // 2)]
    a, b = starts(left), starts(right)
    assert b[0] - a[0] > b[1] - a[1] >= 1, (a, b)
    clean = actor_frame(1, 2)
    assert min(clean.getpixel((x, mid_y))[0] for x in range(15, pw - 15)) > 190
    reveal = actor_frame(1, 3)
    def middle_row(image):
        return (image.getpixel((x, mid_y)) for x in range(pw))

    assert any(g > 180 and b > 150 and r < 80 for r, g, b in middle_row(reveal))
    fallback = actor_frame(1, 3, False)
    assert any(r > 170 and g > 80 and b < 80 for r, g, b in middle_row(fallback))
    assert starts(actor_frame(1, 0, False)) == a
    assert actor_frame(1).tobytes() == left.tobytes()

    # Same missing SAM area on both figures. Only the left gap contains
    # a foreground prop. The right one sees through to the background.
    prop_depth = Image.new("RGB", actors.size, (12, 0, 0))
    incomplete = []
    for i, x in enumerate((60, 205)):
        m = Image.new("RGBA", actors.size)
        ImageDraw.Draw(m).rectangle((x, 30, x + 43, 155), fill="white")
        gap = (x + 16, 75, x + 27, 105)
        ImageDraw.Draw(m).rectangle(gap, fill=(0, 0, 0, 0))
        incomplete.append(_to_data_url(m))
        if i:
            ImageDraw.Draw(actors).rectangle(gap, fill=(238, 210, 160))
        else:
            ImageDraw.Draw(prop_depth).rectangle(gap, fill=(245, 0, 0))
        # One-pixel fringe missed by both segmentation and raw depth.
        ImageDraw.Draw(actors).line((x - 1, 70, x - 1, 120), fill=(16, 20, 28))
    load_actors(prop_depth, incomplete, "incomplete-")
    for direction in (1, -1):
        mask = actor_frame(direction, 1)
        final = actor_frame(direction)
        start, other = starts(final)
        for x, solid in ((start, True), (other, False)):
            center = x + round(pw * 22 / 320)
            assert (mask.getpixel((center, mid_y))[0] > 140) == solid
            assert (final.getpixel((center, mid_y))[0] < 110) == solid
        clean = actor_frame(direction, 2)
        assert min(pixel[0] for pixel in middle_row(clean)) > 190

    # 9) Wide 10px Depth Pro 2 ramp + wispy foreground fringe over a bright warm background
    #    inpaints clean background into the disoccluded gap without image sticking.
    hair_img = Image.new("RGB", (320, 180), (245, 205, 95))
    hair_px = hair_img.load()
    hair_depth = Image.new("RGB", (320, 180))
    hair_dpx = hair_depth.load()
    for y in range(180):
        for x in range(320):
            if x >= 170:
                hair_px[x, y] = (34, 24, 20)  # dark foreground subject on right
            elif x >= 166:
                hair_px[x, y] = (110, 82, 48)  # semi-transparent wispy fringe extending past core silhouette
            if x >= 176:
                q = near_q
            elif x <= 166:
                q = far_q
            else:
                q = int(near_q * ((x - 166) / 10.0))
            hair_dpx[x, y] = ((q >> 8) & 0xFF, q & 0xFF, 0)
    assert page.evaluate("""async ({hairUrl, hairDepthUrl, meta}) => {
      const load = (src) => new Promise((ok, bad) => {
        const img = new Image(); img.onload = () => ok(img); img.onerror = bad; img.src = src;
      });
      const [hairStill, hairDepth] = await Promise.all([load(hairUrl), load(hairDepthUrl)]);
      const {renderWebGPU} = await import('/soundstage/effects_webgpu.js');
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: hairStill, depthImage: hairDepth, depthMeta: meta,
        cam: {tx: 3.0, ty: 0, scale: 1.08, shake: 0, angle: 0, blur: 0},
        pointer: {u: 0.1, v: 0.5, active: 1, mode: 0, parallaxX: -1.0, parallaxY: 0, depthZ: 2.0},
      });
    }""", {"hairUrl": _to_data_url(hair_img), "hairDepthUrl": _to_data_url(hair_depth), "meta": depth_meta})
    hair_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    hw, hh = hair_frame.size
    hy = hh // 2
    # Locate the shifted dark subject edge and ensure the disoccluded strip immediately left of it stays clean warm gold.
    fg_start = next((x for x in range(hw // 3, hw) if sum(hair_frame.getpixel((x, hy))) / 3 < 70), hw)
    assert hw // 2 <= fg_start < hw - 10, f"expected shifted foreground subject, got fg_start={fg_start}"
    stuck_fringe_pixels = sum(
        1 for x in range(max(0, fg_start - 12), max(0, fg_start - 2))
        if hair_frame.getpixel((x, hy))[0] < 180 or hair_frame.getpixel((x, hy))[1] < 140
    )
    assert stuck_fringe_pixels == 0, f"expected clean inpainted background left of silhouette, found {stuck_fringe_pixels} stuck pixels"

    # 10) Rain respects depth map: far right (25m) accumulates noticeably more rain streaks & mist than near left (1.5m).
    def _half_means(img_rgb):
        iw, ih = img_rgb.size
        left_vals = [
            sum(img_rgb.getpixel((x, y))) / 3.0
            for x in range(iw // 10, iw * 4 // 10, 2)
            for y in range(ih // 10, ih * 9 // 10, 2)
        ]
        right_vals = [
            sum(img_rgb.getpixel((x, y))) / 3.0
            for x in range(iw * 6 // 10, iw * 9 // 10, 2)
            for y in range(ih // 10, ih * 9 // 10, 2)
        ]
        return sum(left_vals) / len(left_vals), sum(right_vals) / len(right_vals)

    rain_depth_left, rain_depth_right = 0.0, 0.0
    for ts in (0.7, 1.4, 2.1):
        assert page.evaluate("""({meta, t}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, ATMO_IDS}) => {
          const p = window.__depthProbe;
          return renderWebGPU(p.host, ATMO_IDS.rain, 0, t, 160, 90, {
            stillBack: p.dark, depthImage: p.depth, depthMeta: meta,
          });
        })""", {"meta": fog_meta, "t": ts})
        rf = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
        lm, rm = _half_means(rf)
        rain_depth_left += lm
        rain_depth_right += rm
    assert rain_depth_right > rain_depth_left + 12.0, (rain_depth_left, rain_depth_right)

    # 11) Rain respects SAM scene segments even when the depth map is flat far background (25m everywhere):
    #     a solid foreground segment ('person' at 1.5m) on the left cleanly occludes midground/far rain,
    #     while an opening segment ('window') does not block rain as a solid occluder.
    flat_far_depth, flat_far_meta = _encode_split_depth_png((160, 90), z_left=25.0, z_right=25.0)
    flat_far_meta = {**flat_far_meta, "z_p10": 1.5, "z_p25": 2.0, "z_p50": 5.0, "subject_z": 2.5}
    flat_far_url = _to_data_url(flat_far_depth)
    seg_left_sum, seg_right_sum = 0.0, 0.0
    for ts in (0.7, 1.4, 2.1):
        assert page.evaluate("""async ({meta, flatUrl, t}) => {
          const p = window.__depthProbe;
          if (!p.flatFar) {
            const im = new Image(); im.src = flatUrl; await im.decode(); p.flatFar = im;
          }
          const {renderWebGPU, ATMO_IDS} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPU(p.host, ATMO_IDS.rain, 0, t, 160, 90, {
            stillBack: p.dark,
            depthImage: p.flatFar,
            depthMeta: meta,
            regionAssets: [{url: 'seg-person-left', label: 'person', depth_m: 1.5, box: [0, 0, 0.5, 1], maskImage: p.mask}],
          });
        }""", {"meta": flat_far_meta, "flatUrl": flat_far_url, "t": ts})
        sf = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
        lm, rm = _half_means(sf)
        seg_left_sum += lm
        seg_right_sum += rm
    assert seg_right_sum > seg_left_sum + 10.0, (seg_left_sum, seg_right_sum)

    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, ATMO_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, ATMO_IDS.rain, 0, 1.4, 160, 90, {
        stillBack: p.dark,
        depthImage: p.flatFar,
        depthMeta: meta,
        regionAssets: [{url: 'seg-window-left', label: 'window', depth_m: 1.5, box: [0, 0, 0.5, 1], maskImage: p.mask}],
      });
    })""", {"meta": flat_far_meta})
    win_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    win_l, win_r = _half_means(win_frame)
    assert abs(win_l - win_r) < 12.0 and win_l > 26.0, (win_l, win_r)

    # 12) Rain in `behind` mode (left mask, region_depth_m=3.0) stays cleanly occluded on the masked left
    #     and falls behind on the right; `inside` mode on a flat glass plane (6.0m) still renders visible rain inside the mask.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [
        {preset: 'rain', mode: 'behind', intensity: 1, feather: 0, region_depth_m: 3.0, maskImages: [p.mask], maskUrls: ['left']},
      ];
      return renderWebGPULayers(p.host, layers, 1.4, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": fog_meta})
    behind_rain = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    br_l, br_r = _half_means(behind_rain)
    assert abs(br_l - 24.0) < 1.0, f"expected leak-free masked foreground in behind rain, got left luma {br_l}"
    assert br_r > br_l + 6.0, (br_l, br_r)

    flat_win_depth, flat_win_meta = _encode_split_depth_png((160, 90), z_left=6.0, z_right=6.0)
    flat_win_meta = {**flat_win_meta, "z_p10": 1.5, "z_p25": 2.5, "z_p50": 6.0, "subject_z": 2.5}
    assert page.evaluate("""async ({meta, winUrl}) => {
      const p = window.__depthProbe;
      const im = new Image(); im.src = winUrl; await im.decode();
      const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
      const layers = [
        {preset: 'rain', mode: 'inside', intensity: 1, feather: 0, region_depth_m: 6.0, maskImages: [p.mask], maskUrls: ['left']},
      ];
      return renderWebGPULayers(p.host, layers, 1.4, 160, 90, {
        stillBack: p.dark, depthImage: im, depthMeta: meta, layers,
      });
    }""", {"meta": flat_win_meta, "winUrl": _to_data_url(flat_win_depth)})
    inside_rain = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    ir_l, ir_r = _half_means(inside_rain)
    assert ir_l > ir_r + 5.0 and abs(ir_r - 24.0) < 1.0, (ir_l, ir_r)

    # 13) Refined atmosphere effects (snow, embers, smoke) respect depth occlusion & behind mode cleanly.
    for atmo_name in ("snow", "embers"):
        a_left, a_right = 0.0, 0.0
        for ts in (0.6, 1.5, 2.4):
            assert page.evaluate("""({meta, name, t}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, ATMO_IDS}) => {
              const p = window.__depthProbe;
              return renderWebGPU(p.host, ATMO_IDS[name], 0, t, 160, 90, {
                stillBack: p.dark, depthImage: p.depth, depthMeta: meta,
              });
            })""", {"meta": fog_meta, "name": atmo_name, "t": ts})
            af = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
            lm, rm = _half_means(af)
            a_left += lm
            a_right += rm
        assert a_right > a_left + 4.0, (atmo_name, a_left, a_right)

    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [
        {preset: 'smoke', mode: 'behind', intensity: 1, feather: 0, region_depth_m: 3.0, maskImages: [p.mask], maskUrls: ['left']},
      ];
      return renderWebGPULayers(p.host, layers, 1.5, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": fog_meta})
    behind_smoke = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    bs_l, bs_r = _half_means(behind_smoke)
    assert abs(bs_l - 24.0) < 1.0 and bs_r > bs_l + 6.0, (bs_l, bs_r)

    # Short and long sun rays share the same split-depth occluder.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPULayers}) => {
      const p = window.__depthProbe;
      const layers = [{preset: 'sunbeams', mode: 'full_frame', intensity: 1, anchor: [0.5, 0.1]}];
      return renderWebGPULayers(p.host, layers, 1.5, 160, 90, {
        stillBack: p.dark, depthImage: p.depth, depthMeta: meta, layers,
      });
    })""", {"meta": fog_meta})
    sun = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    near, far = _half_means(sun)
    assert far > near + 3, (near, far)

    # 14) 3D Cursor Light casts real dark shadows behind a SAM 3.1 solid 'person' segment (not just brightening).
    mid_gray_img = Image.new("RGB", (160, 90), (140, 140, 140))
    wall_depth, wall_meta = _encode_split_depth_png((160, 90), z_left=5.0, z_right=5.0)
    wall_meta = {**wall_meta, "z_p10": 2.0, "z_p25": 2.5, "z_p50": 4.2, "z_p90": 8.0, "subject_z": 2.0}
    pillar_mask = Image.new("RGBA", (160, 90), (0, 0, 0, 0))
    ImageDraw.Draw(pillar_mask).rectangle((67, 40, 90, 88), fill=(255, 255, 255, 255))

    def _box_mean(img_rgb, x0_f, x1_f, y0_f, y1_f):
        iw, ih = img_rgb.size
        vals = [
            sum(img_rgb.getpixel((x, y))) / 3.0
            for x in range(int(iw * x0_f), int(iw * x1_f), 2)
            for y in range(int(ih * y0_f), int(ih * y1_f), 2)
        ]
        return sum(vals) / max(1, len(vals))

    assert page.evaluate("""async ({grayUrl, wallUrl, pillarUrl, meta}) => {
      const load = (src) => new Promise((ok, bad) => {
        const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = src;
      });
      const p = window.__depthProbe;
      [p.midGray, p.wallDepth, p.pillarMask] = await Promise.all([load(grayUrl), load(wallUrl), load(pillarUrl)]);
      const {renderWebGPU} = await import('/soundstage/effects_webgpu.js');
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: p.midGray,
        depthImage: p.wallDepth,
        depthMeta: meta,
        regionAssets: [{url: 'seg-pillar-person', label: 'person', is_person: true, depth_m: 2.0, box: [0.42, 0.44, 0.56, 0.98], maskImage: p.pillarMask}],
        pointer: {u: 0.22, v: 0.62, active: 1, mode: 1, parallaxX: 0, parallaxY: 0, depthZ: 2.6},
      });
    }""", {
        "grayUrl": _to_data_url(mid_gray_img),
        "wallUrl": _to_data_url(wall_depth),
        "pillarUrl": _to_data_url(pillar_mask),
        "meta": wall_meta,
    })
    cursor_shadow_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    lit_left = _box_mean(cursor_shadow_frame, 0.16, 0.30, 0.50, 0.72)
    shadow_right = _box_mean(cursor_shadow_frame, 0.62, 0.78, 0.55, 0.78)
    unocc_top_right = _box_mean(cursor_shadow_frame, 0.62, 0.78, 0.04, 0.16)
    # Also render without the SAM occluder for an exact same-pixel cast-shadow comparison.
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, 0, 1.0, 160, 90, {
        stillBack: p.midGray,
        depthImage: p.wallDepth,
        depthMeta: meta,
        pointer: {u: 0.22, v: 0.62, active: 1, mode: 1, parallaxX: 0, parallaxY: 0, depthZ: 2.6},
      });
    })""", {"meta": wall_meta})
    cursor_unocc_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    no_seg_right = _box_mean(cursor_unocc_frame, 0.62, 0.78, 0.55, 0.78)
    assert lit_left > 148.0, f"expected lit left wall to brighten above 140 gray, got {lit_left}"
    assert shadow_right < 115.0, f"expected cast shadow behind SAM person to darken below base 140 gray, got {shadow_right}"
    assert no_seg_right > shadow_right + 30.0, (lit_left, shadow_right, no_seg_right, unocc_top_right)
    assert unocc_top_right > shadow_right + 16.0, (lit_left, shadow_right, no_seg_right, unocc_top_right)

    # 15) warm_glow lighting preset also casts a visibly dark shadow behind the SAM 3.1 solid segment.
    warm_meta = {**wall_meta, "warm_anchor": {"u": 0.22, "v": 0.62, "z": 2.6, "strength": 1.0}}
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, LIGHT_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, LIGHT_IDS.warm_glow, 1.0, 160, 90, {
        stillBack: p.midGray,
        depthImage: p.wallDepth,
        depthMeta: meta,
        regionAssets: [{url: 'seg-pillar-person', label: 'person', is_person: true, depth_m: 2.0, box: [0.42, 0.44, 0.56, 0.98], maskImage: p.pillarMask}],
      });
    })""", {"meta": warm_meta})
    warm_shadow_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    warm_lit = _box_mean(warm_shadow_frame, 0.16, 0.30, 0.50, 0.72)
    warm_shadow = _box_mean(warm_shadow_frame, 0.62, 0.78, 0.55, 0.78)
    assert page.evaluate("""({meta}) => import('/soundstage/effects_webgpu.js').then(({renderWebGPU, LIGHT_IDS}) => {
      const p = window.__depthProbe;
      return renderWebGPU(p.host, 0, LIGHT_IDS.warm_glow, 1.0, 160, 90, {
        stillBack: p.midGray,
        depthImage: p.wallDepth,
        depthMeta: meta,
      });
    })""", {"meta": warm_meta})
    warm_unocc_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    warm_no_seg = _box_mean(warm_unocc_frame, 0.62, 0.78, 0.55, 0.78)
    assert warm_lit > warm_shadow + 25.0, (warm_lit, warm_shadow, warm_no_seg)
    assert warm_shadow < 130.0 and warm_no_seg > warm_shadow + 18.0, (warm_lit, warm_shadow, warm_no_seg)

    # 16) 3D Rain differentiates exposed horizontal floors (world-space 3D puddle ripples + wet sheen)
    #     from foreground SAM character segments (occluded behind-character rain, no flat floor puddles on body).
    floor_depth = Image.new("RGB", (160, 90))
    inv_min_f, inv_max_f = 0.0, 1.0 / 1.2
    f_pixels = []
    for y in range(90):
        if y < 44:
            z_val = 22.0
        else:
            # Smooth perspective floor plane: z = camH / ((y - horizon) / f_px)
            z_val = max(1.6, min(18.0, 1.55 / ((y - 38.0) / 52.0)))
        u_f = max(0.0, min(1.0, ((1.0 / z_val) - inv_min_f) / (inv_max_f - inv_min_f)))
        q_f = int(round(u_f * 65535.0))
        px_f = (q_f >> 8, q_f & 0xFF, 0)
        f_pixels.extend([px_f] * 160)
    floor_depth.putdata(f_pixels)
    floor_meta = {
        "inv_min": inv_min_f, "inv_max": inv_max_f, "width": 160, "height": 90,
        "f_px": 176.0, "depth_strength": 1.0, "parallax_scale": 1.0,
        "z_p10": 1.8, "z_p25": 2.4, "z_p50": 5.0, "z_p90": 22.0,
        "subject_z": 2.0, "subject_uv": [0.25, 0.65], "rack_start_z": 22.0,
        "warm_anchor": {"u": 0.75, "v": 0.4, "z": 4.0, "strength": 0.6},
        "sky_dir": {"u": 0.5, "v": 0.1},
    }
    floor_depth_url = _to_data_url(floor_depth)
    char_body_sum, floor_exposed_sum = 0.0, 0.0
    for ts in (0.7, 1.4, 2.1):
        assert page.evaluate("""async ({floorUrl, meta, t}) => {
          const p = window.__depthProbe;
          if (!p.floorDepth) {
            const im = new Image(); im.src = floorUrl; await im.decode(); p.floorDepth = im;
          }
          const {renderWebGPU, ATMO_IDS} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPU(p.host, ATMO_IDS.rain, 0, t, 160, 90, {
            stillBack: p.dark,
            depthImage: p.floorDepth,
            depthMeta: meta,
            regionAssets: [{url: 'seg-char-left', label: 'person', is_person: true, depth_m: 1.8, box: [0, 0, 0.5, 1], maskImage: p.mask}],
          });
        }""", {"floorUrl": floor_depth_url, "meta": floor_meta, "t": ts})
        rf3d = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
        char_body_sum += _box_mean(rf3d, 0.12, 0.38, 0.58, 0.88)
        floor_exposed_sum += _box_mean(rf3d, 0.60, 0.88, 0.58, 0.88)
    assert floor_exposed_sum > char_body_sum + 10.0, (char_body_sum, floor_exposed_sum)

    # Snow builds up on a reconstructed floor while the person stays clear.
    snow = []
    roof_depth = floor_depth.copy()
    ImageDraw.Draw(roof_depth).rectangle((86, 47, 155, 53), fill=(255, 255, 0))
    for ts, roof in ((0, None), (10, None), (0, None), (10, _to_data_url(roof_depth))):
        assert page.evaluate("""async ({meta, t, roof}) => {
          const p = window.__depthProbe;
          let depthImage = p.floorDepth;
          if (roof) {
            depthImage = new Image(); depthImage.src = roof; await depthImage.decode();
          }
          const {renderWebGPU, ATMO_IDS} = await import('/soundstage/effects_webgpu.js');
          return renderWebGPU(p.host, ATMO_IDS.snow, 0, t, 160, 90, {
            stillBack: p.dark, depthImage, depthMeta: meta,
            regionAssets: [{url: 'seg-char-left', label: 'person', is_person: true,
              depth_m: 1.8, box: [0, 0, 0.5, 1], maskImage: p.mask}],
          });
        }""", {"meta": floor_meta, "t": ts, "roof": roof})
        snow.append(Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB"))
    assert snow[0].tobytes() == snow[2].tobytes()
    body, floor = [
        _box_mean(snow[1], x0, x1, 0.58, 0.88) - _box_mean(snow[0], x0, x1, 0.58, 0.88)
        for x0, x1 in ((0.12, 0.38), (0.60, 0.88))
    ]
    assert floor > 15 and floor > body + 15, (body, floor)
    exposed, sheltered = [_box_mean(snow[i], 0.60, 0.88, 0.63, 0.70) for i in (1, 3)]
    assert exposed > sheltered + 10, (exposed, sheltered)

    # 17) Stacked env_light (night) + local light_3d emitter + rain preserves bright highlights,
    #     avoids crushing unoccluded midtones, and keeps full >=1920px resolution for 3+ layers.
    hi_contrast = Image.new("RGB", (160, 90))
    hc_px = hi_contrast.load()
    for y in range(90):
        c = (240, 240, 240) if y < 45 else (140, 140, 140)
        for x in range(160):
            hc_px[x, y] = c
    lamp_mask = Image.new("RGBA", (160, 90), (0, 0, 0, 0))
    ImageDraw.Draw(lamp_mask).rectangle((16, 27, 48, 63), fill=(255, 255, 255, 255))
    assert page.evaluate("""async ({hcUrl, lampUrl, meta}) => {
      const load = (src) => new Promise((ok, bad) => {
        const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = src;
      });
      const p = window.__depthProbe;
      const [hcImg, lampImg] = await Promise.all([load(hcUrl), load(lampUrl)]);
      const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
      const layers = [
        {preset: 'env_light', mode: 'full_frame', color: 'night', intensity: 1},
        {preset: 'light_3d', mode: 'inside', region_id: 'lamp', region_role: 'light_source', maskImages: [lampImg], maskUrls: ['lamp'], intensity: 1},
        {preset: 'rain', mode: 'full_frame', intensity: 0.6},
      ];
      return renderWebGPULayers(p.host, layers, 1.0, 160, 90, {
        stillBack: hcImg,
        depthImage: p.wallDepth,
        depthMeta: meta,
        regionAssets: [{url: 'lamp', label: 'lantern', role: 'light_source', depth_m: 3.0, box: [0.1, 0.3, 0.3, 0.7], maskImage: lampImg}],
        layers,
      });
    }""", {"hcUrl": _to_data_url(hi_contrast), "lampUrl": _to_data_url(lamp_mask), "meta": wall_meta})
    stacked_frame = Image.open(BytesIO(page.locator("#depth-probe").screenshot())).convert("RGB")
    bright_far = _box_mean(stacked_frame, 0.62, 0.88, 0.08, 0.38)
    mid_far = _box_mean(stacked_frame, 0.62, 0.88, 0.56, 0.86)
    assert bright_far >= 185.0, f"expected bright highlights to stay preserved, got {bright_far}"
    assert mid_far >= 110.0, f"expected unoccluded midtones not to crush under stacked lights, got {mid_far}"

    hi_res_width = page.evaluate("""async ({meta}) => {
      const srcCanvas = document.createElement('canvas');
      srcCanvas.width = 1920;
      srcCanvas.height = 1080;
      srcCanvas.getContext('2d').fillRect(0, 0, 1920, 1080);
      const hiImg = new Image();
      hiImg.src = srcCanvas.toDataURL();
      await hiImg.decode();
      const wrap = document.createElement('div');
      const host = document.createElement('canvas');
      wrap.append(host);
      document.body.append(wrap);
      const p = window.__depthProbe;
      const {renderWebGPULayers} = await import('/soundstage/effects_webgpu.js');
      const layers = [
        {preset: 'env_light', mode: 'full_frame', intensity: 0.6},
        {preset: 'light_3d', mode: 'full_frame', intensity: 0.6},
        {preset: 'rain', mode: 'full_frame', intensity: 0.6},
      ];
      renderWebGPULayers(host, layers, 0.5, 1920, 1080, {
        stillBack: hiImg, depthImage: p.wallDepth, depthMeta: meta, layers,
      });
      const gpuCanvas = wrap.querySelector('.still-effects-gpu');
      const wOut = gpuCanvas ? gpuCanvas.width : 0;
      wrap.remove();
      return wOut;
    }""", {"meta": wall_meta})
    assert hi_res_width >= 1920, f"expected >=1920px target for 3 layers, got {hi_res_width}"

    page.evaluate("""() => {
      delete window.__depthProbe;
      document.getElementById('depth-probe')?.remove();
    }""")


def check_enhancement(page, fixture):
    from h3_ui.soundstage import effect_regions, visuals

    fixture.runtime.script_dir = Path.cwd()
    video = fixture.project()["video"]
    folder = visuals.stills_dir(fixture.mix, fixture.runtime.output_dir)
    labels = {subject["key"]: subject for subject in video["plan"]["subjects"]}
    for row in video["plan"]["rows"]:
        if not row["image_file"]:
            continue
        image = row["image_file"]
        path = effect_regions.manifest_path(folder, image, effect_regions.concepts(row, labels))
        path.parent.mkdir(exist_ok=True)
        mask1 = f"{image}.{'a' * 32}.region_1.png"
        mask2 = f"{image}.{'b' * 32}.region_2.png"
        with Image.open(folder / image) as still:
            Image.new("RGBA", still.size, (255, 255, 255, 180)).save(path.parent / mask1)
            Image.new("RGBA", still.size, (255, 255, 255, 180)).save(path.parent / mask2)
        path.write_text(json.dumps([
            {"id": "region_1", "label": "window", "mask": mask1, "box": [0, 0, 0.4, 1]},
            {"id": "region_2", "label": "lamp", "mask": mask2, "box": [0.6, 0, 1, 1]},
        ]), encoding="utf-8")
    api = f"{API}/project/video/effects"
    prompt = fixture.ok(fixture.client.post(f"{api}/prompt", params=NAME))["prompt"]
    request = json.loads(prompt.split("\n\n")[-1])
    reply = {"revision": request["revision"], "shots": [
        {"shot_id": shot["shot_id"], "action": "replace" if index == 0 else "keep",
         "effects": [{"preset": "rain", "mode": "inside", "region_id": "region_1"},
                     {"preset": "cold_tint", "mode": "inside", "region_id": "region_1"}]}
        for index, shot in enumerate(request["shots"])
    ]}
    page.reload(wait_until="networkidle")
    page.locator("#step-illustrate").click()
    page.get_by_role("button", name="Enhance visual effects").click()
    dialog = page.locator("#effect-pass-dialog")
    dialog.locator(".pass-external-chat summary").click()
    dialog.get_by_label("Pasted effects reply").fill(json.dumps(reply))
    dialog.get_by_role("button", name="Preview pasted result").click()
    summary = dialog.locator(".pass-proposal-summary")
    expect(summary.get_by_text("1 proposed")).to_be_visible()
    expect(summary.get_by_text("1 kept · 0 skipped")).to_be_visible()
    expect(dialog.get_by_role("slider", name="Preview time")).to_be_visible()
    dialog.get_by_role("button", name="Apply all").click()
    expect(dialog.get_by_role("button", name="Apply all")).to_have_count(0)
    dialog.get_by_role("button", name="Close").click()
    page.locator('.shot-row[data-shot="0"]').click()
    page.locator("#shot-effects").click()

    # Verify mask refine overlay/click alignment and right-click exclude.
    dialog.locator(".pass-seg-chip").first.click()
    mask_box_el = dialog.locator(".pass-mask")
    mask_img_el = mask_box_el.locator("img")
    mask_img_el.evaluate("img => img.decode()")
    mask_box = mask_box_el.bounding_box()
    img_box = mask_img_el.bounding_box()
    assert mask_box and img_box
    assert abs(mask_box["width"] - img_box["width"]) <= 1, (mask_box, img_box)
    assert abs(mask_box["height"] - img_box["height"]) <= 1, (mask_box, img_box)
    assert abs(mask_box["x"] - img_box["x"]) <= 1, (mask_box, img_box)
    assert abs(mask_box["y"] - img_box["y"]) <= 1, (mask_box, img_box)
    mask_box_el.click(position={"x": 40, "y": 40})
    mask_box_el.click(button="right", position={"x": 80, "y": 40})
    expect(dialog.locator(".pass-point.include")).to_have_count(1)
    expect(dialog.locator(".pass-point.exclude")).to_have_count(1)
    dialog.get_by_role("button", name="Done").click()

    # Verify adding a new segment with label and include/exclude points.
    dialog.get_by_role("button", name="+ Add segment").click()
    expect(dialog.locator(".pass-mask-overlay")).to_have_count(0)
    dialog.get_by_label("Segment label").fill("lantern")
    add_mask_el = dialog.locator(".pass-mask")
    add_mask_el.locator("img").evaluate("img => img.decode()")
    add_mask_el.click(position={"x": 45, "y": 45})
    add_mask_el.click(button="right", position={"x": 90, "y": 45})
    expect(dialog.locator(".pass-point.include")).to_have_count(1)
    expect(dialog.locator(".pass-point.exclude")).to_have_count(1)
    dialog.get_by_role("button", name="Done").click()

    # Grouped multi-effect + multi-object set.
    expect(dialog.get_by_text("1 set · 2 / 16 effects")).to_be_visible()
    set0 = dialog.locator('.pass-set-card[data-set-index="0"]')
    set0_effects = set0.get_by_role("combobox", name="Effect")
    expect(set0_effects).to_have_count(2)
    assert set0_effects.nth(0).locator("optgroup").count() == 3
    set0_effects.nth(0).select_option("snow")
    expect(set0_effects.nth(0)).to_have_value("snow")

    preset_dialog = page.locator("#effect-preset-dialog")
    set0.locator('.pass-effect-row[data-effect-index="0"]').get_by_role("button", name="Previews").click()
    expect(preset_dialog).to_be_visible()
    expect(dialog).to_be_visible()
    expect(preset_dialog.get_by_role("button", name="Atmosphere", exact=True)).to_have_attribute("aria-pressed", "true")
    expect(preset_dialog.get_by_role("button", name="Snow", exact=True)).to_have_attribute("aria-pressed", "true")
    rain_card = preset_dialog.get_by_role("button", name="Rain", exact=True)
    rain_canvas = rain_card.locator("canvas")
    rain_poster = rain_canvas.evaluate("canvas => canvas.toDataURL()")
    rain_card.hover()
    expect(rain_card).to_have_attribute("data-playing", "")
    page.wait_for_function(
        """poster => document.querySelector('#effect-preset-dialog [data-effect="rain"] canvas').toDataURL() !== poster""",
        arg=rain_poster,
    )
    shot_image = video["plan"]["rows"][0]["image"]
    preset_dialog.get_by_role("button", name="This shot", exact=True).click()
    expect(rain_card.locator("img")).to_have_attribute("src", shot_image)
    preset_dialog.get_by_role("button", name="Demo scenes", exact=True).click()
    assert (rain_card.locator("img").get_attribute("src") or "").endswith("effect-demo-atmosphere.webp")
    rain_card.click()
    expect(preset_dialog).to_be_hidden()
    expect(set0_effects.nth(0)).to_have_value("rain")

    set0.get_by_role("combobox", name="Add object", exact=True).select_option("region_2")
    expect(set0.locator(".pass-region-chip")).to_have_count(2)

    set0.get_by_role("button", name="+ Add effect").click()
    expect(preset_dialog).to_be_visible()
    preset_dialog.get_by_role("button", name="Camera movement", exact=True).click()
    expect(preset_dialog.get_by_role("button", name="Slow push in", exact=True)).to_be_disabled()
    expect(preset_dialog.get_by_text("Camera moves apply to Full frame only.")).to_be_visible()
    page.keyboard.press("Escape")
    expect(preset_dialog).to_be_hidden()

    # Full frame set with Camera + Lightning + Rain sharing intensity.
    dialog.get_by_role("button", name="+ Add effect set").click()
    expect(preset_dialog).to_be_visible()
    expect(preset_dialog.get_by_role("heading", name="Add effect set")).to_be_visible()
    push_card = preset_dialog.get_by_role("button", name="Slow push in", exact=True)
    push_image = push_card.locator("img")
    push_poster = push_image.get_attribute("style")
    push_card.hover()
    expect(push_card).to_have_attribute("data-playing", "")
    page.wait_for_function(
        """poster => document.querySelector('#effect-preset-dialog [data-effect="push_in"] img').getAttribute('style') !== poster""",
        arg=push_poster,
    )
    push_card.click()
    expect(preset_dialog).to_be_hidden()
    expect(dialog.get_by_text("2 sets · 3 / 16 effects")).to_be_visible()

    set1 = dialog.locator('.pass-set-card[data-set-index="1"]')
    set1.get_by_role("button", name="+ Add effect").click()
    expect(preset_dialog).to_be_visible()
    preset_dialog.get_by_role("button", name="Lighting & framing", exact=True).click()
    preset_dialog.get_by_role("button", name="Lightning", exact=True).click()
    expect(preset_dialog).to_be_hidden()

    set1.get_by_role("button", name="+ Add effect").click()
    expect(preset_dialog).to_be_visible()
    preset_dialog.get_by_role("button", name="Atmosphere", exact=True).click()
    preset_dialog.get_by_role("button", name="Rain", exact=True).click()
    expect(preset_dialog).to_be_hidden()
    expect(dialog.get_by_text("2 sets · 5 / 16 effects")).to_be_visible()

    set1.get_by_role("slider", name="intensity").fill("0.7")
    expect(set1.get_by_text("70%")).to_be_visible()
    set1_apply = set1.get_by_role("combobox", name="Apply")
    for mode in ("inside", "outside", "behind"):
        assert set1_apply.locator(f'option[value="{mode}"]').is_disabled()
    expect(set1.get_by_text("Camera moves apply to Full frame only.")).to_be_visible()
    assert set0_effects.nth(0).locator('optgroup[label="Camera movement"]').is_disabled()
    assert not set1.get_by_role("combobox", name="Effect").nth(0).locator('optgroup[label="Camera movement"]').is_disabled()

    # Separate set with different intensity.
    dialog.get_by_role("button", name="+ Add effect set").click()
    expect(preset_dialog).to_be_visible()
    preset_dialog.get_by_role("button", name="Atmosphere", exact=True).click()
    preset_dialog.get_by_role("button", name="Fog", exact=True).click()
    expect(preset_dialog).to_be_hidden()
    set2 = dialog.locator('.pass-set-card[data-set-index="2"]')
    set2.get_by_role("slider", name="intensity").fill("0.4")
    expect(set2.get_by_text("40%")).to_be_visible()

    with page.expect_response(lambda response: "/project/video/effects/shot" in response.url and response.request.method == "POST"):
        dialog.get_by_role("button", name="Save shot effects").click()
    expect(dialog).to_be_hidden()
    saved_effects = fixture.project()["video"]["effect_enhancement"]["shots"][0]["effects"]
    assert saved_effects == [
        {"preset": "rain", "mode": "inside", "region_ids": ["region_1", "region_2"]},
        {"preset": "cold_tint", "mode": "inside", "region_ids": ["region_1", "region_2"]},
        {"preset": "push_in", "mode": "full_frame"},
        {"preset": "lightning", "mode": "full_frame", "intensity": 0.7},
        {"preset": "rain", "mode": "full_frame", "intensity": 0.7},
        {"preset": "fog", "mode": "full_frame", "intensity": 0.4},
    ], saved_effects

    page.locator("#shot-effects").click()
    expect(dialog.get_by_text("3 sets · 6 / 16 effects")).to_be_visible()
    dialog.get_by_role("button", name="Close").click()
    expect(dialog).to_be_hidden()


def run(*, webgpu=False, renderer_only=False, enhancement_only=False, packed_only=False):
    fixture = SoundstagePageVideoTests()
    fixture.setUp()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(fixture.client.app, log_level="error"))
    thread = Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    try:
        fixture.ok(fixture.client.post(f"{API}/project/video/reply", params=NAME, json={"reply": json.dumps(PLAN)}))
        audio = BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 8000 * 8)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        with sync_playwright() as p:
            chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
            flags = ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader", "--enable-unsafe-swiftshader"] if webgpu else []
            browser = p.chromium.launch(headless=True, args=flags,
                                        **({"executable_path": str(chrome)} if chrome.exists() else {}))
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, reduced_motion="no-preference",
                                    device_scale_factor=2 if webgpu else 1)
            if not webgpu:
                page.add_init_script("Object.defineProperty(navigator, 'gpu', {value: undefined})")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            def record_console_error(msg):
                if msg.type == "warning" and msg.text in (
                    "No available adapters.",
                    "An iframe which has both allow-scripts and allow-same-origin for its sandbox attribute can escape its sandboxing.",
                ):
                    return
                if msg.type in ("error", "warning"):
                    errors.append(f"[{msg.type}] {msg.text}")

            page.on("console", record_console_error)
            page.route("**/soundstage/api/audio?*", lambda route: route.fulfill(body=audio.getvalue(), content_type="audio/wav"))
            url = f"http://127.0.0.1:{port}/soundstage/"
            page.goto(url, wait_until="networkidle")
            assert not errors, errors
            if enhancement_only:
                list(fixture.fake_export(fixture.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
                page.set_default_timeout(7000)
                check_enhancement(page, fixture)
                assert not errors, errors
                browser.close()
                return
            if renderer_only or packed_only:
                check_packed_layer_focus(page)
                assert not errors, errors
            if packed_only:
                browser.close()
                return
            if renderer_only:
                check_webgpu_composite(page)
                check_webgpu_depth_and_layers(page)
                assert not errors, errors
                browser.close()
                return
            fullscreen = page.locator("#player-fullscreen")
            expect(fullscreen).to_have_count(0)
            page.locator("#step-illustrate").click()
            summary = page.locator("#shot-effects")
            dialog = page.locator("#effects-dialog")
            source = dialog.get_by_label("Preview source")
            preview_image = dialog.locator(".effect-preview img")
            summary.click()
            expect(source).to_have_value("camera")
            assert source.locator('option[value="shot"]').evaluate("option => option.disabled")
            expect(preview_image).to_have_attribute("src", f"{url}effect-demo-camera.webp")
            preview_image.evaluate("image => image.decode()")
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            list(fixture.fake_export(fixture.mix.name, "qwen", "ink wash", 2, True, "landscape", '"all"'))
            page.reload(wait_until="networkidle")
            page.locator("#step-timeline").click()
            expect(page.locator("#still-back")).to_be_visible()
            inline_width = page.locator("#video-stage").evaluate("stage => stage.clientWidth")
            fullscreen.click()
            expect(page.locator("#player:fullscreen #still-back")).to_be_visible()
            expect(page.locator("#player:fullscreen #play")).to_be_visible()
            expect(page.locator("#player:fullscreen #video-caption")).to_contain_text("Plums!")
            assert page.locator("#video-stage").evaluate("stage => stage.clientWidth") > inline_width
            expect(fullscreen).to_have_text("Exit fullscreen")
            fullscreen.click()
            expect(fullscreen).to_have_text("Fullscreen")
            expect(page.locator("#player:fullscreen")).to_have_count(0)
            engine = page.locator("#effects-engine")
            expect(engine).to_have_text("Effects engine · Idle")
            expect(page.locator("#lanes .effect-lane")).to_have_count(0)
            page.locator("#step-illustrate").click()
            expect(summary).to_be_visible()
            # Moving to the layer editor carries over the quick selection without saving it.
            summary.click()
            dialog.locator('[data-kind="lighting"]').click()
            dialog.locator('[data-effect="warm_glow"]').click()
            dialog.get_by_role("button", name="3D controls & layers…").click()
            editor = page.locator("#effect-pass-dialog")
            pin = editor.locator(".pass-anchor-pin").first
            expect(pin).to_be_visible()
            pin.press("ArrowUp")
            expect(pin).to_contain_text("m")
            page.once("dialog", lambda prompt: prompt.accept())
            editor.get_by_role("button", name="Close", exact=True).click()
            expect(summary).to_contain_text("No effects selected")
            apply = dialog.get_by_role("button", name="Apply effects")
            first_shot, second_shot = fixture.project()["video"]["plan"]["rows"]
            page.locator('#shot-list .shot-row[data-shot="1"]').click()
            summary.click()
            expect(source).to_have_value("shot")
            expect(preview_image).to_have_attribute("src", second_shot["image"])
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            page.evaluate("""() => {
              const decode = HTMLImageElement.prototype.decode;
              HTMLImageElement.prototype.decode = function () {
                if (this.closest('.effect-preview') && this.src.includes('/api/video/still?')) {
                  HTMLImageElement.prototype.decode = decode;
                  return Promise.reject(new Error('Cannot decode the shot'));
                }
                return decode.call(this);
              };
            }""")
            summary.click()
            expect(source).to_have_value("camera")
            expect(dialog.get_by_role("status")).to_contain_text("The shot image couldn’t load.")
            expect(preview_image).to_have_attribute("src", f"{url}effect-demo-camera.webp")
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            page.locator('#shot-list .shot-row[data-shot="0"]').click()
            expect(summary).to_contain_text("No effects selected")
            summary.click()
            expect(dialog).to_be_visible()
            expect(apply).to_be_disabled()
            expect(source).to_have_value("shot")
            expect(preview_image).to_have_attribute("src", first_shot["image"])
            preview_image.evaluate("image => image.decode()")
            push = dialog.get_by_role("button", name="Slow push in", exact=True)
            close_picker = dialog.get_by_role("button", name="Close", exact=True)
            hover_previews = dialog.get_by_label("Hover previews")
            expect(hover_previews).to_be_checked()
            close_picker.hover()
            push_image = push.locator("img")
            push_poster = push_image.get_attribute("style")
            push.hover()
            expect(push).to_have_attribute("data-playing", "")
            page.wait_for_function("""poster => document.querySelector(
                '#effects-dialog [data-effect="push_in"] img').getAttribute('style') !== poster""", arg=push_poster)
            expect(push).to_have_attribute("aria-pressed", "false")
            expect(apply).to_be_disabled()
            page.emulate_media(reduced_motion="reduce")
            expect(hover_previews).to_be_checked()
            hover_previews.uncheck()
            expect(push_image).to_have_attribute("style", push_poster)
            close_picker.hover()
            push.hover()
            assert push_image.evaluate("""async image => {
                const poster = image.getAttribute('style');
                for (let i = 0; i < 8; i++) {
                  await new Promise(requestAnimationFrame);
                  if (image.getAttribute('style') !== poster) return false;
                }
                return true;
            }""")
            close_picker.click()
            summary.click()
            expect(hover_previews).to_be_checked()
            push.hover()
            expect(push).to_have_attribute("data-playing", "")
            expect(push).to_have_attribute("aria-pressed", "false")
            page.emulate_media(reduced_motion="no-preference")
            close_picker.hover()
            push.click()
            expect(push).to_have_attribute("aria-pressed", "true")
            for demo in ("camera", "atmosphere", "lighting"):
                source.select_option(demo)
                expect(preview_image).to_have_attribute("src", f"{url}effect-demo-{demo}.webp")
                preview_image.evaluate("image => image.decode()")
            atmosphere = dialog.get_by_role("button", name="Atmosphere", exact=True)
            atmosphere.click()
            rain = dialog.get_by_role("button", name="Rain", exact=True)
            rain_canvas = rain.locator("canvas")
            rain_poster = rain_canvas.evaluate("canvas => canvas.toDataURL()")
            rain.hover()
            page.wait_for_function("""poster => document.querySelector(
                '#effects-dialog [data-effect="rain"] canvas').toDataURL() !== poster""", arg=rain_poster)
            expect(rain).to_have_attribute("aria-pressed", "false")
            atmosphere.hover()
            expect(rain).not_to_have_attribute("data-playing", "")
            poster_img = Image.open(BytesIO(base64.b64decode(rain_poster.split(",", 1)[1]))).convert("RGBA")
            stopped_url = rain_canvas.evaluate("canvas => canvas.toDataURL()")
            stopped_img = Image.open(BytesIO(base64.b64decode(stopped_url.split(",", 1)[1]))).convert("RGBA")
            diffs = [abs(a - b) for pa, pb in zip(poster_img.getdata(), stopped_img.getdata()) for a, b in zip(pa, pb)]
            mean_diff = sum(diffs) / max(1, len(diffs))
            max_diff = max(diffs, default=0)
            assert mean_diff < 0.25 and max_diff <= 32, (mean_diff, max_diff)
            expect(source).to_have_value("lighting")
            expect(dialog.locator(".effect-summary-chips")).to_have_text("Slow push in")
            source.select_option("shot")
            expect(preview_image).to_have_attribute("src", first_shot["image"])
            play_preview = dialog.get_by_role("button", name="Play preview")
            play_preview.click()
            page.wait_for_function("document.querySelector('.effect-preview img').style.transform !== 'scale(1)'")
            dialog.get_by_role("button", name="Stop preview").click()
            assert fixture.project()["video"]["plan"]["rows"][0]["effects"] == []
            with page.expect_response(lambda response: "/project/video/shot" in response.url and response.request.method == "PATCH"):
                apply.click()
            expect(dialog).to_be_hidden()
            expect(summary).to_be_focused()
            expect(summary).to_contain_text("Slow push in")
            assert fixture.project()["video"]["plan"]["rows"][0]["effects"] == ["push_in"], "camera did not save"
            expect(engine).to_have_text("Effects engine · Camera only")
            summary.click()
            expect(source).to_have_value("shot")
            expect(push).to_have_attribute("aria-pressed", "true")
            dialog.get_by_role("button", name="None", exact=True).click()
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            expect(summary).to_contain_text("Slow push in")
            summary.click()
            dialog.get_by_role("button", name="Atmosphere", exact=True).click()
            expect(preview_image).to_have_attribute("src", first_shot["image"])
            dialog.get_by_role("button", name="Rain", exact=True).click()
            expect(dialog.locator(".effect-summary-chips")).to_contain_text("Rain")
            with page.expect_response(lambda response: "/project/video/shot" in response.url and response.request.method == "PATCH"):
                apply.click()
            expect(summary).to_contain_text("Rain")
            actual = fixture.project()["video"]["plan"]["rows"][0]["effects"]
            assert actual == ["push_in", "rain"], (actual, page.locator("body").inner_text(), errors)
            effect = page.locator("#lanes .effect-clip")
            expect(effect).to_have_count(1)
            expect(effect).to_have_text("Slow push in · Rain")
            assert effect.evaluate("clip => clip.style.width") == page.locator(
                '#lanes .shot-clip[data-shot="0"]').evaluate("clip => clip.style.width")
            page.evaluate("""async source => {
              const audio = document.getElementById('mix-audio');
              await new Promise(resolve => { audio.addEventListener('canplaythrough', resolve, {once: true}); audio.src = source; audio.load(); });
            }""", "data:audio/wav;base64," + base64.b64encode(audio.getvalue()).decode())
            # Picking a shot while the mix plays must seek without pausing it.
            page.locator("#play").click()
            page.wait_for_function("!document.getElementById('mix-audio').paused")
            page.locator('#shot-list .shot-row[data-shot="1"]').click()
            page.wait_for_function("document.getElementById('mix-audio').currentTime >= 4")
            assert page.locator("#mix-audio").evaluate("audio => !audio.paused")
            page.locator("#step-timeline").click()
            page.locator('#lanes .shot-clip[data-shot="0"]').click()
            page.wait_for_function("document.getElementById('mix-audio').currentTime < 3")
            assert page.locator("#mix-audio").evaluate("audio => !audio.paused")
            page.locator("#play").click()
            # Let the renderer settle before choosing which canvas to capture.
            status = page.evaluate("""async () => {
              const {gpuStatus, probeWebGPU} = await import('/soundstage/effects_webgpu.js');
              await probeWebGPU(null, {layers: true});
              return gpuStatus();
            }""")
            # Seek the actual player while paused; every frame must reconstruct deterministically.
            def seek_frame(t):
                info = page.evaluate("""async t => {
                  const audio = document.getElementById('mix-audio');
                  await new Promise(resolve => { audio.addEventListener('seeked', resolve, {once: true}); audio.currentTime = t; });
                  const gpu = document.querySelector('#video-stage .still-effects-gpu');
                  const active = gpu && gpu.style.visibility === 'visible' ? gpu : document.getElementById('still-effects');
                  return {className: active.className, engine: document.getElementById("effects-engine").textContent, transform: document.getElementById('still-back').style.transform,
                    time: audio.currentTime, duration: audio.duration, clock: document.getElementById('clock').textContent};
                }""", t)
                selector = "#video-stage .still-effects-gpu" if "still-effects-gpu" in info["className"] else "#still-effects"
                info["image"] = page.locator(selector).screenshot()
                return info

            a, b, c = seek_frame(1), seek_frame(2), seek_frame(1)
            frame = {
                "moves": a["image"] != b["image"] and a["transform"] != b["transform"],
                "seeks": a["image"] == c["image"] and a["transform"] == c["transform"],
                "className": a["className"],
                "transforms": [a["transform"], b["transform"], c["transform"]],
                "times": [a["time"], b["time"]], "duration": a["duration"],
                "clock": a["clock"], "imageChanged": a["image"] != b["image"],
            }
            assert frame["moves"] and frame["seeks"], (frame, errors)
            backend = "WebGPU" if "still-effects-gpu" in c["className"] else "Canvas 2D"
            assert backend == ("WebGPU" if webgpu else "Canvas 2D"), (status, frame, c["engine"], errors)
            expect(engine).to_have_text(f"Effects engine · {backend}")
            with page.expect_response(lambda response: response.url.split("?")[0].endswith("/project/video") and response.request.method == "PATCH"):
                page.get_by_label("FX", exact=True).uncheck()
            expect(page.locator("#still-back")).to_have_css("transform", "none")
            expect(engine).to_have_text("Effects engine · Off")
            assert fixture.project()["video"]["effects_enabled"] is False
            with page.expect_response(lambda response: response.url.split("?")[0].endswith("/project/video") and response.request.method == "PATCH"):
                page.get_by_label("FX", exact=True).check()
            page.locator("#step-illustrate").click()
            page.evaluate("""() => {
              const originalFetch = window.fetch;
              window.effectWrites = [];
              window.fetch = async (url, options) => {
                if (url.includes('/project/video/shot') && options?.method === 'PATCH') {
                  window.effectWrites.push(JSON.parse(options.body));
                  if (window.effectWrites.length === 1) {
                    await new Promise(resolve => { window.releaseEffectWrite = resolve; });
                  }
                }
                return originalFetch(url, options);
              };
              window.restoreEffectFetch = () => { window.fetch = originalFetch; };
            }""")
            summary.click()
            dialog.get_by_role("button", name="Atmosphere", exact=True).click()
            dialog.get_by_role("button", name="Snow", exact=True).click()
            dialog.get_by_role("button", name="Lighting & framing", exact=True).click()
            expect(preview_image).to_have_attribute("src", first_shot["image"])
            dialog.get_by_role("button", name="Lightning", exact=True).click()
            expect(dialog.get_by_text("Playing this preview includes brief flashes.")).to_be_visible()
            assert page.evaluate("window.effectWrites.length") == 0
            apply.click()
            page.wait_for_function("window.releaseEffectWrite !== undefined")
            expect(dialog.get_by_role("button", name="Saving…")).to_be_disabled()
            page.keyboard.press("Escape")
            expect(dialog).to_be_visible()
            page.evaluate("window.releaseEffectWrite()")
            expect(effect).to_have_text("Slow push in · Snow · Lightning")
            assert page.evaluate("window.effectWrites") == [
                {"index": 0, "effects": ["push_in", "snow", "lightning"]},
            ]
            page.evaluate("window.restoreEffectFetch()")
            summary.click()
            dialog.get_by_role("button", name="Atmosphere", exact=True).click()
            dialog.get_by_role("button", name="Rain", exact=True).click()
            with page.expect_response(lambda response: "/project/video/shot" in response.url and response.request.method == "PATCH"):
                apply.click()
            expect(effect).to_have_text("Slow push in · Rain · Lightning")
            assert fixture.project()["video"]["plan"]["rows"][0]["effects"] == ["push_in", "rain", "lightning"]
            page.locator("#step-timeline").click()
            page.emulate_media(reduced_motion="reduce")
            expect(page.locator("#still-back")).to_have_css("transform", "none")
            expect(page.get_by_label("FX", exact=True)).not_to_be_checked()
            expect(page.locator("#effects-motion-hint")).to_be_visible()
            expect(engine).to_have_text("Effects engine · Paused")
            with page.expect_response(lambda response: response.url.split("?")[0].endswith("/project/video") and response.request.method == "PATCH"):
                page.get_by_label("FX", exact=True).check()
            expect(page.locator("#still-back")).not_to_have_css("transform", "none")
            assert fixture.project()["video"]["effects_override_reduced_motion"] is True
            # The explicit choice survives a reload with reduced motion still enabled.
            page.reload(wait_until="domcontentloaded")
            page.locator("#step-timeline").click()
            expect(page.get_by_label("FX", exact=True)).to_be_checked()
            expect(page.locator("#still-back")).not_to_have_css("transform", "none")
            with page.expect_response(lambda response: response.url.split("?")[0].endswith("/project/video") and response.request.method == "PATCH"):
                page.get_by_label("FX", exact=True).uncheck()
            assert fixture.project()["video"]["effects_override_reduced_motion"] is False
            expect(page.locator("#still-back")).to_have_css("transform", "none")
            page.emulate_media(reduced_motion="no-preference")
            expect(page.locator("#still-back")).to_have_css("transform", "none")
            # A planned effect stays on the timeline when its playback is off.
            page.locator("#step-timeline").click()
            expect(effect).to_have_text("Slow push in · Rain · Lightning")
            page.locator('#lanes .shot-clip[data-shot="1"]').click()
            effect.click()
            expect(effect).to_have_attribute("aria-pressed", "true")
            page.wait_for_function("document.getElementById('mix-audio').currentTime < 1")
            page.locator("#step-script").click()
            page.locator(".estimate-toggle").click()
            expect(page.locator("#estimate .effect-clip")).to_have_text("Slow push in · Rain · Lightning")
            page.locator("#step-timeline").click()
            expect(effect).to_have_text("Slow push in · Rain · Lightning")
            if webgpu:
                check_webgpu_composite(page)
                check_webgpu_depth_and_layers(page)
            if backend == "Canvas 2D":
                alpha = page.evaluate("""async () => {
                  const {paintEffects} = await import('/soundstage/effects.js');
                  const canvas = document.createElement('canvas');
                  canvas.style.cssText = 'width: 160px; height: 90px';
                  document.body.append(canvas);
                  const context = canvas.getContext('2d', {willReadFrequently: true});
                  const alpha = [0, 0.5, 1].map(fadeMix => {
                    paintEffects(canvas, ['vignette'], 0, null, {
                      fading: true, fadeMix, backEffects: ['vignette'],
                    });
                    return context.getImageData(0, 0, 1, 1).data[3];
                  });
                  canvas.remove();
                  return alpha;
                }""")
                assert min(alpha) > 0 and max(alpha) - min(alpha) <= 1, alpha
            check_enhancement(page, fixture)
            assert not errors, errors
            browser.close()
        print(f"PASS ({backend}): effect controls, persistence, animation, seeking, reduced motion, module loading")
    finally:
        server.should_exit = True
        if thread.is_alive():
            thread.join(timeout=10)
        listener.close()
        fixture.doCleanups()


def run_export():
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        size = (160, 90)
        images = [folder / "before.png", folder / "after.png"]
        Image.new("RGB", size, (48, 48, 48)).save(images[0])
        Image.new("RGB", size, (192, 48, 32)).save(images[1])
        audio = folder / "mix.wav"
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(8000 * 2 * 2))
        shots = [Shot(0, FPS, False, ""), Shot(FPS, FPS, True, "")]
        timeline = [{"index": 0, "start": 0, "end": 1, "fade": 0, "effects": ["push_in", "flash"]},
                    {"index": 1, "start": 1, "end": 2, "fade": 0.5, "effects": []}]
        sounds = [{"name": "Impact", "start": 0.75, "end": 0.8, "loop": False}]

        def capture(workspace):
            return effects_export.capture_frames(workspace, timeline, sounds, images, size, FPS * 2)

        with patch.object(effects_export, "BATCH_FRAMES", 12):
            video = render_video(audio, shots, images, folder, size=size, frame_batches=capture)
        streams = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]))["streams"]
        visual, sound = streams
        assert (visual["width"], visual["height"], int(visual["nb_frames"])) == (*size, FPS * 2)
        assert sound["codec_name"] == "aac" and abs(float(sound["duration"]) - 2) < 1 / FPS
        pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(video), "-an",
                                          "-vf", "crop=2:2:80:44,scale=1:1", "-pix_fmt", "rgb24",
                                          "-f", "rawvideo", "-"])
        def red(frame):
            return pixels[frame * 3]

        assert red(19) > red(17) + 30, (red(17), red(19))
        assert red(24) < red(30) < red(36) - 25, (red(24), red(30), red(36))
        assert red(42) > 170, red(42)
    print("PASS: MP4 frame count, soundtrack, sound-cued flash, and dissolve")


def run_masked_export():
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        size = (160, 90)
        image = folder / "shot.jpg"
        Image.new("RGB", size, (50, 50, 50)).save(image)
        masks = folder / ".effect-masks"
        masks.mkdir()
        left_mask = Image.new("RGBA", size)
        ImageDraw.Draw(left_mask).rectangle((0, 0, 49, 89), fill="white")
        left_mask.save(masks / "left.png")
        right_mask = Image.new("RGBA", size)
        ImageDraw.Draw(right_mask).rectangle((110, 0, 159, 89), fill="white")
        right_mask.save(masks / "right.png")

        def render_frames(effects):
            timeline = [
                {"index": 0, "start": 0, "end": 1 / FPS, "fade": 0,
                 "effects": [layer["preset"] for layer in effects], "effect_layers": effects},
                {"index": 1, "start": 1 / FPS, "end": 4 / FPS, "fade": 2 / FPS, "effects": []},
            ]
            frames = effects_export.capture_frames(folder, timeline, [], [image, image], size, 4)
            try:
                stream, count = next(frames)
                assert count == 4
                return [Image.open(BytesIO(b"\xff\xd8" + frame)).copy().convert("RGB")
                        for frame in stream.read_bytes().split(b"\xff\xd8")[1:]]
            finally:
                frames.close()

        inside_images = render_frames([
            {"preset": "push_in", "mode": "full_frame"},
            *({"preset": "cold_tint", "mode": "inside", "mask_files": ["left.png", "right.png"], "feather": 0}
              for _ in range(3)),
        ])
        left = [frame.getpixel((18, 45))[2] for frame in inside_images]
        center = [frame.getpixel((80, 45))[2] for frame in inside_images]
        right = [frame.getpixel((140, 45))[2] for frame in inside_images]
        assert left[0] > left[2] + 5 and left[2] > left[3] + 5, left
        assert right[0] > right[2] + 5 and right[2] > right[3] + 5, right
        assert max(center) - min(center) <= 4, center

        outside_images = render_frames([
            *({"preset": "cold_tint", "mode": "outside", "mask_files": ["left.png", "right.png"], "feather": 0}
              for _ in range(3)),
        ])
        out_left = outside_images[0].getpixel((18, 45))[2]
        out_center = outside_images[0].getpixel((80, 45))[2]
        out_right = outside_images[0].getpixel((140, 45))[2]
        assert out_center > out_left + 10 and out_center > out_right + 10, (out_left, out_center, out_right)
    print("PASS: stacked effects share multi-region union masks and fade with their source shot during export")


def run_depth_export():
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        size = (160, 90)
        image = folder / "shot.png"
        Image.new("RGB", size, (24, 24, 24)).save(image)
        depth_img, depth_meta = _encode_split_depth_png(size, z_left=1.5, z_right=25.0)
        depth_meta = {**depth_meta, "subject_z": 3.2}
        depth_dir = folder / ".effect-depth"
        depth_dir.mkdir()
        depth_file = f"{image.name}.{'a' * 16}.depth.png"
        depth_img.save(depth_dir / depth_file)
        timeline = [{
            "index": 0, "start": 0, "end": 2 / FPS, "fade": 0, "effects": ["fog"],
            "depth_file": depth_file, "depth_meta": depth_meta,
        }]
        frames = effects_export.capture_frames(folder, timeline, [], [image], size, 2)
        try:
            stream, count = next(frames)
            assert count == 2
            exported = [Image.open(BytesIO(b"\xff\xd8" + frame)).copy().convert("RGB")
                        for frame in stream.read_bytes().split(b"\xff\xd8")[1:]]
        finally:
            frames.close()
        rgb = exported[1]
        left_luma = sum(sum(rgb.getpixel((x, y))) / 3.0 for x in range(20, 60, 4) for y in range(45, 80, 4))
        right_luma = sum(sum(rgb.getpixel((x, y))) / 3.0 for x in range(100, 140, 4) for y in range(45, 80, 4))
        assert right_luma > left_luma + 50, (left_luma, right_luma)
    print("PASS: depth-enhanced export serves /depth maps and applies volumetric fog")


def run_focus_export():
    """A brief interruption should never snap the lens onto the far stripes."""
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        size = (160, 90)
        image = folder / "stripes.png"
        stripes = Image.new("RGB", size)
        stripes.putdata([(235 if (x // 3) % 2 == 0 else 20,) * 3 for _ in range(90) for x in range(160)])
        stripes.save(image)
        depth, meta = _encode_split_depth_png(size)
        depth_file = f"{image.name}.{'a' * 16}.depth.png"
        (folder / ".effect-depth").mkdir()
        depth.save(folder / ".effect-depth" / depth_file)
        count = 2 * FPS
        timeline = [{
            "index": 0, "start": 0, "end": 2, "fade": 0, "effects": ["look_3d"],
            "depth_file": depth_file, "depth_meta": meta,
            "focus_cues": [{"time": t, "z": z} for t, z in [(0, 1.5), (0.6, 25), (0.8, 1.5), (1, 25)]],
        }]
        frames = effects_export.capture_frames(folder, timeline, [], [image], size, count)
        try:
            stream, total = next(frames)
            assert total == count
            encoded = stream.read_bytes().split(b"\xff\xd8")[1:]
            assert len(encoded) == count
            for idx, sign in [(0, 1), (ceil(0.8 * FPS), 1), (count - 1, -1)]:
                rgb = Image.open(BytesIO(b"\xff\xd8" + encoded[idx])).convert("RGB")
                left = _row_contrast(rgb, 20, 65, 45)
                right = _row_contrast(rgb, 95, 140, 45)
                assert sign * (left - right) > 15, (idx, left, right)
        finally:
            frames.close()


if __name__ == "__main__":
    if "--enhancement-only" in sys.argv:
        run(webgpu=True, enhancement_only=True)
        sys.exit(0)
    if "--packed-only" in sys.argv:
        run(webgpu=True, packed_only=True)
        sys.exit(0)
    if "--renderer-only" in sys.argv:
        run(webgpu=True, renderer_only=True)
        sys.exit(0)
    run(webgpu="--webgpu" in sys.argv)
    run_export()
    run_masked_export()
    run_depth_export()
    run_focus_export()
