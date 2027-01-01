"""One transparent NB3 image per WebGL2 sheet, with no billable retry loop."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np
from PIL import Image

from h3_app.errors import H3Error
from h3_app.generation.hosted_image import RATE_LIMITERS, _gemini_image
from h3_app.hosted_image import GEMINI_NANO_BANANA_3, NANO_BANANA, hosted_image_endpoint
from h3_app.jobs import check_cancelled
from .store import _atomic_write_bytes


@dataclass(frozen=True)
class Sheet:
    name: str
    cols: int
    parts: tuple[str, ...]
    required: tuple[int, ...]

    @property
    def rows(self) -> int:
        return len(self.parts) // self.cols

    def prompt(self, character: str = "") -> str:
        lead = (
            f"Create ONE {'vertical 2:3' if self.cols == self.rows else 'square'} transparent PNG sprite sheet "
            f"with {self.cols} columns and {self.rows} rows "
            f"of equal vertical 2:3 cells. Design a single character. {character} "
            "Draw the complete portrait in the first cell. Derive all the other cells from that exact portrait. "
            if character
            else f"Edit this {self.cols} by {self.rows} repeated reference grid into ONE transparent PNG sprite sheet. "
        )
        if self.name == "single":
            lead += "All sixteen cells use exactly the same full bust framing. Never zoom in on eyes or face. "
        instructions = [
            lead
            + "Return one flat image only. Keep every equal cell the original size and position with no margins, "
            "gutters, labels, borders, shadows or checkerboard. For each cell keep ONLY the parts specified below. "
            "Erase everything else to transparent alpha. Do not enlarge, move, center or restyle a part. "
            "Preserve original coordinates, line widths, colors, fine details and antialiased edges. "
            "Cells must overlay exactly when stacked. Do not invent absent accessories or hair."
        ]
        for index, part in enumerate(self.parts):
            row, col = divmod(index, self.cols)
            instructions.append(f"Row {row + 1} column {col + 1}: {part}")
        return "\n".join(instructions)


BODY = Sheet(
    "body",
    2,
    (
        "Rear hair only, continuous dark inner hair behind the face, jaw and neck. No face-shaped hole.",
        "Neck, shoulders and dressed torso only. Complete clothing behind hair and extend neck under jaw.",
        "Whole head including ears, face, features, bangs and long side locks. No rear hair, accessories or neck.",
        "Headwear and accessories only, including glasses, hairpins or horns. Leave fully transparent if absent.",
    ),
    (1, 2),
)

PORTRAIT = Sheet(
    "portrait",
    3,
    (
        "Finished front-facing bust portrait including all hair, clothing and accessories.",
        *BODY.parts,
        "Interior rear-hair shadow only, solid behind the face from crown to nape. Transparent if bald.",
    ),
    (0, 2, 3),
)

HEAD = Sheet(
    "head",
    3,
    (
        "Bare face skin with ears, chin outline, forehead and temples completed under hair. No features or hair.",
        "Both eyebrows AND a separate compact rounded 'oo' pout at the lips. Leave a transparent gap.",
        "Both open eye whites only, complete beneath the irises. No lashes, irises or skin.",
        "Nose shading AND closed neutral mouth line only.",
        "Both round iris discs with pupils and original white catchlights, complete under eyelids. No eye whites.",
        "Front bangs and crown hair only.",
        "Both side locks only, complete from roots to tips. Keep center transparent.",
        "Two closed blink lines AND a separate speaking 'ah' mouth with dark cavity, upper teeth, tongue and lip rim.",
        "Upper and lower lashes of both OPEN eyes, including creases. Transparent between rims, no whites or irises.",
    ),
    (0, 1, 2, 3, 4, 7, 8),
)


# All 16 cells use the portrait coordinate system. The final pair separates
# upper and lower lashes at generation time, including their overlapping tips.
SINGLE = Sheet(
    "single",
    4,
    (
        *PORTRAIT.parts,
        *HEAD.parts[:-1],
        "Upper lashes and eyelid creases of both OPEN eyes only. No eyeballs, skin or eyebrows.",
        "Lower eyelid rims and lower lashes of both OPEN eyes only. No eyeballs or skin.",
    ),
    (*PORTRAIT.required, 6, 7, 8, 9, 10, 13, 14),
)


def sheet_options(resolution: str, scale: int) -> tuple[str, int]:
    if (
        resolution not in ("2K", "4K")
        or type(scale) is not int
        or scale not in (1, 2, 4)
        or (resolution == "4K" and scale != 1)
    ):
        raise H3Error("Choose native 4K or 2K with optional 2× or 4× local upscaling.")
    return resolution, scale


def enlarge_tiles(tiles: list[Image.Image], scale: int) -> None:
    """Resize isolated cells in premultiplied alpha before registration and cutting."""
    if scale == 1:
        return
    for index, tile in enumerate(tiles):
        check_cancelled()
        tiles[index] = tile.resize(
            (tile.width * scale, tile.height * scale), Image.Resampling.LANCZOS
        )


def enlarge_int8(tiles: list[Image.Image], scale: int, runtime, report: Callable[[str], None]) -> None:
    """Super-resolve RGB crops only. Keep the source masks and panel coordinates."""
    from h3_app.imaging import kandinsky_imagesr
    from h3_app.serve.client import shared_h3_serve

    if shared_h3_serve(runtime).settings.endpoint_url:
        raise H3Error("Local INT8 sheet upscaling requires a local h3-serve runtime.")
    with TemporaryDirectory(prefix="webgl-int8-") as temp:
        crops = {}
        inputs = []
        for i, tile in enumerate(tiles):
            check_cancelled()
            box = tile.getchannel("A").point(lambda a: 255 if a >= 32 else 0).getbbox()
            if not box:
                continue
            x, y, right, bottom = box
            # Give the model context around fine linework without adjacent cells.
            bounds = (x - 12, y - 12, right + 12, bottom + 12)
            patch = tile.crop(bounds)
            rgb = Image.new("RGB", patch.size, (150, 150, 150))
            rgb.paste(patch, mask=patch.getchannel("A"))
            path = Path(temp) / f"{i}.png"
            rgb.save(path)
            inputs.append((str(i), path))
            crops[i] = bounds
        outputs = kandinsky_imagesr.upscale_images(
            inputs, scale=scale, precision="int8", creativity=1, runtime=runtime,
            output_dir=Path(temp), report=report,
        )
        for i, tile in enumerate(tiles):
            check_cancelled()
            size = (tile.width * scale, tile.height * scale)
            result = Image.new("RGBA", size)
            if i in crops:
                bounds = tuple(v * scale for v in crops[i])
                base = tile.resize(size, Image.Resampling.LANCZOS).crop(bounds)
                with Image.open(outputs[str(i)]) as sr:
                    if sr.size != base.size:
                        raise H3Error(f"Unexpected INT8 output size for WebGL2 cell {i + 1}.")
                    # Reject the neutral matte at translucent edges while reaching full SR opacity inside.
                    alpha = base.getchannel("A")
                    weight = alpha.point(lambda a: min(255, max(0, (a - 165) * 4)))
                    base.paste(sr.convert("RGB"), mask=weight)
                    base.putalpha(alpha)
                result.paste(base, bounds)
            tiles[i] = result


def _reference(image: Image.Image, side: int) -> bytes:
    tile = image.convert("RGB")
    limit = 3072 // side
    tile.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    grid = Image.new("RGB", (tile.width * side, tile.height * side))
    for y in range(side):
        for x in range(side):
            grid.paste(tile, (x * tile.width, y * tile.height))
    buf = io.BytesIO()
    grid.save(buf, "PNG", compress_level=2)
    return buf.getvalue()


def split_sheet(raw: bytes, layout: Sheet, aspect: str) -> list[Image.Image]:
    """Use rounded boundaries so 4096px divides into three cells without pixel loss."""
    cols, rows = layout.cols, layout.rows
    aw, ah = map(int, aspect.split(":"))
    with Image.open(io.BytesIO(raw)) as image:
        w, h = image.size
        if w < cols * 64 or h < rows * 64 or abs((w * ah) / (h * aw) - 1) > 0.025:
            raise H3Error(f"Invalid WebGL2 {layout.name} sheet dimensions {w}×{h}.")
        if "A" not in image.getbands() and "transparency" not in image.info:
            raise H3Error(f"WebGL2 {layout.name} sheet has no transparency.")
        tiles = []
        for index, part in enumerate(layout.parts):
            row, col = divmod(index, cols)
            tile = image.crop(
                (
                    round(col * w / cols),
                    round(row * h / rows),
                    round((col + 1) * w / cols),
                    round((row + 1) * h / rows),
                )
            ).convert("RGBA")
            alpha = np.asarray(tile.getchannel("A"))
            if np.mean(alpha < 16) < 0.02:
                raise H3Error(
                    f"Opaque WebGL2 {layout.name} cell {index + 1}. Expected isolated artwork."
                )
            if index in layout.required and np.count_nonzero(alpha >= 64) < 8:
                raise H3Error(
                    f"Empty WebGL2 {layout.name} cell {index + 1}. Expected {part}"
                )
            tiles.append(tile)
    return tiles


@dataclass
class SheetResult:
    tiles: list[Image.Image]
    path: Path
    raw: bytes | None

    def accept(self) -> None:
        if self.raw is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(self.path, self.raw)
            self.raw = None


def generate_sheet(
    image: Image.Image | None,
    layout: Sheet,
    aspect: str,
    cache_dir: Path,
    report: Callable[[str], None],
    *,
    character: str = "",
    resolution: str = "4K",
) -> SheetResult:
    endpoint = hosted_image_endpoint(NANO_BANANA)
    if endpoint is None:
        raise H3Error(
            "Configure Nano Banana 3 in System before building a WebGL2 host."
        )
    if character:
        reference = b""
        if image is not None:
            photo = image.copy()
            photo.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            photo.save(buf, "PNG")
            reference = buf.getvalue()
    else:
        if image is None:
            raise H3Error("A portrait is required to split an existing WebGL2 host.")
        reference = _reference(image, layout.cols)
    prompt = layout.prompt(character)
    key = hashlib.sha256(
        f"{endpoint.url}|{GEMINI_NANO_BANANA_3}|{resolution}|{aspect}|{prompt}".encode()
    )
    key.update(reference)
    path = (
        cache_dir / "portrait_sheet.png"
        if character
        else cache_dir / f"{layout.name}-{key.hexdigest()[:24]}.png"
    )
    if path.is_file():
        try:
            tiles = split_sheet(path.read_bytes(), layout, aspect)
        except (OSError, ValueError, H3Error):
            report(f"Unreadable cached {layout.name} sheet. Requesting a replacement.")
        else:
            report(f"Reusing validated {layout.name} sheet.")
            return SheetResult(tiles, path, None)

    check_cancelled()
    RATE_LIMITERS[NANO_BANANA].acquire(
        endpoint.url,
        NANO_BANANA,
        api_key=endpoint.api_key,
        on_wait=lambda delay: report(f"Waiting {delay:.0f}s for Nano Banana quota…"),
    )
    check_cancelled()
    raw = _gemini_image(
        endpoint,
        GEMINI_NANO_BANANA_3,
        prompt,
        resolution,
        [(layout.name, reference, "image/png")] if reference else [],
        aspect_ratio=aspect,
        background="transparent",
        grounding="off",
        thinking_level="high",
    )
    if not isinstance(raw, bytes):
        raise H3Error(
            "Expected one transparent WebGL2 sheet. No automatic retry was made."
        )
    try:
        return SheetResult(split_sheet(raw, layout, aspect), path, raw)
    except (OSError, ValueError) as exc:
        raise H3Error(f"Unreadable WebGL2 {layout.name} sheet.") from exc


def check_motion_parts(parts: dict[str, Image.Image]) -> None:
    """Reject obvious blank or misregistered cuts before caching the face sheet."""
    for key in ("face_base", "mouth_closed", "mouth_cavity", "mouth_pout"):
        if not parts[key].getbbox():
            raise H3Error(
                f"Missing {key} in WebGL2 sheets. No automatic retry was made."
            )
    for side in ("R", "L"):

        def mask(role: str) -> np.ndarray:
            return np.asarray(parts[f"eye_{side}_{role}"].getchannel("A")) >= 64

        white = mask("sclera")
        iris = mask("iris")
        if (
            not white.any()
            or not iris.any()
            or (white & iris).sum() < 0.20 * iris.sum()
        ):
            raise H3Error(
                f"Eye {side} is misaligned on the head sheet. Check the portrait or try separate layers."
            )
        if not mask("closed").any() or not mask("lashes_upper").any():
            raise H3Error(
                f"Missing blink or lashes for eye {side}. No automatic retry was made."
            )
