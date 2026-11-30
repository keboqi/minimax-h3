"""Editable OpenRaster projects stored alongside their Media image."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from threading import RLock
from uuid import uuid4
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from PIL import Image

from h3_app.errors import H3Error

project_lock = RLock()


def layer_project_path(image: Path) -> Path:
    return image.with_name(f"{image.name}.ora")


def layer_project_revision(image: Path) -> str | None:
    """Return the stack revision for ``image``'s OpenRaster sidecar, or None if absent."""
    project = layer_project_path(image.resolve())
    if not project.exists() or project.is_symlink():
        return None
    try:
        with ZipFile(project) as archive:
            return sha256(archive.read("stack.xml")).hexdigest()
    except (BadZipFile, KeyError, OSError):
        try:
            info = project.stat()
            return f"corrupt:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
        except OSError:
            return None


def _layer_entry(layer_id: int) -> str:
    return f"data/layer_{layer_id:02d}.png"


def _png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _write_project(path: Path, size, layers, assets, *, image: Path | None = None):
    width, height = size
    root = ET.Element("image", w=str(width), h=str(height), name=Path(path.stem).stem, version="0.0.3")
    stack = ET.SubElement(root, "stack")
    for layer in layers:
        ET.SubElement(stack, "layer", {
            "src": _layer_entry(layer["id"]), "name": layer["name"],
            "x": str(layer["x"]), "y": str(layer["y"]),
            "opacity": str(layer["opacity"] / 100),
            "visibility": "visible" if layer["visible"] else "hidden",
            "composite-op": "svg:src-over",
        })
    composite = Image.new("RGBA", size)
    for layer in reversed(layers):
        if not layer["visible"] or not layer["opacity"]:
            continue
        with Image.open(BytesIO(assets[layer["id"]])) as source:
            pixels = source.copy()
        if layer["opacity"] < 100:
            opacity = layer["opacity"] / 100
            pixels.putalpha(pixels.getchannel("A").point(lambda value: round(value * opacity)))
        composite.alpha_composite(pixels, (layer["x"], layer["y"]))

    merged = _png(composite)
    composite.thumbnail((256, 256), Image.Resampling.LANCZOS)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary_image = (
        image.with_name(f".{image.name}.{uuid4().hex}.tmp")
        if image is not None else None
    )
    try:
        with ZipFile(temporary, "w") as output:
            output.writestr("mimetype", "image/openraster")
            output.writestr("stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
            output.writestr("mergedimage.png", merged)
            output.writestr("Thumbnails/thumbnail.png", _png(composite))
            for layer_id, pixels in assets.items():
                output.writestr(_layer_entry(layer_id), pixels)
        if temporary_image is not None:
            temporary_image.write_bytes(merged)
        backup = temporary.with_suffix(".bak") if temporary_image is not None and path.is_file() else None
        try:
            if backup is not None:
                copyfile(path, backup)
            temporary.replace(path)
        except OSError:
            if backup is not None:
                backup.unlink(missing_ok=True)
            raise
        try:
            if temporary_image is not None and image is not None:
                temporary_image.replace(image)
        except OSError:
            if backup is not None:
                backup.replace(path)
            else:
                path.unlink()
            raise
        if backup is not None:
            backup.unlink()
    finally:
        temporary.unlink(missing_ok=True)
        if temporary_image is not None:
            temporary_image.unlink(missing_ok=True)
    return merged


def create_layer_project(image: Path, frames: list[Path], size: tuple[int, int]) -> None:
    """Publish one gallery PNG with an editable stack of full-canvas RGBA images."""
    assets, layers = {}, []
    for index, frame in enumerate(frames, 1):
        with Image.open(frame) as pixels:
            if pixels.mode != "RGBA" or pixels.size != size:
                raise H3Error("Ming returned a layer without the expected RGBA canvas.")
            assets[index] = _png(pixels)
        layers.append({"id": index, "name": f"Layer {index}", "x": 0, "y": 0, "opacity": 100, "visible": True})
    _write_project(layer_project_path(image), size, layers, assets, image=image)


def _read_stack(project: ZipFile) -> dict:
    data = project.read("stack.xml")
    root = ET.fromstring(data)
    layers = []
    for layer in root.findall("./stack/layer"):
        layer_id = int(Path(layer.attrib["src"]).stem.removeprefix("layer_"))
        layers.append({
            "id": layer_id, "name": layer.attrib["name"],
            "x": int(layer.attrib["x"]), "y": int(layer.attrib["y"]),
            "opacity": round(float(layer.attrib["opacity"]) * 100),
            "visible": layer.attrib["visibility"] == "visible",
        })
    return {"width": int(root.attrib["w"]), "height": int(root.attrib["h"]),
            "layers": layers, "revision": sha256(data).hexdigest()}


def read_layer_project(path: Path) -> dict:
    try:
        with ZipFile(path) as project:
            return _read_stack(project)
    except (BadZipFile, ET.ParseError, KeyError, OSError, ValueError) as exc:
        raise H3Error("This layer project could not be opened.") from exc


def read_layer_png(path: Path, layer_id: int | None = None) -> bytes:
    try:
        with ZipFile(path) as project:
            return project.read("mergedimage.png" if layer_id is None else _layer_entry(layer_id))
    except (BadZipFile, KeyError, OSError) as exc:
        raise H3Error("This layer image is unavailable.") from exc


def save_layer_project(path: Path, revision, edits, *, image: Path | None = None) -> dict:
    try:
        with ZipFile(path) as project:
            current = _read_stack(project)
            if revision != current["revision"]:
                raise H3Error("This project changed. Reopen it to load the latest layers.")
            assets = {layer["id"]: project.read(_layer_entry(layer["id"])) for layer in current["layers"]}
    except (BadZipFile, ET.ParseError, KeyError, OSError, ValueError) as exc:
        raise H3Error("This layer project could not be opened.") from exc

    width, height = current["width"], current["height"]
    if not isinstance(edits, list) or len(edits) != len(assets):
        raise H3Error("The edit must include each project layer once.")
    clean, seen = [], set()
    for edit in edits:
        if not isinstance(edit, dict):
            raise H3Error("Invalid layer edit.")
        layer_id, name = edit.get("id"), edit.get("name")
        x, y, opacity, visible = (edit.get(key) for key in ("x", "y", "opacity", "visible"))
        if type(layer_id) is not int or layer_id not in assets or layer_id in seen:
            raise H3Error("The edit must include each project layer once.")
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 80
                or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF or ord(char) in (0xFFFE, 0xFFFF) for char in name)):
            raise H3Error("Enter a layer name of 1 to 80 characters.")
        if (type(x) is not int or not -width <= x <= width
                or type(y) is not int or not -height <= y <= height
                or type(opacity) is not int or not 0 <= opacity <= 100 or type(visible) is not bool):
            raise H3Error("Invalid layer position, opacity, or visibility.")
        clean.append({"id": layer_id, "name": name.strip(), "x": x, "y": y, "opacity": opacity, "visible": visible})
        seen.add(layer_id)
    target = image
    if target is None and path.name.endswith(".ora"):
        candidate = path.with_name(path.name.removesuffix(".ora"))
        if candidate.is_file() and not candidate.is_symlink():
            target = candidate
    if target is not None and target.is_symlink():
        raise H3Error("This layer image cannot be updated.")
    try:
        _write_project(path, (width, height), clean, assets, image=target)
    except OSError as exc:
        raise H3Error("Could not save the layer project. Close any other apps using the files and try again.") from exc
    return read_layer_project(path)
