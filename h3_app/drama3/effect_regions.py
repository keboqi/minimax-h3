"""SAM 3.1 region concept detection and manifest persistence for Soundstage stills."""

from __future__ import annotations

import json
from pathlib import Path
import re

from h3_app.drama3 import voice_looks
from h3_app.drama3.effect_enhancement import revision
from h3_models import MODEL_SPECS

MODEL = "soundstage_sam31"
MASK_OUTPUT_NODE = "H3SaveDetectedMasks"
MASK_FOLDER = ".effect-masks"
OBJECTS = (
    "window", "door", "lamp", "candle", "screen", "mirror", "fire", "tree",
    "vehicle", "sign", "table", "chair", "book", "cup", "microphone", "telephone",
)
_CJK_OBJECT_PATTERNS = (
    ("window", r"窗户|窗子|舷窗|窗框|落地窗|天窗|窗外|窗前|窗边|窗台"),
    ("door", r"大门|木门|铁门|舱门|房门|车门|拱门|门口|门框|门帘"),
    ("lamp", r"灯笼|台灯|路灯|壁灯|吊灯|油灯|提灯|汽灯|霓虹灯|探照灯|车灯|灯光"),
    ("candle", r"蜡烛|烛火|烛台|烛光"),
    ("screen", r"屏幕|显示器|监视器|荧光屏|电脑屏|手机屏|大屏"),
    ("mirror", r"镜子|铜镜|后视镜|穿衣镜|玻璃镜"),
    ("fire", r"火焰|篝火|炉火|炭火|火把|火苗|火光|壁炉|火盆"),
    ("tree", r"大树|古树|松树|柳树|竹林|树林|树枝|树干|树冠"),
    ("vehicle", r"汽车|轿车|卡车|列车|火车|电车|船只|渔船|木船|潜艇|飞船|马车"),
    ("sign", r"招牌|路牌|指示牌|告示牌|灯牌|站牌"),
    ("table", r"桌子|木桌|书桌|餐桌|茶几|案几|柜台|讲台|工作台"),
    ("chair", r"椅子|木椅|长椅|扶手椅|座椅|板凳"),
    ("book", r"书本|古籍|书籍|卷宗|笔记本|日记本|账本|书册"),
    ("cup", r"茶杯|酒杯|水杯|咖啡杯|瓷杯|玻璃杯|茶碗"),
    ("microphone", r"麦克风|话筒|广播话筒"),
    ("telephone", r"电话|听筒|话机|对讲机|步话机"),
)
MERGE_LABELS = frozenset({"window", "lamp", "candle", "fire", "tree"})
MAX_REGIONS = 12


def concepts_with_people(row, subjects):
    descriptions = []
    people = {"person", "woman", "man"}
    for key in row.get("subjects", []):
        subject = subjects.get(key)
        if not subject or subject.get("kind") == "locations":
            continue
        if subject.get("kind") == "props":
            descriptions.append(key.replace("_", " ").lower())
        else:
            anchor = str(subject.get("anchor") or "")
            words = anchor.split(",")
            name = key.replace("_", " ").casefold()
            phrase = next((part.strip() for part in words if part.strip() and part.strip().casefold() != name), "")
            if phrase and phrase.isascii():
                descriptions.append(phrase.lower())
                people.add(phrase.lower())
            elif phrase:
                sex = voice_looks.gender(anchor)
                if sex == "female":
                    descriptions.append("woman")
                elif sex == "male":
                    descriptions.append("man")
    raw_text = " ".join((
        row.get("prompt", ""),
        row.get("beat", ""),
        *(subjects[key]["anchor"] for key in row.get("subjects", []) if key in subjects),
    ))
    text = raw_text.lower()
    detected_words = [
        label for label in OBJECTS
        if re.search(rf"\b{label}(?:s|es)?\b", text)
        or any(target == label and re.search(pattern, raw_text) for target, pattern in _CJK_OBJECT_PATTERNS)
    ]
    labels = list(dict.fromkeys([*descriptions, "person", *detected_words, "window", "door", "lamp"]))[:MAX_REGIONS]
    return labels, sorted(people)


def concepts(row, subjects):
    return concepts_with_people(row, subjects)[0]


def manifest_path(folder, image, labels):
    key = revision([MODEL_SPECS[MODEL].expected_sha256, 1, labels])[:16]
    return folder / MASK_FOLDER / f"{image}.{key}.json"


def _load_manifest(path: Path) -> list | None:
    try:
        regions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(regions, list):
        return None
    if all(
        isinstance(region, dict)
        and isinstance(region.get("mask"), str)
        and (path.parent / region["mask"]).is_file()
        for region in regions
    ):
        return regions
    return None


def _manifest_sort_key(path: Path) -> tuple[int, str]:
    try:
        return (path.stat().st_mtime_ns, path.name)
    except OSError:
        return (-1, path.name)


def read_regions(folder, image, labels):
    exact = manifest_path(folder, image, labels)
    if (regions := _load_manifest(exact)) is not None:
        return regions
    mask_dir = Path(folder) / MASK_FOLDER
    if not mask_dir.is_dir():
        return None
    pattern = re.compile(rf"{re.escape(str(image))}\.[0-9a-f]{{16}}\.json")
    try:
        candidates = [
            entry
            for entry in mask_dir.iterdir()
            if entry != exact and pattern.fullmatch(entry.name) and entry.is_file()
        ]
    except OSError:
        return None
    for candidate in sorted(candidates, key=_manifest_sort_key, reverse=True):
        if (regions := _load_manifest(candidate)) is not None:
            return regions
    return None
