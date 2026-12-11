"""SAM 3.1 region concept detection and manifest persistence for Soundstage stills."""

from __future__ import annotations

import json
from pathlib import Path
import re

from h3_app.soundstage import voice_looks
from h3_app.soundstage.effect_cache import manifest_candidates
from h3_app.soundstage.effect_enhancement import revision
from h3_models import MODEL_SPECS

MODEL = "soundstage_sam31"
MASK_OUTPUT_NODE = "H3SaveDetectedMasks"
MASK_FOLDER = ".effect-masks"
OBJECTS = (
    "window", "skylight", "door", "archway", "lamp", "lantern", "candle", "fire",
    "fireplace", "umbrella", "awning", "pillar", "puddle", "screen", "mirror",
    "tree", "vehicle", "sign", "table", "chair", "book", "cup", "microphone", "telephone",
)
_EN_EXTRA_PATTERNS = {
    "window": r"\b(?:windows?|casement|porthole|windowpane|storefront glass)\b",
    "skylight": r"\b(?:skylights?|roof window|transom)\b",
    "door": r"\b(?:doors?|doorways?|gate|gates|hatch|entryway)\b",
    "archway": r"\b(?:archways?|arches|colonnade|alcove|balcony)\b",
    "lamp": r"\b(?:lamps?|streetlamp|streetlight|sconce|chandelier|headlight)\b",
    "lantern": r"\b(?:lanterns?)\b",
    "candle": r"\b(?:candles?|candlestick|taper)\b",
    "fire": r"\b(?:fires?|flames?|bonfire|campfire|torch|torches|brazier)\b",
    "fireplace": r"\b(?:fireplaces?|hearth)\b",
    "umbrella": r"\b(?:umbrellas?|parasol|brolly)\b",
    "awning": r"\b(?:awnings?|canopy|canopies|overhang|eaves|porch roof)\b",
    "pillar": r"\b(?:pillars?|columns?|post|posts)\b",
    "puddle": r"\b(?:puddles?|rainwater|wet pavement|wet street)\b",
    "vehicle": r"\b(?:vehicles?|car|cars|truck|train|tram|boat|ship|carriage|bicycle|motorcycle)\b",
}
_CJK_OBJECT_PATTERNS = (
    ("window", r"窗户|窗子|舷窗|窗框|落地窗|窗外|窗前|窗边|窗台|玻璃窗"),
    ("skylight", r"天窗|采光顶"),
    ("door", r"大门|木门|铁门|舱门|房门|车门|门口|门框|门帘"),
    ("archway", r"拱门|拱廊|门廊|牌楼|阳台|廊柱"),
    ("lamp", r"灯笼|台灯|路灯|壁灯|吊灯|油灯|提灯|汽灯|霓虹灯|探照灯|车灯|灯光"),
    ("candle", r"蜡烛|烛火|烛台|烛光"),
    ("fire", r"火焰|篝火|炉火|炭火|火把|火苗|火光|火盆"),
    ("fireplace", r"壁炉|炉膛"),
    ("umbrella", r"雨伞|油纸伞|阳伞|黑伞|长柄伞|伞面"),
    ("awning", r"雨棚|遮阳棚|屋檐|檐廊|凉亭|棚子"),
    ("pillar", r"柱子|石柱|木柱|立柱|门柱|电线杆"),
    ("puddle", r"水洼|积水|雨水倒影"),
    ("screen", r"屏幕|显示器|监视器|荧光屏|电脑屏|手机屏|大屏"),
    ("mirror", r"镜子|铜镜|后视镜|穿衣镜|玻璃镜"),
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
_CJK_BY_LABEL = {label: re.compile(pattern) for label, pattern in _CJK_OBJECT_PATTERNS}
_OBJECT_PATTERNS = tuple(
    (
        label,
        re.compile(_EN_EXTRA_PATTERNS.get(label, rf"\b{label}(?:s|es)?\b")),
        _CJK_BY_LABEL.get(label),
    )
    for label in OBJECTS
)
MERGE_LABELS = frozenset({"window", "skylight", "lamp", "lantern", "candle", "fire", "tree", "pillar", "awning", "puddle"})
MAX_REGIONS = 12

_ROLE_PATTERNS = (
    ("opening", re.compile(r"\b(?:window|skylight|door|doorway|archway|porthole|balcony|gate|aperture|glass pane|storefront)\b")),
    ("light_source", re.compile(r"\b(?:lamp|lantern|candle|fire|flame|fireplace|hearth|torch|chandelier|sconce|neon|streetlight|headlight|bulb)\b")),
    ("shelter", re.compile(r"\b(?:umbrella|parasol|brolly|awning|canopy|roof|eaves|overhang|gazebo|porch)\b")),
    ("surface", re.compile(r"\b(?:floor|ground|road|street|sidewalk|pavement|cobblestone|puddle|water|pond|river|lake|pool|sea|ocean|stream|canal|rainwater|mirror|wet floor|wet street)\b")),
    ("display", re.compile(r"\b(?:screen|monitor|television|tv|display|phone|tablet|laptop|radar)\b")),
    ("character", re.compile(r"\b(?:person|woman|man|boy|girl|child|kid|elder|figure|silhouette|character|detective|guard|soldier|monk|traveler|stranger|pilot|singer|dancer|actor|rider|driver|host|guest)\b")),
)


def classify_region_role(label: str | None, *, is_person: bool = False) -> str:
    """Classify a SAM region into a physical/semantic role for 3D shadows, rain, and VLM reasoning."""
    if is_person:
        return "character"
    text = str(label or "").strip().lower()
    if not text:
        return "object"
    for role, pattern in _ROLE_PATTERNS:
        if pattern.search(text):
            return role
    return "object"


def sam_detection_params(label: str | None) -> tuple[float, int]:
    """Return tuned (threshold, refine_iterations) for SAM 3.1 based on semantic region role."""
    role = classify_region_role(label)
    if role in ("light_source", "opening", "display"):
        return 0.42, 3
    if role in ("character", "shelter"):
        return 0.48, 3
    return 0.46, 3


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
        label for label, en_re, cjk_re in _OBJECT_PATTERNS
        if en_re.search(text) or (cjk_re is not None and cjk_re.search(raw_text))
    ]
    labels = list(dict.fromkeys([*descriptions, "person", *detected_words, "window", "door", "lamp"]))[:MAX_REGIONS]
    return labels, sorted(people)


def concepts(row, subjects):
    return concepts_with_people(row, subjects)[0]


def manifest_path(folder, image, labels):
    key = revision([MODEL_SPECS[MODEL].expected_sha256, 1, labels])[:16]
    return folder / MASK_FOLDER / f"{image}.{key}.json"


def grounding_report_path(folder, image):
    return Path(folder) / MASK_FOLDER / f"{image}.grounding.json"


def read_grounding_report(folder, image, *, dir_names=None) -> dict | None:
    report_name = f"{image}.grounding.json"
    if dir_names is not None and report_name not in dir_names:
        return None
    path = grounding_report_path(folder, image)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _load_manifest(path: Path, *, known_files=None) -> list | None:
    try:
        regions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(regions, list):
        return None
    if all(
        isinstance(region, dict)
        and isinstance(region.get("mask"), str)
        and (
            region["mask"] in known_files
            if known_files is not None
            else (path.parent / region["mask"]).is_file()
        )
        for region in regions
    ):
        return regions
    return None


def read_regions(folder, image, labels, *, dir_names=None):
    preferred = manifest_path(folder, image, labels)
    for path in manifest_candidates(Path(folder) / MASK_FOLDER, image, preferred, ".json", dir_names=dir_names):
        if (regions := _load_manifest(path, known_files=dir_names)) is not None:
            return regions
    return None


def refine_regions_with_decision(image_path: str | Path, regions: list[dict], *, api_key: str = "") -> list[dict]:
    """Optionally attach refined ``decision_role`` tags on detected regions via Gemini Decision."""
    if not regions or not Path(image_path).is_file():
        return regions
    try:
        from h3_app.soundstage import visual_decision

        role_map = visual_decision.verify_region_roles(image_path, regions, api_key=api_key)
        if not role_map:
            return regions
        updated = []
        for reg in regions:
            copy = dict(reg)
            label = str(reg.get("label") or reg.get("mask") or "")
            if label in role_map:
                copy["role"] = role_map[label]
            updated.append(copy)
        return updated
    except Exception:
        return regions
