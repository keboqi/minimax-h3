"""Soundstage slot contracts: speaker and sound slot counts, input field names, and sampling presets."""

SOUNDSTAGE_VOICE_SLOTS = 16
SOUNDSTAGE_VISIBLE_SLOTS = 1

SOUNDSTAGE_SLOT_INPUT_NAMES = tuple(
    f"speaker_{speaker}_{field}"
    for speaker in range(SOUNDSTAGE_VOICE_SLOTS)
    for field in ("voice", "audio", "transcript")
)

SOUNDSTAGE_CAST_INPUT_NAMES = tuple(
    f"speaker_{speaker}_{field}"
    for speaker in range(SOUNDSTAGE_VOICE_SLOTS)
    for field in ("name", "description", "preview_text")
)

UPLOAD_VOICE = "Upload a clip"

# Fixed width of the published Gradio signature. Page projects grow beyond it.
SOUNDSTAGE_SOUND_SLOTS = 16
SOUNDSTAGE_VISIBLE_SOUND_SLOTS = 1

UPLOAD_SOUND = "Upload a clip"


def sound_slot_count(data: dict) -> int:
    """Include hidden slots retained by Remove and pad legacy positional calls."""
    count = max(SOUNDSTAGE_SOUND_SLOTS, int(data.get("shown_sound_slots") or 1))
    for key in data:
        if key.startswith("sound_"):
            index, sep, _ = key[6:].partition("_")
            if sep and index.isdecimal():
                count = max(count, int(index) + 1)
    return count


def sync_script_sounds(data: dict) -> None:
    """Match by name, keeping existing clips and manual settings in their original slots."""
    from h3_app.drama3.serving.tree import clean_sound_slot_name, extract_script_sounds
    from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED

    if data.get("script_mode") != DRAMA3_SCRIPT_ADVANCED:
        return
    sounds = extract_script_sounds(data.get("text") or "")
    names = {}
    occupied = set()
    for slot in range(sound_slot_count(data)):
        prefix = f"sound_{slot}_"
        name = clean_sound_slot_name(data.get(prefix + "save_name") or "")
        if name:
            names[name.casefold()] = slot
        if (name or data.get(prefix + "audio") or data.get(prefix + "description")
                or data.get(prefix + "preset") not in (None, "", UPLOAD_SOUND)):
            occupied.add(slot)

    free = 0
    shown = int(data.get("shown_sound_slots") or 1)
    for sound in sounds:
        key = sound["name"].casefold()
        if key not in names:
            while free in occupied:
                free += 1
            names[key] = free
            occupied.add(free)
            data[f"sound_{free}_save_name"] = sound["name"]
            data[f"sound_{free}_duration"] = sound["duration"]
        slot = names[key]
        for field in ("description", "duration"):
            if not data.get(f"sound_{slot}_{field}"):
                data[f"sound_{slot}_{field}"] = sound[field]
        shown = max(shown, slot + 1)
    data["shown_sound_slots"] = shown
    data["_dynamic_sound_slots"] = True


def upgrade_sound_slots(data: dict) -> dict:
    """Expand previously truncated projects on read, persisting only on the next edit."""
    if not data.get("_dynamic_sound_slots") and data.get("shown_sound_slots") == SOUNDSTAGE_SOUND_SLOTS:
        sync_script_sounds(data)
    return data

SOUNDSTAGE_SOUND_SLOT_INPUT_NAMES = tuple(
    f"sound_{index}_{field}"
    for index in range(SOUNDSTAGE_SOUND_SLOTS)
    for field in ("preset", "audio", "name", "description", "duration")
)

DRAMA3_SAMPLING_PRESETS = {
    "Strict": (0.7, 0.7, 30),
    "Balance": (1.0, 0.9, 0),
    "Expressive": (2.0, 1.0, 30),
}
