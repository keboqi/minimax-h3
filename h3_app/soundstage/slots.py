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

SOUNDSTAGE_SOUND_SLOTS = 16
SOUNDSTAGE_VISIBLE_SOUND_SLOTS = 1

UPLOAD_SOUND = "Upload a clip"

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
