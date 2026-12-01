"""Soundstage slot contracts: speaker and sound slot counts, input field names, and sampling presets."""

DRAMA3_VOICE_SLOTS = 16
DRAMA3_VISIBLE_SLOTS = 1

DRAMA3_SLOT_INPUT_NAMES = tuple(
    f"speaker_{speaker}_{field}"
    for speaker in range(DRAMA3_VOICE_SLOTS)
    for field in ("voice", "audio", "transcript")
)

DRAMA3_CAST_INPUT_NAMES = tuple(
    f"speaker_{speaker}_{field}"
    for speaker in range(DRAMA3_VOICE_SLOTS)
    for field in ("name", "description", "preview_text")
)

UPLOAD_VOICE = "Upload a clip"

DRAMA3_SOUND_SLOTS = 16
DRAMA3_VISIBLE_SOUND_SLOTS = 1

UPLOAD_SOUND = "Upload a clip"

DRAMA3_SOUND_SLOT_INPUT_NAMES = tuple(
    f"sound_{index}_{field}"
    for index in range(DRAMA3_SOUND_SLOTS)
    for field in ("preset", "audio", "name", "description", "duration")
)

DRAMA3_SAMPLING_PRESETS = {
    "Strict": (0.7, 0.7, 30),
    "Balance": (1.0, 0.9, 0),
    "Expressive": (2.0, 1.0, 30),
}
