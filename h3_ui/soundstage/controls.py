"""Soundstage slot contracts: how many speaker and sound slots a project has, and their API names.

The writer and examples answer with one value per slot, shaped by ``_slot_visibility``.
"""

import gradio as gr

from h3_app.soundstage.slots import (
    SOUNDSTAGE_CAST_INPUT_NAMES,
    DRAMA3_SAMPLING_PRESETS,
    SOUNDSTAGE_SLOT_INPUT_NAMES,
    SOUNDSTAGE_SOUND_SLOTS,
    SOUNDSTAGE_SOUND_SLOT_INPUT_NAMES,
    SOUNDSTAGE_VISIBLE_SLOTS,
    SOUNDSTAGE_VISIBLE_SOUND_SLOTS,
    SOUNDSTAGE_VOICE_SLOTS,
    UPLOAD_SOUND,
    UPLOAD_VOICE,
)


def _clamp_count(count, total):
    try:
        return max(1, min(total, int(count or 1)))
    except (TypeError, ValueError):
        return 1


def _slot_visibility(count, previous=None, total=SOUNDSTAGE_VOICE_SLOTS):
    """Show ``count`` slots; disable Add at the limit and Remove at one slot.

    With the ``previous`` count only slots whose visibility changes are sent:
    each visibility update of an unrendered slot makes Gradio re-walk its layout.
    """
    count = _clamp_count(count, total)
    if previous is not None:
        previous = _clamp_count(previous, total)
        if previous == count:
            return (gr.skip(),) * (total + 3)
    groups = [gr.skip() if previous is not None and (index < count) == (index < previous)
              else gr.update(visible=index < count) for index in range(total)]
    return (count, *groups, gr.update(interactive=count < total), gr.update(interactive=count > 1))


def _sound_slot_visibility(count, previous=None):
    """Show ``count`` sound slots; disable Add at the limit and Remove at one slot."""
    return _slot_visibility(count, previous, SOUNDSTAGE_SOUND_SLOTS)

