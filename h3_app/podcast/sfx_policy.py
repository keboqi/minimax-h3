"""Content-adaptive SFX style profiles, density levels (Low -> Rich), role specs, and auto-detection.

Single source of truth shared across Podcast schema, SFX planner prompts, Gemini Decision Gate 4,
stereo DSP compositing, and Step 4 UI controls.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Expanded SFX Roles (backward-compatible superset of the original 4 roles)
# ---------------------------------------------------------------------------

SFX_ROLE_SPECS: dict[str, dict[str, Any]] = {
    "intro_stinger": {
        "id": "intro_stinger",
        "label": "Intro Stinger",
        "short_label": "Intro",
        "layer": "bridge",
        "is_bed": False,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (1.8, 5.0),
        "default_duration_s": 2.5,
        "gain_range_db": (-14.0, -8.0),
        "default_gain_db": -10.5,
        "duck_db": -5.0,
    },
    "intro_bed": {
        "id": "intro_bed",
        "label": "Intro Music Bed",
        "short_label": "Intro Bed",
        "layer": "bed",
        "is_bed": True,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": True,
        "default_loop": False,
        "duration_range_s": (5.0, 20.0),
        "default_duration_s": 10.0,
        "gain_range_db": (-22.0, -12.0),
        "default_gain_db": -16.0,
        "duck_db": -10.0,
    },
    "chapter_transition": {
        "id": "chapter_transition",
        "label": "Chapter Transition",
        "short_label": "Transition",
        "layer": "bridge",
        "is_bed": False,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (1.4, 3.5),
        "default_duration_s": 2.0,
        "gain_range_db": (-14.0, -8.0),
        "default_gain_db": -11.5,
        "duck_db": -5.0,
    },
    "reveal_accent": {
        "id": "reveal_accent",
        "label": "Reveal / Insight Accent",
        "short_label": "Reveal",
        "layer": "bridge",
        "is_bed": False,
        "end_anchor": False,
        "onset_trim": True,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (1.2, 3.0),
        "default_duration_s": 1.6,
        "gain_range_db": (-14.0, -8.0),
        "default_gain_db": -11.5,
        "duck_db": -4.0,
    },
    "comic_sting": {
        "id": "comic_sting",
        "label": "Comic / Reaction Sting",
        "short_label": "Comic",
        "layer": "punch",
        "is_bed": False,
        "end_anchor": False,
        "onset_trim": True,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (0.8, 2.4),
        "default_duration_s": 1.4,
        "gain_range_db": (-13.0, -7.0),
        "default_gain_db": -10.0,
        "duck_db": -2.5,
    },
    "story_foley": {
        "id": "story_foley",
        "label": "Story / World Foley",
        "short_label": "Foley",
        "layer": "bridge",
        "is_bed": False,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (1.5, 5.0),
        "default_duration_s": 2.6,
        "gain_range_db": (-16.0, -9.0),
        "default_gain_db": -12.5,
        "duck_db": -6.0,
    },
    "underscore_bed": {
        "id": "underscore_bed",
        "label": "Music Underscore Bed",
        "short_label": "Underscore",
        "layer": "bed",
        "is_bed": True,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": True,
        "default_loop": True,
        "duration_range_s": (8.0, 45.0),
        "default_duration_s": 18.0,
        "gain_range_db": (-26.0, -15.0),
        "default_gain_db": -20.0,
        "duck_db": -11.0,
    },
    "ambience_bed": {
        "id": "ambience_bed",
        "label": "Atmosphere / Ambience Bed",
        "short_label": "Ambience",
        "layer": "bed",
        "is_bed": True,
        "end_anchor": False,
        "onset_trim": False,
        "vocal_eq": True,
        "default_loop": True,
        "duration_range_s": (8.0, 45.0),
        "default_duration_s": 20.0,
        "gain_range_db": (-28.0, -17.0),
        "default_gain_db": -21.5,
        "duck_db": -9.0,
    },
    "outro_stinger": {
        "id": "outro_stinger",
        "label": "Outro Stinger",
        "short_label": "Outro",
        "layer": "bridge",
        "is_bed": False,
        "end_anchor": True,
        "onset_trim": False,
        "vocal_eq": False,
        "default_loop": False,
        "duration_range_s": (2.0, 5.0),
        "default_duration_s": 3.5,
        "gain_range_db": (-14.0, -8.0),
        "default_gain_db": -10.0,
        "duck_db": -5.0,
    },
    "outro_bed": {
        "id": "outro_bed",
        "label": "Outro Music Bed",
        "short_label": "Outro Bed",
        "layer": "bed",
        "is_bed": True,
        "end_anchor": True,
        "onset_trim": False,
        "vocal_eq": True,
        "default_loop": False,
        "duration_range_s": (5.0, 20.0),
        "default_duration_s": 10.0,
        "gain_range_db": (-22.0, -12.0),
        "default_gain_db": -15.5,
        "duck_db": -10.0,
    },
}

SFX_ROLES: tuple[str, ...] = tuple(SFX_ROLE_SPECS.keys())
SFX_BED_ROLES: frozenset[str] = frozenset(k for k, v in SFX_ROLE_SPECS.items() if v["is_bed"])
SFX_END_ANCHOR_ROLES: frozenset[str] = frozenset(k for k, v in SFX_ROLE_SPECS.items() if v["end_anchor"])

# ---------------------------------------------------------------------------
# SFX Density Levels (Low -> Balanced -> Rich)
# ---------------------------------------------------------------------------

SFX_LEVEL_ORDER: tuple[str, ...] = ("auto", "low", "balanced", "rich")
SFX_CONCRETE_LEVELS: tuple[str, ...] = ("low", "balanced", "rich")

SFX_LEVEL_SPECS: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "label": "Auto (Match Content)",
        "short_label": "Auto",
        "description": "Automatically selects the ideal SFX density for the detected show style.",
    },
    "low": {
        "id": "low",
        "label": "Low · Minimal",
        "short_label": "Low",
        "description": "Clean broadcast restraint: essential show intro/outro and at most 1 key transition; zero continuous beds or foley.",
        "decision_min_fit": 0.55,
        "planner_rule": (
            "LOW / MINIMAL DENSITY: Keep the episode ultra-clean and voice-first. Emit ONLY essential framing "
            "(opening stinger, closing stinger, and at most one major chapter pivot). Skip routine chapters completely; "
            "emit ZERO continuous beds and ZERO foley."
        ),
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced · Standard",
        "short_label": "Balanced",
        "description": "Polished studio production: cohesive intro/outro themes, reusable chapter bridges, and selective highlights at genuine twists or laughs.",
        "decision_min_fit": 0.45,
        "planner_rule": (
            "BALANCED / STANDARD DENSITY: Deliver a polished, lively show rhythm with a recognizable opening and closing theme, "
            "consistent reusable chapter bridges (shared `motif_id`), and 1–2 well-timed accents per chapter where a genuine twist, "
            "punchline, or vivid moment earns emphasis—never cluttering routine back-and-forth."
        ),
    },
    "rich": {
        "id": "rich",
        "label": "Rich · Immersive",
        "short_label": "Rich",
        "description": "Full audio-produced soundscape: intro/outro music beds, chapter bridges, frequent punchlines/reveals, plus tasteful mood beds or story foley suited to the show style.",
        "decision_min_fit": 0.36,
        "planner_rule": (
            "RICH / IMMERSIVE DENSITY: Produce a vivid, entertaining, high-craft soundscape tailored to this show's genre! "
            "Use musical intro/outro beds, consistent reusable chapter bridges (`motif_id`), expressive accents on twists, jokes, "
            "or energy peaks, and tasteful background beds or illustrative story foley where allowed by the show profile. "
            "Still keep dialogue crystal clear—place punchy hits in `[GAP]` pockets or `-150ms` lead-ins, and keep beds quiet (`-24` to `-18 dB`)."
        ),
    },
}

# ---------------------------------------------------------------------------
# Content-Adaptive Show Style Profiles
# ---------------------------------------------------------------------------

SFX_PROFILE_ORDER: tuple[str, ...] = (
    "auto",
    "professional",
    "comedy",
    "kids",
    "adult_chill",
    "storytelling",
)
SFX_CONCRETE_PROFILES: tuple[str, ...] = (
    "professional",
    "comedy",
    "kids",
    "adult_chill",
    "storytelling",
)

COMMON_HARD_GUARDRAILS = (
    "NEVER propose noisy or distracting foley over speech: "
    "NO desk taps, paper rustles, chair creaks, keyboard clicks, coughs, applause, laugh tracks, crowds, or spoken vocals."
)

SFX_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "auto": {
        "id": "auto",
        "label": "Auto (Detect from Content)",
        "short_label": "Auto",
        "description": "Automatically adapts sonic style, instruments, and cue roles from the episode topic, personas, and transcript.",
    },
    "professional": {
        "id": "professional",
        "label": "Professional · Tech · Business",
        "short_label": "Professional",
        "audience": "Professional, executive, engineering, news, or educational adult listeners",
        "default_level": "balanced",
        "description": "Crisp, modern broadcast polish: warm Rhodes, muted marimba, felt piano, airy studio bridges—zero goofy or cartoon sounds.",
        "instrument_palette": (
            "Warm minimalist Rhodes electric piano, soft felt piano harmonics, muted wooden marimba, "
            "clean filtered airy whoosh, subtle modern analog synth shimmer"
        ),
        "allowed_roles": {
            "low": ("intro_stinger", "chapter_transition", "outro_stinger"),
            "balanced": ("intro_stinger", "intro_bed", "chapter_transition", "reveal_accent", "outro_stinger", "outro_bed"),
            "rich": ("intro_bed", "chapter_transition", "reveal_accent", "underscore_bed", "outro_bed"),
        },
        "budget_per_4_chapters": {
            "low": (2, 3),
            "balanced": (3, 6),
            "rich": (6, 10),
        },
        "planner_guidance": (
            "Style: PROFESSIONAL / TECH / BUSINESS TALK. Aim for credible, crisp NPR/modern-tech-podcast polish. "
            "Use clean musical framing, consistent subtle chapter bridges (reuse `motif_id: \"chapter_bridge\"`), "
            "and restrained tonal pings ONLY for major data reveals, paradigm shifts, or key takeaways. "
            "If Rich level includes an `underscore_bed`, keep it an ultra-subtle minimal pulsing felt-piano/synth bed (`-22` to `-20 dB`). "
            "NEVER use cartoon boings, slapstick, record scratches, or whimsical toys."
        ),
        "decision_rubric": (
            "Professional / Tech / Business podcast standard: approve only crisp, modern, restrained musical stingers, "
            "clean chapter bridges, subtle insight pings, or ultra-subtle minimal studio beds. Reject goofy, cartoonish, "
            "dramatic movie-trailer, or distracting foley cues."
        ),
    },
    "comedy": {
        "id": "comedy",
        "label": "Comedy · Funny · Banter",
        "short_label": "Comedy",
        "audience": "Adults and general listeners enjoying witty banter, roasts, absurd premises, and comedy talk",
        "default_level": "balanced",
        "description": "Snappy, playful comic timing: funky bass plucks, crisp rimshots, quirky pizzicato, subtle record-scratches, punchline stings.",
        "instrument_palette": (
            "Upbeat funky bass pluck, crisp dry rimshot or woodblock click, cheeky pizzicato strings, "
            "snappy brass stab, subtle vinyl record-scratch stop, bouncy lo-fi clavinet"
        ),
        "allowed_roles": {
            "low": ("intro_stinger", "chapter_transition", "comic_sting", "outro_stinger"),
            "balanced": ("intro_stinger", "intro_bed", "chapter_transition", "comic_sting", "reveal_accent", "outro_stinger", "outro_bed"),
            "rich": ("intro_bed", "chapter_transition", "comic_sting", "reveal_accent", "story_foley", "underscore_bed", "outro_bed"),
        },
        "budget_per_4_chapters": {
            "low": (2, 4),
            "balanced": (5, 9),
            "rich": (9, 15),
        },
        "planner_guidance": (
            "Style: COMEDY / FUNNY BANTER TALK. Make the show feel punchy, cheeky, and rhythmically alive! "
            "Use an upbeat funky/quirky intro and outro, crisp reusable chapter bumps (`motif_id: \"chapter_bridge\"`), "
            "and well-timed `comic_sting` accents right in `[GAP]` pockets or just after deadpan absurd claims, roasts, "
            "or `[OVERLAP]` laugh bursts (e.g., cheeky pizzicato pluck, dry woodblock/rimshot, brief record-scratch halt, "
            "dramatic mini-sting for an absurd boast). Optionally pan host-targeted reaction stings slightly (`pan: -0.25` or `+0.25`). "
            "NEVER use canned sitcom laugh tracks or crowd applause—the hosts' real laughs are already on Tracks 1 & 2."
        ),
        "decision_rubric": (
            "Comedy / Funny Banter podcast standard: WELCOME snappy, playful comic stings (pizzicato plucks, dry rimshots, "
            "subtle record scratches, funky bumps) that land cleanly on jokes, absurd claims, or pauses and make the banter funnier. "
            "Reject only fake laugh tracks, applause, vocals, harsh noise, or cues that trample active punchline words."
        ),
    },
    "kids": {
        "id": "kids",
        "label": "Kids · Family · Storytime",
        "short_label": "Kids",
        "audience": "Children and families enjoying playful learning, adventures, animals, science wonder, or bedtime stories",
        "default_level": "rich",
        "description": "Warm, magical, playful soundscape: glockenspiel, xylophone, ukulele, bouncy pops, twinkling chimes, and vivid kid-friendly story foley.",
        "instrument_palette": (
            "Cheerful glockenspiel and wooden xylophone, warm playful ukulele pluck, bouncy pizzicato strings, "
            "magical sparkling wind chimes, soft cartoon bubble pop and gentle whoosh, friendly nature/adventure foley"
        ),
        "allowed_roles": {
            "low": ("intro_stinger", "chapter_transition", "story_foley", "outro_stinger"),
            "balanced": ("intro_bed", "chapter_transition", "comic_sting", "reveal_accent", "story_foley", "outro_bed"),
            "rich": ("intro_bed", "underscore_bed", "chapter_transition", "comic_sting", "reveal_accent", "story_foley", "outro_bed"),
        },
        "budget_per_4_chapters": {
            "low": (3, 5),
            "balanced": (6, 11),
            "rich": (10, 18),
        },
        "planner_guidance": (
            "Style: KIDS / FAMILY STORYTIME & DISCOVERY. Make listening magical, playful, and vividly imaginative! "
            "Open and close with joyful, warm musical beds (`intro_bed` / `outro_bed` with glockenspiel, ukulele, marimba). "
            "Bring the story or facts to life with gentle, vivid `story_foley` whenever hosts mention animals, weather, rockets, "
            "oceans, magic, footsteps on leaves, or silly inventions, plus bright `comic_sting` pops/twinkles on fun surprises and giggles. "
            "At Rich level, weave a soft whimsical `underscore_bed` (`-21` to `-18 dB`) under story chapters. "
            "Keep every sound friendly, warm, and non-scary—NO harsh jumpscares, loud alarms, or scary distortion."
        ),
        "decision_rubric": (
            "Kids / Family podcast standard: WELCOME joyful musical beds, twinkling chimes, playful cartoon pops, "
            "and vivid friendly story foley (animals, weather, space, nature, magic) that delight children and illustrate the story. "
            "Reject scary/harsh sounds, vocals, or cluttered noises that drown out speech."
        ),
    },
    "adult_chill": {
        "id": "adult_chill",
        "label": "Adults · Late-Night · Culture",
        "short_label": "Adults / Chill",
        "audience": "Adults listening to candid late-night talks, culture, relationships, philosophy, or coffee-shop conversations",
        "default_level": "balanced",
        "description": "Intimate, warm, stylish vibe: lo-fi electric piano, mellow nylon guitar, brushed jazz drums, subtle vinyl warmth, atmospheric bridges.",
        "instrument_palette": (
            "Warm lo-fi Fender Rhodes, mellow nylon-string acoustic guitar, soft brushed snare shimmer, "
            "subtle warm vinyl crackle and cozy analog synth pad, deep smooth upright bass harmonic"
        ),
        "allowed_roles": {
            "low": ("intro_stinger", "chapter_transition", "outro_stinger"),
            "balanced": ("intro_bed", "chapter_transition", "reveal_accent", "ambience_bed", "outro_bed"),
            "rich": ("intro_bed", "underscore_bed", "ambience_bed", "chapter_transition", "reveal_accent", "outro_bed"),
        },
        "budget_per_4_chapters": {
            "low": (2, 4),
            "balanced": (4, 8),
            "rich": (7, 12),
        },
        "planner_guidance": (
            "Style: ADULTS / LATE-NIGHT / CULTURE CONVERSATION. Cultivate an intimate, stylish, headphones-friendly lounge mood. "
            "Use warm lo-fi/jazz-inflected `intro_bed` and `outro_bed` music, velvety chapter transitions (`motif_id: \"chapter_bridge\"`), "
            "and subtle emotional swells on honest reflections or surprising confessions. "
            "At Balanced/Rich levels, a very quiet cozy `ambience_bed` or mellow lo-fi `underscore_bed` (`-23` to `-19 dB`) adds rich late-night presence. "
            "Keep it grown-up and tasteful—NEVER use goofy cartoon boings or hyperactive game-show bells."
        ),
        "decision_rubric": (
            "Adults / Late-Night / Culture podcast standard: approve warm, stylish lo-fi/jazz/acoustic intro-outro beds, "
            "velvety chapter bridges, cozy low-level ambience/underscore beds, and restrained emotional accents. "
            "Reject cheesy cartoon stings, harsh noises, or vocals."
        ),
    },
    "storytelling": {
        "id": "storytelling",
        "label": "Storytelling · Mystery · Sci-Fi",
        "short_label": "Storytelling",
        "audience": "Listeners of narrative podcasts, history, true crime, sci-fi, and investigative deep dives",
        "default_level": "rich",
        "description": "Cinematic narrative immersion: cello drones, atmospheric tension pads, subtle setting ambience, dramatic reveals, and scene foley.",
        "instrument_palette": (
            "Deep bowed cello drone, cinematic dark analog pad, resonant low-mid sub pulse, "
            "crystalline glass harmonic swell, subtle environmental wind/rain/radar textures"
        ),
        "allowed_roles": {
            "low": ("intro_stinger", "chapter_transition", "reveal_accent", "outro_stinger"),
            "balanced": ("intro_bed", "ambience_bed", "chapter_transition", "reveal_accent", "story_foley", "outro_bed"),
            "rich": ("intro_bed", "ambience_bed", "underscore_bed", "chapter_transition", "reveal_accent", "story_foley", "outro_bed"),
        },
        "budget_per_4_chapters": {
            "low": (3, 5),
            "balanced": (6, 10),
            "rich": (10, 16),
        },
        "planner_guidance": (
            "Style: STORYTELLING / MYSTERY / SCI-FI / HISTORY. Build cinematic momentum and atmosphere! "
            "Frame the episode with evocative `intro_bed` and `outro_bed` themes, shift chapters with resonant tonal bridges "
            "(`motif_id: \"chapter_bridge\"`), underline plot twists and dramatic facts with `reveal_accent` swells, "
            "and ground vivid narrative scenes with quiet `ambience_bed` textures or brief `story_foley` vignettes (distant thunder, "
            "sonar ping, radio static shimmer, crackling fire). Keep beds deeply ducked (`-22` to `-18 dB`) so narration stays intimate."
        ),
        "decision_rubric": (
            "Storytelling / Mystery / Sci-Fi podcast standard: WELCOME atmospheric beds, cinematic reveal swells, "
            "evocative setting ambience, and narrative foley vignettes that deepen immersion. "
            "Reject immersion-breaking comedy/cartoon stings, vocals, or loud clutter over dialogue."
        ),
    },
}

# ---------------------------------------------------------------------------
# Style-Categorized 0-Token Quick Presets (includes original 4 presets first!)
# ---------------------------------------------------------------------------

PODCAST_SFX_PRESETS: tuple[dict[str, Any], ...] = (
    # --- Professional / Broadcast (original 4 preserved verbatim by ID) ---
    {
        "id": "intro_warm_chime",
        "profile": "professional",
        "label": "Intro · Warm Studio Chime",
        "role": "intro_stinger",
        "anchor_hint": "start",
        "offset_ms": -200,
        "duration_s": 2.5,
        "gain_db": -10.5,
        "motif_id": "theme_intro",
        "reason": "Clean show-opening signature chime that sets studio tone",
        "prompt": "Warm minimalist podcast intro stinger, soft Rhodes electric piano chord with gentle airy shimmer, smooth fade out, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "chapter_soft_whoosh",
        "profile": "professional",
        "label": "Transition · Airy Chapter Bridge",
        "role": "chapter_transition",
        "anchor_hint": "start",
        "offset_ms": -180,
        "duration_s": 1.8,
        "gain_db": -11.5,
        "motif_id": "chapter_bridge",
        "reason": "Smooth chapter-change audio bridge without masking speech",
        "prompt": "Subtle broadcast podcast chapter transition, soft filtered airy whoosh into a muted warm marimba harmonic tap, gentle decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "reveal_subtle_ping",
        "profile": "professional",
        "label": "Accent · Insight / Reveal Ping",
        "role": "reveal_accent",
        "anchor_hint": "selected",
        "offset_ms": -120,
        "duration_s": 1.5,
        "gain_db": -12.0,
        "reason": "Restrained tonal accent highlighting a key insight or twist",
        "prompt": "Tasteful minimal documentary podcast reveal accent, soft resonant glass bell harmonic with warm low-mid bloom and smooth natural decay, clean studio mix, no speech, no vocals",
    },
    {
        "id": "outro_warm_swell",
        "profile": "professional",
        "label": "Outro · Warm Closing Swell",
        "role": "outro_stinger",
        "anchor_hint": "end",
        "offset_ms": 150,
        "duration_s": 3.5,
        "gain_db": -10.0,
        "motif_id": "theme_outro",
        "reason": "Polished musical sign-off bed trailing cleanly after goodbye",
        "prompt": "Warm modern podcast outro stinger, gentle acoustic guitar harmonic and soft analog synth pad resolving into a calm major chord with smooth fade out, clean studio mix, no speech, no vocals",
    },
    {
        "id": "pro_intro_bed",
        "profile": "professional",
        "label": "Intro Bed · Modern Tech Pulse",
        "role": "intro_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 10.0,
        "gain_db": -16.5,
        "motif_id": "theme_intro",
        "reason": "Polished 10 s modern tech/business intro music bed that ducks under hosts",
        "prompt": "Modern minimalist tech podcast intro music bed, warm felt piano and gentle pulsing muted synth arpeggio with light clean groove, smooth gradual fade out, clean dry studio mix, no speech, no vocals",
    },
    # --- Comedy / Funny Banter ---
    {
        "id": "comedy_intro_funk",
        "profile": "comedy",
        "label": "Intro Bed · Funky Banter Groove",
        "role": "intro_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 9.0,
        "gain_db": -15.5,
        "motif_id": "theme_intro",
        "reason": "Upbeat cheeky comedy podcast opening groove",
        "prompt": "Upbeat cheeky comedy podcast intro music bed, bouncy funky electric bass groove with crisp dry snare pocket and playful clavinet riffs, smooth fade out, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "comedy_rimshot_sting",
        "profile": "comedy",
        "label": "Comic · Crisp Punchline Sting",
        "role": "comic_sting",
        "anchor_hint": "selected",
        "offset_ms": 60,
        "duration_s": 1.4,
        "gain_db": -10.0,
        "reason": "Dry, snappy comedic punctuation after a witty joke or roast",
        "prompt": "Crisp dry comedy podcast punchline sting, cheeky muted pizzicato pluck and tight jazz woodblock rimshot tap, short clean decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "comedy_record_halt",
        "profile": "comedy",
        "label": "Comic · Wait-What Record Halt",
        "role": "comic_sting",
        "anchor_hint": "selected",
        "offset_ms": -80,
        "duration_s": 1.3,
        "gain_db": -10.5,
        "reason": "Playful turntable halt accentuating an absurd claim or sudden twist",
        "prompt": "Short playful comedy podcast vinyl turntable needle scratch halt into a tiny deadpan bass pluck, crisp and dry, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "comedy_chapter_bump",
        "profile": "comedy",
        "label": "Transition · Bouncy Bass Bump",
        "role": "chapter_transition",
        "anchor_hint": "start",
        "offset_ms": -150,
        "duration_s": 1.8,
        "gain_db": -10.5,
        "motif_id": "chapter_bridge",
        "reason": "Snappy upbeat chapter bridge for comedy banter",
        "prompt": "Snappy comedy podcast chapter transition bumper, bouncy funky slap bass riff with light crisp brush hit and quick clean decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "comedy_outro_groove",
        "profile": "comedy",
        "label": "Outro Bed · Playful Sign-Off",
        "role": "outro_bed",
        "anchor_hint": "end",
        "offset_ms": 100,
        "duration_s": 9.0,
        "gain_db": -15.0,
        "motif_id": "theme_outro",
        "reason": "Fun, upbeat musical outro resolving the comedy episode",
        "prompt": "Playful upbeat comedy podcast outro music bed, warm funky bass line, cheeky muted brass harmony, and crisp light drums resolving on a bright final chord, clean dry studio mix, no speech, no vocals",
    },
    # --- Kids / Family Storytime ---
    {
        "id": "kids_intro_wonder",
        "profile": "kids",
        "label": "Intro Bed · Sunny Storytime Theme",
        "role": "intro_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 10.0,
        "gain_db": -15.5,
        "motif_id": "theme_intro",
        "reason": "Joyful, welcoming music bed for kids and family episodes",
        "prompt": "Cheerful warm children's storytime podcast intro music bed, playful glockenspiel melody, sunny acoustic ukulele strumming, and gentle bouncy pizzicato strings, smooth fade out, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "kids_magic_sparkle",
        "profile": "kids",
        "label": "Comic · Magical Sparkle Pop",
        "role": "comic_sting",
        "anchor_hint": "selected",
        "offset_ms": -100,
        "duration_s": 1.6,
        "gain_db": -9.5,
        "reason": "Playful twinkling chime and pop for a fun discovery or silly moment",
        "prompt": "Playful children's audio story sparkle accent, bright ascending glockenspiel chime with a soft whimsical cartoon bubble pop and gentle shimmer, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "kids_story_whoosh",
        "profile": "kids",
        "label": "Transition · Whimsical Page Turn",
        "role": "chapter_transition",
        "anchor_hint": "start",
        "offset_ms": -150,
        "duration_s": 2.0,
        "gain_db": -10.5,
        "motif_id": "chapter_bridge",
        "reason": "Playful story-chapter bridge that keeps kids engaged",
        "prompt": "Whimsical children's podcast chapter transition, soft breezy whoosh into a bright playful wooden xylophone arpeggio with warm gentle decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "kids_wonder_bed",
        "profile": "kids",
        "label": "Underscore · Gentle Wonder Loop",
        "role": "underscore_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 18.0,
        "gain_db": -20.0,
        "loop": True,
        "motif_id": "bed_main",
        "reason": "Soft whimsical background music bed looping cleanly under story narration",
        "prompt": "Gentle whimsical children's storytime underscore loop, soft marimba pulse, warm plucked harp harmonics, and tender light celesta texture, steady calm mood without sudden hits, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "kids_outro_lullaby",
        "profile": "kids",
        "label": "Outro Bed · Happy Closing Theme",
        "role": "outro_bed",
        "anchor_hint": "end",
        "offset_ms": 120,
        "duration_s": 10.0,
        "gain_db": -15.5,
        "motif_id": "theme_outro",
        "reason": "Warm joyful closing music for kids and families",
        "prompt": "Warm joyful children's podcast outro music bed, sunny ukulele chords, gentle wooden xylophone melody, and soft glockenspiel twinkle resolving peacefully, clean dry studio mix, no speech, no vocals",
    },
    # --- Adults / Late-Night / Culture ---
    {
        "id": "adult_lofi_intro",
        "profile": "adult_chill",
        "label": "Intro Bed · Late-Night Lo-Fi",
        "role": "intro_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 11.0,
        "gain_db": -16.5,
        "motif_id": "theme_intro",
        "reason": "Intimate warm late-night opening music bed for adult conversations",
        "prompt": "Warm intimate late-night podcast intro music bed, mellow lo-fi Fender Rhodes jazz chords, gentle brushed snare pocket, subtle cozy vinyl warmth, smooth fade out, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "adult_velvet_bridge",
        "profile": "adult_chill",
        "label": "Transition · Velvet Guitar Bridge",
        "role": "chapter_transition",
        "anchor_hint": "start",
        "offset_ms": -160,
        "duration_s": 2.2,
        "gain_db": -11.5,
        "motif_id": "chapter_bridge",
        "reason": "Smooth, grown-up acoustic/Rhodes transition between topics",
        "prompt": "Stylish late-night culture podcast chapter bridge, mellow warm nylon acoustic guitar chord strummed gently into a soft Rhodes tail with smooth decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "adult_lofi_bed",
        "profile": "adult_chill",
        "label": "Underscore · Cozy Lounge Loop",
        "role": "underscore_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 20.0,
        "gain_db": -21.0,
        "loop": True,
        "motif_id": "bed_main",
        "reason": "Ultra-smooth low-level lo-fi lounge bed for intimate late-night chat",
        "prompt": "Smooth minimal late-night lounge underscore loop, warm Rhodes sustained chords, deep soft muted upright bass, and subtle cozy studio warmth, steady unobtrusive mood without sharp hits, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "adult_lofi_outro",
        "profile": "adult_chill",
        "label": "Outro Bed · Midnight Fade-Out",
        "role": "outro_bed",
        "anchor_hint": "end",
        "offset_ms": 150,
        "duration_s": 11.0,
        "gain_db": -16.0,
        "motif_id": "theme_outro",
        "reason": "Smooth midnight sign-off bed trailing warmly after goodbye",
        "prompt": "Warm late-night podcast outro music bed, mellow lo-fi electric piano jazz progression and gentle nylon guitar resolving softly with cozy fade out, clean dry studio mix, no speech, no vocals",
    },
    # --- Storytelling / Mystery / Sci-Fi ---
    {
        "id": "story_cinematic_intro",
        "profile": "storytelling",
        "label": "Intro Bed · Atmospheric Mystery",
        "role": "intro_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 11.0,
        "gain_db": -16.0,
        "motif_id": "theme_intro",
        "reason": "Evocative cinematic opening theme for narrative/mystery/sci-fi episodes",
        "prompt": "Cinematic narrative podcast intro music bed, deep warm bowed cello drone with subtle crystalline glass harmonic and understated low pulse, smooth fade out, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "story_tension_swell",
        "profile": "storytelling",
        "label": "Reveal · Dramatic Tension Swell",
        "role": "reveal_accent",
        "anchor_hint": "selected",
        "offset_ms": -160,
        "duration_s": 2.4,
        "gain_db": -11.0,
        "reason": "Cinematic harmonic swell underlining a major plot twist or eerie discovery",
        "prompt": "Cinematic documentary podcast reveal swell, warm deep cello harmonic rising softly into a resonant glassy bell overtone with smooth tail decay, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "story_ambient_bed",
        "profile": "storytelling",
        "label": "Ambience · Cinematic Pulse Loop",
        "role": "ambience_bed",
        "anchor_hint": "start",
        "offset_ms": 0,
        "duration_s": 20.0,
        "gain_db": -21.5,
        "loop": True,
        "motif_id": "bed_main",
        "reason": "Subtle steady cinematic atmosphere bed under narrative chapters",
        "prompt": "Subtle steady cinematic documentary ambience loop, soft low analog drone pad and distant gentle airy shimmer, calm continuous texture without sudden hits, clean dry studio mix, no speech, no vocals",
    },
    {
        "id": "story_cinematic_outro",
        "profile": "storytelling",
        "label": "Outro Bed · Resonant Resolution",
        "role": "outro_bed",
        "anchor_hint": "end",
        "offset_ms": 150,
        "duration_s": 11.0,
        "gain_db": -15.5,
        "motif_id": "theme_outro",
        "reason": "Evocative closing theme resolving a narrative episode",
        "prompt": "Evocative narrative podcast outro music bed, warm bowed cello melody over soft atmospheric analog synth pad resolving into a serene chord with smooth fade out, clean dry studio mix, no speech, no vocals",
    },
)

# ---------------------------------------------------------------------------
# Normalization & Content Auto-Detection
# ---------------------------------------------------------------------------

def normalize_sfx_profile(raw: Any, *, allow_auto: bool = True) -> str:
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "pro": "professional",
        "tech": "professional",
        "business": "professional",
        "news": "professional",
        "formal": "professional",
        "funny": "comedy",
        "humor": "comedy",
        "humour": "comedy",
        "banter": "comedy",
        "roast": "comedy",
        "kid": "kids",
        "children": "kids",
        "child": "kids",
        "family": "kids",
        "storytime": "kids",
        "adult": "adult_chill",
        "adults": "adult_chill",
        "chill": "adult_chill",
        "lofi": "adult_chill",
        "late_night": "adult_chill",
        "culture": "adult_chill",
        "story": "storytelling",
        "mystery": "storytelling",
        "scifi": "storytelling",
        "sci_fi": "storytelling",
        "history": "storytelling",
        "narrative": "storytelling",
        "drama": "storytelling",
    }
    val = aliases.get(val, val)
    if val in SFX_CONCRETE_PROFILES:
        return val
    if allow_auto and val in {"", "auto", "default"}:
        return "auto"
    return "auto" if allow_auto else "professional"


def normalize_sfx_level(raw: Any, *, allow_auto: bool = True) -> str:
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "minimal": "low",
        "sparse": "low",
        "subtle": "low",
        "light": "low",
        "1": "low",
        "medium": "balanced",
        "mid": "balanced",
        "standard": "balanced",
        "normal": "balanced",
        "moderate": "balanced",
        "2": "balanced",
        "high": "rich",
        "full": "rich",
        "dense": "rich",
        "immersive": "rich",
        "cinematic": "rich",
        "3": "rich",
    }
    val = aliases.get(val, val)
    if val in SFX_CONCRETE_LEVELS:
        return val
    if allow_auto and val in {"", "auto", "default"}:
        return "auto"
    return "auto" if allow_auto else "balanced"


def role_spec(role: str | None) -> dict[str, Any]:
    key = str(role or "").strip().lower()
    return SFX_ROLE_SPECS.get(key) or SFX_ROLE_SPECS["reveal_accent"]


def clamp_cue_gain_for_role(gain_db: float, role: str | None) -> float:
    spec = role_spec(role)
    lo, hi = spec["gain_range_db"]
    # Allow user/LLM slight headroom beyond preset window while still respecting role safety bounds.
    return round(max(min(lo, -28.0), min(max(hi, -6.0), float(gain_db))), 1)


def clamp_cue_duration_for_role(duration_s: float, role: str | None) -> float:
    spec = role_spec(role)
    lo, hi = spec["duration_range_s"]
    return round(max(min(lo, 0.5), min(max(hi, 45.0 if spec["is_bed"] else 6.0), float(duration_s))), 2)


# Keyword/pattern bank for fast, zero-token multilingual content classification.
_PROFILE_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], float], ...]] = {
    "kids": (
        (re.compile(r"\b(?:kids?|children|child|toddler|bedtime|fairy\s*tale|storytime|cartoon|princess|dragon|dinosaur|unicorn|magic(?:al)?|wizard|superhero|puppy|kitten|playground|kindergarten|elementary|schoolkid|adventure\s+for\s+kids)\b", re.I), 3.0),
        (re.compile(r"(?:儿童|小孩|小朋友|宝宝|睡前故事|童话|亲子|绘本|恐龙|小动物|魔法森林|幼儿园|小学生|子供|キッズ|童話|어린이|동화)", re.I), 3.2),
        (re.compile(r"\b(?:wonder|giggle|silly\s+song|bedtime\s+story|talking\s+animal|space\s+explorer)\b", re.I), 1.6),
    ),
    "comedy": (
        (re.compile(r"\b(?:comedy|comedic|funny|hilarious|humor|humour|roast|satire|parody|absurd|prank|joke|jokes|stand[- ]?up|banter|sarcastic|deadpan|ridiculous|laughing|chaotic|meme|memes|awkward\s+story|sketch)\b", re.I), 2.8),
        (re.compile(r"(?:搞笑|喜剧|吐槽|脱口秀|段子|爆笑|幽默|整活|荒诞|调侃|互怼|笑死|沙雕|コメディ|お笑い|爆笑|코미디|유머)", re.I), 3.0),
        (re.compile(r"\b(?:teas(?:e|es|ing)|snarky|witty|mischievous|punchline|smart\s+toast|startup\s+pitch)\b", re.I), 1.5),
    ),
    "storytelling": (
        (re.compile(r"\b(?:mystery|thriller|true\s+crime|detective|murder|conspiracy|haunted|ghost|sci[- ]?fi|science\s+fiction|space\s+signal|alien|first\s+contact|expedition|historical|ancient\s+history|empire|war\s+story|survival|legend|mythology|investigation|case\s+file|cliffhanger|unsolved|cyberpunk)\b", re.I), 2.6),
        (re.compile(r"(?:悬疑|推理|奇案|科幻|外星|历史故事|纪录片|探险|奇闻|未解之谜|怪谈|叙事|传说|ミステリー|歴史|미스터리|역사)", re.I), 2.8),
        (re.compile(r"\b(?:midnight\s+signal|eerie|suspense|plot\s+twist|dramatic|chronicle|odyssey)\b", re.I), 1.5),
    ),
    "adult_chill": (
        (re.compile(r"\b(?:late[- ]?night|midnight\s+chat|dating|relationship|relationships|romance|love\s+life|therapy|mental\s+health|burnout|lifestyle|pop\s+culture|movie\s+review|cinema|music\s+taste|coffee\s+shop|wine|whiskey|cocktail|candid\s+adult|after\s+hours|grown[- ]?up|confession|philosophy|life\s+advice|heartbreak|modern\s+life|unfiltered)\b", re.I), 2.5),
        (re.compile(r"(?:深夜|夜谈|情感|恋爱|两性|成年人|职场焦虑|生活美学|电影|影评|播客漫谈|微醺|咖啡馆|心事|随聊|大人|深夜ラジオ|어른|연애|심야)", re.I), 2.7),
        (re.compile(r"\b(?:intimate|cozy|laid[- ]?back|chill|relaxed|nostalgic|personal\s+story|culture\s+talk)\b", re.I), 1.4),
    ),
    "professional": (
        (re.compile(r"\b(?:engineering|software|architecture|algorithm|gpu|llm|model|benchmark|quantization|nvfp4|moe|vllm|finance|investing|market|economics|startup|enterprise|leadership|management|strategy|productivity|research|academic|paper|medical|clinical|legal|policy|economics|cybersecurity|cloud|devops|hardware|science|quarterly|earnings|briefing|industry|podcast\s+production|studio\s+workflow)\b", re.I), 2.0),
        (re.compile(r"(?:科技|技术|工程|架构|模型|算力|显卡|商业|财经|投资|创业|管理|方法论|学术|研究|行业|专业|深度对谈|产品设计|工作流|テクノロジー|ビジネス|기술|비즈니스)", re.I), 2.1),
        (re.compile(r"\b(?:analytical|skeptical|systems\s+engineer|deep[- ]?dive|practical|workflow|metrics)\b", re.I), 1.2),
    ),
}


def infer_sound_profile(project: Mapping[str, Any]) -> tuple[str, str]:
    """Deterministically infer the best content style profile and a short human-readable reason."""
    chunks: list[tuple[str, float]] = [
        (str(project.get("title") or ""), 2.2),
        (str(project.get("topic_or_draft") or ""), 1.8),
    ]
    speakers = project.get("speakers") if isinstance(project.get("speakers"), Mapping) else {}
    for role in ("host_a", "host_b"):
        spk = speakers.get(role) if isinstance(speakers.get(role), Mapping) else {}
        chunks.append((str(spk.get("speaking_style") or ""), 1.3))
        chunks.append((" ".join(str(b) for b in (spk.get("backchannels") or [])), 0.7))

    for sc in (project.get("scenes") or [])[:8]:
        if not isinstance(sc, Mapping):
            continue
        chunks.append((str(sc.get("title") or ""), 1.3))
        for beat in (sc.get("display_script") or [])[:6]:
            if isinstance(beat, Mapping):
                chunks.append((f"{beat.get('cue', '')} {beat.get('text', '')}", 0.9))
        cues = sc.get("haru_cues") if isinstance(sc.get("haru_cues"), Mapping) else {}
        chunks.append((str(cues.get("situation_a") or "")[:300], 0.6))
        words = sc.get("words") or []
        if words:
            sample_text = " ".join(str(w.get("word") or "") for w in words[:80] if isinstance(w, Mapping))
            chunks.append((sample_text, 0.8))

    scores: dict[str, float] = {p: 0.0 for p in SFX_CONCRETE_PROFILES}
    hits: dict[str, list[str]] = {p: [] for p in SFX_CONCRETE_PROFILES}

    for text, weight in chunks:
        if not text.strip():
            continue
        for prof, patterns in _PROFILE_PATTERNS.items():
            for regex, pts in patterns:
                found = regex.findall(text)
                if found:
                    # Cap repeated identical hits per chunk so one repeated word does not dominate.
                    capped = min(3, len(found))
                    scores[prof] += pts * weight * (1.0 + 0.35 * (capped - 1))
                    for m in found[:2]:
                        tok = str(m).strip().lower()
                        if tok and tok not in hits[prof] and len(hits[prof]) < 4:
                            hits[prof].append(tok)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_prof, best_score = ranked[0]
    if best_score < 1.5:
        return "professional", "Clean studio default (no strong genre markers found)"

    # Break close ties cleanly: kids/comedy/storytelling beat generic professional words when both appear strongly.
    second_prof, second_score = ranked[1]
    if best_prof == "professional" and second_prof in {"kids", "comedy", "storytelling", "adult_chill"} and second_score >= best_score * 0.78:
        best_prof, best_score = second_prof, second_score

    sample_hits = ", ".join(hits[best_prof][:3])
    reason = f"Matched {SFX_PROFILE_SPECS[best_prof]['short_label'].lower()} cues ({sample_hits})" if sample_hits else f"Matched {SFX_PROFILE_SPECS[best_prof]['short_label']}"
    return best_prof, reason


def cue_budget_for(profile_id: str, level_id: str, scene_count: int) -> tuple[int, int]:
    """Compute recommended ``(min_cues, max_cues)`` scaled cleanly by profile, level, and chapter count."""
    prof = normalize_sfx_profile(profile_id, allow_auto=False)
    lvl = normalize_sfx_level(level_id, allow_auto=False)
    base_lo, base_hi = SFX_PROFILE_SPECS[prof]["budget_per_4_chapters"][lvl]
    n = max(1, int(scene_count or 1))
    scale = n / 4.0
    if n == 1:
        lo = max(1, int(round(base_lo * 0.45)))
        hi = max(lo + 1, int(round(base_hi * 0.45)))
    else:
        lo = max(1, int(round(base_lo * scale)))
        hi = max(lo + 1, int(round(base_hi * scale)))
    # Hard safety bounds so ultra-short episodes stay sensible and long episodes scale linearly.
    if lvl == "low":
        hi = max(2, min(hi, n + 2))
        lo = min(lo, hi)
    return lo, hi


def resolve_sfx_settings(
    project: Mapping[str, Any],
    *,
    profile_override: str | None = None,
    level_override: str | None = None,
    scene_count: int | None = None,
) -> dict[str, Any]:
    """Resolve effective `(profile, level, allowed_roles, cue_budget, palette, reason)` for a project."""
    bus = project.get("sfx_bus") if isinstance(project.get("sfx_bus"), Mapping) else {}
    req_profile = normalize_sfx_profile(
        profile_override if profile_override is not None else bus.get("profile", "auto"),
        allow_auto=True,
    )
    req_level = normalize_sfx_level(
        level_override if level_override is not None else bus.get("level", "auto"),
        allow_auto=True,
    )

    if req_profile == "auto":
        resolved_profile, auto_reason = infer_sound_profile(project)
    else:
        resolved_profile = req_profile
        auto_reason = f"Manual style override ({SFX_PROFILE_SPECS[resolved_profile]['short_label']})"

    prof_spec = SFX_PROFILE_SPECS[resolved_profile]
    resolved_level = prof_spec["default_level"] if req_level == "auto" else req_level
    lvl_spec = SFX_LEVEL_SPECS[resolved_level]

    count = scene_count if scene_count is not None else max(1, len(project.get("scenes") or []))
    min_cues, max_cues = cue_budget_for(resolved_profile, resolved_level, count)
    allowed_roles = tuple(prof_spec["allowed_roles"][resolved_level])

    return {
        "requested_profile": req_profile,
        "requested_level": req_level,
        "profile": resolved_profile,
        "profile_label": prof_spec["label"],
        "profile_short_label": prof_spec["short_label"],
        "level": resolved_level,
        "level_label": lvl_spec["label"],
        "level_short_label": lvl_spec["short_label"],
        "audience": prof_spec["audience"],
        "palette": prof_spec["instrument_palette"],
        "allowed_roles": list(allowed_roles),
        "cue_budget": {"min": min_cues, "max": max_cues, "scenes": count},
        "decision_min_fit": float(lvl_spec["decision_min_fit"]),
        "reason": auto_reason,
    }


def build_sfx_system_prompt(resolved: Mapping[str, Any]) -> str:
    """Build a style- and level-tailored Stable Audio 3 Medium SFX system prompt."""
    prof_id = str(resolved.get("profile") or "professional")
    lvl_id = str(resolved.get("level") or "balanced")
    prof_spec = SFX_PROFILE_SPECS.get(prof_id) or SFX_PROFILE_SPECS["professional"]
    lvl_spec = SFX_LEVEL_SPECS.get(lvl_id) or SFX_LEVEL_SPECS["balanced"]
    allowed_roles = list(resolved.get("allowed_roles") or prof_spec["allowed_roles"][lvl_id])
    budget = resolved.get("cue_budget") or {}
    min_cues = int(budget.get("min") or 2)
    max_cues = int(budget.get("max") or 5)
    scenes_n = int(budget.get("scenes") or 1)

    role_descriptions = {
        "intro_stinger": "`intro_stinger`: Crisp opening signature chime/chord at the OPENING chapter start (`offset_ms` -250..0, `duration_s` 2.0–4.0, `gain_db` -13..-9, `motif_id`: `\"theme_intro\"`).",
        "intro_bed": "`intro_bed`: Musical show-opening theme bed at OPENING chapter start that plays gently under the welcome and fades out cleanly (`offset_ms` 0, `duration_s` 8.0–14.0, `gain_db` -18..-14, `motif_id`: `\"theme_intro\"`).",
        "chapter_transition": "`chapter_transition`: Cohesive chapter divider at the start of MIDDLE/CLOSING chapters or inside a real `[GAP >= 400ms]` marking a major pivot (`duration_s` 1.5–2.8, `gain_db` -13..-9.5). Reuse `motif_id`: `\"chapter_bridge\"` across chapters for recognizable show branding!",
        "reveal_accent": "`reveal_accent`: Tonal ping or harmonic swell for a genuine twist, surprising stat, or key insight — placed in a `[GAP]` or `-150ms` lead-in (`duration_s` 1.4–2.5, `gain_db` -13..-9.5).",
        "comic_sting": "`comic_sting`: Snappy playful punchline / reaction sting (pizzicato, woodblock, rimshot, subtle record-scratch, sparkle pop) placed in a `[GAP]` or just after an `[OVERLAP]` laugh/joke (`duration_s` 1.0–2.0, `gain_db` -12..-8.5, optional `pan` -0.25 or +0.25 toward reacting host).",
        "story_foley": "`story_foley`: Brief, vivid illustrative sound (nature, weather, space, animal, magic, setting texture) when hosts paint a concrete visual moment (`duration_s` 1.8–4.2, `gain_db` -15..-10.5).",
        "underscore_bed": "`underscore_bed`: Subtle, calm, steady-texture musical loop under a chapter (no sharp melodic spikes) that ducks deeply under dialogue (`duration_s` 14.0–24.0, `loop`: true, `gain_db` -23..-18, optional shared `motif_id`: `\"bed_main\"`).",
        "ambience_bed": "`ambience_bed`: Quiet continuous setting/atmosphere loop (cozy room warmth, gentle rain, sci-fi hum, soft forest) that ducks under dialogue (`duration_s` 14.0–24.0, `loop`: true, `gain_db` -24..-19, optional shared `motif_id`: `\"bed_ambience\"`).",
        "outro_stinger": "`outro_stinger`: Musical closing cadence anchored to the CLOSING chapter's `[END_ANCHOR]` word (`offset_ms` +100..+300, `duration_s` 2.5–4.5, `gain_db` -13..-9, `motif_id`: `\"theme_outro\"`).",
        "outro_bed": "`outro_bed`: Warm closing show-theme bed anchored near/after the CLOSING chapter's `[END_ANCHOR]` word (`offset_ms` -1500..+200, `duration_s` 8.0–14.0, `gain_db` -18..-14, `motif_id`: `\"theme_outro\"`).",
    }

    role_lines = "\n".join(
        f"{idx}. {role_descriptions[r]}"
        for idx, r in enumerate(allowed_roles, start=1)
        if r in role_descriptions
    )

    return f"""You are an award-winning podcast sound designer crafting content-adaptive Track 3 SFX and musical cues for Stable Audio 3 Medium.

You receive the episode vibe summary, chapter beat cues, and a compact turn-and-gap transcript. Each speaker turn starts with `w_<id>[<speaker>@<ms>ms]: <text>`, real silence pockets appear as `[GAP <ms>ms]`, and energetic simultaneous laughs/banter appear as `[OVERLAP]`.

ADAPTIVE SHOW PROFILE: {prof_spec['label']}
- Target Audience: {prof_spec['audience']}
- Sonic Palette: {prof_spec['instrument_palette']}
- {prof_spec['planner_guidance']}

SFX DENSITY LEVEL: {lvl_spec['label']}
- {lvl_spec['planner_rule']}
- Target total cues across the {scenes_n} provided chapter(s): roughly {min_cues}–{max_cues} cues (treat as a creative guide for this density level, never pad with weak filler).

ALLOWED ROLES FOR THIS STYLE & LEVEL (use ONLY these roles):
{role_lines}

SONIC BRANDING & REUSE:
- Give recurring show themes the same short `motif_id` (`"theme_intro"`, `"chapter_bridge"`, `"theme_outro"`, `"bed_main"`) and matching prompt so the episode has a cohesive audio identity and renders faster without duplicate GPU work.

STRICT QUALITY GUARDRAILS:
- {COMMON_HARD_GUARDRAILS}
- Write every `prompt` in concise, vivid English tailored for Stable Audio 3 Medium: specify instrument/timbre from the Sonic Palette, mood, clean envelope/decay, and end with `"clean dry studio mix, no speech, no vocals"`.
- For `underscore_bed` or `ambience_bed`, describe a steady, calm, loopable texture without sudden one-off hits or melody spikes.
- Anchor EVERY cue to an EXACT `w_<id>` present in that scene's transcript (`anchor_word_id`).
- Keep one-shot `duration_s` >= 1.2 (Stable Audio cuts off ultra-short clips); beds should be 10–24 s with `"loop": true`.

Respond with ONLY valid JSON matching this schema:
{{
  "sound_identity": {{
    "profile": "{prof_id}",
    "level": "{lvl_id}",
    "mood": "2–5 word mood summary",
    "palette": "1-sentence cohesive instrument/sound palette used across this episode"
  }},
  "sfx_cues": [
    {{
      "scene_id": "sc_01",
      "cue_id": "sfx_01",
      "role": "{allowed_roles[0]}",
      "motif_id": "theme_intro",
      "anchor_word_id": "w_0",
      "offset_ms": -200,
      "pan": 0.0,
      "loop": false,
      "reason": "Sets the episode's signature opening mood",
      "prompt": "Warm minimalist podcast intro stinger, soft Rhodes electric piano chord with gentle airy shimmer and smooth decay, clean dry studio mix, no speech, no vocals",
      "duration_s": 2.5,
      "gain_db": -10.5
    }}
  ]
}}"""


def public_boot_catalog() -> dict[str, Any]:
    """Return UI-ready metadata for `/podcast/api/boot`."""
    return {
        "sfx_profiles": [
            {
                "id": pid,
                "label": SFX_PROFILE_SPECS[pid]["label"],
                "short_label": SFX_PROFILE_SPECS[pid]["short_label"],
                "description": SFX_PROFILE_SPECS[pid]["description"],
                "default_level": SFX_PROFILE_SPECS[pid].get("default_level", "balanced"),
                "palette": SFX_PROFILE_SPECS[pid].get("instrument_palette", ""),
            }
            for pid in SFX_PROFILE_ORDER
        ],
        "sfx_levels": [
            {
                "id": lid,
                "label": SFX_LEVEL_SPECS[lid]["label"],
                "short_label": SFX_LEVEL_SPECS[lid]["short_label"],
                "description": SFX_LEVEL_SPECS[lid]["description"],
            }
            for lid in SFX_LEVEL_ORDER
        ],
        "sfx_roles": [
            {
                "id": spec["id"],
                "label": spec["label"],
                "short_label": spec["short_label"],
                "is_bed": spec["is_bed"],
                "default_duration_s": spec["default_duration_s"],
                "default_gain_db": spec["default_gain_db"],
                "gain_range_db": list(spec["gain_range_db"]),
                "duration_range_s": list(spec["duration_range_s"]),
            }
            for spec in SFX_ROLE_SPECS.values()
        ],
        "sfx_presets": list(PODCAST_SFX_PRESETS),
    }


__all__ = [
    "COMMON_HARD_GUARDRAILS",
    "PODCAST_SFX_PRESETS",
    "SFX_BED_ROLES",
    "SFX_CONCRETE_LEVELS",
    "SFX_CONCRETE_PROFILES",
    "SFX_END_ANCHOR_ROLES",
    "SFX_LEVEL_ORDER",
    "SFX_LEVEL_SPECS",
    "SFX_PROFILE_ORDER",
    "SFX_PROFILE_SPECS",
    "SFX_ROLES",
    "SFX_ROLE_SPECS",
    "build_sfx_system_prompt",
    "clamp_cue_duration_for_role",
    "clamp_cue_gain_for_role",
    "cue_budget_for",
    "infer_sound_profile",
    "normalize_sfx_level",
    "normalize_sfx_profile",
    "public_boot_catalog",
    "resolve_sfx_settings",
    "role_spec",
]
