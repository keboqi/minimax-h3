"""Multilingual full-pipeline showcase story for Sound Stage.

An international five-nation restoration team (British, Chinese, Japanese, Korean,
and Spanish) gathers at an abandoned railway observatory during an autumn storm.
Dialogue flows naturally in English as the shared working language while characters
code-switch organically into Mandarin Chinese, Japanese, Korean, and Spanish.

Paired with a 22-shot visual plan intentionally left without pre-baked effects so
the runtime SAM 3.1 segmentation + Depth Pro 2 / MoGe-3 metric depth + MoGe-3
surface normals + VLM auto-enhance pipeline authors the full visual effects stack
after audio and stills are generated.
"""

from __future__ import annotations

EXAMPLE_STORY_SHOWCASE_TITLE = "The Meridian Conservatory"

EXAMPLE_STORY_SHOWCASE_SPEAKERS: tuple[dict, ...] = (
    {
        "speaker_id": 0,
        "name": "narrator",
        "description": (
            "A female voice: mature, mid-forties, warm contralto with velvety resonance, "
            "crisp British studio articulation, and an unhurried, atmospheric storytelling "
            "cadence. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "The railway viaduct above the old botanical gardens had carried its last express "
            "forty winters ago. Most passengers passed the rusted iron arches without noticing "
            "the glass dome rising behind the chestnut trees. Every autumn when the rain settled "
            "in, the brass instruments inside still caught the dusk."
        ),
    },
    {
        "speaker_id": 1,
        "name": "Clara",
        "description": (
            "A female voice: late twenties, clear bright British mezzo-soprano, sharp and "
            "observant horologist with poised breath control, crisp consonants, and a nimble "
            "conversational rhythm. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "I brought the survey ledger and the spare calibration notes from the London "
            "archive this afternoon. Every glass rib in the upper dome was aligned to the "
            "winter meridian rather than the railway timetable. If the counterweights are "
            "still balanced, we can verify the mechanism before midnight."
        ),
    },
    {
        "speaker_id": 2,
        "name": "Lin",
        "description": (
            "A male voice: late fifties, weathered gravelly baritone with a warm Mandarin-English "
            "cadence, veteran Chinese master clockmaker with grounded warmth, unhurried phrasing, "
            "and quiet understated authority. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "Forty years on the night shift teaches a clockmaker to trust his ears before his "
            "lantern. The timbers along the signal platform settle differently whenever the "
            "barometer drops ahead of an autumn storm. Leave your bag beside the iron stove, "
            "and I will brew a pot of tea while the rain clears."
        ),
    },
    {
        "speaker_id": 3,
        "name": "Kenji",
        "description": (
            "A male voice: mid-thirties, calm focused tenor with subtle Japanese-English "
            "intonation, Kyoto optical engineer with clean precise diction, steady breath "
            "support, and thoughtful measured pacing. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "We inspected three of the lower prism mounts from the scaffolding before dusk "
            "settled over the gardens. Even after decades of damp air, the hand-ground glass "
            "edges still hold a remarkably crisp line. Once the main lamp is lit, we should "
            "see immediately whether the upper rings are level."
        ),
    },
    {
        "speaker_id": 4,
        "name": "Seoyeon",
        "description": (
            "A female voice: early thirties, crisp alert alto with a clear Seoul-English "
            "cadence, Korean acoustic and telemetry specialist with bright agile diction and "
            "focused operational energy. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "Signal tower four to the south viaduct, all mainline switches are locked for the "
            "overnight freight window. We logged a brief voltage dip along the conservatory "
            "feeder cable ten minutes ago. Keep your handheld channel open and report back as "
            "soon as you check the main breaker."
        ),
    },
    {
        "speaker_id": 5,
        "name": "Mateo",
        "description": (
            "A male voice: early forties, warm resonant baritone with a natural Castilian "
            "Spanish-English lilt, Madrid architectural archivist with expressive clarity, "
            "relaxed warmth, and easy conversational charm. Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "The original blueprints were rolled inside a cedar tube at the back of the Madrid "
            "railway museum for thirty years. Whoever drew the glass dome signed every margin "
            "in five languages so none of the workshops would misread a single measurement. "
            "Seeing the real arches tonight feels like stepping into the ink."
        ),
    },
    {
        "speaker_id": 6,
        "name": "Vesper",
        "description": (
            "An androgynous voice: cool precision-engineered mid-register voice with even "
            "syllable spacing, glassy synthetic clarity, and calm unshakeable composure. "
            "Clean dry studio speech, no music or noise."
        ),
        "preview_text": (
            "Optical meridian sensors have completed their baseline sweep across the upper dome. "
            "Counterweight tension remains nominal on all twelve bronze cables beneath the stone "
            "gallery. Archival playback will initialize as soon as the primary brass key is "
            "seated in the console."
        ),
    },
    {
        "speaker_id": 7,
        "name": "Aurelia",
        "description": (
            "A female voice: timeless, airy alto with soft Spanish-inflected English resonance, "
            "luminous unhurried phrasing, and delicate breathy overtones. Clean dry studio "
            "speech, no music or noise."
        ),
        "preview_text": (
            "When the rain gathers under the glass arches, the still water holds every lantern "
            "that ever crossed the stone walk. Nothing built with patience is ever truly lost "
            "to the dark. Wait until the clouds part above the dome, and the reflections will "
            "answer back."
        ),
    },
)

EXAMPLE_STORY_SHOWCASE_SCRIPT = """\
narrator: The Meridian Conservatory.
<#0.6#>
<parallel room="outdoors" stage="Clara=-0.45, Mateo=-0.1, Kenji=0.25, Lin=0.5" lead_in="2.0" tail="2.5">
  <sound loop="true" volume="0.34" duration="25" role="physical" perspective="in_world" name="viaduct_rain">Steady night rain falling on an iron railway canopy and wet stone platform, light evening wind</sound>
  <sequential>
    <parallel>
      <sound name="passing_express" duration="5" role="physical" perspective="in_world" anchor="night freight rolled past" edge="start" pan="-0.8,0.7">Heavy electric freight train rumbling smoothly past a wet stone viaduct platform with steel rail clatter</sound>
      narrator: Rain slickened the viaduct flagstones [measured, atmospheric] as the last night freight rolled past the conservatory arches.
    </parallel>
    Clara: You kept the signal lantern burning, [warm, observant] <emphasis>Master Lin</emphasis>. Even with the platform closed.
    Mateo: Madre mía, [good-humored, shaking off rain] esto no es lluvia, es un océano. In Madrid we call this a flood, not an autumn drizzle!
    <parallel>
      <sound name="watch_spring" volume="0.3" duration="1" role="comic" perspective="editorial" anchor="lost a minute" edge="end">Single crisp playful metallic pocket-watch spring boing with quick clean decay, no vocals</sound>
      <parallel>
        Lin: 老伙计，关键时刻掉链子了。[dryly amused] Old habits outlast timetables, Mateo, though this watch just <soft>lost a minute</soft>. [small laugh]
        <parallel reaction="true">
          Mateo: Qué reloj! [chuckles]
        </parallel>
      </parallel>
    </parallel>
    <parallel>
      <sound name="distant_thunder" duration="5" role="physical" perspective="in_world" anchor="flashed above the glass dome" edge="start" distance="far">Deep rolling nocturnal thunderclap rumbling across open wet stone and distance</sound>
      narrator: Sheet lightning [sudden, vivid] flashed above the glass dome beyond the wet iron canopy.
    </parallel>
    Kenji: <far> 見ろ、天窓の骨組みが動いている！[urgent, calling over rain] Look at the skylight ribs, Clara, something inside the dome is <stress>already rotating</stress>!
    <parallel>
      Clara: The upper rings!
      Mateo: Mira arriba!
    </parallel>
    Lin: Step inside the signal box first, [steady, guiding them] before the squall <forceful>drowns Mateo's blueprints</forceful>!
  </sequential>
</parallel>
<#0.3#>
<parallel room="small_room" stage="Clara=-0.4, Mateo=-0.15, Kenji=0.15, Lin=0.45" lead_in="1.5" tail="2.5">
  <sound loop="true" volume="0.3" duration="25" role="physical" perspective="in_world" name="hearth_stove">Warm crackling cast-iron stove fire with quiet brass pendulum clock ticking in a small wooden signal room</sound>
  <sequential>
    <parallel>
      <sound name="brass_key_drop" duration="2" role="physical" perspective="in_world" anchor="set the brass key" edge="start" pan="-0.3" distance="near">Heavy tarnished brass key clinking crisply onto a solid oak desk</sound>
      narrator: Beside the glowing iron stove, [quiet, deliberate] Mateo set the brass key on the oak desk while rain streaked the wide window behind them.
    </parallel>
    <parallel>
      <sound loop="true" volume="0.18" duration="36" role="emotional" perspective="editorial" anchor="Five meridians" edge="start" end_anchor="forty years ago" fade="0.6" envelope="0:0.15,0.55:0.7,1:0.15" name="archive_cello">Intimate minor-key solo cello and soft muted harp arpeggio, nocturnal wonder and mystery, no vocals</sound>
      <sequential>
        Mateo: Five meridians, [quietly proud] stamped right into the bow. London, Beijing, Kyoto, Seoul, and Madrid, all balanced on one <emphasis>Beauchamp{B IY1 CH AH0 M}</emphasis> key.
        <#-0.3#>
        Clara: Wait a second, [focused, leaning in] the brass is still warm. That key wasn't made for the switchyard, it opens the <emphasis>meridian vault</emphasis>.
        Kenji: なるほど、だから図面の角度が合わなかったのか。[thoughtful, realizing] That explains why the roof pitch never matched a normal station.
        <parallel>
          Lin: 当年我们亲手把星盘还{huan2}给暗库。[gravelly, uneasy] We bolted that archway shut when the skylight cracked <slow>forty years ago</slow>.
          <parallel reaction="true">
            Clara: Wait. [gasps]
          </parallel>
        </parallel>
      </sequential>
    </parallel>
    <parallel>
      <sound name="crt_power_on" duration="3" role="physical" perspective="in_world" anchor="green telemetry screen" edge="start" pan="0.45">Vintage cathode-ray monitor switching on with crisp relay click and rising phosphor hum</sound>
      narrator: On the wall rack, [sharp, sudden] the old green telemetry screen flickered awake by itself.
    </parallel>
    <parallel holds="measuring the water~0.7">
      Clara: <near><intimate_whisper> Look at the waveform, [hushed, intense] the cistern below is <whisper>measuring the water</whisper> in real time.
    </parallel>
    Seoyeon: <walkie_talkie> Signal tower to viaduct box, [urgent, brisk] come in! 잠깐만요, 지금 전력이 천문대 쪽으로 전부 몰리고 있어요! The feeder just drew a <fast>full grid surge</fast>.
    <#-0.3#>
    Clara: Copy, Seoyeon, [steady, clear] we are looking right at the <emphasis>telemetry console</emphasis> now.
    Seoyeon: <bad_signal> Cut the main relay, [panicked, breaking up] the dome motor is <forceful>unlocking the skylight</forceful> in this storm! I'm running over now! [coughs]
    <#-0.3#>
    Kenji: 行こう、時間がない！[urgent, grabbing his coat] Grab the lantern, we have to reach the atrium before the skylight opens!
  </sequential>
</parallel>
<#0.8#>
<parallel room="large_hall" stage="Clara=-0.45, Kenji=-0.2, Vesper=0.0, Mateo=0.2, Lin=0.45, Seoyeon=-0.3" lead_in="2.0" tail="2.5">
  <sound loop="true" volume="0.3" duration="25" role="physical" perspective="in_world" name="atrium_wind">Hollow high wind sighing through a tall glass conservatory hall with slow distant water drips</sound>
  <sound loop="true" volume="0.18" duration="40" role="emotional" perspective="editorial" name="meridian_ostinato">Suspenseful pulsing low string ostinato with delicate metallic celesta chimes, steady build, no vocals</sound>
  <sequential>
    <parallel>
      <sequential>
        <sound name="iron_gate" duration="3" role="physical" perspective="in_world" pan="-0.6">Heavy wrought-iron conservatory gate unlatching and swinging open with resonant metal creak</sound>
        <sound name="prism_shatter" duration="2" role="physical" perspective="in_world" pan="0.5" distance="near">Small faceted glass lens dropping and shattering crisply onto wet stone flagstones</sound>
      </sequential>
      narrator: Inside the vaulted glass atrium, [hushed, sweeping] moonlit clouds parted above the iron ribs as a cracked lens shattered across the flagstones.
    </parallel>
    Kenji: 京都有数の研磨職人が削ったレンズだ。[quietly amazed] Not a single cloud in the crystal, even after all these winters.
    Vesper: <robotic_voice> Five-nation charter key detected, [icy calm, steady] <emphasis>archivist</emphasis> credentials accepted.
    Lin: That relay voice, [shaken, stepping back] Beauchamp{B IY1 CH AH0 M} swore the <stress>Vesper core</stress> had been dismantled —
    Clara: Master Lin, [turning on him, insistent] you <emphasis>helped</emphasis> her seal the mirror dome, didn't you?
    <#-0.3#>
    Mateo: Tranquilo, Lin, [gentle, stepping between them] nadie te está culpando. Tell us what happened that night.
    <parallel holds="kept her promise~0.6">
      Lin: I only kept the rain out, [heavy with regret] so the glass <slow>kept her promise</slow> until the five keys came home. [sighs]
    </parallel>
    <parallel>
      <sound name="iron_gate" duration="3" role="physical" perspective="in_world" pan="-0.6">Heavy wrought-iron conservatory gate unlatching and swinging open with resonant metal creak</sound>
      narrator: The side archway clanged open [brisk, urgent] as Seoyeon hurried in from the rain with her acoustic tablet glowing.
    </parallel>
    <parallel>
      Seoyeon: 다들 괜찮아요? [breathless, relieved] I cut the auxiliary breaker, yet the harmonic resonance beneath the floor is <emphasis>climbing on its own</emphasis>.
      <parallel reaction="true">
        Kenji: なるほど、床下からか。
      </parallel>
    </parallel>
    <parallel>
      <sound name="lantern_sweep" duration="4" role="physical" perspective="in_world" anchor="swept her lantern" edge="start" pan="-0.5,0.6">Steady brass gearwhir and crisp bootsteps shifting across damp stone tiles</sound>
      narrator: Clara swept her lantern across the carved pillars, [tense, alert] tracing the glowing brass track toward the central pool.
    </parallel>
    <parallel>
      Clara: The floor sluice!
      Kenji: 気をつけろ、開くぞ！
      Seoyeon: 물길이 열려요!
    </parallel>
  </sequential>
</parallel>
<#0.3#>
<parallel room="dream_sequence" lead_in="2.0">
  <sound loop="true" volume="0.32" duration="25" role="physical" perspective="in_world" name="cistern_water">Gentle rippling water inside a flooded stone cistern with soft lapping reflections</sound>
  <sound loop="true" volume="0.2" duration="40" role="emotional" perspective="subjective" name="memory_harmonics">Luminous glass harmonica and warm shimmering bowed strings, nostalgic and transcendent, no vocals</sound>
  <sequential>
    narrator: Above the still reflecting pool, [hushed, spellbound] golden fireflies drifted between the drowned arches like a <slow>remembered summer</slow>.
    <parallel>
      Aurelia: <ghost_spirit><far> Cuarenta inviernos bajo el cristal, [distant, luminous] y el cielo aún nos recuerda. Forty winters under glass, and still the <soft>meridian</soft> holds the light.
      <parallel reaction="true">
        Mateo: Es su voz. [exhales]
      </parallel>
    </parallel>
    Clara: <near> Who is speaking, [whispering, awed] is that echo rising from <whisper>the water itself</whisper>?
    Seoyeon: 물이 하늘을 기억하고 있어요.[softly amazed] The acoustic ribs are projecting her original dedication straight off the <soft>water surface</soft>.
    Kenji: 美しいな。[hushed, reverent] Every mirror in the upper dome is locking directly onto the cistern below.
    Lin: 原来她一直把星图留给后来的人。[warm, deeply moved] She never asked us to lock it away forever. She left it waiting for <emphasis>all of us</emphasis>.
    Aurelia: <ghost_spirit><near> No teman a la noche. [warm, otherworldly] Do not grieve the closed line, Beauchamp{B IY1 CH AH0 M} and I built this dome so the <emphasis>shared sky</emphasis> would never be forgotten.
  </sequential>
</parallel>
<#0.8#>
<parallel room="outdoors" stage="Clara=-0.4, Seoyeon=-0.15, Mateo=0.1, Kenji=0.3, Lin=0.5" lead_in="1.5">
  <sound loop="true" volume="0.34" duration="25" role="physical" perspective="in_world" resume="true" name="viaduct_rain">Steady night rain falling on an iron railway canopy and wet stone platform, light evening wind</sound>
  <sequential>
    Vesper: <robotic_voice><reverb_large_hall> Meridian alignment complete, [solemn, resonant] the <emphasis>conservatory</emphasis> dome is illuminated.
    <parallel>
      <sound name="meridian_sting" volume="0.4" duration="6" role="transition" perspective="editorial" anchor="golden arc" edge="start">Triumphant cinematic brass swell with warm shimmering strings and chime, single grand hit, no vocals</sound>
      narrator: A warm golden arc [warm, triumphant] rose through the parted storm clouds, <slow>lighting the entire viaduct</slow>.
    </parallel>
    Mateo: Salud por los próximos cuarenta años. [warm, smiling] Five cities under one roof, and not a single drop of rain inside.
    <parallel>
      Clara: To the meridian.
      Kenji: 乾杯だな。
      Seoyeon: 건배해요!
    </parallel>
    Lin: 走吧，茶该泡好了。[quiet wonder, relieved] Come on, everyone, I suppose my pocket watch can <soft>rest</soft> tonight. [chuckles]
  </sequential>
</parallel>"""
