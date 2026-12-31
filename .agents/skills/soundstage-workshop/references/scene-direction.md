# Direct a Soundstage scene

## Make a demonstration audible and visible

Start with the intended audience and one question they can answer by the end. For a product demo, trace each claim from the current prompt to the parser, renderer or UI that implements it. Check the running build's capabilities. Distinguish what the skill authors, what Workshop can edit or play and what Studio must generate.

Plan each beat as an action, a heard or seen consequence, then a short explanation. Let an impatient character interrupt the explanation. Bring the same clue back later with one changed setting so the audience can hear the difference. For example, a stolen bell rings at the word “brass”, a witness recognizes it, then a replay reveals how an anchor follows the phrase. Show the actual anchor on the replay. Do not claim an automatic linkage between audio anchors and HyperFrame animation. Time the overlay to the measured word separately.

Give each character a reason to be there, a distinct register and rhythm, and a relationship to another voice. For an ensemble showcase, write roles that can disagree, mishear, correct and collaborate. Avoid a host reading feature names while another voice agrees. Preserve supplied dialogue and speaker attribution when the user requests fidelity. Size the cast and sound palette to the story without turning one project's counts into quotas.

For a requested runtime, budget by scene using spoken words, likely delivery pace, pauses and overlapping branches. Use the repo's preview timing for an unspoken draft. Count simultaneous dialogue once on the clock. Recheck the saved duration when speech exists. Raw tag count, summed sound durations and shot count give misleading estimates.

## Worked Advanced scene

The outer bed spans the exchange. One character keeps talking through a mechanical sequence. A second pair of sounds starts together after the latch. A different cue follows a spoken phrase. The final exchange demonstrates a simultaneous reply. Put each tag or turn on its own line.

```text
<parallel room="large_hall" stage="Inez=-0.35, Bo=0.35">
<sound name="rafters" loop="true" duration="25" volume="0.22" role="physical" perspective="in_world">Soft draught through timber rafters, steady distant air, no voices</sound>
<sequential>
<parallel>
Inez: The trick with this cabinet, [trying to sound casual] is to keep talking while I open it.
<sequential>
<sound name="latch" duration="1" volume="0.7" role="physical" perspective="in_world">Single spring latch releasing with a dry snap</sound>
<parallel>
<sound name="hinge" duration="2" volume="0.65" role="physical" perspective="in_world">Short rising wooden hinge creak</sound>
<sound name="coins" duration="2" volume="0.6" role="physical" perspective="in_world" pan="-0.6,0.2">Small cascade of silver coins skittering across wood</sound>
</parallel>
</sequential>
</parallel>
<parallel>
Bo: That's our brass bell, [suddenly certain] the one they buried with the mayor.
<sound name="bell" duration="2" volume="0.75" role="physical" perspective="in_world" anchor="brass bell" edge="end">One bright handbell strike with a thin metallic decay</sound>
</parallel>
Inez: Then who's ringing it?
<#-0.3#>
Bo: Oh, [losing confidence] please don't say it.
<parallel>
Inez: The mayor.
Bo: The mayor.
</parallel>
</sequential>
</parallel>
```

- **Sound under speech** is the default for dialogue. Put a bed beside the sequential conversation. Give each action a local parallel block with speech. A one-shot between turns in the speech sequence still plays alone even if a bed covers the whole scene. For an explicit “never alone” request check actual cue intervals against the union of speech intervals, including lead-ins, tails, pauses and last-word triggers. Shorten or move exposed cues. The skill validator checks structure only. Intentional interludes are possible when requested.
- **Timing** uses an exact spoken phrase without direction tags. Disambiguate repeats with `occurrence`. Use `holds="exact words~0.6"` on a parallel block for an internal pause. For a bounded score use `anchor`, `end_anchor` and `fade`. Keep an ordered sound chain within its speech window. Use one steady ambience and at most one music bed at a time. Reuse the same name and brief for the same object, varying placement or level per cue.
- **Performance** alternates clean turns with short overlaps at moments of recognition, disbelief or shared intent. Put two short direct speaker lines inside a parallel block for a simultaneous start. Use a small negative pause for a cut-in, avoiding a double interruption with an em dash. For a listener response put a nested `<parallel reaction="true">` containing a sequential branch with one brief response beside the lead. Keep essential new information in one voice at a time.
- **Clarity** matters more than effect strength. Try the same sentence dry and treated when audio review is authorized. Keep the environment vivid with room tone, distance and panning. Leave consonants clear and avoid stacking muffling effects over key facts. Check words at ordinary listening level with captions hidden.

## Design motion around the reveal

Sketch the first frame, change and payoff for each shot. Choose one focal object. A rotating cabinet dial can stop on the latch click, release a trail of coins and reveal a portrait where the last coin lands. Reuse the dial as a timing diagram on replay. Vary composition, scale, acceleration and pauses. Repeated title cards, floating rectangles and the same entrance tween across scenes rarely demonstrate anything.

For a multimedia showcase give stills, full motion, hybrid shots, video slots and 3D object slots different jobs. For example, hold an illustrated wide view, cut to a full-frame mechanism animation, place a muted close-up video in a hybrid shot with a transparent animated trace tied to the actual hinge, or reveal a physical artifact as an isolated 3D object (`model3d` / `3d_artifact_showcase`) on a slow deterministic `turntable`, `hero_arc`, or `reveal_zoom`. Reserve any video or 3D rectangle inside the `y = 10%..64%` safe band in both the image prompt and layout. For text-to-3D slots, write `model3d.description` as a single centered object with clear silhouette and materials (the generator builds a clean studio-background reference image first using the 3D image model, defaulting to the project's draw-shots model, then converts it to `.glb`). Label unfilled video and 3D slots planned until the clip or `.glb` exists.

Follow [the runtime contract](authoring-and-vfx-rules.md). Check the opening, reveal, end and backward seek. Test both missing and ready video/3D states where available. Check contrast, faces, captions, masks and actual depth boundaries. Time key poses to speech after generation. If the visuals still make the same point when every animation is removed, redesign the action.
