# Soundstage

Soundstage is Prism Studio's audio production workspace: write and direct
scripts, cast voices, stage sound effects and music, review individual takes,
and remix the result. Speech generation is powered by Fish Audio Drama 3.
Open **Create → Soundstage** to begin. In the task bar it sits with the production
workspaces (Remake, Storyboard, Soundstage, Dubbing), after the basic Video, Image and
Song tasks.

## The Soundstage page

Soundstage is a page of its own at `/soundstage/`, outside Gradio, as Remake and Storyboard are;
the Soundstage tab shows it in a frame and follows the studio's light or dark theme. The page's
design is the [Soundstage Redesign canvas](https://claude.ai/artifact/WuBCLzyfabowc2uLy3CZZi).
It holds four steps: **Script**, **Cast & sounds**, **Mix & review** and **Illustrate**. The step bar moves
between them without asking the server for anything, and the address keeps the screen
(`#script`, `#cast`, `#mix`, `#illustrate`). Projects are saved in the shared workspace database as you work.

The CPU Workshop shows the same page in its Sound Stage tab.
There it prepares projects: write and rewrite the script, cast speakers and sounds (describe,
upload, transcripts, saved voices and the Voice library), set the speech and video settings, and
play a mix already made. The top bar says **Prepare only**; anything that needs the GPU (speaking,
Auto, making voices or sounds, transcribing, word timing, new voices and drawing illustrations)
is off and says to open the project in Studio, where the same project continues. **Batch** then
produces many prepared projects in one go there. Workshop can plan and edit illustration shots
before audio exists; both Workshop and Studio save dialogue cue anchors that adapt to generated speech.

Pick a saved project at the top, or click **New project** to start one; it opens on Script as an
Advanced draft. **Basic** and **Advanced** at the top switch the script mode.

**Auto-produce**, at the top on every screen, does the whole production in one run: it rewrites the script with the writer (unless the writer already wrote it and it hasn't
changed since, or the edits are small wording corrections), makes every missing voice and, in Advanced,
every missing sound, then speaks. **Generate illustrations** reuses the saved shot plan and existing
drawings. Cloud image models can start once the script is ready, alongside voices, sounds and speech.
Local image models wait for speech to finish. Auto fits the illustrations to the spoken timing.
Batch has an explicit illustration override for its selected projects. Unchanged speech lines reuse their saved takes. See
[Correcting a Sound Stage script](../examples/soundstage-incremental-edits.md) for adaptation limits.
While Auto runs, the top bar shows its step and
progress with **Interrupt**, the screens fill in as each step lands, and other voice, sound and
speech jobs wait; it opens Mix & review when it finishes, or says which step stopped it and why.
Interrupting it while the writer works stops it once the writer answers, before any GPU work. Its
menu has **Save the voices it makes to the speaker group**, which saves every voiced speaker to the
group selected on Cast & sounds after the voices are made. Like speaking, it carries on if the page
is closed. Before making voices, Auto gives every speaker without a voice the saved voice of the same
name in the speaker group (or Global), as typing the name would, so a project prepared before those
voices were saved still uses them.

**Batch**, beside Auto-produce, runs Auto-produce on several projects one after another, so
projects prepared in the CPU Workshop can all be produced in one go once Studio is up. Tick the
projects; each says whether its script is prepared or the writer rewrites it first, how many voices
and sounds it still needs, and whether it was spoken before (it then speaks again). **Select all not
yet spoken** ticks the projects with a script that have no mix. A project without a script, or one
that is already running something, can't be ticked. **Produce** starts them in the order listed,
by name with numbers in numeric order (Chapter 2 before Chapter 10); projects the writer hasn't
prepared are rewritten with the writer service set on Script in that browser tab. Each project runs exactly as its own Auto-produce would, and a project
that fails is marked **Failed** with its reason while the queue moves on. For a series, put every
chapter in the same speaker group and tick **Save the voices it makes to the speaker group** in
each: the first chapter designs and saves its speakers, and each later chapter reuses the ones it
shares by name, designing only new characters. The queue runs on the
server, so the page can be closed; while it runs, the top bar shows which project it is on (click it
to open the list), and a page showing the project the queue just finished moves to the next one.
**Stop the batch** interrupts the current project, keeping what it made, and the rest don't start;
interrupting the current project from its own page stops the batch the same way.
The queue lives in the server process: a restart ends it, and nothing resumes on its own. In the
Workshop the list shows what each project still needs, but the batch starts only in Studio.

### Script

Every change on Script saves to the project a moment after you stop typing; the top bar says
when everything is saved. Saving an Advanced script gives each of its `<sound>` tags a sound slot.

- **The editor** colors each speaker's name as the mix does, cues green, sound tags amber and
  other tags purple. Above it, a chip per speaker counts their lines; a name the cast doesn't
  have is underlined and marked **not in cast**, because that line can't be spoken.
- **Examples** loads one of three example stories, with its cast and sounds, after
  asking before it replaces a script.
- **Rewrite with the writer** offers **Speakers** (Auto, Adapt to voices,
  Single), **How it writes** (Single-pass, Step by step, Smart scenes) and **Keep my exact
  words**. **More writer settings** holds the writer service and its keys, which stay in that
  browser tab, and the Guided batch size and Smart budget profile when they apply. A rewrite
  fills the script, title and cast; its notes appear below with **Undo**, which puts the script
  back (the cast keeps the writer's names and descriptions).
- **Use another chat model** copies the full writer prompt and applies a pasted JSON reply,
  checked like the built-in writer.

With **Keep my exact words** off (the default), a rewrite or pasted reply that changes the source
words, such as a model correcting a typo, is kept, and the status lists each change to review.
With it on, such an answer is refused and the script stays as it was.

The bar at the bottom shows the script's estimated timeline, with no audio, and leads on to
Cast & sounds or Mix & review.

### Cast & sounds

A card per speaker shows its color, how many lines it has, and whether its voice is ready; the
**Sounds & music** table lists each sound with whether the script loops it or plays it once, its
length and whether it has a clip. Click a card or a row to edit it on the right; edits save on
their own. **Add speaker** and **Add sound** open a new slot.

- **Regenerate selected** replaces the checked sound slots, including selections hidden by a
  filter. **Regenerate all** covers every described sound across filters. Both skip linked library
  sounds. Use **Regenerate track** separately for the background music.
- **Generator settings** lets you choose 1, 2 or 3 takes per speaker and independently per sound
  or background track. One is the default. When Google Gemini Decision is configured, Soundstage
  sends the audio and brief for each speaker, sound or track for scoring, including single takes.
  The highest scoring take becomes active. Without scoring, it uses the first usable take and
  labels each take **Unscored**. Extra takes increase generation time and cost.
- **Generated takes** keeps each batch in the project. Open a speaker or sound, or go to
  **Background music**, to preview each take and see its score out of 100. **Use take** changes
  the active clip and restores the matching voice transcript. For a linked library clip, this
  switches the project to its own copy and leaves the library unchanged. **Auto pick** marks
  the original choice in each batch. Select it again to switch back. Regenerating creates a
  new batch and automatically applies its winner.
- **A speaker's voice** comes from one of three places. **Describe** takes a voice description
  and the line it reads (and a language with Qwen3-TTS VoiceDesign), then **Generate voice**.
  **Upload clip** takes a few seconds of clean speech; a new clip needs its exact transcript, which
  **Transcribe** fills with Qwen3-ASR. **Saved voice** picks one from the selected group or Global.
  A clip plays in the panel; **Save to** keeps it in the group shown at the top of Voices, and the
  speaker then uses the saved voice. **New group** starts a group for a series or book. Typing a
  speaker's name that the group (or Global) has a saved voice for gives a speaker without a clip
  that voice, and choosing another group does the same for every such speaker.
- **Voice library** opens the saved speakers and sounds. Pick a group and a saved speaker to hear
  it, edit its name, description and transcript (**Save changes**; a name another speaker in the
  group has is refused), **Copy to group**, or **Delete** it; **Delete this group** removes a group
  and its speakers (Global stays). **Try new voices** designs one to four new voices from the
  description and transcript with the Cast's voice generator, leaving the saved clip alone until
  **Keep this voice** replaces it. Saved sounds can be heard and deleted. A renamed voice stays in
  use by the project's speakers; speakers using a deleted one lose it and need another.
- **A sound** is described with its length and generated with Stable Audio 3 Medium, uploaded, or
  picked from the saved sounds; **Save to library** keeps a clip for other projects.
- **Generator settings** hold the voice generator (Qwen3-TTS VoiceDesign or Drama 3), the
  transcript model, and whether **Make the missing** skips speakers and sounds that have a clip.

The bar at the bottom counts what still needs making before speaking, by name, and **Make the
missing** makes every missing voice, then (for an Advanced script) every missing sound, in one
job. Each clip lands in its slot after scoring. The cards say what each slot is waiting
for, and **Interrupt** stops the job. One such job runs per project at a time, and like speaking
it carries on if the page is closed.

### Take scoring

Voice Design and SFX each group up to five slots per Google Decision request.
Up to four requests run concurrently as groups become ready. Each speaker or
cue keeps its own brief and winner. Background music prepares the track previews
and loop joins in parallel, then compares all takes of the track in one request.

Open **Score breakdown** to see the scores and weights used for a new take. The displayed
total is rounded and limited to 0–100. Missing criteria are omitted and the remaining
weights are normalized. Google Decision's overall preference adds 6–8 points when it
selects a candidate. A likely vocal or artifact problem costs an effect or music clip
35 points. Older batches keep the data originally saved for them.

| Take | Criteria and default weights |
| --- | --- |
| Voice design | Voice match 25%, consistency across the clip 20%, transcription accuracy 15%, delivery 25%, cleanliness 15% |
| Sound effect | Prompt match 45%, cleanliness 25%, duration fit 10%, onset and decay timing 20% |
| Background music | Musical fit 45%, cleanliness 25%, loop seamlessness 30% |
| Speech | Transcription accuracy 30%, reference voice consistency 25%, expression 20%, intelligibility 10%, cleanliness 15% |

Transcription accuracy is Gemini's listening estimate of word-for-word agreement with
the supplied script, including names and numbers. Sound effect duration uses the measured
file length relative to the requested seconds. For a loop, Gemini hears an extra excerpt
joining the track's end directly to its beginning.

### Mix & review

The page opens a generated project here and shows:

- **The mix**, with a play button and a timeline: each line on the **Voices** lane in its
  speaker's color and each sound on the **Sounds** lane, looped beds apart from one-shot effects.
  Clicking a clip, or an empty spot on a lane, jumps there.
- **Lines**, highlighted as they are spoken (word by word when the mix has word timings), each
  marked **New**, **Reused** or **Flagged** (a take that failed its check or has warnings). Filter
  them by mark; **Follow playback** keeps the spoken line in view.
- **The picked line** beside them: its take before staging and effects, its warnings,
  **Regenerate line** and **Play in mix**. **Generated takes** shows each batch and its
  Google Decision scores. Preview the alternatives and choose **Use take** to remix with
  a different reading. **Auto pick** marks the original choice and **Active** marks the
  current one. Takes that failed the audio check can be previewed but cannot be selected.
- **Takes per line** under **How it sounds → Speech settings** defaults to one. Choose up
  to three performances for each new or regenerated line. Existing lines reuse their saved
  audio until regenerated. With Google Decision configured, the script, voice reference
  and performances are scored together for accuracy, expression and clean audio.
  Up to five lines from the same speaker share one scoring request while synthesis
  continues. Longer clips can require smaller groups. Each line gets its own ranking.
  Without scoring, the first usable take is selected and scores show **Unscored**. Extra
  takes increase generation cost. Retries for failed audio checks are separate.
- **How it sounds**: the speech preset and word-by-word subtitles, saved with the project.
  **Speech settings** below them hold sliders for temperature, top-p, top-k, parallel
  requests, retries per chunk and maximum audio frames per take. Changing a sampling value makes
  the preset **Custom**; values outside a slider's range are kept at its end. **Word timing**
  says how many of the mix's lines have their words timed, and **Time every word** (or **Repair
  word timing**) aligns the mix from its saved takes without speaking or remixing: lines already
  timed are kept and missing ones are tried again.

The bar at the bottom holds the next move: **Speak** (or **Speak again**), **Remix** and
**Interrupt**. They speak the project as last saved, on the usual GPU job path, and the page
checks on the run, so it carries on if the page is closed. Playing, seeking and picking lines ask
the server for nothing. The page reads each project's mix and only that mix's takes.

**Illustrate**, the fourth step after Mix & review, plans the pictures and draws one image per shot;
they slide along the mix in the same player Mix & review uses, which moves to the top of whichever of
the two steps is open, and a 720p MP4 is rendered only when you save it to Media. Mix & review keeps
a short Illustrated video card that opens the step. On Illustrate the bottom bar starts with **How
it's drawn**, always in view: the style with its preview, then the frame, minimum shots and image
model. Clicking it opens the **How it's drawn** window, which holds
every control: the **Image model**, the **Frame** (**Landscape 16:9** or **Portrait 9:16**), **Minimum
shots** and **Keep characters consistent**, the
**Style** (a preset that fills **Art direction**; editing that makes the style Custom), **Plan with
another chat model**, and **Done** or **Plan shots** at its foot; the action bar's **Plan shots**
plans too. **Draw every shot again** sits in the shot list's head. New
projects default to Digital painting. The 16 presets are grouped by use: **Drama & fiction**
(Digital painting for any genre, Realistic photo for grounded drama and crime, American comic for
action and thrillers, Oil painting for period stories, Chinese ink painting for wuxia, xianxia and
Chinese myth, Watercolor for gentle slice of life), **Anime, manga & games** (Anime, Japanese comic,
Pixel art), **Kids & family** (Children's book, 2D cartoon, 3D animation) and **Explainers & slides**
(Flat illustration for training, Isometric illustration for systems and processes, Minimal vector
for keynotes, Editorial illustration for commentary); the slide presets leave space for text to be
added later and do not generate labels or data. In the window every preset is listed by use
with a large preview for the selected Image model and what it is for; a card picks that preset and
keeps the window open. One without a preview has **Draw preview**, which draws the preset's own sample
scene (with faces, hands and a finished setting typical of its use), and **Draw missing previews**
draws every one still missing in one run, which **Interrupt** there stops. Previews
run on the usual GPU job path with the Image tab's settings, are kept per image model under
`.soundstage/style_previews/` for every project, and are drawn again only when a preset's prompt
changes. The shot plan keeps style and frame apart from what each shot shows: the planner never
sees the art direction and writes the looks and image descriptions without a medium or aspect ratio,
composed to read in a wide or a tall frame. When shots are drawn, each prompt opens with the frame
(a widescreen 16:9 or a vertical 9:16 image), followed by the Art direction and scene description, so changing the style
or the frame keeps the same plan: the shots drawn in another style or frame show as **Changed** until
drawn again, and portraits follow the chosen style. Plans made before this keep the style their
planner wrote, used only while the art direction they were planned with is chosen. The story presets
keep background detail subordinate to the focal action, and the planner names
concrete background elements in every shot (an explainer, lesson or business talk gets simple,
uncluttered settings instead). The planner also gets each speaker's Cast voice description and keeps
their gender and age. Saved art direction is preserved as written; a preset's earlier wording still
shows as that preset. A mix keeps its latest plan with the Minimum shots it was made for: with
another Minimum shots chosen, the step says what that plan used and **Restore that plan** sets it
back to show its shots again, in any style or frame. The plan uses the writer
service set on Script, shows its elapsed time and
stops after 5 minutes; a reply that arrives later is still saved unless a newer plan was made by
then. **Plan with another chat model** copies the full planner prompt and applies a pasted plan, checked
like the planner's.

The step has two views. **Shot plan** lists each shot with its image, time, cut or dissolve, story
beat and prompt, and a status: **Drawn**, **Changed** (an earlier prompt, style, frame or character portrait) or **Not
drawn**; **Needs drawing** filters to the last two. It only lists the plan drawing would use, and
says so when the saved plan was made for another Minimum shots. Picking a shot, in
the list or on the player's **Shots** lane above the voices, jumps the player to it and opens it in
the side panel, where its prompt can be edited (`@name` brings in a character, prop or place) and
its cut or dissolve changed; a new transition applies to the drawn image at once, a new prompt marks
the shot changed. **Characters & places** shows each character's kept portrait, their voice from
Cast & sounds and the looks written into every shot that mentions them, and each place and prop;
editing a look marks those shots changed. A look that states a gender or age the Cast voice
contradicts (a boy of sixteen voiced as an elderly man) is flagged, with a count on the view's tab.

The action bar's **Draw N shots** draws only the shots not drawn from their current prompt, with the
Image tab's settings for the model, which the studio hands to the page each time it opens or switches
task; **Draw this shot** in the side panel draws one, and **Draw every shot again** in the Shot plan header
redraws them all with new portraits. The other shots keep their images, and characters are matched to
the portraits kept from earlier drawings while their looks are unchanged, so a redrawn shot matches the
rest. Portrait images have immutable, content-specific URLs. If a full redraw is interrupted after
new portraits are used, remaining shots made with older portraits stay marked **Changed**.
Drawing runs on the usual job path and can be interrupted. It renders no video: it keeps a JPEG
copy of each image (the *stills*) with its shot's time, and the portraits, under `.soundstage/stills/`
in the outputs, out of Media; a shot not drawn yet holds the image before it. When it finishes, the
player switches to Video.

Every scene is drawn from its text first, with the character, prop and location descriptions
written into the prompt, at the chosen 16:9 or 9:16 size. When **Keep characters
consistent** is enabled, Qwen, P-H3-Image, FLUX 3 and Fibo Dev draw one square portrait per
character, then repaint each finished scene's characters to match their portraits, with the scene
as the first input so its composition stays. Props and locations are never image inputs: an edit
model handed a location or a multi-view sheet copies it instead of drawing a new scene. When a
model has fewer input slots than a shot needs, the characters the planner mentions first win.
MOSS-Image uses the text prompts throughout.

Once the mix has stills, **Audio** and **Video** above the timeline switch the player, keeping the
position. Video shows the shot under the playhead over the mix's own audio, cutting or dissolving
on the plan's frames as the rendered video would, and fetches the next images before they are due;
nothing is encoded, so it starts at once and each image stays sharp. A mix drawn before stills
existed plays its newest rendered video instead. The line being spoken shows over the picture,
word by word when the mix has word timings. **Subtitles** shows or hides those lines (C does the
same on Mix & review and Illustrate), and **A−**/**A+** size them from 50% to 200%, scaled to the video's width;
both are saved with the project. The timeline and lines follow Video as they follow Audio.

The shot planner can choose one camera move, one atmosphere, and one lighting effect per shot.
The shot inspector lists the selected effects. Open **Visual effects** there to browse preview
cards for **Camera movement**, **Atmosphere**, and **Lighting & framing**. Move the pointer over
a card to play its effect. **Hover previews** is on by default and can be turned off in the
picker. **Play preview** shows
the combination on the selected shot's image. Use **Preview source** to switch to a demo scene.
Shots without an image open on a demo. **Apply effects** saves your choices without redrawing.
Impact shake and flash can follow one-shot sound cues as well as the start of the shot.
Flash pulses are spaced at least half a second apart, including across cuts. **Visual effects**,
beside Subtitles, turns effects on or off and saves that preference with the project. Effects
follow the audio clock when playing, pausing and seeking. The browser's reduced-motion preference
pauses them by default, with an unchecked
Visual effects control and an explanation. Explicitly turning Visual effects on overrides reduced
motion for that project; turning it off clears the override. Existing plans stay still until
effects are added or the shots are planned again.

After drawing, Sound Stage automatically estimates metric depth maps using Apple Depth Pro 2 or
Microsoft MoGe-3 Giant on the GPU server (configured with **Depth model** in **How it's drawn**,
defaulting to `depthpro2-l`). When both **Depth model** and **Normal model** are set to `moge3-vitg`,
MoGe-3 estimates metric depth and surface normals together in a single pass. For older
projects drawn before depth was added, or after switching **Depth model**, use **Generate missing depth**
beside **Depth model** in **How it's drawn** to estimate depth for the drawn stills without redrawing.
Missing depth maps are also backfilled automatically when running **Enhance visual effects** or **Save to Media**
on the GPU server. Depth automatically enhances full-frame camera moves with 2.5D parallax and
thin-lens optical rack focus, gives fog/smoke/underwater/sunbeams depth attenuation and occlusion, adds
3D normal relighting for warm glow and flicker, and lets **Enhance visual effects** occlude **Behind**
atmospheres accurately using each SAM 3.1 segment's metric distance (`depth_m`) in both WebGPU
playback and headless export.

**3D Look** uses the existing still and depth map. On first motion, WebGPU fills and caches
background pixels for small reveals behind foreground edges. Large moves can still expose
inaccurate detail. Atmospheric planes use the same projection and travel limit as the still.
No extra model, generated video or saved background is required.

For a difficult silhouette, open the shot's **Visual effects** editor in Studio.
Under **3D Maps**, generate depth if needed, then choose **Reconstruct AI background**.
This optional step runs once per still and depth revision. Studio downloads the
[LaMa FP32 ONNX checkpoint](https://huggingface.co/Carve/LaMa-ONNX) (~208 MB) on first use.
The still stays on the server. Studio infers a foreground mask from depth and fills
it at up to 512 pixels on the long edge. The original image remains unchanged.
WebGPU uses the result only in revealed areas during 3D Look and other camera moves.
Playback and export need no model inference. Shots sharing the still share its fill.

For a project-wide pass, open **Generation Center → 4C · AI Backgrounds for 3D Look**
and choose **Generate AI backgrounds**. The count includes distinct stills with
depth that have no cached background. The batch leaves explicit standard-fill choices
alone, skips pure HyperFrames and continues past unsuitable depth maps. The progress
banner lets you interrupt the batch and keep completed backgrounds. This step is
optional and does not affect project readiness or run during Auto.

During camera motion WebGPU projects SAM characters at their own depths over
the reconstructed background. Existing masks and AI backgrounds work immediately.
Characters at the same quantized depth share a plane. Shots without character
masks or with more than 16 distinct character planes use depth-based parallax.
The renderer checks gaps between parts of the same character against the
depth map to keep held objects attached. It clears a wider area behind the
moving silhouette to suppress stray outlines. These adjustments affect the
preview and render without changing the saved SAM masks.

Open **VFX Studio → Shot effects → Inspect** above the preview and move the
pointer across the image. **SAM foreground** shows projected masks in white.
**Clean background** isolates the fill. **Reveal overlay** marks exposed areas
in cyan for AI fill, amber for standard GPU fill and pink for gaps. The status
below the preview reports the plane count and whether the AI background loaded.
Choose **Final image** to resume the normal preview. Diagnostics and the preview
**Focus** toggle leave saved effects and exports unchanged.

Inspect both directions of motion. Invented detail can be inaccurate around text,
complex overlaps and fine patterns. Choose **Use standard fill** to disable the
reconstruction while retaining the cached plate for reuse. If there is no distinct
foreground or the plate cannot load, the standard GPU fill remains available.

Studio setup includes ONNX Runtime. Existing installations can install
`onnxruntime>=1.20,<2` in the app environment if no ONNX Runtime provider is present.
For offline generation, set `H3_LAMA_ONNX` to the local `lama_fp32.onnx` file.
Studio checks the pinned SHA-256 before loading it. Active and disabled plates live
beside the depth map in `.effect-depth` as `*.lama1.png` and `*.lama1.off.png`.

**Focus** follows dialogue changes from the current lens distance, including when the
previous pull is unfinished. A rack between two regions keeps the camera pivot steady.
Choose **Dolly Focus** to move the framing with the target. Fixed single-region locks
still use the selected region as their centre. The lens scales its maximum blur radius
with the output size up to a 3840-pixel long edge.

After drawing, **Enhance visual effects** can segment the finished stills in a batch with SAM 3.1
on the GPU server. The first run downloads the optional SAM checkpoint. Then choose **Generate**
with the writer selected in Script, or **Copy prompt** and paste the text reply from another
model. The writer gets text descriptions and positions of the visible regions. Preview the
proposal and use **Apply all** when ready. A shot can have multiple layers, including several
on the same object. Layers can fill the frame, stay inside an outline, skip it, or put atmosphere
behind it. Open the shot's **Visual effects** to reorder layers, adjust their strength, or refine
a region. Manually edited stacks are skipped on later runs unless you include them. A redrawn shot
uses its planned effects until the new image is enhanced.

### Export a self-hosted website

With a playable stage, choose **Stage → More → Export website (HTML ZIP)**. The archive contains
the player, mixed soundtrack, timeline, stills, ready video clips, HyperFrame animations, effects
assets, and any enabled captions and speaking hosts. The browser plays the stage from the audio
clock. No Soundstage server or build step is needed after export.

Extract the ZIP and publish the contents on Cloudflare Pages or GitHub Pages. Keep `index.html`
at the publishing root and preserve the folders and `.nojekyll`. Relative paths also work under
a project URL such as `/my-show/`. To preview locally, run `python -m http.server 8000` in the
extracted folder and visit `http://localhost:8000/`. Opening the HTML by double-clicking can
block the player modules.

The player assembles media larger than 24 MiB from smaller files before playback. Allow extra
startup time for large projects. Check the host's total deployment size limit. Visitors can
download the packaged media and read the captions and animation code. Publish only material
you intend to share. Export again to publish edits.

### Publish to Cloudflare

Choose **Stage → More → Publish to Cloudflare** to publish the current player and its media
immediately. Anyone with the URL can view and download the files. The progress panel shows
elapsed time, file checks, uploads and deployment. Upload percentages count the media and
other files Cloudflare has acknowledged by size, excluding cached files. Use **Copy link** in the
result dialog to share the public `pages.dev` address. If deployment is still pending, check
the deployment status in Cloudflare Pages before sharing.

The first publish creates a Pages project. Publishing again updates the same address, even
after renaming the Soundstage project. Clones get separate sites. Deleting a Soundstage
project leaves the public site online. Remove it in Cloudflare Pages to take it down.

Configure `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` on the server using the local
`.env` or Modal's `custom-secret`. Grant the token Cloudflare Pages Edit on the target account.
Restrict access to the editor to people you trust to publish. Restart the local server or
redeploy the Modal app after setup.

### Save to Media

**Save to Media** renders the stage and the finished soundtrack into a 720p MP4 beside the mix
(1280x720, or 720x1280 for Portrait 9:16). It includes visual effects when the player's
**Visual effects** control is checked and burns in subtitles at the chosen size when enabled.
Once saved, **Download video** stays available until the stills, enabled effects, or subtitle settings
change. In Media, the mix offers the same Audio/Video switch.

Export uses FFmpeg and works in CPU Workshop. With visual effects enabled, it also captures frames
in headless Chromium using the player's renderer and its available WebGPU or Canvas 2D backend.
The Modal images include Chromium. On a local server with Playwright installed, use the existing
Chrome or Edge installation or run `python -m playwright install chromium`. On Linux servers
without browser system libraries, use `python -m playwright install --with-deps chromium`.

## Scripts, takes and timings

Start each line of a script with a speaker's name from the cast, such as `Mia: Hello.` (a
full-width `：` works too), and add cues such as `[laughs]` for delivery. `Speaker 2:` means cast
slot 2 whatever its name. Text before the first named line, or prose that names nobody, is read by
the first speaker with a voice. In a script that names its speakers, a line starting with a name
not in the cast is an error, so a typo is not read aloud. Older scripts with `<|speaker:N|>` tags
still work. **Basic** is dialogue; **Advanced** (the default) adds sound effects, music and vocal
effects. Basic keeps those tags in the script but ignores them.

The Script step offers three refined example presets, each using local cue scoping, explicit sound
roles and perspectives, scene transitions (`lead_in`/`tail` bridges and cuts), and calm multi-sentence
voice references:

- **Example 1: The Beacon of Blackthorn Reef** (English, six voices) showcases multi-room staging
  (`small_room`, `outdoors`, `large_hall`, `underwater`), stage positions, a resuming storm bed, an
  anchored and enveloped score span with a measured listener reaction, held beats, panned and moving
  one-shots, character/device/place vocal effects, `<near>`/`<far>` distance, barge-in overlaps and
  cut-off dashes, all seven scoped delivery tags, and Arpabet pronunciation notes.
- **示例二：昆仑墟底的回响** (Chinese, six voices) mirrors those multi-room, local-staging, and
  barge-in controls in an expedition story with Pinyin pronunciation notes.
- **示例三：雨巷里的末班广播** (Chinese, five voices) moves through three mostly dry scenes — a
  playful street market, a quiet confession, and a reunion over the neighborhood broadcast — using
  the shared Single-pass and Guided controls: social ambience, locally scoped phrase-anchored effects,
  a restrained comic accent, held beats, a short listener reaction, a bridge transition, a score that
  withdraws and resumes, device filtering, far-to-near movement, and Pinyin notes. The confession
  plays over rain alone; music returns with the reunion, then withdraws for the repaired clock's
  ticking.

In a mix, consecutive lines of one speaker are spoken as one take, so each line's time inside the
take is placed at the pauses between them, or estimated from its length when the take has too few
pauses. Clips that play at the same time stack in rows on the timeline, such as speakers talking
over each other in a parallel block, or an effect over the music bed. Results made before line or
sound timings were recorded show no lines or no Sounds lane until they are remixed; Remix gives
them timings without generating anything. **Word-by-word subtitles** (on by default) times every
word with Qwen3's forced aligner after speaking; a take the aligner cannot time keeps plain line
subtitles.

### Takes

Every generated line is saved as a take, keyed by its text, speaker name, voice clip and
transcript, and sampling settings; renaming a speaker generates its lines again. Drama 3 receives
only each line's text with its speaker's clip and transcript, never a speaker number or name.
Repeated identical lines have separate takes, distinguished by their occurrence order. Speaking
reuses saved takes, so after editing a script only changed lines are generated; when nothing
changed, the mix is rebuilt without starting SGLang-Omni. **Regenerate line** makes a new take of
just that line, and **Remix** rebuilds the mix from saved takes after changing sounds, staging or
vocal effects (which are applied at mix time). Takes live in the private workspace
(`drama3_takes`) and are removed after 30 days unused.

Drama 3 runs on SGLang-Omni, which requires Linux and a CUDA GPU. Auto respects the
skip-existing voice and sound options in **Generator settings**; clear them when you want new
clips. Each stage uses its model immediately if loaded or loads it when needed, and skipped slots
do not require their generation model.

## Script writer and cast

Projects keep the script and its settings, the cast and sound slots, reference clips and
transcripts. A speech result marks the project **Generated**. Projects live in the shared workspace
database, so one prepared in the CPU Workshop opens in Studio; on Modal, stop one endpoint before
editing on the other.

To use a chat model outside the app, open **Use another chat model** on Script and click
**Copy full writer prompt**. The prompt contains the system prompt, the current speaker slots, and
the script. Paste the model's JSON reply (code fences and surrounding chat text are fine) and click
**Apply pasted reply**; it goes through the same checks as the built-in writer, including **Keep my
exact words**, before the script and speaker slots change.

The script writer returns a Drama 3 script plus an indexed cast. It separates
narration and dialogue, resolves character aliases, preserves supplied dialogue
and story order, and fills the corresponding speaker slots with names, voice
descriptions, and preview speech. The script names its speakers as the cast
does; each cast entry keeps its slot, and existing references and sparse slots
are preserved. Invalid or
inconsistent writer responses leave the current script and slots in place.

The writer directs expressive lines, narration included, with Fish Audio cues and the
seven scoped tags, briefing each cue like a note to a voice actor (the feeling plus the
line's intent or who it is aimed at). It keeps a speaker's continuous passage in one
staging block, since consecutive lines of one speaker are generated as one take, and
pins a sound to a sentence mid-passage only when it must land on those words. Each new
voice's preview is written as a calm reference: two to four sentences, about 10–20
seconds, in the character's everyday mood. It also says whether it preserved supplied text or wrote from a
brief. Both workflows check supplied words in order and known speaker labels;
source loss, reordering or unsupported wording changes reject the reply and keep
the current text. Explicitly supported spelling repairs, performance controls and
pronunciation notes are allowed; approximate word similarity is never enough to
authorize a substitution. The validator also recognizes deterministic English
readings of currency, percentages, numbers, common metric units and selected
abbreviations (for example, `$15` and `fifteen dollars`, or `Dr.` and `doctor`),
while keeping values, signs and units distinct. Unknown readings remain conservative.
Repeated quotations require explicit joint attribution and distinct voices rather
than treating every quotation as permission to repeat it. The app then repairs placements Drama 3 performs poorly: a
cue that opens a line moves after its opening words, ellipses become commas or
periods, pause and silence cues are removed, and cues beyond one per sentence and
two per line are dropped. The status reports repairs and optional-stage failures.
A continuing emotional state may keep its cue; there is no cue, tag or reaction quota.

Guided treats short finished prose and a single labelled line as source to preserve.
For original writing, explicitly ask to write or create a scene. Single-speaker
preservation still analyzes scenes and shared beats. Existing Advanced scripts keep
their supported staging and sound assets while Guided enhances delivery; the sound
planning step is skipped for those scripts. Reference voices retain their authored
descriptions and do not require a new voice-design call. New voice previews are
checked for practical length, including Latin-language samples.

Guided's content response can identify narrow spelling repairs and risky-word
pronunciations without rewriting the locked source. For expansion, put an explicit
instruction such as `Expand with more dialogue.` on its own line before or after
the supplied text. Only complete recognized expansion directives at those edges
are separated from the speech; a spoken instruction such as `Expand your chest
and breathe in.` stays in the script. New lines are anchored after source units; the original words
remain in order. The shared fidelity check is deliberately conservative: an
uncertain or larger rewording can be rejected rather than silently applied.

For Chinese it also accepts same-sound character slips (的/地/得, 在/再, 以/已, 象/像,
做/作, 青/轻, 帐/账), a character restored to a cast member's name (韩竟是 for 韩立竟是)
and a dropped doubled character (三名名老者). By default a rewrite that
changes your words in any other way is still kept: the status lists up to four
changed spots, for example `Source check off: kept 6 changes to your words
(…[回复] → …[恢复]; …)`, so you can review them in the script. Turn on **Keep my exact
words** in the writer panel to reject such a rewrite and keep your text instead. The setting is
saved with the project, and Auto and pasted replies from another chat model follow it too.

With a Gemini key, the free Gemma models also help with a few small checks. When a strict check
finds only a handful of short word changes (no numbers and no speaker changes), Gemma judges
whether each one is a typo repair. If every change gets a yes, the rewrite is kept and the status
lists them, for example `Source check accepted 1 small typo repair (…[keey] → …[key])`.
Gemma also tries to fix a malformed pronunciation note before it rejects a script or a Guided
step. The same rules still check its answer, and if Gemma is unavailable or out of free quota
the checks behave exactly as described above. Set `H3_GEMMA=0` to turn this off.

The writer plans each scene before directing it (what each character wants and hides,
whom each line is aimed at, where the scene turns) and uses contrast: narration stays
restrained and the strongest delivery is kept for turning points. In Advanced mode it
also adds a few short listener reactions under dialogue, such as `Mm.` or
`Right. [scoffs]`, delayed into gaps of the line they answer.

When fewer than 60% of a script's lines (of three or more) carry direction, or the
direction is shallow (most cues are one bare word, one speaker repeats a cue three
times or more, or five lines in a row go undirected), **Rewrite** and **Auto** make one
more call to the same chat model, a performance director
(`prompt_soundstage_direction.txt`) that may only insert, sharpen or move cues and scoped tags.
Each of its lines is accepted only when the speaker, vocal effects and every word
and punctuation mark are unchanged; other lines keep the writer's version, and a
reply that changes lines, sounds or staging is ignored. Pasted replies from another
chat model are not sent to the director.

A long turn is sent to Drama 3 in several requests, and each request starts
afresh, so a request whose first sentence has no delivery cue of its own repeats the
turn's last one (never an audible event such as [laughs]) after its opening words; a cue
later in the request takes over from there.

The writer's script is formatted for reading: each turn, sound, and
`<parallel>`/`<sequential>` tag sits on its own line, indented two spaces per
level of nesting. Indentation and blank lines do not change the performance.
The Script editor colors the narrator's name slate and characters in eight further colors in
order of their first line, as the mix's timeline does; [cues], sound tags and other tags each
have their own color.

The writer starts every voice description by naming the voice's sex ("A female
voice: ..."), since voice design otherwise guesses from roles such as "mother" and
sometimes guesses wrong; the status names any description that still does not say.

Chinese characters with several readings can carry a pronunciation note: tone-number
pinyin in braces right after the characters, one syllable per character, such as
`把书还{huan2}给他` or `尉迟{yu4 chi2}恭` (tone 5 is neutral; write ü as `v`). The
writer adds notes only where a reading is easy to get wrong: a character away from its
everyday reading with little context to settle it, names and titles with special
readings, and literary readings. It leaves ordinary words such as 银行 or 还是 alone. The
script, subtitles, takes and the writer's checks keep the characters; only the request
to Drama 3 replaces each noted character with Drama 3's phoneme tag
(`<|phoneme_start|>huan2<|phoneme_end|>`). A note must follow exactly as many Chinese
characters as it has syllables; a malformed note is an error, as is a raw `<|phoneme_…|>`
tag in the script. The director keeps the writer's notes. Notes change a line's text, so a line takes a new take
when a note is added or changed.

English names and rare words take the same kind of note in CMU Arpabet, uppercase
phonemes with a stress digit (0-2) on every vowel, right after the word:
`Siobhan{SH IH0 V AO1 N}` or `Leicester{L EH1 S T ER0}`. The request to Drama 3 replaces
the word and its note with one phoneme tag; everything else keeps the word. The writer
adds these only for names and words a reader would plausibly misread.

**Generate voice** designs a voice from its description and the line it reads; that line becomes
the clip's exact transcript. **Make the missing** designs every speaker without a clip that has a
description and a line to read, skipping saved speakers; with **Make the missing skips speakers
with a voice** unticked in **Generator settings**, it remakes speakers that have a clip too. With
Drama 3, the SGLang-Omni server is prepared once and up to **Parallel requests** voices generate at
the same time; a failed voice does not stop the others. Qwen runs the voices one after another.
**Voice generator** picks the engine:

- **Qwen3-TTS VoiceDesign** (default) uses
  [Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)
  and also takes a language.
- **Drama 3** generates one take with no reference on SGLang-Omni, with the speech settings on
  Mix & review. The description is inserted as a delivery cue after the line's opening phrase,
  for example `Well now, [gravelly old sailor, slow and amused] the tide is turning.`, so it must
  not contain brackets. The cue is not part of the transcript.

The line a speaker reads for a new voice is separate from the current clip's transcript: editing it
does not change the words paired with an existing clip. Uploading a new clip clears the previous
transcript. Saved speakers live in groups: a story or series group is reused across chapters, and
rewrites and newly named speakers take matching saved voices from that group first, then from
**Global**. A group's narrator overrides the global one. The writer uses the canonical name
`narrator`, and matching also recognizes legacy names such as `旁白` and `story teller`. Saving
the same name again replaces that group's speaker; other groups are unaffected, and renaming or
copying refuses to overwrite a different saved speaker.

Scripted clients reach Soundstage through API-only endpoints, which have no controls in the
studio. `/generate_soundstage`, `/remix_soundstage`, `/regenerate_soundstage_line`, `/enhance_soundstage_text`,
`/generate_soundstage_voice`, `/transcribe_soundstage_voice` and `/generate_soundstage_sound` keep their
parameter names; a result from `/generate_soundstage` belongs to no saved project. Every endpoint
below is also published under its older `drama3` name (`/generate_drama3`, `/drama3_library_speakers`,
`/preload_drama3_models`...), so existing scripts keep working. The library and
results:

| Endpoint | Parameters | Returns |
| --- | --- | --- |
| `/soundstage_library_groups` | | every group, Global first |
| `/soundstage_library_speakers` | `group` | the group's own speakers: name, group, key, description, exact transcript, clip SHA-256 |
| `/soundstage_library_save_speaker` | `group`, `name`, `audio`, `transcript`, `description` | the saved entry; creates the group, replaces a same-named speaker |
| `/soundstage_library_speaker_clip` | `group`, `name` | a copy of the clip and its entry |
| `/soundstage_library_sounds` | | every saved sound: name, description, duration, clip SHA-256 |
| `/soundstage_library_save_sound` | `name`, `audio`, `description`, `duration` | the saved entry |
| `/soundstage_library_sound_clip` | `name` | a copy of the clip and its entry |
| `/soundstage_result_details` | `result` (the file name `/generate_soundstage` returned) | the result's settings: every take with its key, check (`ok` false for a take kept after every attempt failed) and line timings |
| `/soundstage_result_audio` | `result` (a file name `/generate_soundstage_batch` listed) | a copy of that result's audio |

Clips are saved byte for byte, so a client can compare digests to keep its own copy
in step. A take key from `/soundstage_result_details` is the `line` argument of
`/regenerate_soundstage_line`. Saved sounds have no groups.

Batch endpoints let a script keep the GPU busy with one queue job per stage instead
of one per item. Each is a single GPU-queue job; an invalid or failed item fails
alone:

| Endpoint | Parameters | Returns |
| --- | --- | --- |
| `/generate_soundstage_voices_batch` | `briefs` (JSON list of `{name, description, preview_text[, language]}`), `language` | the clips and a listing `{name, ok, file, transcript, error}` per brief (Qwen VoiceDesign, one worker request) |
| `/generate_soundstage_sounds_batch` | `sounds` (JSON list of `{name, description, duration}`) | the clips and a listing `{name, ok, file, error}` per sound (Stable Audio 3 Medium, one worker request) |
| `/generate_soundstage_batch` | `jobs` (JSON list), `fix_rounds` (0-3, default 1) | yields `(listing, status)`; one listing entry `{id, ok, result, status, failed, rounds, error}` per finished job |
| `/preload_soundstage_models` | `voice_engine`, `script_mode` | the preload status |

A `/generate_soundstage_batch` job is `{id, text, title, script_mode, temperature,
top_p, top_k, max_frames, parallel, retries, speakers, sounds}`. Each speaker is
`{slot, name, group, voice}`: the saved speaker `voice` in `group` gives the clip
and exact transcript, and `name` is the Cast name the script's lines use. Each
sound is `{name}` of a saved sound. Nothing is uploaded, so a client saves its
voices and sounds once and renders a whole book from them. The jobs run back to
back; after each one, takes that still fail their check are generated again up to
`fix_rounds` times before the next job starts. Every finished job is listed as soon
as it is done, so a client can fetch its audio (`/soundstage_result_audio`) and details
while the next job renders. An interrupt stops the batch.

**Try new voices**, in the Voice library, designs one to four fresh clips for a saved speaker from
its description and exact clip transcript, using the Cast's **Voice generator** and the speech
settings. The saved clip is untouched until **Keep this voice** saves one of them with the
description and transcript it was made from.

VoiceDesign and Stable Audio 3 Medium sound generation require a CUDA GPU. They
share one separate Python 3.12 environment with `qwen-tts==0.1.1` and its pinned
Transformers stack, a pinned `stable-audio-tools`, `hf_xet`, and a prebuilt
FlashAttention 2.8.3 wheel; ComfyUI's packages are unchanged. Local installs
prepare it on first use. Set `H3_AUDIO_TOOLS_VENV` to override the default
`h3/audio-tools-venv` under the app directory. Modal bakes that environment into
the image, so existing deployments need rebuilding.

Weights download once over hf_xet: VoiceDesign snapshots cache under
`ComfyUI/models/qwen3_tts`, and Stable Audio 3 Medium (gated; set a Hugging Face
token) with its bundled T5Gemma encoder lands in `ComfyUI/models/stable_audio3/medium`
(both on Modal's models volume). One worker serves both models with
`HF_HUB_OFFLINE=1`; each model loads on its first request and stays in VRAM
beside Drama 3. ComfyUI and SGLang are released only when the GPU lacks room for a
model's first load. Other engines' jobs, **Unload**, and an SGLang start or wake
without enough free VRAM stop the worker. A slot's
**Interrupt voice generation** button cancels the work and stops the worker. Clips
are written under `ComfyUI/output/drama3_voices` and `ComfyUI/output/soundstage_sounds`;
worker and setup logs under `ComfyUI/output/audio_tools`.

The worker warms cold runtime libraries and checkpoint files in parallel (`mincore`
skipping cached pages on warm Linux restarts), constructs both models on `meta` without
CPU random initialization, and streams `safetensors` weights straight into GPU memory via
pinned-memory async DMA. Podcast Studio keeps the worker loaded between Stable Audio
music jobs. Concurrent requests arriving while the worker starts or runs coalesce
automatically into shared GPU batches, and WAV encoding runs in parallel overlapped with
subsequent GPU batches. Within a batch, VoiceDesign groups similar transcript lengths
with a static-KV fused sub-talker loop and Stable Audio deduplicates prompt conditioning
and groups compatible sampler settings by duration. Both default to four clips per
batch in Local Studio and 16 in full GPU Studio (server, Modal, and Colab).
Long music beds use smaller batches locally, and explicit Stable Audio seeds run
individually. A failed batch splits into smaller groups before reporting individual
errors. Results stay in request order.

Set `H3_QWEN_VOICE_BATCH_SIZE` or `H3_STABLE_AUDIO_BATCH_SIZE` before launching
the worker to tune each limit (`H3_AUDIO_COALESCE_MS` tunes the warm micro-batching
window, default `2`). Use `1` for sequential inference on smaller GPUs.

Drama 3 generates parallel, speaker-based chunks on SGLang-Omni. It has no
per-request seed. SGLang uses an isolated environment, stays loaded
between TTS jobs, and sleeps or stops when another engine needs the GPU. Image jobs
(Qwen Image 2.1, FLUX 3, MOSS Image, Fibo 2) leave it awake when the GPU outside its
reserved share still gives them `H3_DRAMA3_IMAGE_ROOM_GIB` (default 48): on a 95.6 GiB
RTX PRO 6000 the int4 checkpoint leaves about 53 GiB and stays loaded, while FP8 leaves
about 37 GiB and sleeps. Video, music and other engines always sleep it. In the other
direction, a speech job unloads ComfyUI's models only when SGLang has to start or wake
and the GPU lacks room for it; an awake server never unloads them. The app defaults
to 16 parallel chunks and zero retries; the server allows 32 concurrent
requests. More parallel chunks make each line slower but a long script faster,
since the GPU generates more frames per second in total. Browsers that saved
the previous default of 8 switch to 16 once. Every new take is checked, and one that clearly failed (silent, holding a
fifth or less of a long line, or stopped by its length cap) is generated once more
even with zero retries; more retries give such takes more attempts. Uncertain
duration and pause advisories are saved with the result and shown in the status only
when retries are enabled. Separately, a dropped connection or
HTTP 5xx from the server is retried twice per request. Missing `<sound>` clips
are generated before any speech, so a sound failure stops the job early. A
failed chunk or **Interrupt** returns at once without waiting for requests still
running on the server. Completed speech is saved as a constant-bitrate (256k)
MP3: browsers seek a variable-bitrate MP3 by estimate, so clicking a subtitle line
or timeline segment could land on different speech than the one lit.

The mix follows the script. Gaps between speakers follow the lines: a line cut off
with a dash is talked over (the next speaker comes in over its last word, and even a
line wrapped in a local `<parallel>` yields smoothly under a barge-in), a line
opening slow, sad or hushed gets a longer breath, a heated line (angry, shouting,
urgent, `<fast>`, `<forceful>`) or the reply to one comes in hard, a question or
exclamation is answered quickly, and consecutive lines by the same speaker stay
tight (`0.06 s` gap on top of trimmed edge pads). In Advanced mode, a block with
an ambience or music loop opens with it alone for 0.8 s; loops fade in, dip under
speech with a phase-coherent 4-band Linkwitz-Riley spectral presence carve (1–4 kHz
carved deeper while sub-200 Hz warmth stays fuller) plus 35 ms lookahead so opening
consonants land cleanly, and fade out over a second under whatever follows. A dip holds
through breaths and short gaps between lines, so beds do not pump up between phrases.
One-shot effects and stingers start on their first sound (up to half a second of leading
dead air is cut with a 3 ms cosine micro-fade, so they land cleanly on their words),
are level-calibrated from their active audio in both parallel and sequential placements,
and always play to their end. A faint stereo room tone, 50 dB under the mix's loudness
with smooth start/end fades, runs under the whole result, so pauses never drop to
digital silence. A negative pause between two lines, such as `<#-0.3#>`, makes the next
line start that much before the previous one ends (at most 2 s, and never past half of
the previous line), for an interruption of a line that does not end in a dash. Each
speaker's takes are conditioned (DC removal + gentle 45 Hz subsonic roll-off) and
evened out toward the cast's typical voiced K-weighted loudness using a
duration-weighted median (by at most 6 dB, so whispers, shouts and single loud outliers
keep their contrast). Speaker vocal effects use Spotify's `pedalboard`, which setup
installs; without it they fall back to matched SciPy versions.

Results are stereo, keeping 44.1 kHz when sound effects or stereo assets are present
(including on 24 kHz TTS engines like Breeze-TTS-2). The narrator stands in the centre;
when a script has two or more other characters, they stand apart in order of their first
line (left 30%, right 30%, then nearer the centre and further out), so a conversation is
heard across the scene. A narrator with a single character stays centred. Horizontal
placement combines equal-power panning, an interaural time delay (cubic fractional delay
for moving pans), and a subtle far-ear high-shelf head shadow, giving cleaner stereo
imaging with much shallower comb filtering if collapsed to mono. Sound clips keep
Stable Audio's stereo image (clips generated before this were mono and play in the
centre). In Advanced mode a sound can be placed with `pan="-0.6"` (-1 left to 1 right),
moved during the clip with `pan="-0.8,0"`, and set `distance="far"` (muffled, quieter,
with room reflections) or `distance="near"`; the writer adds these where the story
implies a position.

A scene can set its room once on its master block: `<parallel room="small_room">`.
Most dialogue should stay dry, as in a movie: the writer omits `room` unless hearing
the acoustics matters to the scene. A location alone does not call for reverb;
ambience and relevant sound effects can establish it. Stage positions work without a room.
Rooms are `small_room`, `medium_room`, `large_hall`, `outdoors`, `underwater` and
`dream_sequence`. Every character line and one-shot effect in the block is heard in that
room; the narrator stays outside it, and a voice through a device (`<phone_call>`,
`<radio_broadcast>`, ...) or with a place effect of its own keeps that instead. The four
real spaces are rendered by convolution with stereo responses the app generates, with
wall-damped multi-order early reflections and quantized position caching. Small and
medium rooms use quiet early reflections with short, subdued tails (0.22 and 0.38 second
mid-band decay times); a large hall keeps an audible 1.5 second decay when the scene
calls for it. Outdoors adds only a faint ground reflection, with no diffuse tail or
simulated walls. Indoor tails decay faster in the highs. The room is mixed beside the
dry voice, so the voice keeps its level and its place while the room surrounds the
listener, and each line's room rings on into the gap after it. `<reverb_small_room>` and
`<reverb_large_hall>` on a line use the same rooms, and written tag order is preserved
(e.g. `<reverb_large_hall><phone_call>` puts the hall inside the phone transmission,
whereas `<phone_call><reverb_large_hall>` plays the phone inside a stereo hall). When a
scene sets no room and its voices share one place effect, its one-shot effects get that
place, as before; ambience and music loops never do, since they are the room already.

A voice is heard in one space. Effects with a reverb or echo of their own
(`<ghost_spirit>`, `<ancient_god>`, `<giant_titan>`, `<stadium_announcement>`,
`<dream_sequence>`, `<underwater>`, `<megaphone>`, `<metallic_helmet>`, ...) render with
their full stereo image and natural decay tail ringing cleanly past the line boundary
(without shifting subtitle sync), leave out their own space when the line is inside a
room while keeping their vocal character (layered pitch/sub-octave, shimmer, modulation,
slapback), keep only the last space when stacked, and skip `<far>` reflections when a
space is already active. `<intimate_whisper>` cuts its enclosing room send to 25% so
close-mic intimacy survives inside large scenes; communications and vintage presets
(`<walkie_talkie>`, `<bad_signal>`, `<old_gramophone>`, `<phone_call>`) include
deterministic, speech-gated radio/analog texture (VHF static and brief squelch tail,
intelligible RF micro-dropouts, wow/flutter and warm shellac crackle). Each preset keeps
the dry voice intelligible in front and matches the voice's BS.1770 K-weighted active
loudness (with soft-knee peak protection and intentional offsets like megaphone/giant
slightly louder and ghost/fairy slightly softer), agreeing closely with or without
`pedalboard`.

The same block can place its characters for that scene: `stage="Mia=-0.5, Leo=0.4"`
(names as the lines use them, -1 left to 1 right). Characters it does not name keep
their places, and the narrator stays centred. A line can also come from further off
or close by: `<far>` or `<near>` right after the speaker's name. A far voice loses its
highs and sub-lows and is quieter while its room stays, so it sounds further away inside
the room; a near voice takes less of the room (60% send) with a gentle proximity shelf.
None of these are sent to Drama 3. A room or stage changes only the mix, so Remix applies
it to saved takes; a distance tag also splits a speaker's passage where the distance
changes, so lines it regroups are generated again. The stage under the player shows each
speaker where the mix placed their first line. A loop repeats from the point near its
end that best matches its start, so its seams are crossfaded where they are least
audible. The finished mix is brought to -16 LUFS with a 4x-oversampled true-peak
look-ahead limiter holding inter-sample peaks under -1.5 dBFS (linked across both
channels) and streamed cleanly to WAV/MP3 alongside a compact dialogue-activity sidecar.
Project background music remixing preserves the mix's native sample rate, calibrates the
music cue's loudness before applying the volume slider, and drives spectral presence
ducking from the clean dialogue sidecar so ambience beds never keep the music permanently
ducked. Remix applies all of this to older results too.

Each take is trimmed at its edges, keeping a soft breath before a line or a sigh
after it and fading the cut, and long silences inside it are shortened,
because the model sometimes generates spurious gaps; use `<#N#>` pause tags for
intended pauses. **Balance** uses uncapped top-k; **Strict** and **Expressive**
use top-k 30. Saved custom sampling settings remain respected. Zero top-k is sent
as SGLang's whole-vocabulary value. Dependency revisions live in `h3_sources.py`
and `h3_requirements.py` rather than in this guide.

Drama 3 supports two global serving backends configured under **System → Drama 3 serving** (persisted server-side for Soundstage, Voice Design, and Dubbing):

- **SGLang-Omni (parallel)**: Best for parallel batch throughput; supports `fp8` (`fishaudio/drama-3`, SM89+: RTX PRO 6000, H100, H200, B200, and B300) and `int4` (`fishaudio/drama-3-int4`, default on L40S and A100). Requires Linux and a CUDA GPU.
- **ComfyUI (sequential, fast start)**: Uses [`PedroMarinhoDev/Drama-3-ComfyUI`](https://huggingface.co/PedroMarinhoDev/Drama-3-ComfyUI) (`FP8`, `INT8`, `W6A8`, and `W4A8` expert quantizations + `drama3_codec.safetensors`) via the `ComfyUI-Drama3` custom nodes. Generates chunks sequentially one by one, trading parallel batching for fast startup across all supported GPUs (default on L4 with `W4A8` + experts in RAM; also supported on L40S, RTX PRO 6000, A100, H100, H200, B200, and B300).

SGLang configuration uses these environment variables:

| Variable | Default |
| --- | --- |
| `H3_DRAMA3_BACKEND` | `comfyui` on L4; `sglang` elsewhere (`sglang` or `comfyui`) |
| `H3_DRAMA3_SGLANG_CHECKPOINT` | `fp8` (official `fishaudio/drama-3` on RTX PRO 6000, H100, H200, B200, B300); `int4` for official `fishaudio/drama-3-int4` (default on L4, L40S, and A100) |
| `H3_DRAMA3_SGLANG_PREFILL_GRAPH` | `disabled` on A100 (eager prefill); `breakable` on RTX PRO 6000, L4, L40S, H100, H200, B200, and B300 |
| `H3_DRAMA3_COMFY_MODEL` | `drama3_comfy_w4a8` on L4; `drama3_comfy_fp8` elsewhere (`drama3_comfy_fp8`, `drama3_comfy_int8`, `drama3_comfy_w6a8`, `drama3_comfy_w4a8`) |
| `H3_DRAMA3_COMFY_EXPERTS` | `in RAM` on L4; `in VRAM` elsewhere (`in VRAM` or `in RAM`) |
| `H3_DRAMA3_SGLANG_ENGINE_MEMORY` | the checkpoint's weights plus 12 GiB, as a share of GPU memory |
| `H3_DRAMA3_SGLANG_CODEC_MEMORY` | `0.08` of GPU memory |
| `H3_DRAMA3_SGLANG_MAX_SEQS` | `32` |
| `H3_DRAMA3_SGLANG_PORT` | `8096` |
| `H3_SGLANG_OMNI_VENV` (`H3_DRAMA3_SGLANG_VENV`) | `h3/sglang-omni-venv` under the app directory |
| `H3_DRAMA3_SGLANG_DATA` | `drama3-serving` beside ComfyUI |
| `H3_DRAMA3_SGLANG_MODELS` | `ComfyUI/models/drama3_serving` |
| `H3_DRAMA3_SGLANG_SLEEP` | `auto`; use `off` for stop/restart only |
| `H3_DRAMA3_IMAGE_ROOM_GIB` | `48`; GPU room an image job needs outside the server before it stays awake |

The default checkpoint is the official FP8 release: a 41.5 GB download with 37 GiB
of engine weights. `H3_DRAMA3_SGLANG_CHECKPOINT=int4` switches to Fish Audio's official
4-bit GPTQ release, which downloads 24 GB and holds 20.8 GiB of weights. In SGLang-Omni's
benchmark it was about 8% slower per request at the same WER. Each checkpoint has its
own pinned revision and folder, and the Library Console can fetch either. The Colab notebook uses `auto` by default (`int4` on A100, `fp8` on RTX PRO 6000,
H100, H200, B200, and B300); its launch cell has a Drama 3 checkpoint option, and
`run_h3_colab.sh` keeps an `H3_DRAMA3_SGLANG_CHECKPOINT` already set in the Terminal.

The engine's memory share is sized to its checkpoint: the weights plus 12 GiB for the
KV cache (20 KiB per token), linear-attention state (about 64 MiB per request), CUDA
graphs and buffers. On a 95.6 GiB RTX PRO 6000 that is 0.513 for FP8 (previously
0.55) and 0.343 for int4. A smaller share also shrinks what sleep moves to host RAM
and what a Modal memory snapshot holds. Set `H3_DRAMA3_SGLANG_ENGINE_MEMORY` to
override it. The startup breakdown lists the KV and state pools SGLang allocated,
and any line where SGLang capped running requests below `H3_DRAMA3_SGLANG_MAX_SEQS`.

Previously downloaded copies of the pinned checkpoint and existing SGLang
kernel caches in sibling serving directories are reused when available.
The environment is installed with precompiled bytecode, so a fresh container does
not compile torch and sglang in every stage process at startup; environments
installed before this rebuild once. After each start the server log (and the app
log) lists a startup breakdown: when the server first printed output, and
SGLang's own weight-load and CUDA graph capture timings, each stamped with its
time since launch. The stage processes start concurrently, so their timings
overlap.
The launcher keeps upstream's decode and first-frame CUDA graphs (up to 16 requests), sets `SGLANG_OMNI_STARTUP_TIMEOUT` to match `start_timeout` (1800 s by default, avoiding 600 s cold-compile stalls), and defaults prefill graphs to `breakable` on RTX PRO 6000, H100, H200, B200, and B300 GPUs and `disabled` (eager prefill) on A100 to prevent SM80 prefill graph capture stalls. Streaming vocoder window graphs are disabled because the app requests complete WAVs.

When another engine needs the GPU, SGLang sleeps instead of stopping: NVIDIA
CUDA process checkpointing moves every Omni worker's GPU state to host RAM while
the processes stay alive, and the next speech job restores them, unloading ComfyUI
first when the GPU lacks room for the restore. On Modal's RTX PRO 6000 this freed 73 GiB in 8.5s and woke in 5.8s,
versus a 156s cold start. Sleeping state does not survive app/container exit,
and **Unload all models** discards it.

Sleep requires **Linux x86_64 and NVIDIA driver 580+**. Omni's stages normally
exchange tensors over cross-process CUDA IPC, which only driver 610+ can
checkpoint. On 580-609 (Colab's driver at the time of writing) the app launches
Omni with an H3 platform (`h3_app/drama3/serving/omni_platform/`, loaded through
Omni's `SGLANG_OMNI_PLATFORM_SPEC`) that routes those tensors through host shared
memory instead, so no IPC is left to checkpoint. The driver belongs to the host;
on older drivers the app logs the detected version and uses stop/restart.
`run_h3.sh` (also used by Colab) prints an `SGLang sleep:` line at startup saying
which mode and stage transport apply. The app downloads a SHA-256-verified, commit-pinned NVIDIA
[`cuda-checkpoint`](https://github.com/NVIDIA/cuda-checkpoint/tree/00d5cce84c628088d6caa203fc4af40c1538b6f7)
helper into the persistent cache; on 610+ it launches Omni in a fresh checkpoint
job, as NVIDIA's IPC support requires.
Workers are found through GPU device handles in their `/proc` process group,
since Modal's gVisor attributes all GPU usage to PID 1 in NVML. Before sleeping
the app requires free host/container RAM (cgroup limits included) of the
server's GPU usage plus the greater of 10% or 2 GiB; afterwards it requires
every worker to report `checkpointed` and device memory to return near the
pre-launch baseline. Wake requires every worker to report `running` and the
server to pass a health check.

Otherwise the app stops SGLang as before and logs the reason. Missing RAM
headroom is retried on the next launch; a failed driver transition disables
sleep for the rest of the app session. Set `H3_DRAMA3_SGLANG_SLEEP=off` to opt
out. `modal run tests/modal_drama3_checkpoint.py` is a manual model-free probe
that checks three sleep/wake cycles with CUDA graph replay and IPC buffers on a
temporary Modal GPU. On Colab, stop the app and run
`python3 -m tests.colab_drama3_sleep` from the workspace: it runs the real
server through three sleep/wake cycles with speech after each, checks that every
GPU worker uses the SHM platform on 580-609, and with `--compare-ipc` also times
the same speech over stock CUDA IPC. In the server log, `asleep after` /
`awake after` confirm a sleep/wake cycle; `Sleep unavailable` means an ordinary
restart.



Subtitle timing: chunks containing multiple script lines are aligned against their generated speech
with Qwen3-ASR's ForcedAligner in the isolated dubbing tools environment. The first such job may
install that environment and download the ASR/alignment weights. Alignment runs on tidied speech
before staging and effects; its timestamps follow resampling and the final mix placement. Results
are cached by audio content and script line boundaries, so remixes reuse them and regenerated takes
invalidate them. If alignment is unavailable or invalid, generation finishes with estimated timing
and reports the affected chunks in its completion message. Result snapshots record `subtitle_timing`
for each chunk. Remix an older result to produce a new file with aligned subtitle timing.
With Word-by-word subtitles on, every take is aligned (not only multi-line chunks), its word
times follow effects and placement like the line times, and alignment caches that hold only line
times are aligned again.


## Automatic immersive staging

Both Single-pass and Guided can now choose social textures (market chatter, crowds),
group reactions, subjective emotional sound and restrained comic accents according to
the content. A sincere scene can remain quiet. Named characters' laughter and other
vocal reactions stay with their reference voice; background sounds should not invent
intelligible dialogue. Guided carries source character profiles and shared beat notes
into voice design, direction and sound without another user step.

Advanced sound tags support `role="physical|social|group_reaction|emotional|comic|transition"`
and `perspective="in_world|subjective|editorial"`. Editorial/subjective sounds bypass the
scene room. Old scripts without metadata retain their room routing. `duration_class`
selects `accent` (1 second), `reaction` (3 seconds), `event` (6 seconds, a sustained
action) or `texture` (25 seconds); an explicit `duration` takes precedence. The generated asset retains its natural tail.

A sound directly inside its local parallel block can set `anchor="exact phrase"`,
`edge="start|end"` and `occurrence="1"` to follow the selected speech take. Alignment
runs automatically when these controls need it, independently of the subtitle setting;
failed word alignment falls back to a matching line boundary. Use a distinctive phrase
and count occurrences within that block. Put an action cue beside its triggering
line or continuous same-speaker passage, rather than collecting every event at the
scene's opening. Ambience and full-scene music remain on the scene master. Anchors
refine timing inside the local context; they do not replace readable placement.
A loop may also set `end_anchor="phrase"`, `fade="0.5"` and `resume="true"` to
enter, withdraw and continue the same asset across blocks. When the ending phrase
repeats, `end_occurrence="2"` selects its second appearance independently of the
entrance occurrence. Anchored score entrances do not add an artificial scene-opening delay.

Guided uses `at` to choose the triggering line and counts `occurrence` within that
line. For a music span it may supply `end_at`, `end_phrase` and `end_occurrence`
to identify the ending line and phrase. The compiler groups just the relevant
speech span, keeps smaller action cues nested in context, and adjusts occurrences
for that local block. It retains uninterrupted same-speaker passages as one take.
Both writers' reply validation also moves existing scene-wide anchored cues into
local blocks when a narrower scope is available, preserving their selected words
and assets. Existing simultaneous speech branches retain their structure.
When the same anchor phrase occurs in overlapping branches, existing cue scope
is retained: textual order cannot establish which voice reaches that phrase first.
Container tags are case-insensitive; malformed nesting is reported as a controlled
writer failure rather than an uncaught parser error.

For a deliberate hold inside a continuous passage, the enclosing parallel supports
`holds="preceding phrase~1.2"` (semicolon-separated for multiple holds). This inserts
silence into the dry performance after synthesis, allowing the atmosphere and room
response to continue; it does not force separate speech requests. Compatible character,
distance and device effects are retained together in Guided.

Short replies in a nested `parallel reaction="true"` enter a measured gap in the
principal performance, falling back to a late entry based on its actual duration.
Nested physical effects no longer count as speech in the bed's ducking sidechain.

Sound tags also support `envelope="0:0.3,0.5:1,1:0"`: 2–8 increasing relative-time/gain points within 0–1, for score rises and withdrawals. Guided supplies the same string in a sound entry. Automation is applied before speech ducking.

## Scene sound design

Both writers work like an audio-drama sound editor. Plot stays fixed, but the physical
sounds a scene already implies (entrances, footsteps, handled objects, the setting's
weather) are rendered, and any scene with a physical setting gets a bed, at least
quiet room tone. Cue density follows the scene type: intimate dialogue stays sparse,
action scenes are dense. Guided keeps up to half a scene's line count in sound events
(at least 6, at most 32).

Every Advanced rewrite reports its density in the status, for example "Sound design:
14 cues (3.5 per 10 lines), beds in 4 of 5 scenes, 11 assets.", so writers and
prompt changes can be compared by numbers.

A scene master `<parallel>` accepts `lead_in="2.5"` (seconds its beds play before
the first line; default 0.8) and `tail="3"` (seconds its beds ring under what
follows; default 1), each bounded to 0.3–4. Guided chooses a scene `transition`:
`cut` (default), `establish` (a longer lead-in for the opening, a new location or a
time jump) or `bridge` (the two scenes' beds crossfade over a 0.3 second gap: the old
beds ring 2.5 seconds while the new ones lead in for 2, so the first new line starts
as the old bed fades; with a bed missing on either side it is a cut).

Guided scene beds and events take an optional `level` of `low`, `mid` or `high`,
which sets that use's volume; the same asset can be quiet in one scene and loud in
another. In Advanced mode, the Guided content step also proposes a story-wide sound
palette: a style line and up to four shared score assets. Every sound batch receives
the palette and selects those assets by name. A batch that redefines a palette asset
keeps the palette's version, so a recurring theme stays one asset that resumes across
scenes.

