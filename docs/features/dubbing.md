# Dubbing

**Dubbing** translates the speech in a video or recording and dubs it with each
speaker's own cloned voice, or keeps the language and re-voices only the lines you
fix or rewrite (see [Same language](#same-language-fix-or-rewrite)). Open **Create**
and choose the **Dubbing** task, after Soundstage.

Dubbing is its own page (`/dubbing/`), shown in the tab as Soundstage's is. It works
in five steps: **Source**, **Review lines**, **Dub**, **Lip sync** (optional) and **Result**. A
finished analysis opens Review lines and a finished dub opens Result. The top bar
holds the project picker with **Load**, **New project**, **Save as…**, **Rename**, **Delete** and **Save project**, and says
whether this server has a GPU. The page keeps its settings, the open session and step
in the browser, so a reload returns to where you were; every run keeps going on the
server and the page picks it up again.

## Projects and Workshop

In Studio, turn on **Auto mode** in Source and click **Auto-dub source** to analyze,
translate and generate without pausing at Review lines. **Auto-dub** in the top bar
also runs the flow; from Review lines, Dub or Result it uses the existing edited
lines and speaker voices. It uses the current Dub settings. Missing translations,
a changed dub language or a failed analysis stop Auto for review. Use **Translate
again** to apply a changed language, and **Interrupt Auto** to stop a running Auto.
By-hand transcription needs its pasted reply first; by-hand rewrites need to be
applied in Review lines before running Auto.

**Batch generate** in the top bar lets you select saved projects and run Auto on
each in turn with its saved settings. Projects with reviewed lines keep those
edits; projects with only a source are analyzed first. A failed project is marked
and the next starts. **Stop batch** interrupts the current project and skips the
remaining projects. Progress and results stay available after closing or reloading
the page. The queue lives on this server: restarting it ends the queue, while
completed analysis and dubs are kept. **Open** beside a queued project loads its
lines and settings. API keys are used for the run only.

**Dubbing** is also available in **Prism Workshop**. Click **New project** to open a
blank Source step. Upload a file or pick one **From Media**, choose the languages
and processing settings, then click **Save project** and enter a new name.
The saved source survives the upload cache;
named projects and their sessions are kept beyond the usual 14-day session cleanup.
API keys are never saved in projects.
**Unsaved changes** and **Save project** appear for an unnamed draft or when you
replace a named project's source. Once a project is named, settings, line, and
speaker edits save automatically.

Workshop can also analyze and translate, because **Gemini (cloud)**, **Gemini by
hand** and translating with Gemini need no GPU here. It leaves vocal separation to
Studio, unless an earlier analysis of the same file has the stems: Studio then
separates before the first preview or dub, and the lines stay as edited. Lines a
Hy-MT translator would fill stay untranslated; use Gemini, or Studio.

When you finish preparing the project, save it and stop Workshop. Open Studio and
**Load project** to analyze with this server's models, preview voices,
generate the dub or align words. Studio publishes each completed analysis as a
revision of the project it started from. Workshop opens the current revision
with its analyzed lines and latest finished dub. If someone replaces the
project's source during analysis, the completed analysis stays available under
**Earlier session**. Processing and mix settings save automatically on a named project.
After generation finishes, stop Studio and reopen Workshop. Load that same project
to edit lines, assign speaker voices,
listen to the original, review the latest completed dub, download audio/video and
subtitles, or export a video with burned-in subtitles. Line and speaker edits save
automatically. Local transcription, Hy-MT translation, voice generation and word
alignment run in Studio.

If Workshop is already open on Modal, opening or returning to **Dubbing** refreshes
the open project and the saved project list.
If you generated a dub without saving a project, open it from **Source → Earlier
session**.

## 1 · Source

Pick the source in one of three tabs: **Upload** a video or audio file (or drop
it on the page), choose one **From Media** (an upload and a Media pick replace each
other), or open an **Earlier session**. The picked file's card shows its kind,
length and size. To use an online video, first download it in **Media → Download from a
URL** (see below). Choose the **Spoken language**, the language to **Dub into**
(any language can be typed, or **Same as spoken**), a **Translation style** and any
**Translation notes**.

**Earlier session** lists analyzed sessions; opening one restores its edited
lines and dub language, for example after reloading the page, and opens Review
lines.

**More options** holds the settings below; its title sums them up while it is
closed. The transcription cards show only what applies: **Gemini by hand** opens
its paste panel, Gemini (or the Gemini translator) asks for the model and key, and
Qwen3-ASR adds its own options under More options.

**Separate vocals from the background** (on by default) splits the soundtrack
with audio-separator. The music and effects then stay under the dub, and voice
references are clean. Models: Fast (UVR-MDX-NET), Balanced (BS-Roformer, the
default) and Quality (Mel-Band-Roformer). With separation off, the original
soundtrack is ducked under the dub, so the original voices remain faintly
audible.

**How to find the lines** offers three transcriptions as cards:

- **Qwen3-ASR on this server** runs entirely on this server. OmniVAD
  finds speech, and pauses shorter than **Join pauses shorter than** become one
  span. Qwen3-ASR 1.7B transcribes each span. Qwen3-ForcedAligner 0.6B times
  every word, so long speech is cut into subtitle-sized lines at sentence ends.
  Without word timing (aligner off, or a language it does not support), long
  spans are split at sentence ends and timed by their share of the text.
  Hy-MT2 1.8B then translates the lines. Local transcription does not separate
  speakers: every line is `speaker1`, and each line is voiced from its own audio.
- **MOSS on this server** tells speakers apart on this
  server, so each speaker keeps their own voice and gets the per-speaker
  settings below. MOSS-Transcribe-Diarize transcribes the whole recording (up to
  90 minutes) in one pass with speaker labels and timestamps; long turns are
  split into subtitle-sized lines at sentence ends, and Hy-MT2 translates them.
  **MOSS model** defaults to **Official (OpenMOSS)**. Choose **Japanese (JA-NSFW)**
  for a Japanese adult recording. New recordings start with the official model.
  [Japanese checkpoint](https://huggingface.co/jaykwok/MOSS-Transcribe-Diarize-JA-NSFW?not-for-all-audiences=true)
  Choose **Python** under **MOSS backend** for short clips. It runs one
  recording at a time directly with Transformers. **SGLang-Omni** is the
  default on Linux and is suited to longer recordings. Windows uses Python.
- **Nemotron on this server** is for complex conversations where people talk
  over each other. Nemotron 3.5 Transcribe (NVFP4, Blackwell GPUs such as the RTX
  PRO 6000, B200, and B300) transcribes up to 60 minutes in one pass and tags each word with its
  speaker and time. Lines are cut from one speaker's consecutive words, so two
  people talking at once stay two lines at the same time. The words and when
  each speaker talks are kept with the session; they set the Nearest clean voice
  default below and word subtitles for unedited lines. Needs Linux.
- **Gemini (cloud)** uploads the vocals (or the soundtrack) once. Gemini
  returns timed lines with speaker labels and their translations. The key comes
  from `GEMINI_API_KEY`, or from **Gemini API key for this session**.

- **Gemini by hand** runs the request yourself in Gemini or a compatible chat model.
  No API key is needed. **Copy prompt** includes your languages, **Translation style**
  and **Translation notes**. Use the same prompt with either the original video and
  its soundtrack, or audio from that source. For video, the prompt asks for visual
  speaker hints alongside the timed dialogue. Valid hints are saved with the source
  transcript. **Prepare audio** makes an MP3 (the vocals when separating in Studio,
  and that separation is reused by the analysis). Paste the JSON reply in
  **Reply**, then **Analyze source**; the lines are checked before anything slow
  starts. Timestamps must come from this file's audio, so keep them exact when
  editing the prompt. Nothing here calls a model: lines the reply left untranslated
  wait in Review lines.

**Translator** chooses who translates lines Gemini left empty, and lines later
in **Translate again**. **Translation style** tells Hy-MT and Gemini how the
translation should read: Precise (the default), Natural, Formal, Casual, Dramatic,
Children, Teens or Older adults, or type your own, such as *for adults over 60,
warm and unhurried*. **Translation notes** are reference for names and terms. Both
reach the translator and Gemini's transcription; a new note or style makes Gemini
transcribe again instead of reusing an earlier transcript. A style applies to
lines translated after it is chosen: to restyle existing lines, pick them and use
**Translate again**.
Turn off **Translate now** to transcribe only.

**Gemini prompt** appears under How to find the lines whenever a Gemini prompt
writes the new text or transcribes the recording. Its options are off by default, and
each one changes only the prompt:

- **Shorten long lines** asks Gemini to shorten a translation (or rewrite) only
  when it would take clearly longer to say than the original line, keeping its
  meaning; other lines are translated as usual. Gemini judges this itself: the
  prompt sets no speech rate or length limit.
- **Mark Chinese readings** asks Gemini to add tone-number pinyin, such as
  `还{huan2}`, only to easily misread characters in Chinese text, in the same
  format as [Soundstage's notes](soundstage.md). Drama 3 receives the notes as phoneme
  tags. Review lines shows them so you can fix or delete them, and the subtitles,
  word timing and result player show only the characters. A malformed note in
  Gemini's reply is dropped and the line keeps its text.
- **Add Drama 3 audio tags and emotion cues** (for **Gemini (cloud)** and **Gemini by
  hand** transcription) asks Gemini to listen for vocal emotion, laughs, sighs,
  whispers and emphasis in the recording. It keeps `Translation` in plain text for
  subtitles and word alignment, and populates **Drama 3 enhanced** (`drama3_text`) on
  each line with Drama 3 `[delivery cues]`, audible events (`[sighs]`, `[laughs]`) and
  scoped tags (`<whisper>`, `<emphasis>`).

The options apply to Analyze, **Translate again** and both **Copy prompt** buttons,
and the page remembers them. When Gemini translates while it transcribes, turning
either one on makes it transcribe again instead of reusing an earlier transcript.
Hy-MT ignores both.

**Refine speech boundaries with Align (experimental)** adds
[Desert Ant Labs Align](https://desertant.com/models/align/) after local
Qwen transcription. It is on by default; turn it off to compare the same source
without refinement: **Qwen3-ASR → Qwen3-ForcedAligner → Align**. ASR and forced
alignment run on VAD speech chunks, not the full recording. Align receives each
chunk's word timings and a matching audio window with context on either side.
VAD chunks remain pause-based, with no hard duration cap on uninterrupted speech.
MOSS keeps its existing transcription and speaker timing pipeline.

Align adjusts acoustic word timestamps. Line cuts use the first word's start
and the last word's end, keeping the existing text and speaker labels. These
cuts feed both subtitles and voice-reference extraction; reference clips still
include their small safety padding. Refinement cannot guarantee exact boundaries
and does not correct a wrong transcript or speaker assignment.

The published Node native runtime supports Linux x64/arm64 and Apple silicon;
Windows requires Linux/WSL for this option. Install Node.js 22+ with npm on the
server; the Modal image includes them. On first use the app installs the pinned
Align 4.2.1 SDK under
`ComfyUI/models/dubbing/align-runtime`; model downloads use `align-models` beside
it. The SDK's license reporting remains enabled. Align supports English, Chinese,
Japanese, Korean, French, German, Spanish, Portuguese and Italian. Unsupported
languages, missing timing, runtime failures or invalid corrections keep the
original line cuts, with a status message. Numbers and mixed-language speech
need particular attention during listening tests.

The session's saved `transcript.refinement` contains the original segments,
original word timestamps, accepted output word timestamps and fallback reasons.
Refinement settings are part of the transcript cache key. Untick **Reuse earlier
results** to rerun a failed refinement. Align uses the
[Desert Ant Labs source-available license](https://license.desertant.com/1.0).
MOSS and Gemini are unaffected by this option.

The **Analyze** card on the right lists the steps the analysis will take, such
as separating vocals, transcribing and translating, and marks the one running.

The first local run installs the isolated tools environment (see
[Runtime](#runtime)) and downloads the models into
`ComfyUI/models/dubbing`.

## Same language: fix or rewrite

Choose **Same as spoken** in **Dub into** to keep the spoken language. Each line's
**New text** (the translation column, renamed) then starts as one of:

- **A copy of what was said**: the translate step is skipped. Edit only the lines
  you want to fix, for example a wrong figure or name, then dub.
- **A rewrite for an audience**: every line is retold in the same language in a
  **Rewrite style** (Simpler words, Children, Teens, Older adults, Formal, or your
  own), for example a version of a lecture for young students. Translation notes
  still keep your terms. The **Rewriter** is Gemini or **By hand** (both
  recommended; by hand, copy the rewrite prompt in Review lines and paste the reply),
  or Hy-MT2 on this server, which is experimental: it is a translation model and may
  change little. In Workshop, Hy-MT leaves the lines as said, to rewrite by hand or
  in Studio.

One rule decides what is voiced: **a line is voiced only when its new text differs
from what was said**. Every other line plays the original audio untouched, so a dub
that fixes three lines generates three takes. Editing a line's new text turns its
Dub switch on, and putting it back (**Revert to what was said**) turns it off; the
switch can still be set by hand, for example to re-voice an unchanged line with a
cough in it. Lines are matched to their saved version by start, speaker and
original text, so editing the original text counts as a change.

In this mode Review lines counts edited and unchanged lines, has an **Edited**
filter, and **Translate again** reads **Copy again** (back to what was said) or
**Rewrite again**. Gemini transcription only transcribes. Timing starts on **Match
the original**, so a fix lands exactly where the old line was. The dub is named
after the spoken language plus "· edited" or "· for <style>", and the player's
switches read **Edited / Original** and **New text / What was said**. Choosing a
real language again later translates and voices every line.

## 2 · Review lines

The board lists every line with its time, speaker, original and translation.
Its summary counts the lines ready to dub, the speakers, the lines still
untranslated and those that may be too long to say in their time (Drama 3's
estimate of their spoken length needs more than 2.0x speed). Lines are flagged
*Not translated*, *May be too long* or *Original voice*; the filters show all
lines, those that need attention, the untranslated ones or one speaker's. Above
the lines, a timeline has a row per speaker: striped lines need attention and
faded ones keep their original voice. Click a line, on the board or the
timeline, to edit it in the inspector beside it.

The inspector edits the focused line: its Start, End, Speaker (pick one or type
a new name), Original, Translation, optional **Speech enhancement** (**Drama 3
enhanced** and **Breeze-TTS-2 enhanced** below Translation) and **Dub this line**.
`Translation` stays in plain text for subtitles, word timing and checks, while speech
synthesis uses **Drama 3 enhanced** (when using Drama 3) or **Breeze-TTS-2 enhanced**
(voice direction plus inline `(tags)` / `[标签]` when using Breeze-TTS-2) whenever
filled. Editing `Translation` clears outdated enhancements on that line. A text field saves
when you leave it, times when you leave them or press Enter; a line given a new
start moves to its place, and the inspector follows it. Under the fields, a note
says whether the translation fits the line's time. ‹ and › move to the previous
and next line; **Add a line after**, **Split line** and **Delete line** change the list, and **Undo** / **Redo** (`Ctrl+Z` / `Ctrl+Y`) step back or forward through line edits. For video sources, **Show video** opens a muted clip preview synced to the focused line's timestamps. Each
line's switch on the board turns Dub on or off. Edits made while a job runs are
kept: jobs write only their own results. With separation, every line that is not
voiced (switched off, untranslated or failed) keeps its original voice; without
stems the original soundtrack plays under every line anyway.

**Edit as a table** shows every line at once for bulk edits: a cell saves when you
leave it, and when an edit changes the order (a new Start time) or removes a row, the
table is renumbered to match. A new row is saved once it has a start, an end and
text.

Tick lines on the board to pick them for the line actions; without picks they
use the focused line:

- **Original** (Listen to original) plays the first picked line (or the focused line) from
  the original soundtrack at its current Start and End, without padding or voice
  generation, in the inspector's **Original segment** player, next to the **Dub
  preview** player for comparison.
- **Preview** voices the first picked line, fits it to its timing and plays it.
  It reuses the line's saved take.
- **New take** records the line again; the dub then uses the new take.
- **Translate again** retranslates the picked lines. With none picked, it fills
  lines that have no translation, or translates every line when **Dub into**
  has changed since the last translation.
- **Enhance** (in the top bar, picks bar, or line inspector) optionally generates
  **Drama 3 enhanced** cues and audio tags from plain translations (for Qwen3-ASR,
  MOSS, Nemotron, or any line), auto-enhances or translates **Drama 3 → Breeze-TTS-2**
  voice direction and official 34 EN/ZH inline tags, or generates **Both** at once,
  without altering the plain-text `Translation`.
- **Combine** appears when two or more lines in a row of one speaker are picked.
  It joins them into one line from the first start to the last end, with their
  original texts and translations joined (spaces only between languages that use
  them). The combined line is dubbed if any of them was.
- **Auto-detect combine** picks runs of neighbouring lines that read as one:
  less than 0.6 s apart and together at most 8 s and 120 characters; lines that
  are dubbed are never grouped with lines that are not. With **By context** on
  (the default), every such pair goes to Gemini Decision in one batch with the
  lines around it, and only pairs it confirms as one sentence or thought by one
  person are joined, whatever their speaker labels say: not every transcription
  separates speakers, and separation can be wrong. A group of more than one
  label takes the speaker heard longest. With it off, or without a Gemini key,
  fixed rules decide instead: one speaker label, and either a sentence that
  continues into the next line or a fragment shorter than 1.2 s. The board
  switches to **To combine** with the groups marked; untick any line to keep it
  apart (which splits its group), then **Combine N groups** joins every group at
  once.
- **Check translations** (**Check rewrites** in the same language) asks Gemini
  Decision two yes/no questions about each picked line, or every voiced line:
  does it keep the original's meaning, names, numbers and negation, and does it
  sound like natural speech. A hundred lines go in one request. Lines below 50%
  for meaning or 35% for naturalness get **Check translation** with the reason
  under the line and in the inspector; editing the translation clears it. It needs
  `GEMINI_API_KEY` or the temporary key from Analyze.

**Translate by hand in a chat model** does this without an API key, also in Workshop.
**Copy translation prompt** copies the picked lines, or every line when none
are picked, with their times, **Translation style** and **Translation notes**.
Its **Shorten long lines** and **Mark Chinese readings** boxes are the
[Gemini prompt](#1--source) options, shared with the Source step.
Fine-tune it in the chat, paste the JSON array in **Reply**, then **Apply pasted translations**. Replies
reach the lines that were copied, even after other edits; a line edited since
copying is left as it is. Long sessions may fit better a few dozen lines at a time.

## 3 · Dub

**Takes per line** generates one to three performances for new or regenerated dialogue.
With Google Decision configured, the translation, delivery instructions, voice reference
and candidates go to Gemini in groups of up to five lines from the same speaker.
Scoring runs alongside synthesis, with up to four requests in flight. Each line keeps
its own reference, timing target and ranking. The highest scoring usable take wins.
Without scoring, the first usable performance becomes active.

In **Review lines**, open **Generated takes** on the selected line to listen to each raw
performance, inspect its **Score breakdown** or choose **Use take**. The choice applies
when previewing or generating the next dub with the same voice settings. The existing
export stays unchanged. **New take** creates a fresh batch. Changing text, speaker or
start time changes the line identity.

The speech criteria match Soundstage. Dubbing adds a timing score based on how closely
the raw duration fits the line before time stretching. Each score point lost represents
a one percent duration mismatch, capped at 100 points lost. The timing criterion has
15 parts of weight in addition to the 100 parts for speech quality.


The **Dub it** card says what the dub will do: how many lines it voices, how
many keep their original voice or are untranslated, and which lines may sound
rushed, each with a **Fix** link back to Review lines. The latest dub sits above
the settings; **Watch result** opens it.

**Speakers** appears for sessions transcribed with MOSS, Nemotron or Gemini, with a card
per speaker: give a speaker a saved Drama 3 voice instead of its cloned
original, or change its volume. Changes save at once.

- **Clone from**: *Each line's own voice* clones every line from its original audio,
  which keeps each line's delivery. *One voice per speaker* uses each speaker's
  best clip (the longest one between 3 and 15 seconds), which is steadier.
  Lines shorter than 2 seconds always use their speaker's clip.
  *Nearest clean voice* (the default for Nemotron sessions; the others start on
  *Each line's own voice*) clones a line from its own audio when nobody else
  talks during it and it lasts at least 2 seconds; otherwise from the same
  speaker's closest such line, before or after, anywhere in the recording, cut to
  15 seconds at a sentence when Nemotron's words allow. A speaker who never talks
  alone is cloned from the line's own audio, overlapping voices included. Who
  talks when comes from the lines as transcribed and as edited (and Nemotron's
  words and diarization), so a line moved to another speaker still counts as
  cross-talk. It needs accurate speaker labels, which is why other transcribers
  do not default to it.
  *Separate overlapping voices* is available for Nemotron, Gemini, and pasted
  speaker transcripts. On Preview or Generate Dub, SR-CorrNet isolates overlapping
  windows with two to five speakers. A local ASR checks the words and timing of
  each stem before it can be used as a clone reference. If isolation or attribution
  fails, the line uses *Nearest clean voice* behavior. A saved speaker voice still
  takes priority. The Gemini API and Copy Prompt workflows both ask for separate
  overlapping utterances and the times when those voices are speaking together.
- **Clean voice-clone references with Inworld Voice Isolator** (off by default):
  runs `inworld/voice-isolator` (48 kHz speech denoiser) only on extracted
  speaker reference clips before TTS cloning, stripping room noise, crowd
  chatter, and reverb tail while leaving saved Voice Library presets, original
  vocals, and BS-Roformer's stereo backing track untouched. Denoised clips are
  cached in the session and reused across previews and dubs.
- **Delivery**: Strict, Balance (default) or Expressive Drama 3 sampling.
- **Timing**:
  - *Smart timing* (default) keeps each take as Drama 3 spoke it whenever it
    fits, and otherwise tries, in order, until it does:
    1. playing into the silence after the line, up to 0.1 s before the next one;
    2. starting up to 0.3 s early, into silence the previous dubbed line left;
    3. shortening pauses inside the take longer than 0.25 s to 0.15 s;
    4. speeding up to 1.25x;
    5. pushing the next line up to 0.5 s later, out of time its own take does
       not need, then speeding up to 1.25x again;
    6. speeding up to **Maximum speed-up**. Such a line is marked **Too long**
       in Review lines and listed on the **Dub it** card. If it still does not
       fit, it overlaps the next line by what is left; raise Maximum speed-up
       to squeeze it in instead, or shorten its translation.

    Shorter takes stay as they are. Lines that keep their original voice are
    never moved, two speakers who overlap in the source may overlap in the dub,
    and no line starts more than 0.5 s late. Translated subtitles start and end
    with the dubbed line. Preview assumes the other lines fill their own time.
  - *Match the original* stretches every take with FFmpeg's
    `atempo`, pitch preserved, so it starts and ends exactly where the original
    line does, as index-tts-vllm's FFmpeg duration control does. Lines sped up
    more than 2.0x or slowed below 0.75x are listed under **Check**; a shorter or
    longer translation sounds more natural there.
  - *Natural pace* keeps each take's own pace. A take longer than its slot (until
    the next line starts) is sped up by at most **Maximum speed-up**. Takes that
    still overrun are listed under **Check**: they overlap the next line, and a
    last line runs past the end of the source rather than being cut. The audio
    gets longer; a re-encoded video (burned subtitles) holds its last frame.
- Translated subtitles stay on screen while a line is still being spoken, up to
  the next line. With Smart timing they also start when the dubbed line does.
- **Dub volume** and **Background volume** set the mix.
- **Word-by-word subtitles** (on by default) times every word of both subtitle
  tracks with Qwen3's forced aligner: translations against their fitted takes,
  sources against the original voice, cached per clip. The player's line list and
  captions light each word as it is said. To add it to a finished dub, turn it on
  and dub again: unchanged lines keep their takes. Lines the aligner cannot time
  keep plain subtitles.
- **Keep the original audio as a second track** adds the source soundtrack to
  the dubbed video. Generation copies the picture without re-encoding and adds
  selectable translated and original subtitle tracks.
- After generation, **Export video with burned-in translated subtitles** makes
  a new MP4 in Media using the completed dub's translated subtitles. It re-encodes
  the picture with x264 and copies all audio tracks, without generating voices
  again. The original dub and interactive player remain uncaptioned. The export
  holds the last frame when the dub runs longer than the source.
- **Advanced → Fresh takes for lines** generates new takes for those lines even
  when they are unchanged. **Parallel requests** sets how many lines the speech engine
  voices at once (16 by default). **Keep original voice when a take fails** lets a dub
  finish with the source voice on any line whose take still fails after retries, instead
  of stopping the run.

On long projects, the status shows how many lines have been checked for saved
takes before voice generation starts. After mixing, it reports audio encoding
and player preparation. With separated audio, the counter shows which of the
three tracks just finished (dub, original voice or music). They can finish in
any order. Wait for **Result** before starting word alignment or a gap remix.

### Failed takes

Each line gets up to two attempts. A take fails its check when it is silent,
holds far less speech than its text needs, or runs until the length cap; a
dropped connection or HTTP 5xx is retried twice before the attempt counts. When
both attempts fail their audio checks, the dub stops rather than mixing an invalid
take. A response with no audio frames also gets a second attempt; if neither
attempt produces audio, that line keeps its original voice and the other lines
continue. Other rejected requests or a server that is down stop the dub.

Failed lines are marked **Take failed** in Review lines, with the reason visible
on the row and in the selected line's inspector. Failure marks save as each batch
finishes, including before an interruption. A partial result shows an
**Incomplete dub** warning above the player with the affected line numbers, and
each affected player line says that its original voice was kept. These warnings
belong to the saved result and survive word-alignment repair; retrying a line
only fixes the finished audio after generating the dub again.
They count under **Needs attention** and get a **Failed takes** filter, and the
**Dub it** card lists their numbers. To fix them, use **New take** on a line, or
enter the numbers under **Fresh takes for lines**, then dub again: every other
line reuses its saved take. A mark clears when the line gets a take that passes,
and it no longer applies once the line's start or translation is edited.

## 4 · Lip sync (optional)

Open **Lip sync** on a completed video dub. Choose **Auto detect faces & speakers**,
then select a speaker in the shot list to jump to their turn. Click a face box or
use the face buttons to correct the match. **Off-screen / Skip** keeps the original
picture, and **Restore automatic match** removes a manual choice. Review uncertain
turns, including fitted speech that crosses a cut.

Before rendering, choose an **Engine** in **Render settings**:

- **MiniMax H3** (default): runs H3's ComfyUI lower-face inpainting graph with
  **Denoise strength** and **Mask feather**, matching full-scene lighting well.
- **MuseTalk 1.5 · Fast**: single-step 256×256 latent inpainting for fast batch
  dubbing, with **Mouth box shift** (`-15` to `+15 px`) and **Mask feather**.
- **LatentSync 1.6 · Quality**: 512×512 Whisper-conditioned latent diffusion
  trained specifically for video-to-video lip sync, with **Diffusion steps**,
  **Guidance scale**, and **Mask feather**.

Studio renders confirmed windows with **Confirm & render lip sync** and caches
unchanged rendered windows separately per engine and settings. The separate
`.lipsync.mp4` preserves the dubbed audio, optional original soundtrack and subtitles.

Use **Score takes** in a shot's take panel to review complete renders in Studio or
Workshop. With the Gemini API key configured in System, Gemini Decision receives up
to three four-second comparisons of the original picture and each new take, with
that speaker's isolated fitted dub audio. The cards show mouth fit, face preservation,
visual quality, and any checks that need review. Partial renders and takes from an
outdated face or timing plan are labeled and excluded from scoring. Scores are saved
with their takes. **Recommended** appears when all complete takes have confident
scores and the leading take passes the checks with every window sampled and a clear
lead over any other passing take. Click a take to make it active for assembly.

## 5 · Result

The finished dub opens on **Result**: its name, when it was made and the settings it
used, then the player with its lines beside it. An **Incomplete dub** banner names
lines whose take failed, with **Play line** and **Retry in Review lines**. The player
plays the dub with **Dub** or **Original** voice, **Music** on or off, and subtitles
in the translation, the original, both or off. The lines beside it follow playback;
click one to jump there, **Search lines** to find one, or turn off **Follow
playback** to scroll freely while it plays. On a phone the lines sit below the
picture.

Below the player:

- **Downloads**: the dubbed video, the MP3 mix and both subtitle files (also in Media).
- **Lip sync** opens the face review. Once rendered, choose the lip-synced video in the player.
- **Video with subtitles**: the burned-in export described under Dub, with its progress.
- **Word timing**: how many lines light word by word, and **Repair word timing**
  (Studio), which aligns the latest dub again without new voices.
- **Share**: in Workshop, the share link (see below); in Studio, a note that
  Workshop makes them. Translated subtitles use the dub's timing, original ones
the source's. Without vocal separation the music cannot be switched off: the
player switches between the finished mix and the original soundtrack. Its
separate tracks are kept in `gradio_outputs/dubbing/.dub-player`, which Media
does not list, and are removed once their dub is deleted from Media.

The player's tracks and the MP3 mix are constant-bitrate MP3s: browsers seek a
long variable-bitrate MP3 by estimate and land seconds away from the time they
report, which put the dub seconds off its subtitles after every jump. The
tracks load only their headers until played, the picture and music pause while
the voice buffers, and they are re-synced only when more than 0.45 s off, so a
slow connection is not flooded with fresh seeks of the video.

Every take is saved by its text, voice clip and preset. Dubbing again after a
few edits voices only the changed lines. Results go to Media
(`gradio_outputs/dubbing`): the MP4 when the source is a video, the MP3 mix, and
`.srt` files for the translation and the original. Each result records its
settings.

## Share a dub

In Workshop, a finished dub has a **Share** card in the Dub step. **Create share
link** makes a view-only page: the player with its voice, music and subtitle
choices, the lines following playback, and word-by-word highlighting when the dub
has word timing. It leaves out the editing notes, such as failed takes. The page
fits desktops, tablets and phones, with the lines beside the picture on wide
screens and below it on narrow ones.

Anyone with the link can watch without signing in, and it is not listed anywhere.
**Stop sharing** ends it at once; deleting the dub from Media ends it too. A link
follows its dub, so a later word alignment appears on the page.

Links are served by Workshop, so:

- On Modal, opening a link starts Workshop if it is asleep, and the first load
  takes a moment. Avoid this while Studio runs, as the two share a volume.
- `H3_MODAL_PROXY_AUTH=1` puts every Workshop URL behind Modal's proxy tokens, so
  viewers without one cannot open links.
- On Colab, links use the session's public URL and end with it.

## Download from a URL

**Media → Download from a URL** downloads a video page (YouTube, Bilibili, X and
most sites yt-dlp supports) into `gradio_outputs/downloads`. The file appears in
the library when it is complete. **Check link** shows the title, length and
available heights. **Quality** caps the height; yt-dlp falls back to the next
available format.

Sign-in, members-only or age-restricted videos need cookies. In **Cookies for
sign-in downloads**, paste a request copied as cURL from your browser's
DevTools, or upload a Netscape `cookies.txt`. Cookies are saved per site in the
private workspace (`.h3-workspace/cookies`, never served). They are used only
for links to that site.

YouTube's signature challenge needs a JavaScript runtime. Setup installs Deno
from PyPI next to the app's Python. A Node, Deno or Bun on `PATH` also works,
and `YTDLP_JS_RUNTIMES` (for example `node` or `deno:/opt/deno`) overrides the
choice.

## Runtime

- Dubbing tools run in `h3/dub-tools-venv` (`H3_DUB_TOOLS_VENV`), separate from
  ComfyUI and from the VoiceDesign/Stable Audio environment. qwen-asr pins
  Transformers 4.57.6, and audio-separator needs NumPy 2. The environment also
  includes `inworld-voice-isolation` for 48 kHz speech denoising (Audio
  Transcribe's Voice Isolator stem mode and Dubbing's reference cleanup). It is
  installed on first use with `uv`; Modal bakes it into the image. Logs go to
  `ComfyUI/output/dub_tools`.
- First-use setup reports whether it is creating the environment, installing
  packages or checking imports. Installer output appears in the backend console
  and in `setup_*.log` under that log directory; the UI shows its latest output.
  This shared Python setup precedes ASR and Align. A ready environment is reused
  without reinstalling packages.
- After setup, worker progress replaces the preparation status: loading audio,
  detecting speech, loading models, separating vocals and processing ASR or
  translation batches. These updates appear in the UI and backend console.
- The tools worker stays loaded between steps of a dubbing session. Any other
  GPU job stops it, and the dub's speech step stops it before Drama 3 starts.
  When VRAM is short, loading a tool first unloads the worker's other models,
  then frees ComfyUI, the VoiceDesign worker and a loaded Drama 3 server.
- Analyze, line actions (Preview, New take, Translate again) and Generate dub are
  separate job families: each **Interrupt** stops only its own step. A
  download's Interrupt stops yt-dlp at its next progress update.
- Speech uses Drama 3 on SGLang-Omni, so dubbing requires Linux, like Soundstage.
  Transcription with Qwen3-ASR, MOSS (Python) or Gemini, translation and
  downloads have no such limit.
- Both MOSS backends share the downloaded checkpoints in `ComfyUI/models/dubbing/moss`.
  Python requires a CUDA GPU. Modal's GPU image includes the Transformers
  environment. Local installs prepare it on first use in
  `h3/moss-python-venv` (`H3_MOSS_PYTHON_VENV`). It loads the
  model for each recording and releases its GPU memory when analysis finishes
  or is interrupted. [OpenMOSS Python inference](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize#python-usage)
- MOSS with SGLang-Omni runs as a second server from Drama 3's environment,
  on port 8097 (`H3_MOSS_SGLANG_PORT`). It keeps
  about 19 GiB (`H3_MOSS_SGLANG_MEMORY_GIB`), index-tts-vllm's 0.20 of an empty
  RTX PRO 6000: room for one 90-minute request's full context, with one request
  at a time. SGLang's `--mem-fraction-static` is a share of the memory free when
  the server starts, not of the whole GPU, so each launch sets it from the free
  memory then (for example 0.41 beside an awake Drama 3). A launch needs about
  21 GiB free.
  After each analysis it sleeps, keeping its CUDA state in host RAM, and the next
  analysis wakes it in seconds; every other job sleeps it too, and unloading
  models stops it. `H3_MOSS_SGLANG_SLEEP=off` stops it instead of sleeping. When
  the GPU is short, the idle dubbing tools stop first, then Drama 3 sleeps.
- Nemotron runs on vLLM from NeMo Speech's locked environment (Python 3.13,
  pinned in `h3_requirements.py`), installed on first use into
  `h3/nemotron-venv` (`H3_NEMOTRON_VENV`) with its editable checkout beside it,
  or baked into the Modal image. It serves on port 8098 (`H3_NEMOTRON_PORT`)
  with NVIDIA's recipe minus speculative decoding, one request at a time, and
  about 40 GiB (`H3_NEMOTRON_MEMORY_GIB`). The ~20 GB checkpoint downloads once
  into `ComfyUI/models/dubbing/nemotron`. It starts for an analysis and stops as
  soon as the words are back. The first start compiles FlashInfer's NVFP4
  kernels with CUDA 13's nvcc. A reply without valid word timings, or cut off,
  fails the analysis so it can be retried.
- Lip-sync engines **MuseTalk 1.5** and **LatentSync 1.6** run in `h3/lip-sync-venv`
  (`H3_LIP_SYNC_VENV`, pinned in `h3_requirements.py` with `diffusers==0.32.2` and
  source checkouts beside it under `h3/lip-sync-venv-src`), separate from ComfyUI's
  `>=0.36` environment and installed on first use with `uv` or baked into the Modal
  image. Model checkpoints download lazily on first use into
  `ComfyUI/models/dubbing/lip_sync`, and the worker exits automatically whenever H3,
  Drama 3, or other GPU jobs claim the GPU.
- Sessions (source copy, soundtrack and stems, references, lines) live in
  `.h3-workspace/dubbing/<session>`. Sessions untouched for 14 days are removed
  when a new one starts.
