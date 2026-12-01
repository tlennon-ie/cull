# AGENTS.md — Operator guide for driving cull

This file is for an AI agent (or automation) **using** cull to accomplish a
curation goal — building a LoRA training set, deduping an archive, triaging
scraped content. Prefer this over reading [`CLAUDE.md`](CLAUDE.md) unless you
are modifying cull's own code.

For editing cull's internals, read [`CLAUDE.md`](CLAUDE.md) and the skills
under [`.claude/skills/`](.claude/skills/).

---

## What cull is (for an agent)

cull is a single-machine image-curation engine. Given a **subject** and a
**preset**, it scrapes candidate images from configured sources, classifies
each one with a vision-language model against a strict JSON schema, and sorts
keepers into category folders next to a caption (`.txt`) and audit record
(`.vision.json`).

Two things you need to internalise:

1. **Jobs are the unit of work.** A *job* wraps `{slug, subject, preset,
   overrides}`. Everything you do — scoring gates, scraper URLs, category
   rules, exports — is attached to a job.
2. **Presets are inherited-by-default.** A job carries only *sparse overrides*
   on top of a preset. Editing a job's `--min-ovr` writes an override; leaving
   it alone means the preset default wins. Change the shipped preset library
   by editing files under [`presets/`](presets/), not per-job.

## Your interface

The `cull` CLI is the sanctioned agent-facing surface. Every subcommand takes
`--json` for machine-readable output. See [`pipeline_code/cull_cli.py`](pipeline_code/cull_cli.py)
for the source of truth.

### Exit codes (contract)

| Code | Meaning |
|------|---------|
| 0 | Success |
| 2 | Bad arguments / invalid predicate |
| 3 | `jobs watch` timed out before the condition matched |
| 4 | Missing job or preset |
| 5 | Subprocess or export failure |

### Subcommands

Every command emits JSON on stdout when passed `--json`, prefixed with
`{"ok": true, …}` on success or `{"ok": false, "error": …, "exit_code": N}`
on failure. Do NOT parse the human-readable output.

#### `cull jobs list [--json]`

Enumerates every job on disk. JSON shape:
```json
{"ok": true, "active": "slug-or-null", "active_slugs": ["slug", ...],
 "jobs": [{"slug": "...", "name": "...", "status": "...", "subject": "...",
           "preset": "...", "active": bool}, ...]}
```

#### `cull jobs activate <slug> [--json]`

Marks a job active and projects its config into env vars +
`cull_categories.json`. JSON: `{"ok": true, "activated": "slug",
"active_slugs": [...]}`.

#### `cull jobs watch --slug SLUG [--until PREDICATE] [--interval N] [--timeout N] [--json]`

Polls a job's sorted / queue counts until a stop predicate matches. Predicate
grammar:

- `sorted-count>=N` / `sorted-count<=N` / `sorted-count=N`
- `queue-count>=N` / `queue-count<=N` / `queue-count=N`
- `active-slug=X`
- `elapsed>=Ns`

JSON on success: `{"ok": true, "condition_met": true, "ticks": N,
"elapsed": seconds, "state": {"slug":"...", "sorted-count":N,
"queue-count":N, "active-slug":"..."}}`. Timeouts exit `3` with
`"condition_met": false`.

With neither `--until` nor `--timeout` set, the command emits one snapshot
and exits 0 (useful for polling from a scripted parent).

#### `cull job create <slug> [--preset NAME] [--subject "text"] [--json]`

Creates a new job. JSON: `{"ok": true, "job": {"slug": "...", "name": "...",
"preset": "...", "subject": "...", "status": "..."}}`.

#### `cull presets list [--json]`

Lists the available preset library. JSON: `{"ok": true, "default": "name",
"presets": [{"name": "...", "builtin": bool, "is_default": bool}, ...]}`.

#### `cull status [--json]`

Global snapshot. JSON: `{"ok": true, "active_slug": "...",
"active_slugs": [...], "queue": [...], "data_dir": "...",
"counts": {"queue": N, "sorted": N}}`.

#### `cull stats [--job SLUG] [--json]`

Per-job category counts + a 10-point-bucketed OVR/REL score distribution.
JSON: `{"ok": true, "slug": "...", "queue_count": N, "sorted_count": N,
"counts_by_category": {"Keep": N, ...},
"score_distribution": {"ovr": {"80-89": N, ...}, "rel": {"70-79": N, ...}},
"nsfw_count": N, "watermark_count": N, "with_prompt": N}`.

#### `cull gallery sample --job SLUG [--category NAME] [--n N] [--json]`

Returns up to `N` random records from `sorted/<slug>[/<category>]`. Each
sample carries the raw `vision_json` payload so you can inspect the model's
verdict without re-parsing `.vision.json`. JSON:
`{"ok": true, "slug": "...", "category": "...", "requested": N,
"returned": N, "samples": [{"path", "relative_path", "category", "ovr",
"rel", "quality_score", "nsfw", "watermark", "prompt", "vision_json"},
...]}`.

#### `cull scoring set --job SLUG [--min-ovr N] [--min-rel N] [--require-prompt BOOL]`

Writes score-gate overrides. Ranges are 0-100 for scores; booleans accept
`true/false/yes/no/1/0/on/off`. JSON:
`{"ok": true, "slug": "...", "updates": {"scoring.ovr_min": N, ...},
"overrides": {...}}`.

#### `cull scrapers list [--job SLUG] [--json]`

Per-job scraper on/off map + gallery-dl / yt-dlp URL counts + local imports.
JSON: `{"ok": true, "slug": "...", "scrapers": [{"name": "X.com",
"enabled": true}, ...], "gallery_dl": {"enabled": bool, "url_count": N,
"limit_per_url": N}, "yt_dlp": {"enabled": bool, "url_count": N},
"local_imports": [...], "x_accounts": [...], "reddit_subreddits": [...]}`.

#### `cull scrapers add-url --job SLUG --source {gallery_dl,yt_dlp} --url URL [--json]`

Appends a URL to a URL-driven scraper. Passes through the SSRF guard
(rejects localhost / private / link-local hosts, exit `2`). Auto-enables the
source when it is the first URL added. JSON:
`{"ok": true, "slug": "...", "source": "gallery_dl", "url": "...",
"changed": bool, "urls": [...]}`.

#### `cull scrapers toggle --job SLUG --name NAME --enabled BOOL [--json]`

Enables or disables a scraper. `NAME` must be one of `SCRAPER_NAMES`
(`X.com`, `Discord-1`, `Civitai-Com`, `Civitai-Red`, `Web`, `Gallery-DL`).

#### `cull config show [--job SLUG] [--json]`

Prints the fully-merged effective config. `api_key`, `token`, `cookies`,
`password`, `secret`, `authorization` values are masked to `***`. Never
log the raw JSON — the masking is defensive, but adjacent fields (URLs
carrying auth params, custom `config_json` blobs) can still carry secrets.

#### `cull run`

Starts the supervisor for the currently active job. Blocking. Prefer
launching this in a detached process and driving with `cull jobs watch`.

#### `cull export kohya --job SLUG --out PATH [options] [--json]`

Convenience wrapper on `export_profiles.export_dataset(slug, "kohya", out)`.
Writes a flat image + caption pair tree under `PATH`. Takes the shared export
options, e.g. `--trigger-word tok --repeats 10 --concept myconcept`.

#### `cull export hf --job SLUG --repo user/name [--public] [--include-video] [--json]`

Pushes the curated set to a HuggingFace dataset repo (PRIVATE by default).
Requires `HF_TOKEN` in the environment. Never surfaces the token.

#### `cull export <slug> --profile P --out PATH [options] [--json]`

Profile export: `kohya`, `webdataset`, `folders`, `clip_caption`, or
`cull-dataset`. Shared options (each profile uses the ones that apply):
`--trigger-word`, `--train-val-split`, `--categories A B`, `--resolution-bucketing`, `--repeats`, `--concept`, `--max-samples-per-shard`, `--video-bucketing`, `--kind`, `--caption-profile`.

`--profile cull-dataset` writes the **`cull-dataset` v1 contract** that the
Bracket training orchestrator consumes: `cull-dataset.json` (manifest) +
`data/<id>.<ext>` + final `data/<id>.txt` caption sidecars (`val/data/` when
`--train-val-split` is set). cull owns media, captions and manifest; Bracket
renders every trainer config. Rules an agent must know:

- `PATH` must be empty or absent — the export refuses to mix with old files.
- Every item needs a caption. Otherwise the export exits 5, writes nothing,
  and the error lists the offending item ids. Caption them (or re-run with
  auto-captioning on) and export again.
- `--trigger-word` is written into every sidecar; the trainer must NOT add it
  again.
- Every kind is implemented: `image`, `image_edit`, `video`, `video_ref`
  (from the sorted library) and `music`, `speech` (from the job's audio
  library, see `cull audio ingest`; `--categories` does not apply to audio). `image_edit` exports the job's edit pairs only
  (target = edited result, `control_1/<id>` = source, caption = instruction);
  `image` never exports a pair target.
- `--caption-profile` picks the model family (`cull caption profiles`). It
  sets the sidecar layout and where the trigger word goes, and warns when a
  caption is over that encoder's token limit (an estimate).
- A scraped generation prompt is not a training caption: items whose caption
  provenance is `source_prompt` make the export fail, listing their ids.
  Re-caption them (`cull caption run`) or pass `--allow-source-prompts` when
  the user really wants the prompts.
- A caption with NO provenance record (a library sorted before provenance
  existed) is of unknown origin and is refused the same way — it may be a
  scraped prompt. Review/re-caption it, or pass `--allow-source-prompts`.
- A model-drafted edit instruction is refused until a person has reviewed it.
- `--kind video` needs `ffmpeg` and `ffprobe`. Every clip is measured (real
  fps, counted frames, audio presence) and conformed to the model's frame
  grid: `--caption-profile` picks the rule (`minimax_h3` 17n+5 @24,
  `ltx2` 8n+1 @24, `wan` 4n+1 @16, `hunyuan_video_15` 4n+1 @24, `framepack`
  4n+1 @30) or pass `--clip-rule` (`wan22`, `none`, …). Clips are converted
  to that fps and trimmed from the start to the largest grid length — never
  padded or time-stretched — with audio muxed in. `--max-frames` /
  `--min-frames` bound the length (e.g. `--min-frames 124 --max-frames 345`
  for musubi MiniMax-H3). Clips too short are listed in `rejected` with a
  reason; `cull-derivations.json` in the export records each clip's source
  and cut times. Sources in `data/sorted` are never modified.
- A produced export is `unproven` for a given trainer until a real training
  run has saved an adapter from it. Never report a model as supported because
  a profile for it exists.

#### `cull export report DIR [--clip-rule R] [--json]`

Read-only size / shape report of a `cull-dataset` export: items per split,
resolutions and aspect ratios, clip lengths (and how many are off the
`--clip-rule` frame grid), audio durations and sample rates, caption token
estimates against the profile limit. It never judges whether the item count
is enough - no trainer minimum is verified. Logic: `dataset_report.py`. The
dashboard shows it after a `cull-dataset` export; its Export tab also has
**Prepare a dataset** (re-caption with a profile, add edit pairs, add
reference sets) and the Audio tab has **Add and analyse audio**; those
endpoints live in [`dataset_tools_api.py`](pipeline_code/dataset_tools_api.py).

#### `python tools/loader_conformance.py EXPORT_DIR --ai-toolkit REPO --ai-toolkit-python PY [--musubi ...] [--sd-scripts ...] [--json]`

Runs each trainer's OWN dataset loader over an export (CPU, offline, no
weights; probes in `tools/loader_probes/`) and checks that the trainer would
train on exactly the manifest's `train` items with the same captions and
controls. Not in CI: it needs the trainers installed. A pass is half of
`supported`; the other half is a real training run that saves an adapter.
Limits: ai-toolkit's model object is a stub, `refs/` and the `val` split are
not probed. Per-trainer audio clip handling (resampling, windows, drops,
Twill's speech trainers) is the sourced table in
[`audio_trainer_rules.py`](pipeline_code/audio_trainer_rules.py), shown by
`cull export report`. Findings for the Bracket side are in
[`docs/cull-dataset-contract-addendum.md`](docs/cull-dataset-contract-addendum.md).

#### `cull export validate DIR [--no-hash] [--json]`

Checks any `cull-dataset` export against the v1 contract (paths, ids,
captions, hashes, kind-specific rules). Exit 0 = valid, 5 = errors; every
issue names its item id. `--json` returns
`{ok, kind, item_count, errors[], warnings[]}`.

#### `cull caption profiles [--kind KIND] [--json]`

Lists the per-model caption profiles: writing style, sidecar layout (`plain`,
`ace_step`, `yue2`, `ideogram4`, `transcript`), token limit (`null` =
unverified) and the pinned trainer source a layout was confirmed in.

#### `cull caption run --profile P [--job SLUG] [--dry-run] [--limit N] [--include-unreviewed] [--categories A B] [--base-url URL --model NAME] [--json]`

Captions ALREADY-SORTED items for a profile, in place — nothing is re-sorted
or re-scored. It calls the job's configured local vision endpoint (the first
enabled fleet worker with a model set), so **ask the user before running it
and check the GPU is idle**; `--dry-run` calls no model and lists what would
be captioned.

- Captions items with no caption, or whose caption is a scraped prompt (the
  replaced prompt is kept in `<stem>.caption.json`).
- `--include-unreviewed` also replaces unreviewed model/unknown captions.
- A caption a person wrote or reviewed is never replaced.
- With an edit profile (e.g. `qwen_image_edit`) it drafts instructions for
  edit pairs from BOTH images; drafts must be reviewed by a person.
- Exit 5 if any item failed; failures are listed per item.

Caption provenance lives in `<stem>.caption.json` beside each item:
`{source: vlm|source_prompt|human|asr|sidecar, profile, model, reviewed}`.
Saving a caption in the dashboard marks it reviewed (and `human` if the text
changed). Items sorted before this existed have no record and export as
`sidecar` (unknown origin).

#### `cull clips split --input FILE_OR_DIR --out DIR [--threshold T] [--min-seconds S] [--json]`

Cuts a video (or each video in a folder) into one clip per detected scene,
with audio, into `DIR` (must be outside `data/queue` / `data/sorted`). Each
clip gets a `<stem>.clip.json` with its source name, sha256 and cut times.
The source is never modified. Add `DIR` as a local-folder import so every
scene is classified and captioned on its own. Needs `ffmpeg` + `ffprobe`.

Video captions: `cull caption run --profile ltx2` (or `minimax_h3`, `wan`, …)
captions each clip from six timestamped frames spread across it, tells the
model to describe only what those frames show, and records the timestamps in
`<stem>.caption.json`. During classification a clip is judged on a contact
sheet of `VIDEO_CLASSIFY_FRAMES` frames (default 4), not a single frame.

#### `cull audio ingest --input DIR [--role music|speech] [--job SLUG] [--source NAME] [--json]`

Copies a folder of audio (`.wav .flac .mp3 .m4a .ogg .opus .aac`, not
recursive) into the job's audio library `data/audio/<slug>/<source>/`. Audio
is not classified by the vision pipeline. Identical audio is ingested once;
video files are never touched; the source folder is only read.

cull never invents anything about a track. It reads only these files beside
each audio file:

| File | Meaning |
|---|---|
| `<stem>.txt` | `music`: the description / style text. `speech`: the exact transcript |
| `<stem>.lrc` or `<stem>.lyrics.txt` | lyrics (`.lrc` timestamps are stripped; `[Verse]` lines kept) |
| `<stem>.meta.json` | `{"bpm": 92, "keyscale": "C major", "timesignature": "4/4", "language": "en", "instrumental": true}` — any subset |

Then export:

```
cull export <slug> --profile cull-dataset --kind music  --caption-profile ace_step_15 --out DIR
cull export <slug> --profile cull-dataset --kind music  --caption-profile yue2        --out DIR
cull export <slug> --profile cull-dataset --kind speech --out DIR
```

- Targets are `.wav`/`.flac`; other formats are decoded to FLAC in the export
  (needs `ffmpeg`). Duration, sample rate and channels are measured
  (`ffprobe`); BPM / key / language appear only if the user supplied them.
- ACE-Step: missing BPM or lyrics are WARNINGS (the trainer would assume 120
  BPM), never filled in. Set `"instrumental": true` when nothing is sung.
- Speech: one line, exactly the words spoken, never a trigger word. An ASR
  transcript must be reviewed by a person before it can be exported.
- Model captions, tags, lyrics, transcripts and BPM/key estimates arrive as
  PROPOSALS that a person accepts or rejects (see "Audio models" below); only
  accepted values are exported. Not built yet: the dashboard review UI.
  Bracket has no TTS trainer, so a `speech` export is `unproven` by definition.
- Quality checks (silent, mostly silent, peaks at full scale) are measured at
  ingest and surface as export warnings; no track is dropped silently.

#### Audio models: `cull audio env-check | analyze | caption | lyrics | transcribe | speakers | proposals | accept | reject`

Audio models never run in cull's own Python (CPU torch, transformers 5). They
run as subprocesses in a separate **audio environment**: the dedicated one
(`python tools/setup_audio_env.py`, several GB of packages, asks first) or
any compatible interpreter named in `CULL_AUDIO_PYTHON`. Model locations are
local paths in `.env` (`CULL_AUDIO_MODEL_MUSIC`, `_ASR`, `_SEPARATOR`,
`_SPEAKER`); nothing is downloaded and the Hugging Face hub is offline.

- `cull audio env-check [--json]` — START HERE. Shows the interpreter, the
  model paths, free GPU memory, and per tool whether it is usable and why not
  (e.g. "transformers 5.16.1 installed; this model code needs 4.57.x").
- **GPU etiquette:** a GPU tool first checks free memory and refuses with
  "GPU is busy" instead of competing with another job. Ask the user before a
  GPU run; never kill another process. Each run is one process and frees the
  GPU when it exits.
- `cull audio analyze --job S` — BPM and key from librosa signal analysis
  (no model). BPM is flagged "may be half or double", key is flagged as an
  estimate with its correlation and runner-up.
- `cull audio caption --job S [--tasks caption tags lyrics]` — music
  description and tags from the music model (about 19 GB of GPU). Its answers
  are stored unchanged; it can exceed length limits and get tags wrong.
- `cull audio lyrics --job S --engine qwen|moss|both [--separate]` — sung
  lyrics. `both` stores one proposal per engine for side-by-side review;
  `--separate` isolates vocals first. No engine adds section tags and cull
  never invents them. A transcription that is mostly one repeated phrase is
  flagged "LIKELY A DECODING LOOP". Measured on three songs with reference
  lyrics (484 words): the ASR model had a 41.5% word error rate on the full
  mix and 41.1% on separated vocals (separation did not help); the music
  model looped or returned nothing. Treat every lyric proposal as a draft.
- `cull audio transcribe --job S [--language L]` — speech transcripts. The
  engine follows the model folder's `config.json`: `qwen3_asr` (Qwen3-ASR) or
  `granite_speech` (Granite speech, reports no language). Anything else is
  refused, never substituted.
- `cull audio speakers --job S` — flags speech clips whose voice may differ
  from the set or changes within the clip. It is not diarization, can miss
  overlapping voices, and never verifies a clip as single-speaker. The model
  is a wespeaker `.onnx` or a speechbrain ECAPA `.ckpt` (needs `speechbrain`
  in the audio environment). Default thresholds (0.75 clip, 0.15 within-clip;
  `--clip-threshold`, `--window-threshold`) were calibrated with wespeaker on
  ONE narrator (30 chapters, 4307 ten-second clips): no narrator clip and no
  unrelated singer was misjudged, but a similar-sounding voice passed for
  42% of its clips. Recalibrate for other voices, clip lengths or the ECAPA
  model.
- `cull audio proposals --job S` — everything waiting for a decision, with
  the method and model that produced each value.
- `cull audio accept|reject --job S --track <source>/<file> --field F
  [--method M] [--value EDITED]` — a PERSON's decision. Do not accept on the
  user's behalf unless they tell you to. An edited value is recorded as
  human. A field nothing produced stays empty.
- **Dashboard → job → Audio** is the same review with a player: play each
  track, edit description / tags / transcript / lyrics / BPM / key, see what
  produced each value, accept (optionally edited) or reject a proposal, and
  Redo one field of one track. Its endpoints and markup live in
  [`audio_review_api.py`](pipeline_code/audio_review_api.py); the logic is in
  `dataset_ops` (`audio_tracks`, `audio_set_field`, `audio_redo`).
- MCP: `cull_audio_env_check`, `cull_audio_analyze`, `cull_audio_caption`,
  `cull_audio_lyrics`, `cull_audio_transcribe`, `cull_audio_speakers` and
  `cull_audio_review` (read-only list). There is deliberately no MCP tool
  that accepts or rejects.

#### `cull audio split --input FILE_OR_DIR --out DIR [--noise-db N] [--min-silence S] [--min-seconds S] [--max-seconds S] [--pad S] [--json]`

Splits long recordings at silences into lossless FLAC segments, with no
model. Every threshold is adjustable because no single setting suits all
audio: raise `--noise-db` (e.g. `-30`) for noisy recordings, lower
`--min-silence` to split on shorter pauses. A stretch longer than
`--max-seconds` with no silence in it is cut at the limit and reported as
`hard_cut` so a person can check the join. Each segment gets a
`<stem>.clip.json` (source name, sha256, cut times, settings). `--out` must
be outside `data/`; ingest it afterwards with `cull audio ingest`.

#### `cull refs ingest --targets DIR --refs DIR [--job SLUG] [--source NAME] [--json]`

Queues target videos with ORDERED references for `--kind video_ref` datasets
(MiniMax-H3 Ref2VA style). `--refs` holds one sub-folder per target, named
like the target's file stem; that folder's files, in file-name order, are the
references (images, videos, audio; at most 12). Name a video
`<name>.visual.mp4` to mark it visual-only (its sound is not used). A
`<stem>.txt` beside a target becomes its caption. A target with no folder, or
a folder with no target, is reported as unmatched — nothing is guessed, and
the user's folders are only read.

`cull export <slug> --profile cull-dataset --kind video_ref --caption-profile
minimax_h3 --out DIR` then exports only clips that carry references: the
target is conformed like `--kind video`, references are copied to
`refs/<id>_<n>.<ext>` and listed in order, and a visual-only or silent video
reference gets `audio_path: null`. A missing reference file fails the export
naming the item.

#### `cull pairs ingest --targets DIR --controls DIR [DIR ...] [--job SLUG] [--source NAME] [--json]`

Queues edit pairs: files in `--targets` (edited results) are paired with the
same-stem file in each `--controls` folder, in order (first = source image).
Pairing is by identical stem only — unmatched and ambiguous stems are
reported and skipped, never guessed. The user's folders are only read. A
`<stem>.txt` beside a target becomes its edit instruction. Pairs then flow
through classification like any item and keep their controls.

---

## Golden-path workflows

Concrete step-by-step recipes for the four common goals live under
[`recipes/`](recipes/):

- [`recipes/lora-training-dataset.md`](recipes/lora-training-dataset.md) —
  build a 500-image LoRA training set for a named subject.
- [`recipes/personal-archive-triage.md`](recipes/personal-archive-triage.md) —
  dedupe + score-rank a local folder you already own.
- [`recipes/brand-ad-curation.md`](recipes/brand-ad-curation.md) —
  commercial-quality images from mixed sources.
- [`recipes/dedupe-existing-folder.md`](recipes/dedupe-existing-folder.md) —
  a pure dedup pass; no new scraping.

Follow the numbered `cull` commands. Every recipe ends with a success check.

---

## Interpreting `.vision.json`

Every classified image lands next to a JSON audit record. The schema is
enforced by structured output — the fields are always present.

| Field | Type | Meaning |
|------|------|---------|
| `category` | string | The kept-bucket / DISCARD / CORRUPT label. |
| `OVR_Quality_Score` | int 0-100 | Overall image quality (composition, sharpness, lighting). |
| `REL_Quality_Score` | int 0-100 | Relevance to the subject / topic. |
| `quality_score` | int 1-10 | Legacy coarse quality band. |
| `nsfw` | bool | The classifier flagged adult content. |
| `watermark` | bool | Visible watermark / studio logo detected. |
| `caption` | string | Auto-generated caption (empty when captioning off). |

For deeper schema notes, load the `metadata-schema` skill.

Do NOT edit `.vision.json` by hand. If you need to re-classify an image,
move it back into `data/queue/<slug>/<source>/` and let the vision workers
pick it up on the next tick.

---

## Deciding when to stop

Curation is open-ended. Use one of these signals as a hard stop:

- **Sorted count** — target N images in a specific keep bucket:
  `cull jobs watch --slug S --until "sorted-count>=500"`.
- **Queue drain** — every scraped image has been classified:
  `cull jobs watch --slug S --until "queue-count<=0"`.
- **Time budget** — bounded run:
  `cull jobs watch --slug S --until "elapsed>=3600s"`.
- **Kept ratio** — poll `cull stats --json` and compute
  `counts_by_category["Keep"] / sorted_count`. Below 0.15 usually means the
  score gate or scraper targets need tightening.

Combine them: run to `sorted-count>=500` under a `--timeout 7200` guardrail
and treat timeout (exit 3) as "loosen a gate or add sources, then retry".

---

## Failure modes and recovery

### Scraper auth failure

Symptom: `cull scrapers list` shows a source on but its counters stay at 0
across two ticks. The supervisor prints `MissingCredentialError` in
`logs/pipeline_<slug>.log`.

Fix: set the missing env var (see below) and either restart the supervisor
or wait for its per-scraper cool-down retry.

### Score gate too strict

Symptom: `sorted_count` grows slowly, `counts_by_category["Keep"]` is nearly
empty, `OFF_TOPIC` and `DISCARD` folders bloat. `stats --json` shows OVR
distribution concentrated below your gate.

Fix: `cull scoring set --job S --min-ovr 55` (dropping ~10 points at a time
is usually right). Prefer never dropping REL below 40 — a model that
matches on relevance despite being off-subject is often a captioning bug.

### Disk full

Symptom: exit code `5` from any command that writes, plus
`OSError: [Errno 28]` in logs.

Fix: `cull export …` the current job to an external target and delete the
`data/queue/<slug>/` tree while the supervisor is stopped. Never delete
under `data/queue/` while `cull run` is executing — the atomic
`.processing` rename that guards the cross-worker lock lives in that tree
and mid-flight deletes race the vision workers.

### Vision worker unresponsive

Symptom: `queue_count` climbs, `sorted_count` flat, worker log silent for
minutes.

Fix: check `LMSTUDIO_PRIMARY_URL` (or the appropriate cloud provider) is
reachable. Restart the supervisor (`cull run` again — it is idempotent and
picks up wherever the queue was).

---

## Never do

- **Never edit `.vision.json` by hand.** The vision workers own the schema
  and re-classify by re-queuing.
- **Never delete `data/queue/<slug>/` while `cull run` is executing.** The
  atomic `.processing` rename is the cross-worker lock; mid-flight deletes
  race the workers.
- **Never override `PIPELINE_SLUG` in the environment.** The active slug is
  managed by `cull jobs activate` (which also projects categories); a stray
  env var routes writes to a slug that has no job config.
- **Never call vision workers or scrapers directly.** Everything routes
  through the supervisor so it can throttle, retry, and log.
- **Never commit `data/`.** It's gitignored. Rely on `cull export …` for
  data you want to move off-machine.

---

## Environment variables

Credentials are global (they live in `.env`, never per-job):

| Variable | Purpose |
|----------|---------|
| `GROQ_API_KEY` (or `GROQ_API_KEYS`) | Cloud Groq vision worker. |
| `LMSTUDIO_PRIMARY_URL` | Local LM Studio vision worker (defaults to `http://127.0.0.1:1234`). |
| `CIVITAI_API_KEY` | Civitai scrapers. |
| `TWITTER_COOKIES` | X.com scraper session cookies. |
| `DISCORD_BOT_TOKEN` | Discord scraper (bot token, NOT a user token). |
| `HF_TOKEN` / `HUGGINGFACE_TOKEN` | `cull export hf`. |
| `PIPELINE_BASE_DIR` | Override the data root (defaults to `<repo>/data`). |
| `FLASK_HOST` | Bind host for the dashboard (defaults to `127.0.0.1`). |

Per-job targets (X account list, subreddits, gallery-dl URLs, category
rules, score gates) are stored in the job's `overrides` — set them through
the CLI, not the environment.

---

For code-level changes read [`CLAUDE.md`](CLAUDE.md) and the skills under
[`.claude/skills/`](.claude/skills/).
