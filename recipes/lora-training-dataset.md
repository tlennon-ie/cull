---
recipe: lora-training-dataset
goal: Build a 500-image LoRA training set on a named subject
inputs:
  subject: "A short subject phrase, e.g. 'goldendoodle puppy at the beach'"
  slug: "URL-safe job name: a-z 0-9 _"
  target_count: 500
outputs:
  - "data/sorted/<slug>/Keep/**/*.png (with .txt captions)"
  - "kohya-shaped export folder at <out>/"
prereqs:
  - "GROQ_API_KEY or LMSTUDIO_PRIMARY_URL configured"
  - "Optional: TWITTER_COOKIES for X.com, CIVITAI_API_KEY for Civitai"
---

# Recipe: build a 500-image LoRA training set

Curate a Kohya-ready training set of ~500 in-topic images with captions, from
scraped sources and quality-gated by the vision model.

## 1. Pick a preset

```bash
cull presets list --json
```

For a photo-realistic subject, the general-purpose `default` preset is fine.
For anime / illustration, use `anime_illustration`. For portrait / person work
use `photoreal_portrait` (has Keep / OffTopic / etc. defined for people).

## 2. Create the job

```bash
cull job create <slug> --preset default --subject "<subject phrase>" --json
```

## 3. Configure sources

Set at least one URL-driven source or scraper. Examples:

```bash
# Add a gallery-dl URL (Reddit thread, Pixiv gallery, DeviantArt page, ...)
cull scrapers add-url --job <slug> --source gallery_dl \
    --url https://www.reddit.com/r/<subreddit>/

# Or enable X.com if TWITTER_COOKIES is set:
cull scrapers toggle --job <slug> --name X.com --enabled true
```

Disable sources you don't want to spend on:

```bash
cull scrapers toggle --job <slug> --name Discord-1 --enabled false
```

## 4. Tune scoring gates

Start moderate. Loosen only if the queue drains without hitting the target.

```bash
cull scoring set --job <slug> --min-ovr 65 --min-rel 55 --require-prompt false
```

## 5. Activate + run

```bash
cull jobs activate <slug>
cull run &                  # detach; the supervisor is blocking
```

## 6. Wait for the target

```bash
cull jobs watch --slug <slug> \
    --until "sorted-count>=500" --timeout 7200 --interval 30 --json
```

Exit codes:

- `0` — condition met (proceed to step 7).
- `3` — timed out. Loosen the score gate (`cull scoring set --min-ovr 55`),
  add more sources (step 3), or extend the timeout, then re-run watch.

## 7. Inspect the distribution before exporting

```bash
cull stats --job <slug> --json
```

Compute the kept ratio from `counts_by_category["Keep"] / sorted_count`.
Above 0.30 is healthy; below 0.15 usually means the gates or sources need
another pass.

Sanity-check a few random keepers:

```bash
cull gallery sample --job <slug> --category Keep --n 5 --json
```

## 8. Caption for the model you will train

A scraped generation prompt is not a training caption. Check what the kept
set carries, then caption it for the target model family:

```bash
cull caption profiles --kind image --json          # pick a profile id, e.g. z_image
cull caption run --job <slug> --profile <profile> --dry-run --json
```

The dry run lists what would be captioned (items with no caption or a scraped
prompt) and calls no model. The real run uses the job's local vision endpoint
— **ask the user first and check the GPU is idle**:

```bash
cull caption run --job <slug> --profile <profile> --json
```

Human-written and reviewed captions are never replaced. For a subject or
style LoRA the captions should describe what stays changeable and leave out
what the LoRA should absorb; a person should spot-check them in the dashboard
(saving a caption there marks it reviewed).

## 9. Export for Bracket (the `cull-dataset` contract)

```bash
cull export <slug> --profile cull-dataset --out /path/to/export \
    --kind image --caption-profile <profile> --trigger-word <token> --json
cull export validate /path/to/export --json
```

- The output directory must be empty or absent.
- The trigger word is written into every sidecar in the right place for the
  profile; the trainer must not add it again.
- The export fails (exit 5, nothing written) and lists the item ids when an
  item has no caption or still carries a scraped prompt. Fix those and
  re-run; use `--allow-source-prompts` only if the user wants the prompts.
- Add `--train-val-split 0.1` for a validation set under `val/`.

Hand the export directory to Bracket; it renders the trainer config. For a
plain kohya folder instead: `cull export kohya --job <slug> --out DIR
--trigger-word <token> --repeats 10 --concept <name>`.

### Edit datasets (`--kind image_edit`)

```bash
cull pairs ingest --job <slug> --targets /path/after --controls /path/before --json
# run the pipeline so the pairs are classified, then:
cull caption run --job <slug> --profile qwen_image_edit --dry-run --json   # optional drafts
cull export <slug> --profile cull-dataset --out /path/to/export --kind image_edit --json
```

Pairs are matched by identical file stem only; anything unmatched or
ambiguous is reported and skipped. A model-drafted instruction must be
reviewed by a person before it can be exported.

## Success criteria

- Exit 0 from `cull export` and from `cull export validate`.
- Summary shows `sample_count >= 500` and an empty `warnings` list (or only
  warnings the user accepted, e.g. `too_long`).
- `caption_sources` in the summary contains no `source_prompt` unless the
  user asked for it.
- The export contains `cull-dataset.json` and `data/<id>.<ext>` + `data/<id>.txt`
  pairs, and no `DISCARD` / `CORRUPT` items.
- Kept ratio (`Keep / sorted_count`) is above 0.30.

This proves the dataset is well-formed. It does not prove a trainer supports
the model: that needs a real training run that saves an adapter.
