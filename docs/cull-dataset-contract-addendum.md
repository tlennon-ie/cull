# `cull-dataset` v1 — addendum for the Bracket side

Status: **proposal**. The contract text in both briefs says neither repo may
change it alone. Nothing below changes the manifest format or the folder
layout; each item is either a clarification of what cull already writes, or a
finding from running the trainers' own loaders over cull exports that the
contract text does not yet state. Accept, reject or amend each one, then copy
the agreed text into both briefs.

Evidence: `python tools/loader_conformance.py` (all three trainers, CPU, no
weights) on the shared fixtures, 2026-12-01. Pins: ai-toolkit `c3e949f7`,
musubi-tuner `f8a1b037`, sd-scripts `88ff6b53`, Twill `d8b32b86`.

## A. Rules to add (trainer behaviour the contract should guard against)

1. **Point the trainer at `<export>/data`, never the export root.**
   ai-toolkit walks folders recursively: given the root it trained on
   `val/data/*` and on `control_1/*` as targets with empty captions. musubi
   globs one level only: given the root it found nothing and raised no error.
2. **A control folder is never inferred.** It must be named in the rendered
   config: ai-toolkit `control_path` (or `control_path_1..3`), musubi
   `control_directory`, sd-scripts `conditioning_data_dir`.
3. **Missing files are not errors in every trainer, so Bracket must validate
   before rendering** (this is rule 6 of the contract; the table is why):

   | Missing | ai-toolkit | musubi-tuner | sd-scripts |
   |---|---|---|---|
   | image caption | trains with an empty caption, silently | drops the image, silently | empty caption + warning |
   | video / audio caption | empty caption, silently | `FileNotFoundError` while iterating | n/a |
   | control image | trains without the control, silently | `ValueError` | `AssertionError` |

4. **ai-toolkit writes into the dataset folder**: `.aitk_size.json` appears in
   `data/` on every scan. Either Bracket trains from a copy / link folder, or
   the contract says an export may gain that one file. cull's validator
   currently reports any unlisted file in `data/` as an `unlisted_file` error,
   so a re-validated export fails after an ai-toolkit run.
5. **`refs/` cannot be read as a folder by any trainer.** cull names
   references `refs/<id>_<n>.<ext>`; ai-toolkit expects `<stem>.<image ext>`
   and silently pairs nothing, musubi's directory loader raises. `video_ref`
   therefore always needs a config rendered from the manifest's `references[]`
   (musubi JSONL extras); a `video_ref` export is not directory-trainable.
6. **Captions are not stripped by ai-toolkit.** cull writes a trailing newline;
   ai-toolkit passes it through, musubi strips it. Harmless for plain captions,
   worth knowing for tagged layouts.

## B. Clarifications of what cull writes today

7. **Caption profile ids** are the ids in `pipeline_code/caption_profiles.py`
   (`cull caption profiles --json`), e.g. `ace_step_15`, `ace_step_xl`, `yue2`,
   `minimax_h3`, `transcript`, `plain`. `caption_profile` matches
   `[a-z0-9_]+`. Bracket should treat an unknown id as a caption *format* it
   does not recognise, not as an error by itself.
8. **`cull-derivations.json`** may sit beside the manifest in video exports. It
   records how each clip was made (source name and sha256, cut times, fps,
   method). It is informational and is not listed in `items[]`.
9. **References**: at most 12 per item (musubi's limit). A video reference
   that is visual-only, or has no audio stream, has `audio_path: null`.
10. **Audio targets are never trimmed, segmented or resampled by cull.**
    `duration_s`, `sample_rate` and `channels` are measured from the exported
    file. Trainers resample themselves (ai-toolkit audio models: 48 kHz
    stereo; musubi MiniMax-H3: 32 kHz stereo).
11. **Provenance gate**: an item whose caption is a scraped prompt, or whose
    origin is unknown, is refused at export unless the user passes
    `allow_source_prompts`. An unreviewed ASR transcript or a model-drafted
    edit instruction is refused outright. So every `caption_source` Bracket
    sees was either accepted by a person or explicitly allowed.

## C. Open questions for the user

12. **`kind=speech` has no Bracket consumer** (`bracket/dataset/cull.py`
    rejects it). Twill's speech trainers (Qwen3-TTS, VoxCPM2, Kokoro voice fit)
    read audio files with a same-stem `.txt` transcript - exactly a cull
    speech export's `data/` folder - and require one speaker. Should speech
    exports go to Twill directly, with Bracket continuing to reject them?
13. **Audio clip length is a training choice, not an export property**: YuE2
    trains on a random 60 s window by default; Qwen3-TTS drops clips over 30 s;
    Kokoro reads only the first 20 s and needs at least 12 clips with distinct
    transcripts; ACE-Step's maximum is unverified. cull reports these per
    export (`cull export report`) and changes nothing. Agree that it stays out
    of the manifest?
14. **Proof status wording.** Bracket's `UPGRADE_STATUS.md` lists adapters
    saved through cull paths from 3-item smoke datasets (one synthetic). The
    brief's bar for `supported` is an export of real media. Until that run
    exists, cull keeps every dataset type `unproven`.
