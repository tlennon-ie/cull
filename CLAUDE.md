# CLAUDE.md — Agent guide for cull

This file orients an AI coding agent (Claude Code, Cursor, Aider, Codex, etc.) to
the repo. It complements [`README.md`](README.md), which is for human users.

If you're a human reading this: nothing here is required to use the project. Skip to the README.

---

## What cull is

cull is a single-machine curation engine for AI-generated images:

1. **Scrapes** images + their generation prompts from 6+ dedicated sources (Civitai, X/Twitter, Reddit, Discord, generic local folders) plus any URL gallery-dl knows ([scraper_gallery_dl.py](pipeline_code/scraper_gallery_dl.py) — Pixiv, DeviantArt, the booru family, ArtStation, Tumblr, FurAffinity / e621, Imgur, Flickr, …).
2. **Queues** them on the local filesystem under `data/queue/<slug>/<source>/`.
3. **Classifies** each image with a vision-language model (LM Studio or Groq) using a strict JSON schema for structured output. The same call optionally emits a training-ready caption (SD prompt / Booru tags / natural language) — see `CaptionConfig` in [vision_prompt.py](pipeline_code/vision_prompt.py).
4. **Sorts** results into category folders alongside the (possibly auto-generated) `.txt` prompt and a `.vision.json` audit record.
5. **Surfaces** everything through a Flask + Alpine.js admin dashboard
   (`http://localhost:5000`) — pipeline control, scraper toggles, gallery
   browsing, prompt editing, ZIP export, per-source analytics.

The product positioning is *automating taste, not running a model*. The architecture is small and the conventions are load-bearing.

## Conventions you must follow

These are load-bearing — breaking them will silently misroute images.

- **Jobs** live in [`pipeline_code/job_config.py`](pipeline_code/job_config.py) — the single source of truth for job state. A *Job* is a named curation target whose config bundle is stored at `data/jobs/<slug>.json`; queue order + the active pointer live in `data/jobs/_index.json`. `slug` (`JOB_SLUG_RE = ^[a-z0-9_]+$`) is the identity and reuses the existing per-slug namespacing of queue/sorted/seen/logs. The keystone is **projection, not rewiring**: activating a job projects its config down into the two contracts the runtime already consumes — env vars via `resolve_env(job)` (merged over `.env` when the supervisor spawns children) and the active taxonomy file `data/cull_categories.json` via `project_categories(job)`. **Scrapers and vision workers are unchanged — they still read `os.environ`.** See [Jobs model](#jobs-model) below and never scatter job state into other modules.
- **Categories** live in [`pipeline_code/categories.py`](pipeline_code/categories.py). Three tuples: `CATEGORIES` (kept buckets), `TERMINAL_CATEGORIES` (DISCARD/CORRUPT), `ALL_CATEGORIES` (everything). Never inline a category list anywhere else.
- **Vision worker registry** lives in [`pipeline_code/vision_workers.py`](pipeline_code/vision_workers.py). It now backs the **cloud Groq worker + legacy back-compat names** only; the **local LLM fleet** (LM Studio / llama.cpp / Ollama) is the user-defined `vision.workers` list projected to `VISION_WORKERS_JSON` and fanned out in `run_pipeline._vision_fleet_specs()` (see the Jobs model below). To add a registry/cloud worker: register a `WorkerSpec` here AND add it to `dashboard_enhanced.ALLOWED_VISION_WORKERS`. The supervisor maps worker name → script via this registry; mismatched names silently no-op.
- **Vision worker base class:** [`pipeline_code/vision_worker_base.py`](pipeline_code/vision_worker_base.py). Subclass `BaseVisionWorker` and implement `classify_image_bytes`. Don't reimplement the resize / rename / save dance — the base owns it.
- **Queue:** use `queue_manager.save_to_queue` / `get_next_image_round_robin` (or the underlying `Queue` Protocol + `FSQueue`). Do NOT iterate the filesystem yourself; the cache layer in `FSQueue` exists for a reason.
- **Dedup:** every scraper uses `seen_store.SeenStore("name", slug=SLUG)`. Adding a new scraper = one `SeenStore(...)` instance + `seen.add(id)` calls and `seen.flush()` between batches. Don't roll your own JSON file.
- **Credentials:** every scraper uses `credentials.get_required("KEY", scraper="name")` for hard requirements and `get_optional` / `get_keylist` for soft ones. `MissingCredentialError` is a `SystemExit` subclass so the supervisor's cooldown applies on misconfigured scrapers.
- **Logging:** library code uses `pipeline_logging.get_logger(__name__)`. Subprocess workers (scrapers, vision workers) keep their `print(..., flush=True)` calls because the supervisor captures and labels stdout cleanly — see [`pipeline_logging.py`](pipeline_code/pipeline_logging.py) for the reasoning.
- **Training-dataset contract:** [`pipeline_code/cull_dataset.py`](pipeline_code/cull_dataset.py) is the single source of truth for the `cull-dataset` v1 export contract shared with the Bracket training orchestrator (layout, manifest fields, `validate_export`). Never change a rule there alone — the same text lives in Bracket. Per-model caption style / layout / token limits live ONLY in [`caption_profiles.py`](pipeline_code/caption_profiles.py); sidecar rendering + trigger placement ONLY in [`caption_layouts.py`](pipeline_code/caption_layouts.py); who-wrote-this-caption ONLY in [`caption_provenance.py`](pipeline_code/caption_provenance.py) (`<stem>.caption.json`); edit pairs (target + ordered controls) ONLY in [`edit_pairs.py`](pipeline_code/edit_pairs.py); a video target's ordered references ONLY in [`reference_sets.py`](pipeline_code/reference_sets.py); music and speech live in the audio library ([`audio_library.py`](pipeline_code/audio_library.py), `data/audio/<slug>/`), which never goes through the vision queue and never invents lyrics, BPM, key or a transcript. Ingest code must not follow symlinks. Audio MODELS never load in cull's own interpreter: [`audio_runtime.py`](pipeline_code/audio_runtime.py) runs the scripts in [`audio_tools/`](pipeline_code/audio_tools/) as subprocesses in a separate, user-configurable environment (`CULL_AUDIO_PYTHON` or the dedicated one from [`requirements-audio.txt`](requirements-audio.txt)); those scripts must not import cull modules, model paths come only from `CULL_AUDIO_MODEL_*`, and a GPU tool refuses to load when the card is busy. Whatever a model or analysis produces is stored as a proposal ([`audio_enrich.py`](pipeline_code/audio_enrich.py)) and reaches a track only when a person accepts it. Anything that moves or deletes a sorted/queued item must take its companions along (`edit_pairs.move_companions`, `reference_sets.move_companions`, `<stem>.caption.json`) BEFORE the media file. Export options for every surface (CLI / MCP / API) are declared once in [`export_options.py`](pipeline_code/export_options.py). A dataset type is `supported` only after a real training run saved an adapter from a cull export — a passing export or a listed profile is `unproven`.
- **Paths:** [`pipeline_code/paths.py`](pipeline_code/paths.py) is the single source of truth. Default is `<repo>/data/`. Never hardcode an absolute path.
- **Vision prompt + JSON schema:** [`pipeline_code/vision_prompt.py`](pipeline_code/vision_prompt.py) exposes `build_classification_prompt` + `build_response_format` + `apply_scores`. Every worker MUST send the schema in `response_format` (or its provider equivalent) — empty/invalid JSON failure modes were fixed by structured output, don't regress.
- **Auto-captioning:** the schema's `caption` field is ALWAYS required (strict-mode JSON schemas can't have conditional fields). When `AUTO_CAPTION_ENABLED=false`, the prompt instructs the model to return an empty string. When `true`, the prompt swaps in style-specific instructions (`sd_prompt` / `booru_tags` / `natural_language`) and `vision_worker_base._finalise` writes the caption to `<image>.txt`. Existing source-side prompts are preserved unless `AUTO_CAPTION_OVERWRITE=true`.
- **Prompt-required gate:** the `REQUIRE_PROMPT` env var (default `true`) governs whether scrapers reject images that have no prompt / a too-short prompt. The single source of truth for the gate logic is [`topic_filter.prompt_optional()`](pipeline_code/topic_filter.py); every scraper checks it before applying its own length floor. If you add a scraper, follow the pattern.
- **gallery-dl backend:** [`scraper_gallery_dl.py`](pipeline_code/scraper_gallery_dl.py) wraps the gallery-dl Python API and is registered in `run_pipeline.compute_desired_agents` only when `GALLERY_DL_ENABLED=true` AND `GALLERY_DL_URLS` is non-empty. Per-image dedup uses gallery-dl's SQLite archive (`<base>/gallery_dl_archive_<slug>.sqlite3`) plus a regular `SeenStore` so analytics stay consistent. Captions are mined from `description` / `caption` / `selftext` / `content` / `title` / `tags` (in that order) of the metadata postprocessor JSON.

## Jobs model (v2: presets + inherit-by-default overrides)

[`pipeline_code/job_config.py`](pipeline_code/job_config.py) is THE single source of truth for jobs and presets — read it directly, don't trust the design docs (they're gitignored and may drift).

- **What a Job is:** a named curation target. v2 splits config into a global **preset library** (`data/jobs/_presets.json`) and per-job **sparse overrides**. A *preset* holds the full inheritable config (topic filters, scraper targets + toggles, categories + rules, scoring, captioning, and a `local_imports` list). A *Job* (`data/jobs/<slug>.json`) is just `{slug, name, status, created_at, updated_at, subject, preset, overrides}` — it references a preset, owns its `subject` (the topic line), and stores only the leaves it overrides. `data/jobs/_index.json` holds the queue order + active pointer. Execution is a **sequential queue**; `advance()` promotes the next queued job. The shipped starter library is authored in [`builtin_presets.py`](pipeline_code/builtin_presets.py) — a general `default` preset (Keep/Borderline/OffTopic, **no** person gates) plus themed presets; `_read_presets` seeds it on a fresh install and additively merges new builtins on upgrade without clobbering user edits. (The old influencer taxonomy is retained as the non-default `photoreal_portrait` preset.)
- **Effective config (inherit-by-default):** `effective_config(job) = preset ⊕ overrides`, with `subject` injected as `topic.topic`, reshaped to the v1-style dict (`topic`/`scrapers`/`categories`/`category_rules`/`scoring`/`captioning`/`vision`) the runtime mappers already consume. Editing a field writes it to `overrides` (`set_override`); "reset to global" removes it (`reset_override`, which prunes emptied parents); `is_overridden(job, path)` tests a dotted path. Lists (x_accounts, categories, local_imports, gallery_dl.urls) override **wholesale**, no element merge.
- **Projection (the keystone):** activating a job projects its EFFECTIVE config down into the two contracts the runtime already consumes — (1) `resolve_env(job)` flattens it into the existing env-var names (`PIPELINE_TOPIC`, `TOPIC_*`, `X_ACCOUNTS`, `REDDIT_SUBREDDITS`, `SCRAPER_DISABLED`, `VISION_*_MIN_SCORE`, `AUTO_CAPTION_*`, `GALLERY_DL_*`, `LOCAL_IMPORTS_JSON`, and `VISION_WORKERS_JSON`) which the supervisor merges over the global `.env` when spawning children, and (2) `project_categories(job)` writes the taxonomy into `data/cull_categories.json` via `categories.set_active(...)`. `activate(slug)` does both. Switching jobs reuses the existing `.env` + `cull_categories.json` mtime hot-reload. **Scrapers and vision workers are unchanged — they still read `os.environ`.**
- **Multi-folder local imports:** `scrapers.local_imports` is a **list** of `{name, dir, enabled, migrate_from}`, each its own concurrent feeder. `resolve_env` emits the enabled ones as `LOCAL_IMPORTS_JSON`; the supervisor fans them out into per-agent `LOCAL_IMPORT_DIR/NAME/...` envs. Local folders are managed only through this list — there is no dedicated local-folder entry in `SCRAPER_NAMES`.
- **Vision-worker fleet (same fan-out pattern):** `vision.workers` is a **list** of local-LLM instances `{id, name, provider (lmstudio|llamacpp|ollama), base_url, model, api_key, enabled}` — an inheritable block (global default = the preset's list, overridable per job), edited in the Vision tab + preset editor. `resolve_env` emits the enabled, sanitised ones (`job_config.clean_vision_fleet`) as `VISION_WORKERS_JSON`; `run_pipeline._vision_fleet_specs()` fans them out into one `Vision-<name>` subprocess each (lmstudio/llamacpp → `vision_worker_balanced_openai.py`, ollama → `vision_worker_balanced_ollama.py`) with per-instance `OPENAI_COMPAT_*` / `OLLAMA_*` env. Cloud **Groq** stays a separate registry worker toggled via `PIPELINE_VISION_WORKERS`. The shipped default is one LM Studio worker at `127.0.0.1:1234` (model auto-detected on connect). `migrate_legacy_vision_to_fleet()` folds legacy `LMSTUDIO_*`/`OLLAMA_*`/`OPENAI_COMPAT_*` env into the default preset's fleet on first run.
- **Auto-save:** the dashboard auto-saves job/preset edits (no Save buttons); for the **active running** job, changes apply on leaving the editor / via an Apply button (re-project + restart once, not on every keystroke).
- **Global vs per-job split:** GLOBAL stays in `.env` — credentials (`GROQ_API_KEY(S)`), `GROQ_MODEL`, cloud-worker selection (`PIPELINE_VISION_WORKERS`, now effectively just Groq), throttle, `PIPELINE_BASE_DIR`, `LOG_DIR`, `BLUR_NSFW_THUMBS`, `PIPELINE_RECONCILE_SECONDS`, LM Studio unload knobs. PER-JOB/PRESET: topic filters; scraper enable-disable + targets (X accounts, subreddits, Discord channels JSON, Civitai domains, gallery-dl urls/limit/cookies/config, local-imports list); categories + judgement rules; scoring; captioning; **the local vision-worker fleet (`vision.workers`)**. Scraper *credentials* are global; scraper *targets/toggles* are per-job. (The legacy single-endpoint `LMSTUDIO_*`/`OPENAI_COMPAT_*`/`OLLAMA_*` env vars are now seeds migrated into the fleet, not the live source of truth.)
- **Migration / back-compat:** upgraders run `python tools/migrate_to_jobs.py` (one-shot, safe, **idempotent**) → `job_config.migrate_existing_data()`, which seeds a `default` preset, adopts `PIPELINE_SLUG` as the `default` job (inheriting `data/queue/<slug>` + `data/sorted/<slug>` **without moving files** via `discover_data_slugs()`), and adopts any other on-disk slug as its own job. The env config becomes the job's `overrides` (effective == old behaviour), folding legacy `LOCAL_IMPORT_*` into `local_imports`. The dashboard + supervisor also call `migrate_env_to_default_job()` on first run. v1 job files (flat `topic`/`scrapers`/`categories`) auto-upgrade on read via `Job.from_dict`. `.env.example` relabels the per-job keys as legacy seeds.

## Repository map (where to look first)

| You want to… | Look at |
|---|---|
| Change job/preset config / add an inheritable field | [`job_config.py`](pipeline_code/job_config.py) — add the field to `_default_preset_cfg`, map it in `resolve_env` (or `effective_config`), wire the override dotted-path into the dashboard editor; keep the three in lockstep |
| Change the shipped starter presets / fix a poor default | [`builtin_presets.py`](pipeline_code/builtin_presets.py) — the library a new job inherits (the general `default` + themed aerial/underwater/wildlife/product/anime + retained portrait/quality). For the Settings→Categories layer, also flip the default in [`cull_categories_default.json`](pipeline_code/cull_categories_default.json) |
| Add a new scraper source | [`scraper_civitai.py`](pipeline_code/scraper_civitai.py) as a template, register in [`run_pipeline.py`](pipeline_code/run_pipeline.py) `compute_desired_agents` |
| Test a scraper's connectivity / auth | [`scraper_test.py`](pipeline_code/scraper_test.py) — add a `_check_<name>` + `SUPPORTED` entry; surfaced as per-scraper Test buttons via the `/api/scrapers/test` endpoint |
| Add a local vision worker / scale out GPUs | No code — add a row to the **Vision workers** fleet (Vision tab or preset editor): pick provider (LM Studio / llama.cpp / Ollama), set base URL + optional model/key, Test, save. The fleet (`vision.workers`) fans out one subprocess per enabled instance; see the vision-fleet bullet above. Add **provider→script** routing in `run_pipeline._VISION_PROVIDER_SCRIPTS` only if introducing a genuinely new API shape. |
| Add a new vision *provider type* (new API shape) | Subclass [`BaseVisionWorker`](pipeline_code/vision_worker_base.py), register in [`vision_workers.py`](pipeline_code/vision_workers.py) (+ `ALLOWED_VISION_WORKERS`) for a registry/cloud worker like Groq, OR add the provider to `job_config.VISION_PROVIDERS` + `run_pipeline._VISION_PROVIDER_SCRIPTS` + the dashboard `_VISION_PROVIDERS` to make it a fleet option. lmstudio/llamacpp reuse `vision_worker_balanced_openai.py` (OpenAI `/v1`); ollama uses `vision_worker_balanced_ollama.py` (native `/api/chat`, stronger JSON-schema). |
| Change classification taxonomy | [`categories.py`](pipeline_code/categories.py) — affects JSON schema + worker mkdir + dashboard automatically |
| Tune classification quality | [`vision_prompt.py`](pipeline_code/vision_prompt.py) — `build_classification_prompt` for the model-side instruction, `apply_scores` for post-hoc validation gates |
| Add a model family's caption format | [`caption_profiles.py`](pipeline_code/caption_profiles.py) — one row in the table (read the limit/layout from a PINNED trainer commit and record it in `confirmed_in`; unknown stays `None` / `UNVERIFIED`). A new sidecar layout also needs a renderer + validator in [`caption_layouts.py`](pipeline_code/caption_layouts.py) |
| Add a `cull-dataset` kind | writer module like [`cull_dataset_edit_export.py`](pipeline_code/cull_dataset_edit_export.py), dispatched from `cull_dataset_export.write_export`; a fixture in [`tools/make_cull_dataset_fixtures.py`](tools/make_cull_dataset_fixtures.py); contract rules stay in `cull_dataset.py` |
| Add an export option | [`export_options.py`](pipeline_code/export_options.py) `OPTION_SPECS` + `export_profiles._Options` — CLI flags, MCP schemas and the API allow-list all derive from it |
| Add an audio model or analysis | a script in [`audio_tools/`](pipeline_code/audio_tools/) (`run(payload) -> dict`, raise `ToolError` for user-facing failures, call `claim_gpu` before loading), register it in `audio_runtime.TOOLS` and `audio_tools/env_check.NEEDS`, store its output with `audio_enrich.propose`; new packages go in `requirements-audio.txt` |
| Add a dashboard endpoint | [`dashboard_enhanced.py`](pipeline_code/dashboard_enhanced.py) — single-file Flask + giant `HTML_TEMPLATE` Alpine.js string |
| Add a new UI theme | [`theme_config.py`](pipeline_code/theme_config.py) is the registry + validation; shipped themes live in [`themes/builtin/*.theme.json`](themes/builtin/), community-contributed themes land in [`themes/community/`](themes/community/), user customs go to `data/themes/`. The CSS token schema (`THEME_VAR_KEYS`) must stay in lockstep with the `:root` block in `dashboard_enhanced.py`. Dashboard editor lives in Settings → Themes; publish goes through the same `_git_run` helpers the preset publish flow uses. |
| Swap the queue backend | Implement the `Queue` Protocol from [`queue_manager.py`](pipeline_code/queue_manager.py); change `_default_queue` factory |
| Configure a setting via UI | Add the env var name to `SETTINGS_KEYS` in [`dashboard_enhanced.py`](pipeline_code/dashboard_enhanced.py) and add inputs in the Settings tab template |

## Run / test commands

```bash
# Bootstrap on first run (creates .venv, installs deps, copies .env)
./launch.sh                      # macOS/Linux
launch.bat                       # Windows

# Run individual modules directly (after activating .venv)
python pipeline_code/run_pipeline.py                  # supervisor only
python pipeline_code/dashboard_enhanced.py            # dashboard only
python pipeline_code/integrated_launcher.py           # both together
python pipeline_code/scraper_civitai.py               # ad-hoc scraper run
python tools/seed_demo_data.py                        # synthetic demo data for screenshots

# Fast import sanity check across every active module
python -c "import sys; sys.path.insert(0, 'pipeline_code'); import importlib; [importlib.import_module(m) for m in (
  'paths','pipeline_logging','categories','job_config','builtin_presets','vision_workers','vision_prompt',
  'queue_manager','topic_filter','seen_store','credentials','scraper_test',
  'feed_local_folder','theme_config',
  'scraper_civitai','scraper_civitai_search','scraper_x','scraper_discord','scraper_web',
  'scraper_gallery_dl',
  'vision_worker_base','vision_worker_balanced_lm','vision_worker_balanced_groq',
  'vision_worker_lm_autodetect','vision_worker_lm_keepalive','vision_worker',
  'run_pipeline','integrated_launcher','dashboard_enhanced')]; print('OK')"
```

## Things you should NOT do

- Do not add a Gemini worker without porting to `google.genai` (the new SDK). The previous attempt was deleted because it used the deprecated `google.generativeai` package and never adopted structured output. See the commit that removed `vision_worker_gemini.py`.
- Do not write secrets into committed files. `.env` is gitignored; `.env.example` is safe but every value there should be a placeholder.
- Do not bypass `safe_inside()` in dashboard endpoints that accept user-supplied paths. It's the only thing preventing path traversal.
- Do not touch the atomic `.processing` rename in vision workers. It's the cross-worker lock; replacing it with anything fancier reintroduces races.
- Do not auto-pip-install dependencies at runtime. The Groq worker used to do this and it broke CI; declare deps in `requirements.txt` instead.
- Do not remove the `after_request` security-headers hook or the `allow_redirects=False` on outbound probes (`/api/vision/test`, `/api/scrapers/test`, scheduler webhook). Both are load-bearing defenses — see [`SECURITY.md`](SECURITY.md) for the threat model and the regression test suite in `tests/test_dashboard_security.py` for what must keep passing.
- Do not surface `str(exc)` from a dashboard endpoint. Every error response funnels through `_err()` so the client gets a fixed generic message and the detail lives in the server log. Regressing this reintroduces the py/stack-trace-exposure CodeQL alert.

## Where the audit / refactor history lives

The architecture you see today landed in a series of commits whose bodies explain *why* each module looks the way it does. `git log --oneline pipeline_code/` shows them all; the most consequential are:

- `c196f57` — release prep (dead code purged, README/requirements/LICENSE)
- `1848f09` — vision-worker registry + Gemini removal
- `9e14117` — Queue Protocol + FSQueue with mtime cache (R4)
- `61fe5cd` — VisionWorker base + thin subclasses (R1)
- `a7e0d88` — `seen_store.py` + `credentials.py` + scraper migration (R2)

Read those commit bodies before refactoring near them.

## Pointers for AI agents

- **Skill bundle:** [`.claude/skills/cull-helper/`](.claude/skills/cull-helper/SKILL.md) — load this when working on cull.
- **Project guidelines:** the conventions section above is the load-bearing list. Re-read it before opening a PR.
- **Task scope:** small, focused changes. The architect's audit recommended five refactors (R1-R5); they're all done. New work should follow the established seams (registry, Protocol, base class) rather than introducing new top-level abstractions.
- **Testing:** `pytest` runs the suite under `tests/` (hermetic: temp `PIPELINE_BASE_DIR`, no network, no real model). MCP tests are skipped unless the `mcp` extra is installed. The `cull-dataset` fixtures under `tests/fixtures/cull_dataset/` are shared with Bracket — regenerate them only on purpose with `tools/make_cull_dataset_fixtures.py`.
