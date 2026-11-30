"""Dashboard surface for dataset preparation (blueprint + UI fragments).

Covers what used to be CLI-only: adding audio, edit pairs and reference sets
from local folders, re-captioning sorted items with a caption profile, running
the audio model steps for a whole job, and the size / shape report of an
export. Long steps run on one background thread at a time and are polled.

Logic lives in :mod:`dataset_ops`; this module only validates input and maps
errors to fixed text (detail goes to the server log). Folder paths are local
paths typed by the person at the dashboard; ingest only reads them, never
follows symlinks, and is refused for callers that are not on this machine.
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from flask import Blueprint, jsonify, request

import cull_dataset
import dataset_ops
import dataset_report
import job_config
import paths
from pipeline_logging import get_logger

logger = get_logger(__name__)
bp = Blueprint("dataset_tools", __name__)

_ROLES: tuple[str, ...] = ("music", "speech")
_ENGINES: tuple[str, ...] = ("qwen", "moss", "both")
_AUDIO_STEPS: tuple[str, ...] = ("analyze", "caption", "lyrics", "transcribe", "speakers")
_MAX_PATH_CHARS = 1024
_MAX_CONTROL_DIRS = 3
_MAX_KEPT = 30
_ACTIVE: tuple[str, ...] = ("queued", "running")

_runs: dict[str, dict[str, Any]] = {}
_guard = threading.Lock()


def _ok(data: Any, code: int = 200):
    return jsonify({"success": True, "data": data, "error": None}), code


def _fail(message: str, code: int, exc: BaseException | None = None):
    if exc is not None:
        logger.warning("%s: %s", message, exc)
    return jsonify({"success": False, "data": None, "error": message}), code


def _known(slug: str) -> bool:
    return bool(job_config.JOB_SLUG_RE.match(slug)) and job_config.get_job(slug) is not None


def _local_only():
    """Refuse callers that are not on this machine.

    The ingest endpoints read a folder path the caller names, so on a
    dashboard bound to the LAN they would let another machine copy this
    machine's files into the library. Same rule as the cookie and gist
    endpoints: loopback only, whatever proxy or API key is in front.
    """
    addr = (request.remote_addr or "").strip()
    if addr in ("127.0.0.1", "::1") or addr.startswith("::ffff:127."):
        return None
    return _fail("this action is only available from the machine running cull", 403)


def _body() -> dict[str, Any] | None:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _folder(data: dict[str, Any], key: str) -> str | None:
    """An absolute local folder path from the request, or ``None``."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_PATH_CHARS:
        return None
    text = value.strip()
    if "\x00" in text or text.startswith(("\\\\", "//")) or not Path(text).is_absolute():
        return None
    return text


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    """Counts only: ingest reports can list thousands of file names."""
    out: dict[str, Any] = {}
    for key, value in report.items():
        if isinstance(value, list):
            out[key + "_count"] = len(value)
        elif isinstance(value, (int, float, bool)) or value is None:
            out[key] = value
    return out


# ── ingest ───────────────────────────────────────────────────────────────────

@bp.route("/api/jobs/<slug>/ingest/audio", methods=["POST"])
def ingest_audio(slug: str):
    refused = _local_only()
    if refused is not None:
        return refused
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body() or {}
    folder, role = _folder(data, "input_dir"), data.get("role") or "music"
    if folder is None or role not in _ROLES:
        return _fail("input_dir must be an absolute local folder; role is music or speech", 400)
    try:
        return _ok(_summary(dataset_ops.ingest_audio(slug, folder, role=role)))
    except (dataset_ops.DatasetOpError, ValueError) as exc:
        return _fail("could not add audio from that folder (missing, empty, or not "
                     "readable)", 422, exc)
    except OSError as exc:
        return _fail("audio ingest failed", 500, exc)


@bp.route("/api/jobs/<slug>/ingest/pairs", methods=["POST"])
def ingest_pairs(slug: str):
    refused = _local_only()
    if refused is not None:
        return refused
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body() or {}
    targets = _folder(data, "targets_dir")
    raw = data.get("control_dirs")
    controls = [_folder({"d": d}, "d") for d in raw] if isinstance(raw, list) else []
    if (targets is None or not controls or len(controls) > _MAX_CONTROL_DIRS
            or any(c is None for c in controls)):
        return _fail("targets_dir and 1 to 3 control_dirs must be absolute local folders", 400)
    try:
        return _ok(_summary(dataset_ops.ingest_edit_pairs(slug, targets, controls)))
    except (dataset_ops.DatasetOpError, ValueError) as exc:
        return _fail("could not pair those folders (missing folder, or no files with "
                     "matching names)", 422, exc)
    except OSError as exc:
        return _fail("pair ingest failed", 500, exc)


@bp.route("/api/jobs/<slug>/ingest/refs", methods=["POST"])
def ingest_refs(slug: str):
    refused = _local_only()
    if refused is not None:
        return refused
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body() or {}
    targets, refs = _folder(data, "targets_dir"), _folder(data, "refs_dir")
    if targets is None or refs is None:
        return _fail("targets_dir and refs_dir must be absolute local folders", 400)
    try:
        return _ok(_summary(dataset_ops.ingest_reference_sets(slug, targets, refs)))
    except (dataset_ops.DatasetOpError, ValueError) as exc:
        return _fail("could not add those reference sets (missing folder, or no "
                     "sub-folder named after a target)", 422, exc)
    except OSError as exc:
        return _fail("reference ingest failed", 500, exc)


# ── background runs (one at a time) ──────────────────────────────────────────

def _start(run_id: str, **fields: Any) -> bool:
    with _guard:
        if any(v.get("state") in _ACTIVE for v in _runs.values()):
            return False
        _runs[run_id] = {"state": "queued", "message": "", "result": None, **fields}
        return True


def _update(run_id: str, **fields: Any) -> None:
    with _guard:
        if run_id not in _runs:
            return
        _runs[run_id] = {**_runs[run_id], **fields}
        finished = [k for k, v in _runs.items() if v.get("state") not in _ACTIVE]
        for stale in finished[:-_MAX_KEPT]:
            del _runs[stale]


def _reason(exc: BaseException) -> str:
    """A fixed, client-safe reason for a failed run (detail is logged)."""
    text = str(exc).lower()
    if "gpu" in text or "vram" in text:
        return "The GPU is busy or has too little free memory. Nothing was changed."
    if "cull_audio_" in text or "not configured" in text or "not set" in text:
        return "A model for this step is not configured. Run 'cull audio env-check'."
    if "connect" in text or "refused" in text or "timed out" in text:
        return "The captioning model did not answer. Check the job's vision worker."
    return "The run failed; see the server log."


def _work(run_id: str, label: str, call: Callable[[], dict[str, Any]]) -> None:
    _update(run_id, state="running")
    try:
        result = call()
    except Exception as exc:  # noqa: BLE001 - a worker thread must always record its outcome
        logger.warning("%s failed: %s", label, exc)
        _update(run_id, state="error", message=_reason(exc))
        return
    _update(run_id, state="done", message="Finished.", result=_summary(result))


def _launch(slug: str, label: str, call: Callable[[], dict[str, Any]]):
    run_id = uuid.uuid4().hex
    if not _start(run_id, slug=slug, label=label):
        return _fail("another run is in progress; wait for it to finish", 429)
    threading.Thread(target=_work, name=f"dataset-run-{run_id[:8]}", daemon=True,
                     args=(run_id, label, call)).start()
    return _ok({"id": run_id, "state": "queued", "label": label}, 202)


@bp.route("/api/jobs/<slug>/runs/status", methods=["GET"])
def run_status(slug: str):
    with _guard:
        entry = dict(_runs.get(request.args.get("id") or "", {}))
    if not entry or entry.get("slug") != slug:
        return _fail("unknown run", 404)
    return _ok({k: entry.get(k) for k in ("state", "message", "label", "result")})


@bp.route("/api/jobs/<slug>/recaption", methods=["POST"])
def recaption(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body() or {}
    profile, limit = data.get("profile"), data.get("limit")
    try:
        known = {p["id"] for p in dataset_ops.list_caption_profiles()["profiles"]}
    except (dataset_ops.DatasetOpError, KeyError, TypeError) as exc:
        return _fail("caption profiles are unavailable", 500, exc)
    if profile not in known:
        return _fail("profile must be a known caption profile", 400)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)
                              or limit < 1):
        return _fail("limit must be a positive whole number", 400)
    dry_run = data.get("dry_run") is True
    unreviewed = data.get("include_unreviewed") is True

    def call() -> dict[str, Any]:
        return dataset_ops.recaption_job(
            slug, profile, include_unreviewed=unreviewed, limit=limit, dry_run=dry_run)

    if dry_run:  # only lists what would be captioned; no model is called
        try:
            return _ok(_summary(call()))
        except (dataset_ops.DatasetOpError, ValueError) as exc:
            return _fail("could not plan the re-caption for this job", 422, exc)
        except OSError as exc:
            return _fail("re-caption planning failed", 500, exc)
    return _launch(slug, f"re-caption ({profile})", call)


@bp.route("/api/jobs/<slug>/audio/run", methods=["POST"])
def audio_run(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body() or {}
    step, engine = data.get("step"), data.get("engine") or "qwen"
    if step not in _AUDIO_STEPS or engine not in _ENGINES:
        return _fail("step is analyze, caption, lyrics, transcribe or speakers; "
                     "engine is qwen, moss or both", 400)
    separate = data.get("separate") is True
    calls: dict[str, Callable[[], dict[str, Any]]] = {
        "analyze": lambda: dataset_ops.audio_analyze(slug),
        "caption": lambda: dataset_ops.audio_caption(slug, tasks=["caption", "tags"]),
        "lyrics": lambda: dataset_ops.audio_lyrics(slug, engine=engine, separate=separate),
        "transcribe": lambda: dataset_ops.audio_transcribe(slug),
        "speakers": lambda: dataset_ops.audio_speakers(slug),
    }
    return _launch(slug, f"audio {step}", calls[step])


# ── export report ────────────────────────────────────────────────────────────

@bp.route("/api/jobs/<slug>/export/report", methods=["GET"])
def export_report(slug: str):
    """Report on ``<base>/exports/<slug>/<name>`` (a folder the export wrote)."""
    if not _known(slug):
        return _fail("unknown job", 404)
    name = request.args.get("name") or ""
    root = (paths.base_dir() / "exports" / slug).resolve()
    target = (root / name).resolve() if name and "\x00" not in name else root
    if target.parent != root or not target.is_dir():
        return _fail("export not found", 404)
    try:
        return _ok(dataset_report.report_export(
            target, clip_rule=request.args.get("clip_rule") or None))
    except cull_dataset.DatasetContractError as exc:
        return _fail("that folder is not a cull-dataset export", 422, exc)
    except (OSError, ValueError) as exc:
        return _fail("could not read that export", 500, exc)


# ── UI fragments (spliced into the dashboard template; no Jinja syntax) ────────

CLIP_FIELDS_HTML = r"""
          <label class="block" x-show="exportForm.profile === 'cull-dataset' && (exportForm.kind === 'video' || exportForm.kind === 'video_ref')">
            <span class="text-xs text-slate-400">Clip frame rule</span>
            <select x-model="exportForm.clip_rule" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 mt-1">
              <option value="">(follow the caption profile)</option>
              <option value="minimax_h3">MiniMax-H3 (17n+5)</option>
              <option value="ltx2">LTX-2 (8n+1)</option>
              <option value="wan21">Wan 2.1 (4n+1, 16 fps)</option>
              <option value="wan22">Wan 2.2 (4n+1, 24 fps)</option>
              <option value="hunyuan_video">HunyuanVideo (4n+1)</option>
              <option value="framepack">FramePack (4n+1)</option>
              <option value="none">none (keep clips as they are)</option>
            </select>
          </label>
          <label class="block" x-show="exportForm.profile === 'cull-dataset' && (exportForm.kind === 'video' || exportForm.kind === 'video_ref')">
            <span class="text-xs text-slate-400">Shortest clip (frames)</span>
            <input x-model="exportForm.min_frames" type="number" min="1" placeholder="rule default"
                   class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 mt-1"/>
          </label>
          <label class="block" x-show="exportForm.profile === 'cull-dataset' && (exportForm.kind === 'video' || exportForm.kind === 'video_ref')">
            <span class="text-xs text-slate-400">Longest clip (frames)</span>
            <input x-model="exportForm.max_frames" type="number" min="1" placeholder="no limit"
                   class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 mt-1"/>
          </label>
"""

REPORT_HTML = r"""
        <div x-show="exportForm.report" x-cloak class="mt-3 bg-slate-900/70 border border-emerald-800/50 rounded p-3 text-xs">
          <div class="font-semibold text-emerald-200 mb-1">What was exported</div>
          <pre class="font-mono whitespace-pre-wrap" x-text="exportForm.report ? datasetReportText(exportForm.report) : ''"></pre>
        </div>
"""

PREP_HTML = r"""
      <div class="card rounded-xl p-5">
        <h2 class="text-lg font-semibold">Prepare a dataset</h2>
        <p class="text-xs text-slate-400 mt-1">Folders are paths on this machine. Files are copied in; the originals are only read. Pairs and references are matched by file name only and are never guessed.</p>
        <div class="grid md:grid-cols-2 gap-5 mt-4">
          <div class="space-y-2">
            <h3 class="text-sm font-medium">Re-caption sorted items</h3>
            <select x-model="prep.profile" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="Caption profile">
              <option value="">Choose a caption profile</option>
              <template x-for="p in captionProfiles" :key="'prep_' + p.id">
                <option :value="p.id" x-text="p.id + ' - ' + (p.label || p.style || '')"></option>
              </template>
            </select>
            <div class="flex flex-wrap items-center gap-3 text-sm">
              <input x-model="prep.limit" type="number" min="1" placeholder="limit (optional)" class="w-36 bg-slate-800 border border-slate-700 rounded px-2 py-1" aria-label="Limit"/>
              <label class="flex items-center gap-2"><input type="checkbox" x-model="prep.include_unreviewed"> Also replace unreviewed model captions</label>
            </div>
            <div class="flex gap-2">
              <button @click="prepRecaption(true)" :disabled="prep.busy || !prep.profile" class="px-3 py-1.5 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Preview</button>
              <button @click="prepRecaption(false)" :disabled="prep.busy || !prep.profile" class="px-3 py-1.5 text-xs bg-indigo-600 hover:bg-indigo-500 rounded disabled:opacity-50">Run with this job's vision worker</button>
            </div>
            <p class="text-xs text-slate-400">Captions you wrote or reviewed are never replaced.</p>
          </div>
          <div class="space-y-2">
            <h3 class="text-sm font-medium">Add edit pairs</h3>
            <input x-model="prep.pairTargets" placeholder="Folder of target (after) images" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="Targets folder"/>
            <input x-model="prep.pairControls" placeholder="Control (before) folders, one per line, control 1 first" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="Control folders"/>
            <button @click="prepIngest('pairs')" :disabled="prep.busy" class="px-3 py-1.5 text-xs bg-indigo-600 hover:bg-indigo-500 rounded disabled:opacity-50">Add pairs to the queue</button>
            <h3 class="text-sm font-medium pt-2">Add video reference sets</h3>
            <input x-model="prep.refTargets" placeholder="Folder of target videos" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="Target videos folder"/>
            <input x-model="prep.refDir" placeholder="References folder (one sub-folder per target name)" class="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="References folder"/>
            <button @click="prepIngest('refs')" :disabled="prep.busy" class="px-3 py-1.5 text-xs bg-indigo-600 hover:bg-indigo-500 rounded disabled:opacity-50">Add reference sets to the queue</button>
          </div>
        </div>
        <p class="text-sm mt-3" :class="prep.failed ? 'text-rose-300' : 'text-emerald-300'" x-show="prep.message" x-text="prep.message"></p>
      </div>
"""

AUDIO_TOOLS_HTML = r"""
      <div class="card rounded-xl p-5 space-y-3">
        <h2 class="text-lg font-semibold">Add and analyse audio</h2>
        <div class="flex flex-wrap items-center gap-2">
          <input x-model="prep.audioDir" placeholder="Folder of audio files on this machine" class="flex-1 min-w-[16rem] bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm" aria-label="Audio folder"/>
          <select x-model="prep.audioRole" class="bg-slate-800 border border-slate-700 rounded px-2 py-2 text-sm" aria-label="Kind of audio">
            <option value="music">Music</option>
            <option value="speech">Speech</option>
          </select>
          <button @click="prepIngest('audio')" :disabled="prep.busy" class="px-3 py-2 text-xs bg-indigo-600 hover:bg-indigo-500 rounded disabled:opacity-50">Add to this job</button>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-xs text-slate-400">Propose for every track still missing a value:</span>
          <button @click="prepAudioRun('analyze')" :disabled="prep.busy" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">BPM and key</button>
          <button @click="prepAudioRun('caption')" :disabled="prep.busy" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Description and tags</button>
          <button @click="prepAudioRun('lyrics')" :disabled="prep.busy" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Lyrics</button>
          <button @click="prepAudioRun('transcribe')" :disabled="prep.busy" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Speech transcripts</button>
          <button @click="prepAudioRun('speakers')" :disabled="prep.busy" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Check for other voices</button>
        </div>
        <p class="text-xs text-slate-400">Model steps use the GPU, refuse to start when it is busy, and only create proposals for you to review below. The voice check flags clips; it never confirms a clip has one speaker.</p>
        <p class="text-sm" :class="prep.failed ? 'text-rose-300' : 'text-emerald-300'" x-show="prep.message" x-text="prep.message"></p>
      </div>
"""

ALPINE_JS = r"""
    prep: { busy: false, message: '', failed: false, profile: '', limit: '',
            include_unreviewed: false, pairTargets: '', pairControls: '', refTargets: '',
            refDir: '', audioDir: '', audioRole: 'music' },
    _prepUrl(tail) { return '/api/jobs/' + encodeURIComponent(this.currentJob) + '/' + tail; },
    _prepSay(text, failed) { this.prep.message = text; this.prep.failed = !!failed; },
    _prepCounts(data) {
      return Object.entries(data || {}).filter(([, v]) => typeof v === 'number')
        .map(([k, v]) => k.replace(/_count$/, '').replace(/_/g, ' ') + ': ' + v).join(', ') || 'nothing to do';
    },
    async _prepPost(tail, body) {
      try {
        const r = await fetch(this._prepUrl(tail), { method: 'POST',
          headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.success) { this._prepSay(j.error || 'Request failed.', true); return null; }
        return j.data;
      } catch (e) { this._prepSay('Network error.', true); return null; }
    },
    async _prepWait(started) {
      for (;;) {
        await new Promise(res => setTimeout(res, 3000));
        const r = await fetch(this._prepUrl('runs/status?id=' + started.id));
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.success) { this._prepSay('Lost track of the run.', true); return; }
        if (j.data.state === 'done') { this._prepSay(started.label + ' finished - ' + this._prepCounts(j.data.result)); return; }
        if (j.data.state === 'error') { this._prepSay(j.data.message, true); return; }
        this._prepSay(started.label + ' is running...');
      }
    },
    async prepIngest(what) {
      const p = this.prep;
      const body = what === 'audio' ? { input_dir: p.audioDir, role: p.audioRole }
        : what === 'pairs' ? { targets_dir: p.pairTargets, control_dirs: p.pairControls.split(/\r?\n|;/).map(s => s.trim()).filter(Boolean) }
        : { targets_dir: p.refTargets, refs_dir: p.refDir };
      p.busy = true; this._prepSay('Working...');
      try {
        const data = await this._prepPost('ingest/' + what, body);
        if (data) { this._prepSay('Added - ' + this._prepCounts(data)); if (what === 'audio') await this.loadAudioReview(); }
      } finally { p.busy = false; }
    },
    async prepRecaption(dryRun) {
      const p = this.prep;
      if (!dryRun && !confirm('This sends each item to the job\'s vision worker and rewrites model-written captions. Captions you wrote or reviewed are kept. Continue?')) return;
      const body = { profile: p.profile, dry_run: dryRun, include_unreviewed: p.include_unreviewed };
      if (String(p.limit).trim()) body.limit = parseInt(p.limit, 10);
      p.busy = true; this._prepSay('Working...');
      try {
        const data = await this._prepPost('recaption', body);
        if (!data) return;
        if (dryRun) this._prepSay('Preview - ' + this._prepCounts(data));
        else await this._prepWait(data);
      } finally { p.busy = false; }
    },
    async prepAudioRun(step) {
      const p = this.prep;
      if (step !== 'analyze' && !confirm('This loads a model on the GPU for every track that needs it and can take a long time. It refuses to start if the GPU is busy. Continue?')) return;
      p.busy = true; this._prepSay('Starting...');
      try {
        const data = await this._prepPost('audio/run', { step, engine: this.audioReview.engine });
        if (data) { await this._prepWait(data); await this.loadAudioReview(); }
      } finally { p.busy = false; }
    },
    async loadDatasetReport(outDir) {
      const parts = String(outDir || '').split(/[\\/]/).filter(Boolean);
      if (parts.length && parts[parts.length - 1].toLowerCase().endsWith('.json')) parts.pop();
      const name = parts.pop();
      if (!name) return;
      const rule = this.exportForm.clip_rule && this.exportForm.clip_rule !== 'none' ? '&clip_rule=' + this.exportForm.clip_rule : '';
      try {
        const r = await fetch(this._prepUrl('export/report?name=' + encodeURIComponent(name) + rule));
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.success) this.exportForm.report = j.data;
      } catch (e) { /* the export itself succeeded; the report is optional */ }
    },
    datasetReportText(rep) {
      const list = (o) => Object.entries(o || {}).map(([k, v]) => k + ' x' + v).join(', ');
      const lines = [rep.kind + ': ' + rep.item_count + ' items (' + list(rep.splits) + ')'];
      if (rep.frames && rep.frames.measured_count) {
        lines.push('aspect ratios: ' + list(rep.frames.aspect_buckets));
        lines.push('resolutions: ' + list(rep.frames.resolutions));
      }
      if (rep.video && rep.video.frame_count) {
        const f = rep.video.frame_count;
        lines.push('frames: ' + f.min + '..' + f.max + ' (median ' + f.median + '), fps ' + Object.keys(rep.video.fps).join(', ') + ', with audio ' + rep.video.with_audio);
        if (rep.video.clip_rule) lines.push('clip rule ' + rep.video.clip_rule.id + ' (' + rep.video.clip_rule.grid + '): ' + rep.video.clip_rule.off_grid_count + ' off the grid');
      }
      if (rep.audio && rep.audio.duration_s) {
        const d = rep.audio.duration_s;
        lines.push('audio: ' + d.total + ' s total, ' + d.min + '..' + d.max + ' s, sample rates ' + Object.keys(rep.audio.sample_rates).join(', '));
      }
      const c = rep.captions;
      if (c && c.token_estimate) lines.push('caption tokens (estimate): ' + c.token_estimate.min + '..' + c.token_estimate.max + ', limit ' + (c.token_limit === null ? 'unknown' : c.token_limit) + ', ' + c.over_limit_count + ' over');
      lines.push('minimum item count: ' + rep.minimum_item_count_note);
      return lines.join('\n');
    },
"""

__all__ = ["bp", "CLIP_FIELDS_HTML", "REPORT_HTML", "PREP_HTML", "AUDIO_TOOLS_HTML",
           "ALPINE_JS"]
