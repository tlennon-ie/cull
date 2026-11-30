"""Dashboard surface for reviewing audio tracks (blueprint + UI fragments).

A person plays each track, edits its description / tags / transcript / lyrics,
sees which model or method produced every value, and accepts, rejects or
re-runs a proposal. Nothing here decides anything on its own: a model's answer
stays a proposal until someone accepts it, and a field nothing produced stays
empty.

The dashboard registers ``bp`` and splices ``SECTION_HTML`` / ``ALPINE_JS``
into its template; the logic lives in :mod:`dataset_ops`. Error responses carry
fixed text only - the detail goes to the server log.
"""
from __future__ import annotations

import mimetypes
import threading
import uuid
from typing import Any

from flask import Blueprint, jsonify, request, send_file

import dataset_ops
import job_config
from pipeline_logging import get_logger

logger = get_logger(__name__)
bp = Blueprint("audio_review", __name__)

_ROLES: tuple[str, ...] = ("music", "speech")
_ENGINES: tuple[str, ...] = ("qwen", "moss", "both")
_MAX_VALUE_CHARS = 20_000
_MAX_REDO_KEPT = 50
_ACTIVE: tuple[str, ...] = ("queued", "running")

# One model run at a time: the tools share one GPU and each refuses a busy card.
_redo_lock = threading.Lock()
_redo_jobs: dict[str, dict[str, Any]] = {}
_redo_guard = threading.Lock()


def _ok(data: Any, code: int = 200):
    return jsonify({"success": True, "data": data, "error": None}), code


def _fail(message: str, code: int, exc: BaseException | None = None):
    if exc is not None:
        logger.warning("%s: %s", message, exc)
    return jsonify({"success": False, "data": None, "error": message}), code


def _known(slug: str) -> bool:
    return bool(job_config.JOB_SLUG_RE.match(slug)) and job_config.get_job(slug) is not None


def _body() -> dict[str, Any] | None:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _text(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) and value else None


@bp.route("/api/jobs/<slug>/audio/tracks", methods=["GET"])
def audio_tracks(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    role = request.args.get("role") or None
    if role is not None and role not in _ROLES:
        return _fail("role must be music or speech", 400)
    try:
        return _ok(dataset_ops.audio_tracks(slug, role=role))
    except dataset_ops.DatasetOpError as exc:
        return _fail("could not read the audio library", 422, exc)
    except OSError as exc:
        return _fail("could not read the audio library", 500, exc)


@bp.route("/api/jobs/<slug>/audio/file", methods=["GET"])
def audio_file(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    try:
        path = dataset_ops.audio_track_path(slug, request.args.get("track") or "")
    except (dataset_ops.DatasetOpError, OSError, ValueError) as exc:
        return _fail("track not found", 404, exc)
    mime = mimetypes.guess_type(path.name)[0] or ""
    if not mime.startswith("audio/"):
        mime = "application/octet-stream"
    return send_file(path, mimetype=mime, conditional=True, max_age=0)


@bp.route("/api/jobs/<slug>/audio/decide", methods=["POST"])
def audio_decide(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body()
    if data is None:
        return _fail("expected a JSON object", 400)
    track, field = _text(data, "track"), _text(data, "field")
    decision = data.get("decision")
    value = data.get("value")
    if not track or not field or decision not in ("accept", "reject"):
        return _fail("track, field and decision (accept or reject) are required", 400)
    if value is not None and (not isinstance(value, str) or len(value) > _MAX_VALUE_CHARS):
        return _fail("value must be text of a reasonable length", 400)
    try:
        return _ok(dataset_ops.audio_decide(
            slug, track, field, decision, method=_text(data, "method"), edited_value=value))
    except (dataset_ops.DatasetOpError, ValueError) as exc:
        return _fail("could not apply that decision (no such proposal, or the value "
                     "is empty or not valid for this field)", 422, exc)
    except OSError as exc:
        return _fail("could not save the decision", 500, exc)


@bp.route("/api/jobs/<slug>/audio/field", methods=["POST"])
def audio_field(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body()
    if data is None:
        return _fail("expected a JSON object", 400)
    track, field = _text(data, "track"), _text(data, "field")
    value = data.get("value", "")
    if not track or not field:
        return _fail("track and field are required", 400)
    if not isinstance(value, str) or len(value) > _MAX_VALUE_CHARS:
        return _fail("value must be text of a reasonable length", 400)
    try:
        return _ok(dataset_ops.audio_set_field(slug, track, field, value))
    except (dataset_ops.DatasetOpError, ValueError) as exc:
        return _fail("could not save that value (unknown track or field, or the value "
                     "is not valid for this field)", 422, exc)
    except OSError as exc:
        return _fail("could not save the value", 500, exc)


def _redo_set(job_id: str, **fields: Any) -> None:
    """Update a known run (never recreates one); forget old finished runs."""
    with _redo_guard:
        if job_id not in _redo_jobs:
            return
        _redo_jobs[job_id] = {**_redo_jobs[job_id], **fields}
        finished = [k for k, v in _redo_jobs.items() if v.get("state") not in _ACTIVE]
        for stale in finished[:-_MAX_REDO_KEPT]:
            del _redo_jobs[stale]


def _redo_start(job_id: str, **fields: Any) -> bool:
    """Register a run unless one is already queued or running (one GPU)."""
    with _redo_guard:
        if any(v.get("state") in _ACTIVE for v in _redo_jobs.values()):
            return False
        _redo_jobs[job_id] = {"state": "queued", "message": "", **fields}
        return True


def _redo_message(exc: BaseException) -> str:
    """A fixed, client-safe reason for a failed run (detail is logged)."""
    text = str(exc).lower()
    if "gpu" in text or "vram" in text:
        return "The GPU is busy or has too little free memory. Nothing was changed."
    if "not configured" in text or "not set" in text or "cull_audio_" in text:
        return "The model for this field is not configured. Run 'cull audio env-check'."
    return "The run failed. Nothing was changed; see the server log and 'cull audio env-check'."


def _run_redo(job_id: str, slug: str, track: str, field: str, engine: str,
              separate: bool) -> None:
    try:
        with _redo_lock:
            _redo_set(job_id, state="running")
            report = dataset_ops.audio_redo(slug, track, field, engine=engine,
                                            separate=separate)
        failed = [f for v in report.values() if isinstance(v, dict) for f in v.get("failed", [])]
        failed += report.get("failed", []) if isinstance(report.get("failed"), list) else []
        if failed:
            logger.warning("audio redo %s/%s %s failed: %s", slug, track, field, failed)
            _redo_set(job_id, state="error", message=_redo_message(ValueError(str(failed))))
        else:
            _redo_set(job_id, state="done", message="A new proposal is ready to review.")
    except Exception as exc:  # noqa: BLE001 - a worker thread must always record its outcome
        logger.warning("audio redo %s/%s %s failed: %s", slug, track, field, exc)
        _redo_set(job_id, state="error", message=_redo_message(exc))


@bp.route("/api/jobs/<slug>/audio/redo", methods=["POST"])
def audio_redo(slug: str):
    if not _known(slug):
        return _fail("unknown job", 404)
    data = _body()
    if data is None:
        return _fail("expected a JSON object", 400)
    track, field = _text(data, "track"), _text(data, "field")
    engine = data.get("engine") or "qwen"
    if not track or not field or engine not in _ENGINES:
        return _fail("track and field are required; engine is qwen, moss or both", 400)
    try:
        dataset_ops.audio_track_path(slug, track)
    except (dataset_ops.DatasetOpError, OSError, ValueError) as exc:
        return _fail("track not found", 404, exc)
    job_id = uuid.uuid4().hex
    if not _redo_start(job_id, slug=slug, track=track, field=field):
        return _fail("another run is in progress; wait for it to finish", 429)
    threading.Thread(
        target=_run_redo, name=f"audio-redo-{job_id[:8]}", daemon=True,
        args=(job_id, slug, track, field, str(engine), data.get("separate") is True),
    ).start()
    return _ok({"id": job_id, "state": "queued"}, 202)


@bp.route("/api/jobs/<slug>/audio/redo/status", methods=["GET"])
def audio_redo_status(slug: str):
    with _redo_guard:
        entry = dict(_redo_jobs.get(request.args.get("id") or "", {}))
    if not entry or entry.get("slug") != slug:
        return _fail("unknown run", 404)
    return _ok({k: entry.get(k) for k in ("state", "message", "track", "field")})


# ── UI fragments (spliced into the dashboard template; no Jinja syntax) ────────

TAB_JS = ("{id:'audio',        label:'Audio',       hint:'Play, edit and approve what "
          "the audio models proposed'},")

SECTION_HTML = r"""
    <!-- AUDIO REVIEW: play each track, edit values, decide on proposals. -->
    <section x-show="view === 'job' && active === 'audio'" class="space-y-4">
<!--AUDIO_TOOLS_CARD-->
      <div class="card rounded-xl p-5">
        <div class="flex flex-wrap items-center gap-3">
          <h2 class="text-lg font-semibold">Audio review</h2>
          <select x-model="audioReview.role" @change="loadAudioReview()" class="bg-slate-800 border border-slate-700 rounded px-2 py-1 text-sm" aria-label="Filter by kind">
            <option value="">Music and speech</option>
            <option value="music">Music</option>
            <option value="speech">Speech</option>
          </select>
          <label class="flex items-center gap-2 text-sm text-slate-300">
            <input type="checkbox" x-model="audioReview.openOnly"> Only tracks with proposals waiting
          </label>
          <button @click="loadAudioReview()" class="px-2.5 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded">Refresh</button>
          <span class="text-xs text-slate-400 ml-auto" x-text="audioReview.tracks.length + ' tracks, ' + audioReview.open + ' proposals waiting'"></span>
        </div>
        <p class="text-xs text-slate-400 mt-2">A model's answer is only a proposal until you accept it. BPM may be half or double the real tempo, key is an estimate, and tags or lyrics can be wrong. A field nothing produced stays empty.</p>
        <p class="text-sm text-amber-300 mt-2" x-show="audioReview.error" x-text="audioReview.error"></p>
        <p class="text-sm text-slate-400 mt-2" x-show="!audioReview.loading && !audioReview.error && audioReview.tracks.length === 0">No audio in this job yet. Add some with <code>cull audio ingest</code>.</p>
      </div>
      <template x-for="t in audioReviewVisible()" :key="t.track">
        <article class="card rounded-xl p-5 space-y-3">
          <header class="flex flex-wrap items-center gap-3">
            <h3 class="font-medium break-all" x-text="t.track"></h3>
            <span class="text-[11px] uppercase tracking-wide px-2 py-0.5 rounded bg-slate-700" x-text="t.role"></span>
            <template x-for="flag in t.quality_flags" :key="flag">
              <span class="text-[11px] px-2 py-0.5 rounded bg-amber-900/60 text-amber-200" x-text="flag"></span>
            </template>
            <audio controls preload="none" class="ml-auto h-8 max-w-full" :src="audioReviewSrc(t)"></audio>
          </header>
          <template x-for="f in audioReviewFields(t)" :key="f">
            <div class="border-t border-slate-700/60 pt-3">
              <div class="flex flex-wrap items-center gap-2 mb-1">
                <label class="text-sm font-medium capitalize" :for="'ar-' + t.track + f" x-text="f"></label>
                <span class="text-[11px] px-2 py-0.5 rounded"
                      :class="t.sources[f] ? 'bg-indigo-900/60 text-indigo-200' : 'bg-slate-800 text-slate-400'"
                      x-text="t.sources[f] ? 'from: ' + t.sources[f] : 'empty - nothing produced this'"></span>
                <button @click="audioReviewSave(t, f)" class="ml-auto px-2 py-1 text-xs bg-indigo-600 hover:bg-indigo-500 rounded">Save my edit</button>
                <button @click="audioReviewRedo(t, f)" :disabled="audioReview.busy" class="px-2 py-1 text-xs bg-slate-700 hover:bg-slate-600 rounded disabled:opacity-50">Redo</button>
                <select x-show="f === 'lyrics'" x-model="audioReview.engine" class="bg-slate-800 border border-slate-700 rounded px-1 py-1 text-xs" aria-label="Lyrics model">
                  <option value="qwen">ASR model</option>
                  <option value="moss">Music model</option>
                  <option value="both">Both, to compare</option>
                </select>
              </div>
              <textarea :id="'ar-' + t.track + f" x-model="t.edit[f]" :rows="(f === 'lyrics' || f === 'transcript') ? 5 : (f === 'description' ? 3 : 1)"
                        class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-sm font-mono focus:border-indigo-400 focus:outline-none"></textarea>
              <template x-for="p in (t.proposals[f] || [])" :key="p.method">
                <div class="mt-2 rounded border border-emerald-800/60 bg-emerald-950/30 p-2">
                  <div class="flex flex-wrap items-center gap-2 text-[11px] text-emerald-200 mb-1">
                    <span>Proposed by <strong x-text="p.method"></strong></span>
                    <span x-show="p.model" x-text="'model: ' + p.model"></span>
                    <span class="text-amber-200" x-show="p.note" x-text="p.note"></span>
                    <button @click="audioReviewDecide(t, f, p, 'accept')" class="ml-auto px-2 py-1 text-xs bg-emerald-600 hover:bg-emerald-500 rounded text-white">Accept</button>
                    <button @click="audioReviewDecide(t, f, p, 'reject')" class="px-2 py-1 text-xs bg-rose-700 hover:bg-rose-600 rounded text-white">Reject</button>
                  </div>
                  <textarea x-model="p.draft" :rows="(f === 'lyrics' || f === 'transcript') ? 5 : 2" :aria-label="'Proposed ' + f + ' from ' + p.method"
                            class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-sm font-mono focus:border-emerald-400 focus:outline-none"></textarea>
                </div>
              </template>
            </div>
          </template>
        </article>
      </template>
    </section>
"""

ALPINE_JS = r"""
    audioReview: { tracks: [], open: 0, role: '', openOnly: false, loading: false,
                   error: '', busy: false, engine: 'qwen' },
    _audioReviewUrl(tail) {
      return '/api/jobs/' + encodeURIComponent(this.currentJob) + '/audio/' + tail;
    },
    audioReviewSrc(t) { return this._audioReviewUrl('file?track=' + encodeURIComponent(t.track)); },
    audioReviewFields(t) {
      return t.role === 'speech' ? ['transcript'] : ['description', 'tags', 'lyrics', 'bpm', 'keyscale'];
    },
    audioReviewVisible() {
      const rows = this.audioReview.tracks;
      return this.audioReview.openOnly ? rows.filter(t => Object.keys(t.proposals).length) : rows;
    },
    async loadAudioReview() {
      if (!this.currentJob) return;
      const st = this.audioReview;
      st.loading = true; st.error = '';
      try {
        const r = await fetch(this._audioReviewUrl('tracks' + (st.role ? '?role=' + st.role : '')));
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.success) { st.error = j.error || 'Could not load the audio library.'; return; }
        st.tracks = j.data.tracks.map(t => {
          const edit = {};
          for (const [k, v] of Object.entries(t.values)) edit[k] = (v === null || v === undefined) ? '' : String(v);
          for (const list of Object.values(t.proposals)) for (const p of list) p.draft = (p.value === null || p.value === undefined) ? '' : String(p.value);
          return Object.assign(t, { edit });
        });
        st.open = j.data.open_count;
      } catch (e) { st.error = 'Could not load the audio library.'; }
      finally { st.loading = false; }
    },
    async _audioReviewPost(tail, body) {
      const r = await fetch(this._audioReviewUrl(tail), { method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.success) { this.notify(j.error || 'Request failed.', 'error'); return null; }
      return j.data;
    },
    async audioReviewSave(t, f) {
      const done = await this._audioReviewPost('field', { track: t.track, field: f, value: t.edit[f] || '' });
      if (done) { this.notify(t.edit[f] ? 'Saved as your edit.' : 'Cleared.', 'success'); await this.loadAudioReview(); }
    },
    async audioReviewDecide(t, f, p, decision) {
      const body = { track: t.track, field: f, decision, method: p.method };
      if (decision === 'accept') body.value = p.draft;
      const done = await this._audioReviewPost('decide', body);
      if (done) { this.notify(decision === 'accept' ? 'Accepted.' : 'Rejected.', 'success'); await this.loadAudioReview(); }
    },
    async audioReviewRedo(t, f) {
      const st = this.audioReview;
      const analysis = f === 'bpm' || f === 'keyscale';
      if (!analysis && !confirm('This loads a model on the GPU and can take a few minutes. It refuses to start if the GPU is busy. Continue?')) return;
      st.busy = true;
      try {
        const started = await this._audioReviewPost('redo', { track: t.track, field: f, engine: st.engine });
        if (!started) return;
        this.notify('Running - a new proposal will appear when it finishes.', 'info');
        for (;;) {
          await new Promise(res => setTimeout(res, 3000));
          const r = await fetch(this._audioReviewUrl('redo/status?id=' + started.id));
          const j = await r.json().catch(() => ({}));
          if (!r.ok || !j.success) { this.notify('Lost track of the run.', 'error'); break; }
          if (j.data.state === 'done') { this.notify(j.data.message, 'success'); break; }
          if (j.data.state === 'error') { this.notify(j.data.message, 'error', 12000); break; }
        }
        await this.loadAudioReview();
      } finally { st.busy = false; }
    },
"""

__all__ = ["bp", "TAB_JS", "SECTION_HTML", "ALPINE_JS"]
