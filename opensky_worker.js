// Aircraft states as a live source: this worker reads the local OpenSky relay (relay/opensky_relay.py), which polls
// OpenSky's REST API for one box, turns each state into a 12-number feature vector and serves the samples with CORS
// (OpenSky itself does not allow cross-origin reads, so this source cannot run without that one local process).
// It speaks the text worker's protocol (start, batch, stop; frames, stats, backfilled) so the page treats it like the
// other sources: the backfill pages through what the relay holds from the cursor, then it polls for new samples.
let relay = 'http://127.0.0.1:8790', running = false, timer = null, lastUs = 0, liveStartUs = 0, cursorUs = 0, backfilling = false;
const stats = { events: 0, post_creates: 0, kept: 0, embedded: 0, embed_ms: 0, batches: 0, not_english: 0, too_short: 0, link_only: 0, duplicate: 0, polls: 0 };
const log = (msg) => postMessage({ type: 'log', msg });

// One request: the relay's frame (u32 JSON length, JSON header, float32 vectors) for samples at or after `since`.
async function fetchFrame(since, limit = 2048) {
  const t0 = performance.now(), buf = await (await fetch(`${relay}/samples?since=${since}&limit=${limit}`, { cache: 'no-store' })).arrayBuffer();
  const len = new DataView(buf).getUint32(0, true), hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
  const vecs = new Float32Array(buf.slice(4 + len)); return { hdr, vecs, ms: performance.now() - t0 };
}
function emit(f, pendingAfter) {
  const n = f.hdr.n; stats.events += n; stats.post_creates += n; stats.kept += n; stats.embedded += n; stats.embed_ms += f.ms; stats.batches++;
  lastUs = f.hdr.posts[n - 1].time_us;
  if (backfilling && lastUs >= liveStartUs) { backfilling = false; postMessage({ type: 'backfilled', liveStartUs, cursorUs }); }
  const hdr = { n, dim: f.hdr.dim, model: f.hdr.model, encoder: f.hdr.encoder, source: 'relay', stream: 'opensky', device: 'relay', embed_ms: f.ms, posts: f.hdr.posts, cursorUs, liveStartUs, pendingAfter, backfilling };
  postMessage({ type: 'frame', hdr, vecs: f.vecs }, [f.vecs.buffer]);
}
async function backfill() {
  let since = cursorUs;
  while (running) {
    const f = await fetchFrame(since); if (!f.hdr.n) break;
    const more = f.hdr.posts[f.hdr.n - 1].time_us < f.hdr.latest_us; emit(f, more ? 1 : 0); since = lastUs + 1;
    if (!more) break;
  }
  if (backfilling) { backfilling = false; postMessage({ type: 'backfilled', liveStartUs, cursorUs }); }
  log(`backfill complete: ${stats.kept} samples`);
}
async function poll() {
  if (!running) return;
  try { stats.polls++; for (;;) { const f = await fetchFrame(lastUs + 1); if (!f.hdr.n) break; emit(f, 0); if (f.hdr.n < 2048) break; } }
  catch (e) { log('relay poll failed: ' + (e.message || e)); }
  postMessage({ type: 'stats', stats: { ...stats, pending: 0 } });
}
onmessage = async (ev) => {
  const m = ev.data;
  if (m.type === 'start') {
    if (m.relay) relay = m.relay; cursorUs = m.cursorUs || 0; liveStartUs = m.liveStartUs || Date.now() * 1000; backfilling = m.backfillMinutes > 0;
    try {
      const info = await (await fetch(`${relay}/info`, { cache: 'no-store' })).json();
      postMessage({ type: 'ready', model: info.model, hf: info.model, device: 'relay', loadMs: 0, cursorUs, liveStartUs, stream: 'opensky' });
      running = true; if (backfilling) await backfill(); else lastUs = info.latest_us;
      timer = setInterval(poll, 5000);   // the relay itself polls OpenSky once a minute (anonymous credits); 5 s keeps the page's lag small
    } catch (e) { postMessage({ type: 'error', msg: `the OpenSky relay at ${relay} did not answer (${e.message || e})` }); }
  } else if (m.type === 'stop') { running = false; clearInterval(timer); timer = null; postMessage({ type: 'stopped' }); }
};
