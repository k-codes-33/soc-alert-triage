"""Single-page demo UI served at '/'. All server data is inserted with textContent (no innerHTML)."""

LANDING_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOC Alert Triage - live demo</title>
<style>
:root{--bg:#fff;--fg:#1b1f24;--mut:#5d6570;--card:#f4f6f8;--bd:#d9dee4;--crit:#b3261e;--low:#2e7d32;--acc:#1d4ed8;--accfg:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--fg:#e6e9ed;--mut:#9aa3ad;--card:#171c23;--bd:#2a313b;--crit:#ff7b72;--low:#6fd08c;--acc:#6b9bff;--accfg:#0b1020}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:940px;margin:0 auto;padding:28px 16px 56px}
h1{font-size:26px;margin:0 0 4px}
p.sub{margin:0 0 18px;color:var(--mut)}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 16px;margin:14px 0}
.card h2{font-size:14px;margin:0 0 6px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut)}
button{font:inherit;border-radius:8px;padding:9px 16px;border:1px solid var(--bd);background:var(--card);color:var(--fg);cursor:pointer}
button.primary{background:var(--acc);color:var(--accfg);border-color:var(--acc);font-weight:600}
button:disabled{opacity:.5;cursor:not-allowed}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:12px 0}
.wrap{overflow-x:auto;border:1px solid var(--bd);border-radius:10px}
table{border-collapse:collapse;width:100%;min-width:640px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--bd);vertical-align:top}
th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);background:var(--card)}
tr:last-child td{border-bottom:0}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid currentColor}
.critical,.high{color:var(--crit)} .low{color:var(--low)}
.bar{height:6px;border-radius:3px;background:var(--bd);margin-top:4px;min-width:70px}
.bar i{display:block;height:100%;border-radius:3px;background:var(--acc)}
.warn{border-color:var(--crit);color:var(--crit)}
small,.note{color:var(--mut);font-size:13px}
a{color:var(--acc)}
</style></head><body><main>
<h1>SOC Alert Triage</h1>
<p class="sub">A machine-learning model ranks network-security alerts so analysts see the likely attacks first.</p>

<div id="synth" class="card warn" hidden><b>Synthetic demo model.</b> These scores are not real results.</div>

<div class="card"><h2>Try it</h2>
Press <b>Run triage</b>. The sample alerts are real network flows from CIC-IDS2017. Their true labels stay
hidden until you reveal them, so you can judge the ranking yourself.
<div class="row">
<button id="run" class="primary" disabled>Run triage</button>
<button id="reveal" disabled>Reveal true labels</button>
<span id="status" class="note">Loading...</span>
</div>
<div id="err" class="note" style="color:var(--crit)"></div>
</div>

<div class="wrap"><table>
<thead><tr><th>Rank</th><th>Alert</th><th>Score</th><th>Priority</th><th>Most unusual signals</th><th>True label</th></tr></thead>
<tbody id="rows"><tr><td colspan="6" class="note">No results yet.</td></tr></tbody>
</table></div>
<p id="meta" class="note"></p>

<div class="card"><h2>How good is it?</h2>
<div id="perf">Loading model details...</div>
<p class="note" style="margin-bottom:0">Scores rank alerts; they are not probabilities. "Most unusual signals" shows which
inputs sit furthest from typical benign traffic, not the model's internal reasoning.
<span id="repo"></span> <a href="/docs">API docs</a>.</p>
</div>
</main>
<script>
const $ = id => document.getElementById(id);
let samples = null, results = null, revealed = false;
const pct = x => (100 * x).toFixed(1) + '%';

function td(text, cls) {
  const c = document.createElement('td');
  c.textContent = text;
  if (cls) c.className = cls;
  return c;
}

function render() {
  const body = $('rows');
  body.replaceChildren();
  for (const r of results.results) {
    const tr = document.createElement('tr');
    tr.appendChild(td(r.rank));
    tr.appendChild(td(r.alert_id));
    const sc = document.createElement('td');
    sc.textContent = r.score.toFixed(3);
    const bar = document.createElement('div'); bar.className = 'bar';
    const fill = document.createElement('i'); fill.style.width = (r.score * 100) + '%';
    bar.appendChild(fill); sc.appendChild(bar); tr.appendChild(sc);
    const pr = document.createElement('td');
    const pill = document.createElement('span');
    pill.className = 'pill ' + r.priority; pill.textContent = r.priority;
    pr.appendChild(pill); tr.appendChild(pr);
    tr.appendChild(td(r.reasons.map(x => x.feature + ' (' + x.deviation_iqr + 'x ' + x.direction + ' normal)').join(', ')));
    tr.appendChild(td(revealed ? ((samples.truth || {})[r.alert_id] || 'n/a') : '?'));
    body.appendChild(tr);
  }
  let meta = 'Model: ' + results.model + ' | trained on: ' + results.data_source;
  if (results.ignored_features.length) meta += ' | inputs this model ignores: ' + results.ignored_features.join(', ');
  $('meta').textContent = meta;
  $('reveal').disabled = !Object.keys(samples.truth || {}).length;
}

async function run() {
  $('run').disabled = true; $('err').textContent = '';
  try {
    const r = await fetch('/triage', {method: 'POST', headers: {'content-type': 'application/json'},
                                      body: JSON.stringify({alerts: samples.alerts})});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    results = await r.json(); render();
  } catch (e) { $('err').textContent = 'Request failed: ' + e.message; }
  $('run').disabled = false;
}

async function init() {
  try {
    const [h, s, m] = await Promise.all(['/health', '/samples', '/model-info'].map(u => fetch(u).then(r => r.json())));
    samples = s;
    $('status').textContent = h.model_loaded ? s.alerts.length + ' sample alerts ready (' + s.source + ').' : 'Model not loaded.';
    $('run').disabled = !h.model_loaded;
    if (m.available) {
      if (m.data_source === 'synthetic') $('synth').hidden = false;
      const parts = ['On held-out test data (attacks are ' + pct(m.attack_prevalence) + ' of traffic): recall ' + pct(m.recall) +
        ', precision ' + pct(m.precision) + ', false-positive rate ' + pct(m.false_positive_rate) + '.'];
      if (m.unseen_recall_avg !== null) parts.push('On attack types never seen in training, average recall is ' + pct(m.unseen_recall_avg) + '.');
      $('perf').textContent = parts.join(' ');
    } else { $('perf').textContent = 'Model metrics are not available.'; }
    if (m.repo_url) { const a = document.createElement('a'); a.href = m.repo_url; a.textContent = 'Source code and full results'; $('repo').appendChild(a); }
  } catch (e) { $('status').textContent = 'Could not reach the API.'; }
}
$('run').addEventListener('click', run);
$('reveal').addEventListener('click', () => { revealed = !revealed; $('reveal').textContent = revealed ? 'Hide true labels' : 'Reveal true labels'; if (results) render(); });
init();
</script></body></html>
"""
