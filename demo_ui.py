"""Local demo UI for the AI-generated-text detection project.

Additive demo only: it does NOT modify the experiment code, settings, data or
results.  It trains the project's TF-IDF + Logistic Regression baseline (seed 0,
same train split and 1%-FPR threshold as src/experiments.py + src/evaluate.py)
and serves a small web page on http://127.0.0.1:7860.

    .venv\\Scripts\\python.exe demo_ui.py
    .venv\\Scripts\\python.exe demo_ui.py --check   # train + sanity check, no server
    .venv\\Scripts\\python.exe demo_ui.py --profile gpu4   # use another run's results
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data import clean  # noqa: E402  (same preprocessing as the experiments)
from metrics import threshold_at_fpr  # noqa: E402

# Set by use_profile() from --profile (default gpu8, the profile of the reported run)
PROFILE = DATA = RESULTS = PREDS = FIGURES = None


def use_profile(profile):
    global PROFILE, DATA, RESULTS, PREDS, FIGURES
    PROFILE = profile
    DATA = ROOT / "data" / profile / "processed" / "dataset.csv"
    RESULTS = ROOT / "results" / profile
    PREDS = RESULTS / "preds"
    FIGURES = RESULTS / "figures"
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found: run 2_RUN.bat (or run_all.py --profile {profile}) first.")

NAMES = {
    "perplexity": "GPT-2 perplexity (zero-shot)",
    "style_lr": "Stylometric LR",
    "tfidf": "TF-IDF + LR",
    "roberta": "RoBERTa",
    "roberta_style": "RoBERTa + style",
    "roberta_style_l2": "RoBERTa + style + L2",
    "proposed": "Proposed (+ Group DRO)",
}


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


class Demo:
    def __init__(self):
        from transformers import AutoTokenizer

        self.df = pd.read_csv(DATA)
        self.tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
        # the run's crop length, so pasted text is cropped like the training text
        log_path = RESULTS / "data_log.json"
        self.log = json.loads(log_path.read_text()) if log_path.exists() else {}
        self.max_len = int(self.log.get("max_len", 512))

        # Exactly the seed-0 classic run: train on all non-L2 train rows,
        # bootstrap-resampled with rng seed 0 (see src/experiments.py).
        tr = np.flatnonzero((self.df.split == "train") & (self.df.group != "l2"))
        tr = np.random.default_rng(0).choice(tr, len(tr))
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=10, max_iter=2000)
        X = self.vec.fit_transform(self.df.text.to_numpy()[tr])
        self.clf.fit(X, self.df.label.to_numpy()[tr])

        val = np.flatnonzero((self.df.split == "val") & (self.df.group == "native"))
        self.threshold = float(threshold_at_fpr(
            self.clf.decision_function(self.vec.transform(self.df.text.to_numpy()[val])), 0.01))

        # Saved scores of the actual RoBERTa / Proposed models (seed 0), used
        # only to show their verdict on test-set examples.
        self.saved, self.saved_threshold = {}, {}
        for method in ("roberta", "proposed"):
            path = PREDS / f"{method}__none__s0.csv"
            if path.exists():
                s = pd.read_csv(path).set_index("id")["score"]
                self.saved[method] = s
                self.saved_threshold[method] = float(threshold_at_fpr(s.loc[self.df.id[val]].to_numpy(), 0.01))

        # Sanity check: our live model should reproduce the saved seed-0 scores.
        self.sanity = None
        saved_path = PREDS / "tfidf__none__s0.csv"
        if saved_path.exists():
            saved = pd.read_csv(saved_path).set_index("id")["score"]
            test = np.flatnonzero(self.df.split == "test")
            ours = self.clf.decision_function(self.vec.transform(self.df.text.to_numpy()[test]))
            self.sanity = float(np.max(np.abs(ours - saved.loc[self.df.id.to_numpy()[test]].to_numpy())))

    def crop(self, text):
        enc = self.tok(text, add_special_tokens=False, truncation=True,
                       max_length=self.max_len - 2, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        return text[:off[-1][1]] if off else ""

    def predict(self, raw):
        text = self.crop(clean(raw))
        if len(text.split()) < 10:
            raise ValueError("Please enter at least 10 words.")
        score = float(self.clf.decision_function(self.vec.transform([text]))[0])
        return {
            "score": score,
            "probability": sigmoid(score),
            "threshold": self.threshold,
            "verdict": "AI-generated" if score > self.threshold else "Human-written",
            "words": len(text.split()),
            "signals": self.explain(text),
            "cropped": len(text) < len(clean(raw)),
        }

    def explain(self, text, k=8):
        X = self.vec.transform([text])
        nz = X.nonzero()[1]
        if len(nz) == 0:
            return []
        vals = X[0, nz].toarray().ravel()
        coef = self.clf.coef_[0][nz]
        contrib = vals * coef
        order = np.argsort(-np.abs(contrib))[:k]
        names = self.vec.get_feature_names_out()
        return [{"term": str(names[nz[i]]), "weight": float(contrib[i])} for i in order]

    def sample(self, kind):
        group = "ai" if kind == "ai" else "native"
        pool = self.df[(self.df.split == "test") & (self.df.group == group)]
        row = pool.sample(1).iloc[0]
        out = self.predict(row.text)
        out.update(id=int(row.id), text=row.text,
                   true_label="AI-generated" if group == "ai" else "Human-written (native)")
        out["saved"] = []
        for method, scores in self.saved.items():
            if row.id in scores.index:
                score = float(scores.loc[row.id])
                thr = self.saved_threshold[method]
                out["saved"].append({
                    "method": NAMES[method], "score": score, "threshold": thr,
                    "verdict": "AI-generated" if score > thr else "Human-written",
                })
        return out

    def page(self):
        seeds = len(list(PREDS.glob("tfidf__none__s*.csv")))
        badge = f"profile: {PROFILE} &middot; {seeds} seeds &middot; {len(self.df):,} essays"
        return (HTML.replace("__BADGE__", badge).replace("__PROFILE__", PROFILE)
                .replace("__MAXTOK__", str(self.max_len - 2)))

    def results(self):
        e1 = pd.read_csv(RESULTS / "e1_e3_per_seed.csv")
        e2 = pd.read_csv(RESULTS / "e2_per_run.csv")
        bias = pd.read_csv(RESULTS / "e3_bias.csv")

        e1_rows = []
        for m, d in e1.groupby("method", sort=False):
            e1_rows.append({
                "method": NAMES.get(m, m),
                "f1": [d.f1.mean() * 100, d.f1.std() * 100],
                "auroc": [d.auroc.mean() * 100, d.auroc.std() * 100],
                "tpr": [d.tpr_at_1fpr.mean() * 100, d.tpr_at_1fpr.std() * 100],
            })

        cols = ["auroc_seen", "auroc_unseen", "auroc_drop",
                "tpr_seen", "tpr_unseen", "tpr_drop"]
        per = e2.groupby(["method", "seed"], sort=False)[cols].mean().reset_index()
        e2_rows = []
        for m, d in per.groupby("method", sort=False):
            row = {"method": NAMES.get(m, m)}
            for c in cols:
                row[c] = [d[c].mean() * 100, d[c].std() * 100]
            e2_rows.append(row)

        bias_rows = []
        for _, r in bias[bias.threshold == "1%"].iterrows():
            bias_rows.append({
                "method": NAMES.get(r.method, r.method),
                "scope": r.scope,
                "n": f"{int(r.n_l2)} / {int(r.n_native)}",
                "l2": r.fpr_l2 * 100,
                "native": r.fpr_native * 100,
                "gap": r.gap * 100,
                "ci": [r.ci_low * 100, r.ci_high * 100],
            })

        figures = [
            ("e3_fpr.png", "False-positive rate: native vs L2 essays"),
            ("e2_seen_unseen.png", "Seen vs unseen generator families"),
            ("e2_heatmap.png", "Unseen-family TPR by generator"),
            ("e3_proficiency.png", "L2 FPR by ELLIPSE proficiency"),
        ]
        figures = [{"file": f, "caption": c} for f, c in figures if (FIGURES / f).exists()]
        return {"e1": e1_rows, "e2": e2_rows, "bias": bias_rows,
                "dataset": self.log.get("final", {}), "figures": figures,
                "profile": PROFILE}


DEMO = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            return self.send(200, DEMO.page(), "text/html; charset=utf-8")
        if url.path == "/api/results":
            return self.send(200, json.dumps(DEMO.results()))
        if url.path == "/api/sample":
            kind = parse_qs(url.query).get("kind", ["ai"])[0]
            try:
                return self.send(200, json.dumps(DEMO.sample(kind)))
            except Exception as exc:
                return self.send(400, json.dumps({"error": str(exc)}))
        if url.path.startswith("/figures/"):
            name = Path(url.path).name
            file = FIGURES / name
            if file.exists() and file.suffix.lower() == ".png":
                return self.send(200, file.read_bytes(), "image/png")
        return self.send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send(404, json.dumps({"error": "not found"}))
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            return self.send(200, json.dumps(DEMO.predict(payload.get("text", ""))))
        except Exception as exc:
            return self.send(400, json.dumps({"error": str(exc)}))


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Text Detector - Demo</title>
<style>
:root{--ink:#17202a;--muted:#64748b;--line:#e2e8f0;--bg:#f4f7fb;--card:#fff;
--blue:#2563eb;--blue2:#1e40af;--ai:#dc2626;--human:#059669;--soft:#eff6ff}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;
background:var(--bg);color:var(--ink)}
header{background:linear-gradient(120deg,#0f172a,#1e3a8a 60%,#2563eb);color:#fff;
padding:26px 0 22px}
.wrap{max-width:1080px;margin:0 auto;padding:0 22px}
header h1{margin:0;font-size:26px;letter-spacing:-.02em}
header p{margin:6px 0 0;color:#cbd5e1;font-size:14px;max-width:760px;line-height:1.5}
.badge{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);
border-radius:999px;padding:3px 10px;font-size:12px;margin-top:12px}
nav{display:flex;gap:6px;margin:22px 0 0}
nav button{border:0;background:transparent;color:#cbd5e1;font:inherit;font-weight:600;
padding:10px 14px;border-radius:9px;cursor:pointer}
nav button.on{background:#fff;color:#0f172a}
main{padding:24px 0 50px}
.grid{display:grid;grid-template-columns:1.05fr .95fr;gap:20px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;
box-shadow:0 8px 24px rgba(15,23,42,.05);padding:20px}
.card h2{margin:0 0 6px;font-size:16px}
.hint{color:var(--muted);font-size:13px;line-height:1.5;margin:0 0 14px}
textarea{width:100%;min-height:270px;resize:vertical;border:1px solid var(--line);
border-radius:11px;padding:14px;font:inherit;font-size:14px;line-height:1.55;outline:none}
textarea:focus{border-color:var(--blue);box-shadow:0 0 0 3px #dbeafe}
.row{display:flex;gap:9px;flex-wrap:wrap;margin-top:12px}
button.btn{border:0;border-radius:10px;padding:10px 15px;font:inherit;font-weight:600;
cursor:pointer;background:var(--blue);color:#fff}
button.btn:hover{background:var(--blue2)}
button.ghost{background:var(--soft);color:var(--blue2)}
button.ghost:hover{background:#dbeafe}
button.mini{background:#f1f5f9;color:#334155;padding:8px 12px;font-size:13px}
.verdict{font-size:27px;font-weight:800;letter-spacing:-.02em;margin:2px 0 4px}
.verdict.ai{color:var(--ai)} .verdict.human{color:var(--human)}
.scoreline{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);
margin-top:16px}
.scoreline b{color:var(--ink);font-size:14px}
.bar{height:9px;background:#eef2f7;border-radius:999px;overflow:hidden;margin:7px 0 4px}
.bar > i{display:block;height:100%;background:linear-gradient(90deg,#f59e0b,#dc2626);
border-radius:999px;transition:width .45s ease}
.meta{font-size:13px;color:var(--muted);line-height:1.55;margin-top:12px}
.note{font-size:12px;color:var(--muted);line-height:1.5;margin-top:14px;
border-top:1px solid var(--line);padding-top:12px}
.signals{margin:16px 0 0;padding:0;list-style:none}
.signals li{display:grid;grid-template-columns:1fr 110px;gap:10px;align-items:center;
font-size:13px;padding:5px 0}
.signals .term{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
font-family:ui-monospace,Consolas,monospace;font-size:12px}
.signals .track{height:6px;background:#eef2f7;border-radius:99px;overflow:hidden}
.signals .track i{display:block;height:100%;border-radius:99px}
.pos{background:var(--ai)} .neg{background:var(--human)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:right;padding:9px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;
letter-spacing:.03em}
tbody tr:hover{background:#f8fafc}
.section{margin-top:22px}
.section h2{font-size:18px;margin:0 0 4px}
.section p.sub{color:var(--muted);font-size:13px;margin:0 0 14px;line-height:1.5}
.tablecard{overflow-x:auto}
.figs{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.figs figure{margin:0;background:#fff;border:1px solid var(--line);border-radius:12px;
padding:10px}
.figs img{width:100%;display:block;border-radius:7px}
.figs figcaption{font-size:12px;color:var(--muted);padding:8px 4px 2px}
.hidden{display:none}
.err{color:var(--ai);font-size:13px;margin-top:10px}
.spinner{display:inline-block;width:14px;height:14px;border:2px solid #bfdbfe;
border-top-color:#2563eb;border-radius:50%;animation:spin .7s linear infinite;
vertical-align:-2px;margin-right:7px}
@keyframes spin{to{transform:rotate(360deg)}}
footer{color:var(--muted);font-size:12px;text-align:center;padding:0 0 30px}
@media(max-width:820px){.grid{grid-template-columns:1fr}.figs{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="wrap">
<h1>AI-Generated Text Detector</h1>
<p>Interactive demo for the robust-and-fair detection project. Paste an essay to score it,
or load a real test essay to see the saved RoBERTa and Proposed predictions.</p>
<span class="badge">__BADGE__</span>
<nav>
<button id="tab-detector" class="on" onclick="tab('detector')">Detector</button>
<button id="tab-results" onclick="tab('results')">Results</button>
</nav>
</div></header>

<main class="wrap">
<section id="detector">
<div class="grid">
  <div class="card">
    <h2>Text to analyse</h2>
    <p class="hint">At least 10 words. Text is cleaned and cropped to __MAXTOK__ RoBERTa tokens,
    exactly as in the experiment. The live model is the project's TF-IDF + Logistic
    Regression baseline (seed 0).</p>
    <textarea id="text" placeholder="Paste an essay or a few paragraphs here..."></textarea>
    <div class="row">
      <button class="btn" id="go" onclick="analyze()">Analyse text</button>
      <button class="btn ghost" onclick="loadSample('ai')">Load AI test essay</button>
      <button class="btn ghost" onclick="loadSample('human')">Load human test essay</button>
      <button class="btn mini" onclick="clearText()">Clear</button>
    </div>
    <div id="err" class="err"></div>
  </div>

  <div class="card" id="resultCard">
    <h2>Result</h2>
    <p class="hint" id="emptyHint">The verdict, decision score, threshold and the
    strongest phrases will appear here.</p>
    <div id="result" class="hidden">
      <div id="verdict" class="verdict"></div>
      <div id="trueLabel" class="meta"></div>
      <div class="scoreline"><span>Decision score</span><b id="score"></b></div>
      <div class="bar"><i id="scoreBar"></i></div>
      <div class="scoreline"><span>Flagging threshold (1% native FPR)</span><b id="threshold"></b></div>
      <div class="meta" id="meta"></div>
      <div id="savedWrap" class="hidden">
        <div class="scoreline" style="margin-top:18px"><span>Saved model scores on this test essay</span></div>
        <table><thead><tr><th>Model</th><th>Score</th><th>Threshold</th><th>Verdict</th></tr></thead>
        <tbody id="savedBody"></tbody></table>
      </div>
      <div id="signalsWrap" class="hidden">
        <div class="scoreline" style="margin-top:18px"><span>Strongest signals in this text</span></div>
        <ul class="signals" id="signals"></ul>
      </div>
      <p class="note">TF-IDF + LR is the project's classical baseline, not the RoBERTa
      or Proposed model. Custom text cannot be scored by those two because their
      trained weights were not saved; their real saved scores are shown for test essays.</p>
    </div>
  </div>
</div>
</section>

<section id="results" class="hidden">
  <div class="section">
    <h2>E1 - in-distribution detection</h2>
    <p class="sub">Mean &plusmn; standard deviation over 3 seeds, percentages. Threshold set
    for 1% FPR on validation native essays.</p>
    <div class="card tablecard"><table>
      <thead><tr><th>Method</th><th>F1</th><th>AUROC</th><th>TPR @ 1% FPR</th></tr></thead>
      <tbody id="e1Body"></tbody></table></div>
  </div>

  <div class="section">
    <h2>E2 (RQ1) - seen vs unseen generators</h2>
    <p class="sub">Per seed, averaged over the 7 held-out families; then mean &plusmn; SD
    over 3 seeds, percentages.</p>
    <div class="card tablecard"><table>
      <thead><tr><th>Method</th><th>AUROC seen</th><th>AUROC unseen</th><th>AUROC drop</th>
      <th>TPR seen</th><th>TPR unseen</th><th>TPR drop</th></tr></thead>
      <tbody id="e2Body"></tbody></table></div>
  </div>

  <div class="section">
    <h2>E3 (RQ2) - L2 vs native false-positive rate</h2>
    <p class="sub">1% threshold. Flags averaged over 3 seeds per essay; gap in percentage
    points with 95% bootstrap CI over essays. "n" is L2 / native essays.</p>
    <div class="card tablecard"><table>
      <thead><tr><th>Method</th><th>Scope</th><th>n</th><th>L2 FPR</th><th>Native FPR</th>
      <th>Gap [95% CI]</th></tr></thead>
      <tbody id="biasBody"></tbody></table></div>
  </div>

  <div class="section">
    <h2>Figures</h2>
    <div class="figs" id="figs"></div>
  </div>
</section>
</main>
<footer>Demo UI added on top of the finished __PROFILE__ run. Experiment code, data and results are unchanged.</footer>

<script>
const $ = id => document.getElementById(id);
const fmt = (v, d=1) => Number(v).toFixed(d);
const pm = v => `${fmt(v[0])} &plusmn; ${fmt(v[1])}`;
const pct = v => `${fmt(v,2)}%`;

function tab(name){
  for (const n of ['detector','results']){
    $(`tab-${n}`).classList.toggle('on', n===name);
    $(n).classList.toggle('hidden', n!==name);
  }
  if(name==='results') loadResults();
}

function clearText(){
  $('text').value=''; $('result').classList.add('hidden');
  $('emptyHint').classList.remove('hidden'); $('err').textContent='';
}

function showError(msg){ $('err').textContent = msg; }

async function analyze(){
  const text = $('text').value.trim();
  if(!text){ showError('Please paste some text first.'); return; }
  $('err').textContent='';
  $('go').innerHTML='<span class="spinner"></span>Analysing';
  try{
    const r = await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text})});
    const data = await r.json();
    if(!r.ok) throw new Error(data.error || 'Request failed');
    render(data, null);
  }catch(e){ showError(e.message); }
  finally{ $('go').textContent='Analyse text'; }
}

async function loadSample(kind){
  $('err').textContent='';
  try{
    const r = await fetch('/api/sample?kind='+kind);
    const data = await r.json();
    if(!r.ok) throw new Error(data.error || 'Request failed');
    $('text').value = data.text;
    render(data, data);
  }catch(e){ showError(e.message); }
}

function render(data, sample){
  $('emptyHint').classList.add('hidden');
  $('result').classList.remove('hidden');
  const ai = data.verdict === 'AI-generated';
  $('verdict').textContent = data.verdict;
  $('verdict').className = 'verdict ' + (ai ? 'ai' : 'human');
  $('trueLabel').innerHTML = sample ? 'True label: <b>'+sample.true_label+'</b>' : '';
  $('score').textContent = fmt(data.score, 3);
  $('threshold').textContent = fmt(data.threshold, 3);
  const span = Math.max(2.5, Math.abs(data.threshold) * 1.5);
  const width = Math.max(3, Math.min(100, (data.score + span) / (2*span) * 100));
  $('scoreBar').style.width = width + '%';
  $('scoreBar').style.background = ai
    ? 'linear-gradient(90deg,#f59e0b,#dc2626)' : 'linear-gradient(90deg,#34d399,#059669)';
  $('meta').innerHTML = `${data.words} words &middot; model probability ${fmt(data.probability*100)}%`
    + (data.cropped ? ' &middot; cropped to __MAXTOK__ tokens' : '');

  const savedWrap = $('savedWrap');
  if(sample && sample.saved && sample.saved.length){
    savedWrap.classList.remove('hidden');
    $('savedBody').innerHTML = sample.saved.map(s => {
      const ok = s.verdict === 'AI-generated';
      return `<tr><td>${s.method}</td><td>${fmt(s.score,3)}</td><td>${fmt(s.threshold,3)}</td>
      <td style="color:${ok?'var(--ai)':'var(--human)'};font-weight:700">${s.verdict}</td></tr>`;
    }).join('');
  } else savedWrap.classList.add('hidden');

  const sig = $('signals');
  if(data.signals && data.signals.length){
    $('signalsWrap').classList.remove('hidden');
    const max = Math.max(...data.signals.map(s => Math.abs(s.weight)));
    sig.innerHTML = data.signals.map(s => {
      const w = Math.max(4, Math.abs(s.weight)/max*100);
      const cls = s.weight >= 0 ? 'pos' : 'neg';
      const sign = s.weight >= 0 ? '+' : '';
      return `<li><span class="term" title="${s.term}">${s.term}</span>
      <span class="track" title="${sign}${fmt(s.weight,3)}"><i class="${cls}" style="width:${w}%"></i></span></li>`;
    }).join('');
  } else $('signalsWrap').classList.add('hidden');
}

let resultsLoaded=false;
async function loadResults(){
  if(resultsLoaded) return;
  resultsLoaded=true;
  try{
    const r = await fetch('/api/results');
    const d = await r.json();
    $('e1Body').innerHTML = d.e1.map(x => `<tr><td>${x.method}</td><td>${pm(x.f1)}</td>
      <td>${pm(x.auroc)}</td><td>${pm(x.tpr)}</td></tr>`).join('');
    $('e2Body').innerHTML = d.e2.map(x => `<tr><td>${x.method}</td><td>${pm(x.auroc_seen)}</td>
      <td>${pm(x.auroc_unseen)}</td><td>${pm(x.auroc_drop)}</td><td>${pm(x.tpr_seen)}</td>
      <td>${pm(x.tpr_unseen)}</td><td>${pm(x.tpr_drop)}</td></tr>`).join('');
    $('biasBody').innerHTML = d.bias.map(x => {
      const g = `${x.gap>=0?'+':''}${fmt(x.gap,2)} [${fmt(x.ci[0],2)}, ${fmt(x.ci[1],2)}]`;
      const color = x.gap>0 ? 'var(--ai)' : 'var(--human)';
      return `<tr><td>${x.method}</td><td>${x.scope}</td><td>${x.n}</td><td>${pct(x.l2)}</td>
      <td>${pct(x.native)}</td><td style="color:${color};font-weight:600">${g}</td></tr>`;
    }).join('');
    $('figs').innerHTML = d.figures.map(f => `<figure><img src="/figures/${f.file}"
      alt="${f.caption}"><figcaption>${f.caption}</figcaption></figure>`).join('');
  }catch(e){
    $('e1Body').innerHTML = `<tr><td colspan="4">Could not load results: ${e.message}</td></tr>`;
  }
}
</script>
</body>
</html>
"""


def main():
    global DEMO
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="train and sanity-check, then exit")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--profile", default="gpu8", help="which run's data and results to show")
    a = p.parse_args()
    use_profile(a.profile)

    print("Loading data and training the TF-IDF baseline...", flush=True)
    t = time.time()
    DEMO = Demo()
    print(f"Ready in {time.time()-t:.1f}s; threshold={DEMO.threshold:.3f}; "
          f"max |live - saved seed-0 test score| = {DEMO.sanity}", flush=True)

    if a.check:
        for kind in ("ai", "human"):
            s = DEMO.sample(kind)
            print(f"{kind}: true={s['true_label']} -> {s['verdict']} score={s['score']:.2f} "
                  f"saved={[(x['method'], round(x['score'],2), x['verdict']) for x in s['saved']]}")
        return

    port = a.port
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port found.")

    url = f"http://127.0.0.1:{port}/"
    print(f"Demo UI: {url}\nPress Ctrl+C to stop.", flush=True)
    if not a.no_browser:
        threading.Thread(target=lambda: (time.sleep(1.0), webbrowser.open(url)),
                         daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
