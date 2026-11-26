"""Chatbot FAQ Indonesia: TF-IDF + Cosine Similarity + Sastrawi + Flask.
Jalankan: python app.py  ->  buka http://127.0.0.1:5000
Ganti topik cukup dengan mengedit knowledge.csv (kolom: Pertanyaan, Jawaban).
"""
import os
import re
import string
import csv
import json
import urllib.request
import datetime
import math
from collections import Counter
from flask import Flask, jsonify, render_template_string, request

# ============================================================
#  EDIT DI SINI: identitas bisnis (otomatis mengisi {penanda} di knowledge.csv)
# ============================================================
BOT_NAME  = "Rally"               # nama chatbot
THRESHOLD = 0.30                  # naikkan jika bot terlalu mudah menjawab salah

# --- Pengaturan RAG (Retrieval-Augmented Generation) ---
TOP_K     = 3                     # jumlah potongan konteks yang diambil
API_KEY   = os.environ.get("ANTHROPIC_API_KEY", "")           # kosong = mode FAQ (tanpa LLM)
LLM_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
MODE_LABEL = f"RAG + {LLM_MODEL}" if API_KEY else "Mode FAQ (tanpa LLM)"

BUSINESS = {
    "nama":           "HRS Padel Arena",                      # nama lapangan/bisnis
    "tagline":        "Main padel, rasa baru",
    "pemilik":        "Hermansyah",                     # nama pemilik
    "alamat":         "Jl. Oryza sativa No. 23, Bogor", # alamat lengkap
    "hari_buka":      "setiap hari",
    "jam_buka":       "06.00-23.00",
    "harga_pagi":     "Rp150.000",                        # 06.00-15.00
    "harga_malam":    "Rp250.000",                        # 15.00-23.00
    "harga_weekend":  "Rp300.000",
    "dp":             "50%",
    "metode_bayar":   "transfer bank atau QRIS",             # metode pembayaran DP
    "sewa_raket":     "Rp25.000",
    "parkir_mobil":   "Rp5.000",
    "jadwal_kelas":   "tiap Sabtu pukul 08.00",
    "biaya_kelas":    "Rp100.000",
    "biaya_coaching": "Rp200.000",
    "harga_member":   "Rp500.000",
    "diskon_pelajar": "15%",
    "wa":             "6289617745178",                    # format 62..., tanpa + dan spasi (untuk tombol WhatsApp)
    "wa_tampil":      "0896-1774-5178",
    "instagram":      "@hrs_padelarena",
    "rekening":       "BCA 098765432 a.n. Hermansyah",   # nomor rekening untuk DP
    "email":          "info_hrs_padel@gamil.com",
}

# 1. Load knowledge base
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.csv"), encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["Pertanyaan"] and r["Jawaban"]]
def fill(text):
    text = text.replace("{bot}", BOT_NAME)
    for k, v in BUSINESS.items():
        text = text.replace("{" + k + "}", v)
    return text

# Satu jawaban boleh punya beberapa variasi pertanyaan, dipisah " | "
questions, answers, chips_q = [], [], []
for r in rows:
    variants = [v.strip() for v in r["Pertanyaan"].split("|") if v.strip()]
    chips_q.append(variants[0])
    for v in variants:
        questions.append(v)
        answers.append(fill(r["Jawaban"]))

# 2. Preprocessing (Sastrawi opsional)
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stemmer = StemmerFactory().create_stemmer()
except ImportError:
    stemmer = None

# Kata umum yang tidak membedakan topik (dibuang saat pencocokan)
STOPWORDS = set("""apa berapa bagaimana gimana bisa bolehkah boleh apakah ada saya aku nya itu ini yang di ke dari
dong ya kah dulu untuk dengan dan atau mau ingin tanya kak min admin tolong minta kasih tau tahu gak ga nggak
sih deh lah pun lagi bisakah dapat kapan siapa kenapa mengapa""".split())

def clean_text(text):
    text = re.sub(r"\s+", " ", str(text).lower().translate(
        str.maketrans("", "", string.punctuation))).strip()
    words = text.split()
    kept = [w for w in words if w not in STOPWORDS] or words   # jangan kosong
    text = " ".join(kept)
    return stemmer.stem(text) if stemmer else text

# 3. TF-IDF + cosine similarity (Python murni, tanpa numpy/scikit-learn)
def ngrams(text, n_min=2, n_max=4):
    """Character n-gram per kata (setara analyzer='char_wb')."""
    grams = []
    for w in text.split():
        w = f" {w} "
        for n in range(n_min, n_max + 1):
            grams += [w[i:i + n] for i in range(len(w) - n + 1)]
    grams += ["w:" + w for w in text.split()] * 3   # bobot lebih untuk kata utuh
    return grams

def l2norm(vec):
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}

clean_q = [clean_text(q) for q in questions]
docs = [Counter(ngrams(q)) for q in clean_q]
N = len(docs)
df_count = Counter(g for d in docs for g in d)
idf = {g: math.log((1 + N) / (1 + c)) + 1 for g, c in df_count.items()}  # idf ala scikit-learn

def tfidf(counter):
    return l2norm({g: tf * idf[g] for g, tf in counter.items() if g in idf})

matrix = [tfidf(d) for d in docs]

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pertanyaan_tidak_terjawab.csv")

def log_unanswered(text):
    """Simpan pertanyaan yang tidak terjawab agar bisa ditambahkan ke knowledge.csv."""
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        if new:
            w.writerow(["Waktu", "Pertanyaan"])
        w.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), text])

def retrieve(query, k=TOP_K):
    """R pada RAG: pertanyaan gabungan ("harga dan jam buka") dipecah, tiap bagian dicari sendiri."""
    parts = [p for p in re.split(r"\s+dan\s+|\s+serta\s+|\s*[&,;?]\s*", query.lower()) if len(p.split()) >= 1 and len(p) > 2]
    if len(parts) < 2:
        return retrieve_one(query, k)
    merged, seen = [], set()
    for p in parts[:3]:
        for h in retrieve_one(p, 2):
            if h[1] not in seen:
                seen.add(h[1]); merged.append(h)
    return merged[: k + 2]

def retrieve_one(query, k=TOP_K):
    """Ambil k entri knowledge base yang paling relevan (jawaban unik)."""
    u = tfidf(Counter(ngrams(clean_text(query))))
    scores = [sum(w * m.get(g, 0.0) for g, w in u.items()) for m in matrix]
    ranked = sorted(range(N), key=scores.__getitem__, reverse=True)
    if not ranked or scores[ranked[0]] < THRESHOLD:
        return []
    top, seen = scores[ranked[0]], set()
    hits = []
    for i in ranked:
        if scores[i] < max(0.15, 0.5 * top) or len(hits) >= k:
            break
        if answers[i] not in seen:
            seen.add(answers[i])
            hits.append((questions[i], answers[i], scores[i]))
    return hits

def generate(query, hits):
    """G pada RAG: minta LLM menyusun jawaban HANYA dari konteks hasil retrieval."""
    context = "\n".join(f"[{n}] Topik: {q}\nInfo: {a}" for n, (q, a, _) in enumerate(hits, 1))
    system = (
        f"Kamu adalah {BOT_NAME}, asisten virtual {BUSINESS['nama']}. "
        "Jawab dalam bahasa Indonesia yang ramah, singkat, dan jelas. "
        "Gunakan HANYA informasi pada KONTEKS. Jangan mengarang harga, jadwal, atau aturan. "
        f"Jika konteks tidak cukup, katakan belum tahu dan arahkan ke WhatsApp {BUSINESS['wa_tampil']}."
    )
    body = json.dumps({
        "model": LLM_MODEL, "max_tokens": 400, "system": system,
        "messages": [{"role": "user", "content": f"KONTEKS:\n{context}\n\nPERTANYAAN: {query}"}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"x-api-key": API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(b.get("text", "") for b in data.get("content", [])).strip()

def get_response(user_input):
    hits = retrieve(user_input)
    if not hits:                                  # di luar topik: jangan biarkan LLM menebak
        log_unanswered(user_input)
        return f"Maaf, saya belum paham. Coba tanya seputar {BUSINESS['nama']}, misalnya harga, jam buka, atau booking."
    if API_KEY:
        try:
            text = generate(user_input, hits)
            if text:
                return text
        except Exception as e:                    # offline/kunci salah/limit: fallback ke FAQ
            print("LLM gagal, memakai jawaban FAQ:", e)
    return hits[0][1]

# 4. Web server
app = Flask(__name__)

PAGE = """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{bot}} - {{b.nama}}</title>
<style>
:root{--navy:#0b2a4a;--blue:#1565c0;--lime:#d4f13b;--bg:#eaf2fb;--ink:#1b2733}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px;
 background:radial-gradient(circle at 15% 10%,#cfe3fa 0,transparent 45%),radial-gradient(circle at 90% 90%,#eef8b8 0,transparent 40%),var(--bg);
 font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink)}
.app{width:100%;max-width:520px;height:min(92vh,760px);display:flex;flex-direction:column;background:#fff;
 border-radius:22px;box-shadow:0 20px 50px rgba(11,42,74,.25);overflow:hidden}
.head{background:linear-gradient(135deg,var(--navy),var(--blue));color:#fff;padding:16px 18px;display:flex;align-items:center;gap:12px;position:relative}
.logo{width:48px;height:48px;border-radius:14px;background:rgba(255,255,255,.12);display:grid;place-items:center;flex:none}
.head h1{margin:0;font-size:17px;line-height:1.2}.head small{color:#cfe3fa;font-size:12px}
.on{display:inline-block;width:8px;height:8px;border-radius:50%;background:#4ade80;margin-right:5px}
.reset{margin-left:auto;background:rgba(255,255,255,.15);border:0;color:#fff;border-radius:10px;padding:7px 10px;cursor:pointer;font-size:12px}
.reset:hover{background:rgba(255,255,255,.28)}
.info{display:flex;gap:8px;overflow-x:auto;padding:10px 14px;background:#f4f8fd;border-bottom:1px solid #e3ecf6;scrollbar-width:none}
.pill{flex:none;font-size:12px;background:#fff;border:1px solid #d5e3f3;border-radius:999px;padding:6px 12px;color:#35506b;white-space:nowrap}
.pill b{color:var(--navy)}
#box{flex:1;overflow-y:auto;padding:16px;background:#f7fafd;display:flex;flex-direction:column;gap:12px;scroll-behavior:smooth}
.row{display:flex;gap:8px;align-items:flex-end;max-width:88%}.row.me{align-self:flex-end;flex-direction:row-reverse}
.av{width:30px;height:30px;border-radius:50%;background:var(--navy);display:grid;place-items:center;flex:none}
.m{padding:10px 14px;border-radius:16px;font-size:14px;line-height:1.5;word-wrap:break-word;white-space:pre-line}
.bot .m,.row:not(.me) .m{background:#fff;border:1px solid #e3ecf6;border-bottom-left-radius:4px;box-shadow:0 1px 2px rgba(11,42,74,.06)}
.me .m{background:linear-gradient(135deg,var(--blue),#0d47a1);color:#fff;border-bottom-right-radius:4px}
.t{font-size:10px;color:#8da2b7;margin:3px 6px 0}.me .t{text-align:right}
.typing .m{display:flex;gap:4px;padding:14px}
.typing i{width:7px;height:7px;border-radius:50%;background:#9db4cc;animation:b 1s infinite}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
@keyframes b{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
.chips{display:flex;flex-wrap:wrap;gap:7px;padding:10px 14px;background:#fff;border-top:1px solid #eef2f7;max-height:92px;overflow-y:auto}
.chip{background:#f0f6fd;border:1px solid #cfe0f3;color:var(--navy);border-radius:999px;padding:6px 12px;font-size:12.5px;cursor:pointer}
.chip:hover{background:var(--lime);border-color:#b9d62a}
.inp{display:flex;gap:8px;padding:12px 14px;border-top:1px solid #e8eef5;background:#fff}
.inp input{flex:1;border:1px solid #cfdcea;border-radius:12px;padding:11px 14px;font-size:14px;outline:none;min-width:0}
.inp input:focus{border-color:var(--blue);box-shadow:0 0 0 3px rgba(21,101,192,.15)}
.send{background:var(--lime);border:0;border-radius:12px;width:46px;cursor:pointer;display:grid;place-items:center}
.send:hover{filter:brightness(.95)}
.wa{background:#22c55e;color:#fff;text-decoration:none;border-radius:12px;padding:0 12px;display:grid;place-items:center;font-size:13px;font-weight:600}
.foot{text-align:center;font-size:11px;color:#8da2b7;padding:0 0 10px;background:#fff}
</style></head>
<body>
<div class="app">
 <div class="head">
  <div class="logo">
   <svg width="34" height="34" viewBox="0 0 48 48" fill="none">
    <g transform="rotate(-35 20 22)"><ellipse cx="20" cy="18" rx="12" ry="14" stroke="#fff" stroke-width="3"/>
    <circle cx="16" cy="13" r="1.6" fill="#fff"/><circle cx="24" cy="13" r="1.6" fill="#fff"/>
    <circle cx="20" cy="18" r="1.6" fill="#fff"/><circle cx="16" cy="23" r="1.6" fill="#fff"/><circle cx="24" cy="23" r="1.6" fill="#fff"/>
    <rect x="18" y="31" width="4" height="12" rx="2" fill="#fff"/></g>
    <circle cx="37" cy="34" r="7" fill="#d4f13b"/><path d="M31 32c4 0 8 2 12 6M32 40c1-4 4-7 9-8" stroke="#0b2a4a" stroke-width="1.4" stroke-linecap="round"/>
   </svg></div>
  <div><h1>{{bot}} <span style="font-weight:400;opacity:.85">· {{b.nama}}</span></h1>
   <small><span class="on"></span>Online · {{b.tagline}}</small></div>
  <button class="reset" onclick="resetChat()">Reset</button>
 </div>
 <div class="info">
  <span class="pill">🕒 <b>{{b.jam_buka}}</b></span>
  <span class="pill">📍 {{b.alamat}}</span>
  <span class="pill">👤 {{b.pemilik}}</span>
 </div>
 <div id="box"></div>
 <div class="chips">{% for s in chips %}<button class="chip">{{s}}</button>{% endfor %}</div>
 <div class="inp">
  <input id="msg" placeholder="Tanya {{bot}} soal harga, jam buka, booking..." autocomplete="off">
  <button class="send" id="send" aria-label="Kirim"><svg width="20" height="20" viewBox="0 0 24 24" fill="#0b2a4a"><path d="M2 21l21-9L2 3v7l15 2-15 2z"/></svg></button>
  <a class="wa" href="https://wa.me/{{b.wa}}" target="_blank" rel="noopener">WA</a>
 </div>
 <div class="foot">{{bot}} · {{mode}} · jawaban bisa berbeda dengan kondisi terbaru</div>
</div>
<script>
const box=document.getElementById('box'),msg=document.getElementById('msg');
const AV='<div class="av"><svg width="18" height="18" viewBox="0 0 48 48"><circle cx="24" cy="24" r="14" fill="#d4f13b"/></svg></div>';
const now=()=>new Date().toLocaleTimeString('id-ID',{hour:'2-digit',minute:'2-digit'});
function add(t,me){const r=document.createElement('div');r.className='row'+(me?' me':'');
 const c=document.createElement('div');const m=document.createElement('div');m.className='m';m.textContent=t;
 const ts=document.createElement('div');ts.className='t';ts.textContent=now();c.append(m,ts);
 r.innerHTML=me?'':AV;r.append(c);box.appendChild(r);box.scrollTop=box.scrollHeight;return r;}
function typing(){const r=document.createElement('div');r.className='row typing';
 r.innerHTML=AV+'<div class="m"><i></i><i></i><i></i></div>';box.appendChild(r);box.scrollTop=box.scrollHeight;return r;}
function resetChat(){box.innerHTML='';add('Halo! Saya {{bot}}, asisten virtual {{b.nama}}. 🎾 Mau tanya harga, jam buka, atau cara booking?',false);}
async function send(t){t=(t||msg.value).trim();if(!t)return;msg.value='';add(t,true);const ty=typing();
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t})});
 const d=await r.json();setTimeout(()=>{ty.remove();add(d.response,false);},450);}
 catch(e){ty.remove();add('Terjadi kesalahan, coba lagi.',false);}}
document.getElementById('send').onclick=()=>send();
msg.onkeydown=e=>{if(e.key==='Enter')send();};
document.querySelectorAll('.chip').forEach(b=>b.onclick=()=>send(b.textContent));
resetChat();
</script></body></html>"""

@app.route("/")
def index():
    return render_template_string(PAGE, bot=BOT_NAME, b=BUSINESS, chips=chips_q[:8], mode=MODE_LABEL)

@app.route("/chat", methods=["POST"])
def chat():
    msg = (request.get_json(silent=True) or {}).get("message", "")
    return jsonify(response=get_response(msg))

if __name__ == "__main__":
    app.run(debug=True)
