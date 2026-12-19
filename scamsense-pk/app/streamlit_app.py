"""ScamSense PK - paste an SMS / WhatsApp message and see if it looks like a scam.
Run:  streamlit run app/streamlit_app.py
"""
import html, json, re, sys
from pathlib import Path

import joblib
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import URL_RE, PHONE_RE, clean_text, keyword_hits, predict_with_conf  # noqa: E402

st.set_page_config(page_title="ScamSense PK", page_icon="🛡️", layout="centered")
MAX_CHARS = 1000
SAMPLES = {
    "Choose an example…": "",
    "🎁 Prize scam": "Congratulations! You have won PKR 500,000 in HBL Lucky Draw. Call 0300-1234567 to claim your prize. Bring your CNIC.",
    "🏦 Bank phishing": "Dear Customer, your Meezan Bank account has been suspended due to suspicious activity. Verify immediately: http://meezan-secure-login.xyz",
    "💸 BISP (Roman Urdu)": "BISP khushkhabri! Aap ko 25000 rupay ki qist mil gayi hai. Hasil karne ke liye is number par call karen: 0331-9876543",
    "✅ Normal message": "Meeting at 3 PM in the office. Please be on time.",
}
# label -> (headline, accent colour, glow, emoji)
LOOK = {
    "ham": ("Looks legitimate", "#22e6a8", "rgba(34,230,168,.35)", "✅"),
    "spam": ("Likely spam or scam", "#ff4d6d", "rgba(255,77,109,.38)", "🚨"),
    "smishing": ("Possible phishing scam", "#ff4d6d", "rgba(255,77,109,.38)", "🚨"),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 700px at 15% -10%, #1b1450 0%, transparent 60%),
                     radial-gradient(900px 600px at 100% 0%, #05363f 0%, transparent 55%), #07080f; color: #e8eaf6; }
header[data-testid="stHeader"], footer, #MainMenu { visibility: hidden; height: 0; }
.block-container { padding-top: 2.2rem; max-width: 760px; }

/* hero */
.hero { text-align: center; margin-bottom: 1.4rem; animation: rise .7s ease both; }
.shield { font-size: 54px; display: inline-block; filter: drop-shadow(0 0 18px rgba(124,92,255,.8)); animation: float 3.4s ease-in-out infinite; }
.title { font-size: 2.6rem; font-weight: 800; letter-spacing: -.02em; margin: .2rem 0 0;
         background: linear-gradient(90deg, #7c5cff, #22d3ee, #22e6a8); -webkit-background-clip: text; background-clip: text; color: transparent; }
.tag { color: #9aa0c3; font-size: .98rem; margin-top: .2rem; }
.pills { display: flex; gap: .5rem; justify-content: center; margin-top: .9rem; flex-wrap: wrap; }
.pill { font-size: .75rem; padding: .28rem .7rem; border-radius: 999px; color: #b9bfe8;
        background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09); backdrop-filter: blur(6px); }

/* inputs */
div[data-baseweb="select"] > div, .stTextArea textarea {
    background: rgba(255,255,255,.045) !important; border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 14px !important; color: #000000 !important; transition: all .25s ease; }
.stTextArea textarea:focus { border-color: #7c5cff !important; box-shadow: 0 0 0 3px rgba(124,92,255,.25), 0 0 28px rgba(124,92,255,.25) !important; }
label, .stSelectbox label, .stTextArea label { color: #aab0d6 !important; font-weight: 600 !important; }
.stButton > button { width: 100%; border: 0; border-radius: 14px; padding: .8rem 1rem; font-weight: 700; font-size: 1.05rem; color: white;
    background: linear-gradient(90deg, #7c5cff, #22d3ee); background-size: 200% 100%;
    box-shadow: 0 8px 30px rgba(124,92,255,.35); transition: transform .15s ease, background-position .4s ease, box-shadow .25s ease; }
.stButton > button:hover { transform: translateY(-2px); background-position: 100% 0; box-shadow: 0 12px 38px rgba(34,211,238,.4); color: white; }
.stButton > button:active { transform: scale(.98); }

/* result card */
.result { margin-top: 1.4rem; padding: 1.5rem; border-radius: 22px; position: relative; overflow: hidden;
          background: linear-gradient(160deg, rgba(255,255,255,.07), rgba(255,255,255,.02));
          border: 1px solid var(--c); box-shadow: 0 0 50px var(--g), inset 0 0 40px rgba(255,255,255,.02);
          backdrop-filter: blur(10px); animation: pop .55s cubic-bezier(.2,1.2,.3,1) both, pulse 2.6s ease-in-out infinite .6s; }
.row { display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap; }
.ring { --p: 0; width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; flex: none;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(255,255,255,.08) 0); animation: fill 1s ease both; }
.ring::before { content: ""; position: absolute; width: 90px; height: 90px; border-radius: 50%; background: #0c0d18; }
.ring span { position: relative; font-weight: 800; font-size: 1.5rem; color: var(--c); }
.verdict { font-size: 1.7rem; font-weight: 800; color: var(--c); line-height: 1.15; }
.sub { color: #a4abd2; font-size: .9rem; margin-top: .25rem; }
.sect { margin-top: 1.2rem; font-size: .78rem; text-transform: uppercase; letter-spacing: .12em; color: #8a91bb; font-weight: 700; }
.chips { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .5rem; }
.chip { padding: .3rem .75rem; border-radius: 999px; font-size: .82rem; font-weight: 600; animation: rise .5s ease both;
        background: rgba(255,77,109,.12); border: 1px solid rgba(255,77,109,.45); color: #ff9db0; }
.chip.ok { background: rgba(34,230,168,.1); border-color: rgba(34,230,168,.4); color: #7ff0cd; }
.chip.neutral { background: rgba(255,255,255,.05); border-color: rgba(255,255,255,.14); color: #c7cbea; }
.tips { margin-top: 1.1rem; padding: .9rem 1rem; border-radius: 14px; font-size: .9rem; line-height: 1.5; color: #ffd6dd;
        background: rgba(255,77,109,.08); border-left: 3px solid #ff4d6d; }
.foot { text-align: center; color: #6e7499; font-size: .78rem; margin-top: 1.6rem; }

@keyframes rise  { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes pop   { from { opacity: 0; transform: scale(.94) translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 40px var(--g); } 50% { box-shadow: 0 0 70px var(--g); } }
@keyframes fill  { from { background: conic-gradient(var(--c) 0%, rgba(255,255,255,.08) 0); } }
</style>
"""

# mouse-follow glow + click shockwave, injected into the main page
FX = """
<script>
const d = window.parent.document;
if (!d.getElementById('ss-fx')) {
  const s = d.createElement('style'); s.id = 'ss-fx';
  s.textContent = `
   #ss-glow{position:fixed;width:420px;height:420px;border-radius:50%;pointer-events:none;z-index:0;left:0;top:0;
     background:radial-gradient(circle,rgba(124,92,255,.28),rgba(34,211,238,.10) 45%,transparent 70%);
     transform:translate(-50%,-50%);transition:opacity .3s;filter:blur(8px)}
   .ss-wave{position:fixed;width:10px;height:10px;border-radius:50%;pointer-events:none;z-index:9999;
     border:2px solid rgba(34,211,238,.9);transform:translate(-50%,-50%);animation:ssw .7s ease-out forwards}
   @keyframes ssw{to{width:260px;height:260px;opacity:0;border-width:1px}}`;
  d.head.appendChild(s);
  const g = d.createElement('div'); g.id = 'ss-glow'; d.body.appendChild(g);
  d.addEventListener('mousemove', e => { g.style.left = e.clientX + 'px'; g.style.top = e.clientY + 'px'; });
  d.addEventListener('click', e => {
    const w = d.createElement('div'); w.className = 'ss-wave';
    w.style.left = e.clientX + 'px'; w.style.top = e.clientY + 'px';
    d.body.appendChild(w); setTimeout(() => w.remove(), 750);
  });
}
</script>
"""


@st.cache_resource
def load():
    meta_p = ROOT / "models" / "meta.json"
    if not meta_p.exists():
        return None, None
    meta = json.load(open(meta_p))
    name = meta["best_by_cv"]
    return joblib.load(ROOT / "models" / (name.lower().replace(" ", "_") + ".joblib")), name


def chips(items, cls=""):
    return "".join(f'<span class="chip {cls}">{html.escape(i)}</span>' for i in items)


def show_detailed_analysis(message):
    """Display charts calculated from the latest submitted message only."""
    text = message.lower()

    # Count selected suspicious terms. These are indicators, not proof of fraud.
    indicator_keywords = {
        "Prize / reward": ["prize", "won", "winner", "reward", "lucky draw", "congratulations", "claim"],
        "Personal information": ["cnic", "otp", "pin", "password", "verify your account", "personal details"],
        "Urgency": ["urgent", "immediately", "today", "expires", "limited time", "act now", "immediately"],
        "Payment request": ["send money", "transfer money", "payment", "pay now", "fee", "deposit"],
    }

    indicator_counts = {}
    for category, keywords in indicator_keywords.items():
        count = 0
        for keyword in keywords:
            # Count whole terms/phrases, case-insensitively.
            pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
            count += len(re.findall(pattern, text))
        indicator_counts[category] = count

    urls = URL_RE.findall(message)
    phone_numbers = PHONE_RE.findall(message)
    indicator_counts["Links"] = len(urls)
    indicator_counts["Phone numbers"] = len(phone_numbers)

    # Message characteristics
    words = message.split()
    uppercase_words = [word for word in words if word.isalpha() and word.isupper()]
    numbers = re.findall(r"\d+", message)
    special_characters = re.findall(r"[^a-zA-Z0-9\s]", message)
    pattern_data = {
        "Total words": len(words),
        "Uppercase words": len(uppercase_words),
        "Numbers": len(numbers),
        "Special characters": len(special_characters),
        "URLs": len(urls),
    }

    with st.expander("📊 View Detailed Analysis", expanded=False):
        st.markdown("### 🔍 Suspicious Indicator Breakdown")
        st.caption("Selected suspicious words and patterns found in this submitted message.")

        found_indicators = {k: v for k, v in indicator_counts.items() if v > 0}
        if found_indicators:
            fig1 = px.bar(
                x=list(found_indicators.values()),
                y=list(found_indicators.keys()),
                orientation="h",
                labels={"x": "Occurrences", "y": "Indicator"},
                color=list(found_indicators.values()),
                color_continuous_scale=["#7439E8", "#EC477B"],
            )
            fig1.update_layout(
                template="plotly_dark", height=320, showlegend=False,
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=25, t=15, b=25),
                font=dict(
    family="Inter",
    size=13,
    color="#FFFFFF"
),

xaxis=dict(
    title_font=dict(color="#FFFFFF"),
    tickfont=dict(color="#FFFFFF")
),

yaxis=dict(
    title_font=dict(color="#FFFFFF"),
    tickfont=dict(color="#FFFFFF")
),
                
            )
            fig1.update_traces(text=list(found_indicators.values()), textposition="outside",textfont=dict(
    color="#FFFFFF",
    size=13
))
            st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})
        else:
            st.success("No indicators from this selected list were detected.")

        st.markdown("---")
        st.markdown("### 📝 Message Pattern Analysis")
        st.caption("Basic text characteristics of the submitted message.")
        fig2 = px.bar(
            x=list(pattern_data.values()),
            y=list(pattern_data.keys()),
            orientation="h",
            labels={"x": "Count", "y": "Message characteristic"},
            color=list(pattern_data.values()),
            color_continuous_scale=["#7439E8", "#25C6DA"],
        )
        fig2.update_layout(
            template="plotly_dark", height=320, showlegend=False,
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=25, t=15, b=25),
            font=dict(
    family="Inter",
    size=13,
    color="#FFFFFF"
),

xaxis=dict(
    title_font=dict(color="#FFFFFF"),
    tickfont=dict(color="#FFFFFF")
),

yaxis=dict(
    title_font=dict(color="#FFFFFF"),
    tickfont=dict(color="#FFFFFF")
),
        )
        fig2.update_traces(text=list(pattern_data.values()), textposition="outside",textfont=dict(
    color="#FFFFFF",
    size=13
))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})


st.markdown(CSS, unsafe_allow_html=True)
try:  # cosmetic glow/shockwave effects; the app still works if this API changes in a future Streamlit
    components.html(FX, height=0)
except Exception:
    pass
st.markdown(
    """<div class="hero"><div class="shield">🛡️</div><div class="title">ScamSense PK</div>
    <div class="tag">Paste an SMS or WhatsApp message. We'll tell you if it smells like a scam.</div>
    <div class="pills"><span class="pill">🔒 Nothing is stored</span><span class="pill">🇵🇰 English · Roman Urdu · اردو</span>
    <span class="pill">⚡ Instant check</span></div></div>""", unsafe_allow_html=True)

model, model_name = load()
if model is None:
    st.error("No trained model found. Run `python src/train.py ...` first (see README).")
    st.stop()

pick = st.selectbox("Try an example", list(SAMPLES))
msg = st.text_area("Message text", value=SAMPLES[pick], height=150, max_chars=MAX_CHARS,
                   placeholder="Paste the suspicious message here…")
go = st.button("🔍  Check message")

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if go:
    if not msg.strip():
        st.warning("Please paste a message first.")
        st.session_state.analysis_result = None
    elif len(clean_text(msg)) < 3:
        st.warning("That message is too short or has no readable text.")
        st.session_state.analysis_result = None
    else:
        label, conf, _ = predict_with_conf(model, [msg])
        st.session_state.analysis_result = {
            "message": msg,
            "label": label[0],
            "confidence": float(conf[0]),
            "model_name": model_name,
            "hits": keyword_hits(clean_text(msg)),
            "has_url": bool(URL_RE.search(msg)),
            "has_phone": bool(PHONE_RE.search(msg)),
        }

# Keep the latest result visible when Streamlit reruns (for example, when
# the user opens the detailed-analysis expander).
result = st.session_state.analysis_result
if result:
    lab = result["label"]
    head, col, glow, emo = LOOK.get(lab, LOOK["spam"])
    pct = int(round(result["confidence"] * 100))
    hits = result["hits"]
    has_url = result["has_url"]
    has_ph = result["has_phone"]
    scam = lab != "ham"
    signals = (
        chips(["🔗 Link found" if has_url else "No link"], "" if has_url else "ok")
        + chips(["📞 Phone number found" if has_ph else "No phone number"], "" if has_ph else "ok")
    )
    tips = (
        '<div class="tips"><b>What to do:</b> don\'t click links or reply. Never share your OTP, PIN or CNIC — banks, '
        'JazzCash and Easypaisa never ask for them. Report to FIA Cybercrime (1991) or your telecom provider.</div>'
    ) if scam else ""

    st.markdown(f"""
    <div class="result" style="--c:{col};--g:{glow}">
      <div class="row">
        <div class="ring" style="--p:{pct}"><span>{pct}%</span></div>
        <div><div class="verdict">{emo} {head}</div>
        <div class="sub">Model confidence · {html.escape(result['model_name'])}</div></div>
      </div>
      <div class="sect">Suspicious words</div>
      <div class="chips">{chips(hits) if hits else chips(["none found"], "ok")}</div>
      <div class="sect">Other signals</div>
      <div class="chips">{signals}</div>
      {tips}
    </div>""", unsafe_allow_html=True)

    show_detailed_analysis(result["message"])

st.markdown('<div class="foot">ScamSense PK · Air University Kamra · A warning aid, not a guarantee — always double-check with your bank.</div>',
            unsafe_allow_html=True)
