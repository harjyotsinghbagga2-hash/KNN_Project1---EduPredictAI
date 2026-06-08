import streamlit as st
import numpy as np
import joblib
import pandas as pd

st.set_page_config(
    page_title="EduPredict · AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=Outfit:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {
  --gold:    #d4a843;
  --gold2:   #f0c96b;
  --teal:    #00d4aa;
  --rose:    #ff6b8a;
  --ink:     #08090f;
  --ink2:    #0d1017;
  --surface: rgba(255,255,255,0.03);
  --border:  rgba(212,168,67,0.18);
  --text:    #e8e0d0;
  --muted:   #6b7280;
}

/* ═══ RESET ═══ */
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body{scroll-behavior:smooth}

/* ═══ BACKGROUND — layered aurora ═══ */
[data-testid="stAppViewContainer"]{
  background: var(--ink) !important;
  font-family: 'Outfit', sans-serif;
  color: var(--text);
  position: relative;
  overflow-x: hidden;
}

/* aurora blobs */
[data-testid="stAppViewContainer"]::before{
  content:'';
  position:fixed; inset:0; pointer-events:none; z-index:0;
  background:
    radial-gradient(ellipse 55% 45% at 8% 15%,  rgba(212,168,67,.13) 0%, transparent 65%),
    radial-gradient(ellipse 40% 55% at 92% 5%,  rgba(0,212,170,.10) 0%, transparent 60%),
    radial-gradient(ellipse 50% 35% at 50% 85%, rgba(255,107,138,.08) 0%, transparent 60%),
    radial-gradient(ellipse 70% 30% at 20% 60%, rgba(0,212,170,.06) 0%, transparent 55%);
  animation: aurora 18s ease-in-out infinite alternate;
}
@keyframes aurora{
  0%  {opacity:.8; filter:blur(0px)}
  50% {opacity:1;  filter:blur(2px)}
  100%{opacity:.7; filter:blur(0px)}
}

/* grid overlay */
[data-testid="stAppViewContainer"]::after{
  content:'';
  position:fixed; inset:0; pointer-events:none; z-index:0;
  background-image:
    linear-gradient(rgba(212,168,67,.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(212,168,67,.04) 1px, transparent 1px);
  background-size: 60px 60px;
  mask-image: radial-gradient(ellipse 80% 80% at 50% 50%, black 40%, transparent 100%);
}

[data-testid="stMain"]{position:relative;z-index:1}
[data-testid="stHeader"]{background:transparent !important}
[data-testid="stToolbar"]{display:none !important}
#MainMenu,footer{visibility:hidden}
.block-container{padding:0 2.5rem 4rem !important; max-width:1340px; margin:0 auto}

/* ═══ HERO ═══ */
.hero{
  padding: 4rem 0 3rem;
  text-align: center;
  position: relative;
}
.hero-eyebrow{
  display:inline-flex; align-items:center; gap:.5rem;
  font-family:'Space Mono',monospace;
  font-size:.65rem; letter-spacing:.25em; text-transform:uppercase;
  color: var(--gold);
  background: rgba(212,168,67,.08);
  border: 1px solid rgba(212,168,67,.25);
  border-radius:2px;
  padding:.4rem 1rem;
  margin-bottom:1.8rem;
  animation: fadeUp .6s ease both;
}
.hero-eyebrow span{ width:6px;height:6px;border-radius:50%;background:var(--gold);display:inline-block;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.7)}}

.hero-title{
  font-family:'Playfair Display',serif;
  font-size: clamp(3.2rem,7vw,6.5rem);
  font-weight:900; line-height:1.0;
  color: var(--text);
  margin-bottom:1rem;
  animation: fadeUp .7s ease .1s both;
}
.hero-title em{
  font-style:italic;
  background: linear-gradient(130deg, var(--gold) 0%, var(--gold2) 40%, var(--teal) 100%);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
}
.hero-sub{
  font-size:1rem; font-weight:300; color:var(--muted); line-height:1.8;
  max-width:520px; margin:0 auto 2.5rem;
  animation: fadeUp .8s ease .2s both;
}
@keyframes fadeUp{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:translateY(0)}}

/* decorative line */
.hero-line{
  width:1px; height:60px;
  background: linear-gradient(to bottom, transparent, var(--gold), transparent);
  margin:0 auto 2.5rem;
  animation: fadeUp .9s ease .3s both;
}

/* ═══ STAT STRIP ═══ */
.stat-strip{
  display:grid; grid-template-columns:repeat(4,1fr); gap:1px;
  background: var(--border);
  border:1px solid var(--border);
  border-radius:4px;
  margin-bottom:3.5rem;
  overflow:hidden;
  animation: fadeUp 1s ease .35s both;
}
.stat-cell{
  background:var(--ink2);
  padding:1.4rem 1rem;
  text-align:center;
  position:relative;
  transition:background .3s;
}
.stat-cell:hover{background:rgba(212,168,67,.06)}
.stat-cell::after{
  content:'';
  position:absolute; bottom:0; left:20%; right:20%; height:1px;
  background:linear-gradient(90deg,transparent,var(--gold),transparent);
  opacity:0; transition:opacity .3s;
}
.stat-cell:hover::after{opacity:1}
.stat-n{
  font-family:'Playfair Display',serif;
  font-size:2rem; font-weight:700; color:var(--gold);
  display:block; line-height:1; margin-bottom:.3rem;
}
.stat-l{
  font-family:'Space Mono',monospace;
  font-size:.6rem; letter-spacing:.15em; text-transform:uppercase; color:var(--muted);
}

/* ═══ SECTION HEADER ═══ */
.sec-hd{
  display:flex; align-items:center; gap:.8rem;
  font-family:'Space Mono',monospace;
  font-size:.62rem; letter-spacing:.2em; text-transform:uppercase;
  color:var(--gold); margin-bottom:1rem;
}
.sec-hd::before{content:'';width:20px;height:1px;background:var(--gold)}
.sec-hd::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,rgba(212,168,67,.3),transparent)}

/* ═══ PANEL (glass card) ═══ */
.panel{
  background: linear-gradient(135deg, rgba(255,255,255,.035) 0%, rgba(255,255,255,.015) 100%);
  border:1px solid var(--border);
  border-radius:6px;
  padding:1.8rem;
  position:relative;
  overflow:hidden;
  transition:border-color .3s, box-shadow .3s;
  margin-bottom:1.4rem;
}
.panel::before{
  content:'';
  position:absolute; top:0;left:0;right:0; height:1px;
  background:linear-gradient(90deg,transparent,rgba(212,168,67,.5),transparent);
}
.panel::after{
  content:'';
  position:absolute; top:0;right:0;
  width:80px;height:80px;
  background:radial-gradient(circle,rgba(212,168,67,.07) 0%,transparent 70%);
  border-radius:50%;
}
.panel:hover{
  border-color:rgba(212,168,67,.38);
  box-shadow:0 0 40px rgba(212,168,67,.07), 0 8px 32px rgba(0,0,0,.5);
}

/* ═══ WIDGET OVERRIDES ═══ */
label, [data-testid="stWidgetLabel"] p, .stSlider label{
  font-family:'Space Mono',monospace !important;
  font-size:.6rem !important;
  letter-spacing:.15em !important;
  text-transform:uppercase !important;
  color:var(--muted) !important;
  font-weight:400 !important;
}

/* sliders */
[data-testid="stSlider"] [data-baseweb="slider"]>div:first-child{
  background:rgba(255,255,255,.08) !important;
  height:4px !important; border-radius:999px;
}
[data-testid="stSlider"]>div>div>div{
  background:linear-gradient(90deg,var(--gold),var(--teal)) !important;
}
[data-testid="stSlider"] [role="slider"]{
  background:var(--ink) !important;
  border:2px solid var(--gold) !important;
  width:18px !important; height:18px !important;
  box-shadow:0 0 12px rgba(212,168,67,.6),0 0 24px rgba(212,168,67,.25) !important;
}

/* selectbox */
[data-testid="stSelectbox"]>div>div{
  background:rgba(255,255,255,.04) !important;
  border:1px solid rgba(212,168,67,.22) !important;
  border-radius:4px !important;
  color:var(--text) !important;
  font-family:'Outfit',sans-serif !important;
  font-size:.9rem !important;
  transition:border-color .25s, box-shadow .25s;
}
[data-testid="stSelectbox"]>div>div:hover{
  border-color:rgba(212,168,67,.55) !important;
  box-shadow:0 0 16px rgba(212,168,67,.12) !important;
}
[data-testid="stSelectbox"] svg{fill:var(--gold) !important}

/* value display on sliders */
[data-testid="stSlider"] [data-testid="stTickBar"]{display:none}

/* ═══ PREDICT BUTTON ═══ */
.stButton>button{
  width:100% !important;
  padding:1.1rem 2rem !important;
  font-family:'Playfair Display',serif !important;
  font-size:1.15rem !important;
  font-weight:700 !important;
  font-style:italic !important;
  letter-spacing:.04em !important;
  color:var(--ink) !important;
  background:linear-gradient(135deg, var(--gold) 0%, var(--gold2) 60%, var(--teal) 100%) !important;
  border:none !important;
  border-radius:4px !important;
  cursor:pointer !important;
  position:relative !important;
  overflow:hidden !important;
  box-shadow:
    0 4px 20px rgba(212,168,67,.45),
    0 1px 0 rgba(255,255,255,.3) inset !important;
  transition:all .35s ease !important;
}
.stButton>button::before{
  content:'';
  position:absolute; top:-50%;left:-60%;
  width:40%;height:200%;
  background:rgba(255,255,255,.25);
  transform:skewX(-20deg);
  transition:left .5s ease;
}
.stButton>button:hover{
  transform:translateY(-3px) !important;
  box-shadow:
    0 10px 40px rgba(212,168,67,.55),
    0 1px 0 rgba(255,255,255,.35) inset !important;
  filter:brightness(1.06) !important;
}
.stButton>button:hover::before{left:140% !important}

/* ═══ RESULT CARD ═══ */
.result-outer{
  position:relative;
  border-radius:6px;
  padding:2.5rem 2rem;
  text-align:center;
  margin-top:1rem;
  overflow:hidden;
  animation:resultPop .6s cubic-bezier(.34,1.56,.64,1) both;
}
@keyframes resultPop{
  from{opacity:0;transform:scale(.8) translateY(24px)}
  to  {opacity:1;transform:scale(1) translateY(0)}
}

/* orbit rings */
.result-outer::before,.result-outer::after{
  content:'';position:absolute;border-radius:50%;
  top:50%;left:50%;transform:translate(-50%,-50%);
}
.result-outer::before{
  width:280px;height:280px;
  border:1px dashed rgba(255,255,255,.07);
  animation:orbit 22s linear infinite;
}
.result-outer::after{
  width:180px;height:180px;
  border:1px dashed rgba(255,255,255,.05);
  animation:orbit 14s linear infinite reverse;
}
@keyframes orbit{to{transform:translate(-50%,-50%) rotate(360deg)}}

.r-high{
  background:linear-gradient(135deg,rgba(0,212,170,.18),rgba(0,212,170,.06));
  border:1px solid rgba(0,212,170,.4);
  box-shadow:0 0 80px rgba(0,212,170,.18),0 12px 40px rgba(0,0,0,.5);
}
.r-medium{
  background:linear-gradient(135deg,rgba(212,168,67,.18),rgba(212,168,67,.06));
  border:1px solid rgba(212,168,67,.4);
  box-shadow:0 0 80px rgba(212,168,67,.18),0 12px 40px rgba(0,0,0,.5);
}
.r-low{
  background:linear-gradient(135deg,rgba(255,107,138,.18),rgba(255,107,138,.06));
  border:1px solid rgba(255,107,138,.4);
  box-shadow:0 0 80px rgba(255,107,138,.18),0 12px 40px rgba(0,0,0,.5);
}

.r-icon{font-size:3rem;margin-bottom:.8rem;display:block;position:relative;z-index:1;animation:float 3s ease-in-out infinite}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
.r-grade{
  font-family:'Playfair Display',serif;
  font-size:3.6rem;font-weight:900;font-style:italic;
  display:block;line-height:1;margin-bottom:.3rem;position:relative;z-index:1;
}
.r-tag{
  font-family:'Space Mono',monospace;
  font-size:.58rem;letter-spacing:.22em;text-transform:uppercase;
  opacity:.5;margin-bottom:1.2rem;display:block;position:relative;z-index:1;
}
.r-desc{
  font-size:.9rem;line-height:1.7;opacity:.75;
  max-width:300px;margin:0 auto;position:relative;z-index:1;
}

/* placeholder */
.placeholder{
  border:1px dashed rgba(212,168,67,.15);
  border-radius:6px;padding:3.5rem 1.5rem;text-align:center;
  background:rgba(212,168,67,.02);
}
.ph-icon{font-size:3rem;margin-bottom:1rem;opacity:.4;display:block}
.ph-title{
  font-family:'Playfair Display',serif;font-size:1.3rem;font-style:italic;
  color:var(--gold);opacity:.5;margin-bottom:.5rem;
}
.ph-sub{font-size:.8rem;color:var(--muted);line-height:1.6}

/* ═══ FOOTER ═══ */
.footer{
  text-align:center;padding:2.5rem 1rem 1rem;
  font-family:'Space Mono',monospace;
  font-size:.58rem;letter-spacing:.15em;text-transform:uppercase;color:#2a2f3a;
}
.footer span{color:rgba(212,168,67,.3)}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ── load model ──
@st.cache_resource
def load_artifacts():
    model   = joblib.load("model (1).pkl")
    scaler  = joblib.load("scaler (1).pkl")
    columns = joblib.load("columns (1).pkl")
    return model, scaler, columns

try:
    model, scaler, columns = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

# ═══════════════════════════════════════
#  HERO
# ═══════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow"><span></span> K-Nearest Neighbours &nbsp;·&nbsp; xAPI-Edu-Data &nbsp;·&nbsp; Real-Time Inference</div>
  <h1 class="hero-title">Predict Student<br><em>Performance</em></h1>
  <p class="hero-sub">An elegantly crafted AI system that reads engagement signals and demographic context to forecast academic outcomes — instantly.</p>
  <div class="hero-line"></div>
</div>
""", unsafe_allow_html=True)

# ── stat strip ──
st.markdown("""
<div class="stat-strip">
  <div class="stat-cell">
    <span class="stat-n">480+</span>
    <span class="stat-l">Training Records</span>
  </div>
  <div class="stat-cell">
    <span class="stat-n">KNN·15</span>
    <span class="stat-l">Model Architecture</span>
  </div>
  <div class="stat-cell">
    <span class="stat-n">~84%</span>
    <span class="stat-l">Test Accuracy</span>
  </div>
  <div class="stat-cell">
    <span class="stat-n">H / M / L</span>
    <span class="stat-l">Output Classes</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"Could not load model artifacts — ensure model.pkl, scaler.pkl, columns.pkl are present.\n\n`{load_error}`")
    st.stop()

# ═══════════════════════════════════════
#  LAYOUT
# ═══════════════════════════════════════
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    # ─ Engagement ─
    st.markdown('<div class="sec-hd">Engagement Metrics</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    ea, eb = st.columns(2)
    with ea:
        raised_hands       = st.slider("Raised Hands",           0, 100, 50)
        announcements_view = st.slider("Announcements Viewed",   0, 100, 40)
    with eb:
        visited_resources  = st.slider("Visited Resources",      0, 100, 60)
        discussion         = st.slider("Discussion",             0, 100, 30)
    st.markdown('</div>', unsafe_allow_html=True)

    # ─ Personal ─
    st.markdown('<div class="sec-hd">Personal Information</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    pa, pb = st.columns(2)
    nat_list = ["Egypt","Iran","Iraq","Jordan","Kuwait","Libya","Morocco",
                "Palestine","Saudi Arabia","Syria","Tunisia","USA","Lebanon","Venezuela"]
    with pa:
        gender      = st.selectbox("Gender",      ["Male","Female"])
        nationality = st.selectbox("Nationality", nat_list)
        relation    = st.selectbox("Responsible Parent", ["Father","Mother"])
    with pb:
        semester      = st.selectbox("Semester",       ["First (F)","Second (S)"])
        place_of_birth= st.selectbox("Place of Birth", nat_list)
    st.markdown('</div>', unsafe_allow_html=True)

    # ─ Academic ─
    st.markdown('<div class="sec-hd">Academic Profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    aa, ab_ = st.columns(2)
    with aa:
        stage_id = st.selectbox("Stage", ["Lower Level","Middle School","High School"])
        topic    = st.selectbox("Subject", ["IT","Math","Arabic","Science","English","Quran",
                                            "Spanish","French","History","Biology","Chemistry","Geology"])
    with ab_:
        grade_id = st.selectbox("Grade", [f"G-{g:02d}" for g in [2,4,5,6,7,8,9,10,11,12]])
        section  = st.selectbox("Section", ["A","B","C"])
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

    # ─ Parent & Attendance ─
    st.markdown('<div class="sec-hd">Parent &amp; Attendance</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    parent_survey  = st.selectbox("Parent Answered Survey",       ["Yes","No"])
    school_satisfy = st.selectbox("Parent School Satisfaction",   ["Good","Bad"])
    absence_days   = st.selectbox("Student Absence Days",         ["Under 7 days","Above 7 days"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)
    predict_btn = st.button("✦  Reveal Prediction", use_container_width=True)
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ─ Result ─
    if predict_btn:
        nat_map = {
            "Egypt":"Egypt","Iran":"Iran","Iraq":"Iraq","Jordan":"Jordan",
            "Kuwait":"KW","Libya":"Lybia","Morocco":"Morocco","Palestine":"Palestine",
            "Saudi Arabia":"SaudiArabia","Syria":"Syria","Tunisia":"Tunis",
            "USA":"USA","Lebanon":"lebanon","Venezuela":"venzuela"
        }
        pob_map = {
            "Egypt":"Egypt","Iran":"Iran","Iraq":"Iraq","Jordan":"Jordan",
            "Kuwait":"KuwaIT","Libya":"Lybia","Morocco":"Morocco","Palestine":"Palestine",
            "Saudi Arabia":"SaudiArabia","Syria":"Syria","Tunisia":"Tunis",
            "USA":"USA","Lebanon":"lebanon","Venezuela":"venzuela"
        }
        stage_map = {"Lower Level":"lowerlevel","Middle School":"MiddleSchool","High School":"HighSchool"}
        sem_map   = {"First (F)":"F","Second (S)":"S"}
        rel_map   = {"Father":"Father","Mother":"Mum"}
        g_map     = {"Male":"M","Female":"F"}

        row = {c:0 for c in columns}
        row["raisedhands"]       = raised_hands
        row["VisITedResources"]  = visited_resources
        row["AnnouncementsView"] = announcements_view
        row["Discussion"]        = discussion

        row[f"gender_{g_map[gender]}"] = 1

        n = nat_map[nationality]
        if f"NationalITy_{n}" in row: row[f"NationalITy_{n}"] = 1

        p = pob_map[place_of_birth]
        if f"PlaceofBirth_{p}" in row: row[f"PlaceofBirth_{p}"] = 1

        s = stage_map[stage_id]
        if f"StageID_{s}" in row: row[f"StageID_{s}"] = 1

        if f"GradeID_{grade_id}" in row: row[f"GradeID_{grade_id}"] = 1
        if f"SectionID_{section}" in row: row[f"SectionID_{section}"] = 1
        if f"Topic_{topic}" in row: row[f"Topic_{topic}"] = 1

        sm = sem_map[semester]
        if f"Semester_{sm}" in row: row[f"Semester_{sm}"] = 1

        rm = rel_map[relation]
        if f"Relation_{rm}" in row: row[f"Relation_{rm}"] = 1

        ps = "Yes" if parent_survey=="Yes" else "No"
        if f"ParentAnsweringSurvey_{ps}" in row: row[f"ParentAnsweringSurvey_{ps}"] = 1

        sc = "Good" if school_satisfy=="Good" else "Bad"
        if f"ParentschoolSatisfaction_{sc}" in row: row[f"ParentschoolSatisfaction_{sc}"] = 1

        ab = "Under-7" if absence_days=="Under 7 days" else "Above-7"
        if f"StudentAbsenceDays_{ab}" in row: row[f"StudentAbsenceDays_{ab}"] = 1

        X_in  = pd.DataFrame([row])[columns]
        X_sc  = scaler.transform(X_in)
        pred  = model.predict(X_sc)[0]

        label_map = {0:"Medium",1:"Low",2:"High"}
        result = label_map[pred]

        cfgs = {
            "High": {
                "cls":"r-high","icon":"🏆","grade":"High","color":"#00d4aa",
                "desc":"Exceptional engagement detected. This student is on a trajectory for outstanding academic achievement."
            },
            "Medium": {
                "cls":"r-medium","icon":"📖","grade":"Medium","color":"#d4a843",
                "desc":"Solid performance profile. Consistent effort with targeted support can elevate this student further."
            },
            "Low": {
                "cls":"r-low","icon":"🔔","grade":"Low","color":"#ff6b8a",
                "desc":"Early intervention recommended. Addressing engagement gaps now can meaningfully shift outcomes."
            },
        }
        c = cfgs[result]
        st.markdown(f"""
        <div class="result-outer {c['cls']}">
          <span class="r-icon">{c['icon']}</span>
          <span class="r-grade" style="color:{c['color']}">{c['grade']}</span>
          <span class="r-tag">Predicted Performance Class</span>
          <p class="r-desc">{c['desc']}</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="placeholder">
          <span class="ph-icon">◈</span>
          <div class="ph-title">Awaiting Input</div>
          <p class="ph-sub">Complete the student profile on the left,<br>then press <em>Reveal Prediction</em>.</p>
        </div>
        """, unsafe_allow_html=True)

# ─ footer ─
st.markdown("""
<div class="footer">
  EduPredict AI &nbsp;<span>·</span>&nbsp; KNN Classification &nbsp;<span>·</span>&nbsp;
  xAPI-Edu-Data &nbsp;<span>·</span>&nbsp; Built with Streamlit
</div>
""", unsafe_allow_html=True)
