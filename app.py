"""
AI Fake News & Deepfake-Text Detector with Explanation
======================================================
Interactive Streamlit web application featuring:
  1. Fake vs. Real news classification (TF-IDF + best scikit-learn model)
  2. LIME explainability (word highlighting + contribution bar chart, with coefficient fallback)
  3. Explainable AI-generated ("deepfake-text") heuristic estimator
  4. Futuristic LIGHT glassmorphism UI with lightweight 3D Three.js animations across sections
     (with pure CSS 3D fallbacks for offline / no-WebGL environments)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from train_model import STOPWORDS, clean_text

try:
    from lime.lime_text import LimeTextExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False

# Relative paths (OS-independent)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
STYLE_PATH = ASSETS_DIR / "style.css"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATASET_PATH = BASE_DIR / "dataset.csv"

MIN_CHARS = 45
MIN_WORDS = 10

# Sample articles for quick live demonstration
SAMPLE_REAL = (
    "Senate negotiators reached a tentative bipartisan agreement Tuesday evening on a major federal "
    "spending bill aimed at avoiding a partial government shutdown before Friday's midnight deadline. "
    "Congressional leaders from both parties said the compromise package would fund core transportation, "
    "defense, and public health agencies through the end of the fiscal year while trimming several "
    "contested administrative accounts. House Republicans insisted the measure must include stricter "
    "oversight provisions, while Senate Democrats secured additional support for disaster relief and "
    "rural infrastructure grants. A floor vote is expected later this week after lawmakers finish "
    "reviewing the final legislative text."
)

SAMPLE_FAKE = (
    "BREAKING SHOCKING BOMBSHELL: Secret government documents leaked late last night prove that top "
    "officials have been hiding a massive conspiracy to ban all private bank accounts by Friday morning! "
    "Mainstream media refuses to tell you the truth because they are totally paid off by global elites "
    "who want to control every citizen in America. Insiders say a mysterious underground network just "
    "exposed the entire plot with undeniable proof that will destroy the establishment forever. "
    "Share this article immediately before it gets deleted and censored from the internet! Wake up people, "
    "this is the biggest scandal in human history and they are panicking right now!!"
)

SAMPLE_AI_STYLE = (
    "In today's rapidly evolving geopolitical landscape, international policymakers face multifaceted "
    "challenges that require balanced and collaborative solutions. Furthermore, it is important to note "
    "that technological innovation plays a pivotal role in shaping modern economic resilience. "
    "Moreover, stakeholders across diverse sectors must leverage data-driven frameworks to foster "
    "sustainable growth and enhance institutional transparency. Additionally, recent initiatives "
    "underscore the significance of cross-border cooperation in addressing shared global priorities. "
    "By fostering continuous dialogue and embracing comprehensive strategies, governments can navigate "
    "uncertainty effectively. In conclusion, the evolving tapestry of global diplomacy highlights the "
    "enduring importance of adaptability, foresight, and strategic alignment for long-term prosperity."
)

AI_TRANSITION_PHRASES = [
    "furthermore", "moreover", "additionally", "in conclusion", "it is important to note",
    "plays a pivotal role", "rapidly evolving", "multifaceted", "comprehensive",
    "underscore", "underscores", "tapestry", "delve into", "leverage", "foster",
    "stakeholders", "landscape", "seamless", "noteworthy", "ultimately",
    "in summary", "consequently", "holistic", "paradigm", "ever-changing",
    "testament to", "it is worth noting", "crucial role", "enduring importance",
]


# ---------------------------------------------------------------------------
# Helpers: CSS, Artifacts & Caching
# ---------------------------------------------------------------------------

def render_html_embed(html_doc: str, height: int) -> None:
    """Embed trusted local HTML/JS cleanly using `st.iframe` (no deprecation warning)."""
    if hasattr(st, "iframe"):
        st.iframe(html_doc, height=height, width="stretch")
    else:
        import streamlit.components.v1 as components
        components.html(html_doc, height=height, scrolling=False)


def load_css(css_path: Path = STYLE_PATH) -> None:
    """Inject custom light glassmorphism CSS from `assets/style.css`."""
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the serialized ML model, TF-IDF vectorizer, and evaluation metrics JSON."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metrics = None
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, vectorizer, metrics


@st.cache_data(show_spinner=False)
def load_dataset_cached(path_str: str) -> pd.DataFrame | None:
    """Load `dataset.csv` with caching for fast Dataset Explorer rendering."""
    p = Path(path_str)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df["word_count"] = df["text"].str.split().str.len()
    return df


# ---------------------------------------------------------------------------
# Light-Theme 3D Animated Components (Three.js + CSS 3D Fallbacks)
# ---------------------------------------------------------------------------

def render_3d_hero(height: int = 238) -> None:
    """
    Render a luminous light-theme 3D hero banner using Three.js via CDN.
    Features a rotating sapphire/cyan geodesic globe, twin orbital rings,
    floating glass cubes, neural particle cloud, mouse parallax, and a
    pure CSS 3D fallback if WebGL/CDN is unavailable.
    """
    hero_html = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Poppins:wght@400;500;600&display=swap" rel="stylesheet">
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          overflow: hidden;
          font-family: 'Poppins', -apple-system, sans-serif;
          color: #0f172a;
        }
        .hero {
          position: relative;
          width: 100%;
          height: 224px;
          border-radius: 22px;
          overflow: hidden;
          background:
            radial-gradient(circle at 78% 46%, rgba(14, 165, 233, 0.22), transparent 44%),
            radial-gradient(circle at 18% 82%, rgba(124, 58, 237, 0.16), transparent 50%),
            radial-gradient(circle at 50% 10%, rgba(219, 39, 119, 0.10), transparent 45%),
            linear-gradient(125deg, #ffffff 0%, #eef5ff 54%, #f5f3ff 100%);
          border: 1.5px solid rgba(2, 132, 199, 0.24);
          box-shadow: 0 14px 36px rgba(15, 23, 42, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.9);
          display: flex;
          align-items: center;
          padding: 0 34px;
        }
        #bg-canvas {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          display: block;
          z-index: 1;
        }
        /* Pure CSS 3D fallback cube shown if WebGL / CDN fails */
        .css3d-fallback {
          display: none;
          position: absolute;
          right: 78px;
          top: 50%;
          transform: translateY(-50%);
          perspective: 600px;
          z-index: 2;
        }
        .cube {
          width: 96px;
          height: 96px;
          position: relative;
          transform-style: preserve-3d;
          animation: spinCube 12s linear infinite;
        }
        .face {
          position: absolute;
          width: 96px;
          height: 96px;
          border: 2px solid rgba(2, 132, 199, 0.72);
          background: rgba(124, 58, 237, 0.10);
          box-shadow: inset 0 0 18px rgba(14, 165, 233, 0.16);
        }
        .f1 { transform: rotateY(0deg) translateZ(48px); }
        .f2 { transform: rotateY(90deg) translateZ(48px); }
        .f3 { transform: rotateY(180deg) translateZ(48px); }
        .f4 { transform: rotateY(-90deg) translateZ(48px); }
        .f5 { transform: rotateX(90deg) translateZ(48px); }
        .f6 { transform: rotateX(-90deg) translateZ(48px); }
        @keyframes spinCube {
          from { transform: rotateX(22deg) rotateY(0deg); }
          to   { transform: rotateX(382deg) rotateY(360deg); }
        }
        .content {
          position: relative;
          z-index: 3;
          max-width: 57%;
          pointer-events: none;
        }
        .badge {
          display: inline-block;
          padding: 4px 12px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 600;
          letter-spacing: 0.11em;
          text-transform: uppercase;
          color: #0369a1;
          background: rgba(2, 132, 199, 0.10);
          border: 1px solid rgba(2, 132, 199, 0.34);
          margin-bottom: 10px;
        }
        h1 {
          font-family: 'Orbitron', 'Poppins', sans-serif;
          font-size: clamp(20px, 2.8vw, 30px);
          font-weight: 800;
          line-height: 1.18;
          background: linear-gradient(90deg, #0f172a 0%, #0284c7 45%, #7c3aed 78%, #db2777 100%);
          -webkit-background-clip: text;
          background-clip: text;
          color: transparent;
          margin-bottom: 9px;
        }
        p {
          font-size: 13.5px;
          color: #334155;
          line-height: 1.52;
          max-width: 540px;
        }
        .chips {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
          margin-top: 12px;
        }
        .chip {
          font-size: 11px;
          font-weight: 600;
          padding: 4px 11px;
          border-radius: 9px;
          background: rgba(255, 255, 255, 0.86);
          border: 1px solid rgba(124, 58, 237, 0.28);
          color: #4c1d95;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        @media (max-width: 640px) {
          .content { max-width: 100%; }
          .css3d-fallback { display: none !important; }
        }
      </style>
    </head>
    <body>
      <div class="hero" id="hero">
        <canvas id="bg-canvas"></canvas>
        <div class="css3d-fallback" id="fallback">
          <div class="cube">
            <div class="face f1"></div><div class="face f2"></div>
            <div class="face f3"></div><div class="face f4"></div>
            <div class="face f5"></div><div class="face f6"></div>
          </div>
        </div>
        <div class="content">
          <div class="badge">● NLP + Explainable AI + Deepfake-Text Check</div>
          <h1>AI Fake News &amp; Deepfake-Text Detector</h1>
          <p>Paste any headline or news article to verify credibility, visualize LIME word-level explanations, and estimate whether the prose appears AI-generated or human-written.</p>
          <div class="chips">
            <span class="chip">TF-IDF + ML Models</span>
            <span class="chip">LIME Explainability</span>
            <span class="chip">Stylometric AI Estimator</span>
          </div>
        </div>
      </div>

      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
              onerror="document.getElementById('fallback').style.display='block';"></script>
      <script>
        (function init3D() {
          const canvas = document.getElementById('bg-canvas');
          const fallback = document.getElementById('fallback');
          const hero = document.getElementById('hero');
          if (!window.THREE) { fallback.style.display = 'block'; return; }
          try {
            const scene = new THREE.Scene();
            const width = hero.clientWidth || 900;
            const height = hero.clientHeight || 224;
            const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 100);
            camera.position.z = 5.2;

            const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
            renderer.setSize(width, height);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

            const group = new THREE.Group();
            group.position.set(3.55, 0.0, 0);
            scene.add(group);

            const globe = new THREE.Mesh(
              new THREE.IcosahedronGeometry(1.56, 2),
              new THREE.MeshBasicMaterial({ color: 0x0284c7, wireframe: true, transparent: true, opacity: 0.42 })
            );
            group.add(globe);

            const innerCore = new THREE.Mesh(
              new THREE.OctahedronGeometry(0.92, 1),
              new THREE.MeshBasicMaterial({ color: 0xdb2777, wireframe: true, transparent: true, opacity: 0.56 })
            );
            group.add(innerCore);

            const ring1 = new THREE.Mesh(
              new THREE.TorusGeometry(2.02, 0.022, 12, 80),
              new THREE.MeshBasicMaterial({ color: 0x7c3aed, transparent: true, opacity: 0.65 })
            );
            ring1.rotation.x = Math.PI / 2.5;
            group.add(ring1);

            const ring2 = new THREE.Mesh(
              new THREE.TorusGeometry(1.86, 0.014, 12, 80),
              new THREE.MeshBasicMaterial({ color: 0x0891b2, transparent: true, opacity: 0.50 })
            );
            ring2.rotation.y = Math.PI / 3.2;
            ring2.rotation.x = Math.PI / 4;
            group.add(ring2);

            // Light-theme subtle neural particle field
            const count = 210;
            const pos = new Float32Array(count * 3);
            for (let i = 0; i < count; i++) {
              pos[i * 3] = (Math.random() - 0.5) * 13;
              pos[i * 3 + 1] = (Math.random() - 0.5) * 4.8;
              pos[i * 3 + 2] = (Math.random() - 0.5) * 4.5;
            }
            const pGeo = new THREE.BufferGeometry();
            pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
            const particles = new THREE.Points(
              pGeo,
              new THREE.PointsMaterial({ color: 0x0284c7, size: 0.055, transparent: true, opacity: 0.45 })
            );
            scene.add(particles);

            // Floating mini cubes
            const miniGeo = new THREE.BoxGeometry(0.30, 0.30, 0.30);
            const cubes = [];
            const specs = [
              { pos: [1.65, 1.15, 0.4], color: 0x7c3aed },
              { pos: [1.85, -1.05, 0.2], color: 0x0284c7 },
              { pos: [5.15, 0.92, -0.4], color: 0xdb2777 },
              { pos: [4.95, -0.98, -0.6], color: 0x0891b2 },
            ];
            specs.forEach((s) => {
              const m = new THREE.Mesh(
                miniGeo,
                new THREE.MeshBasicMaterial({ color: s.color, wireframe: true, transparent: true, opacity: 0.62 })
              );
              m.position.set(s.pos[0], s.pos[1], s.pos[2]);
              scene.add(m);
              cubes.push(m);
            });

            let mx = 0, my = 0;
            hero.addEventListener('mousemove', (e) => {
              const r = hero.getBoundingClientRect();
              mx = ((e.clientX - r.left) / r.width - 0.5) * 2;
              my = ((e.clientY - r.top) / r.height - 0.5) * 2;
            });

            window.addEventListener('resize', () => {
              const w = hero.clientWidth || 900;
              const h = hero.clientHeight || 224;
              camera.aspect = w / h;
              camera.updateProjectionMatrix();
              renderer.setSize(w, h);
            });

            let t = 0;
            function animate() {
              requestAnimationFrame(animate);
              t += 0.009;
              globe.rotation.y += 0.0055;
              globe.rotation.x += 0.002;
              innerCore.rotation.y -= 0.011;
              innerCore.rotation.z += 0.006;
              ring1.rotation.z += 0.005;
              ring2.rotation.z -= 0.006;
              particles.rotation.y = t * 0.055;

              group.position.x += ((3.55 + mx * 0.28) - group.position.x) * 0.05;
              group.position.y += ((-my * 0.20) - group.position.y) * 0.05;

              cubes.forEach((c, i) => {
                c.rotation.x += 0.01 + i * 0.002;
                c.rotation.y += 0.013;
                c.position.y += Math.sin(t * 2.0 + i) * 0.0026;
              });
              renderer.render(scene, camera);
            }
            animate();
          } catch (e) { fallback.style.display = 'block'; }
        })();
      </script>
    </body>
    </html>
    """
    render_html_embed(hero_html, height=height)


def render_3d_section_banner(title: str, subtitle: str, badge: str, scene_mode: str = "knot", height: int = 152) -> None:
    """
    Render a compact, luminous 3D animated header banner for secondary pages
    (`Model Insights`, `Dataset Explorer`, `About & Ethics`).

    `scene_mode`:
      - 'knot'    -> rotating torus-knot analytics sculpture (Model Insights)
      - 'helix'   -> rotating 3D double-helix particle lattice (Dataset Explorer)
      - 'shield'  -> rotating dodecahedron wireframe + ring (About & Ethics)
    """
    banner_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&family=Poppins:wght@400;500;600&display=swap" rel="stylesheet">
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: transparent; overflow: hidden; font-family: 'Poppins', sans-serif; }}
        .wrap {{
          position: relative;
          width: 100%;
          height: 140px;
          border-radius: 18px;
          overflow: hidden;
          background:
            radial-gradient(circle at 86% 50%, rgba(124, 58, 237, 0.16), transparent 42%),
            radial-gradient(circle at 12% 20%, rgba(2, 132, 199, 0.14), transparent 45%),
            linear-gradient(120deg, #ffffff 0%, #eff6ff 55%, #f5f3ff 100%);
          border: 1.4px solid rgba(2, 132, 199, 0.22);
          box-shadow: 0 10px 26px rgba(15, 23, 42, 0.07);
          display: flex;
          align-items: center;
          padding: 0 28px;
        }}
        canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }}
        .txt {{ position: relative; z-index: 2; max-width: 62%; pointer-events: none; }}
        .bdg {{
          display: inline-block; font-size: 10px; font-weight: 700; letter-spacing: 0.12em;
          text-transform: uppercase; color: #7c3aed; background: rgba(124, 58, 237, 0.09);
          border: 1px solid rgba(124, 58, 237, 0.28); border-radius: 999px;
          padding: 2px 10px; margin-bottom: 6px;
        }}
        h2 {{
          font-family: 'Orbitron', sans-serif; font-size: clamp(19px, 2.5vw, 25px); font-weight: 800;
          background: linear-gradient(90deg, #0f172a 0%, #0284c7 48%, #7c3aed 100%);
          -webkit-background-clip: text; background-clip: text; color: transparent;
          margin-bottom: 4px;
        }}
        p {{ font-size: 12.8px; color: #475569; line-height: 1.45; }}
        .fb {{
          display: none; position: absolute; right: 56px; top: 50%; transform: translateY(-50%);
          width: 68px; height: 68px; border-radius: 50%; border: 2.5px solid #0284c7;
          border-top-color: #db2777; animation: spinFb 3.5s linear infinite; z-index: 2;
        }}
        @keyframes spinFb {{
          from {{ transform: translateY(-50%) rotateX(55deg) rotateZ(0deg); }}
          to   {{ transform: translateY(-50%) rotateX(55deg) rotateZ(360deg); }}
        }}
      </style>
    </head>
    <body>
      <div class="wrap" id="w">
        <canvas id="c"></canvas>
        <div class="fb" id="fb"></div>
        <div class="txt">
          <div class="bdg">{html.escape(badge)}</div>
          <h2>{html.escape(title)}</h2>
          <p>{html.escape(subtitle)}</p>
        </div>
      </div>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
              onerror="document.getElementById('fb').style.display='block';"></script>
      <script>
        (function() {{
          const canvas = document.getElementById('c');
          const wrap = document.getElementById('w');
          const fb = document.getElementById('fb');
          if (!window.THREE) {{ fb.style.display = 'block'; return; }}
          try {{
            const scene = new THREE.Scene();
            const w = wrap.clientWidth || 900, h = wrap.clientHeight || 140;
            const camera = new THREE.PerspectiveCamera(46, w / h, 0.1, 100);
            camera.position.z = 4.6;
            const renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true }});
            renderer.setSize(w, h);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

            const g = new THREE.Group();
            g.position.set(4.55, 0, 0);
            scene.add(g);

            const mode = {json.dumps(scene_mode)};
            if (mode === 'knot') {{
              const m1 = new THREE.Mesh(
                new THREE.TorusKnotGeometry(0.95, 0.24, 72, 10),
                new THREE.MeshBasicMaterial({{ color: 0x0284c7, wireframe: true, transparent: true, opacity: 0.45 }})
              );
              const m2 = new THREE.Mesh(
                new THREE.TorusGeometry(1.55, 0.025, 10, 64),
                new THREE.MeshBasicMaterial({{ color: 0xdb2777, transparent: true, opacity: 0.55 }})
              );
              m2.rotation.x = Math.PI / 2.8;
              g.add(m1, m2);
            }} else if (mode === 'helix') {{
              const matA = new THREE.MeshBasicMaterial({{ color: 0x0284c7 }});
              const matB = new THREE.MeshBasicMaterial({{ color: 0x7c3aed }});
              const geoS = new THREE.SphereGeometry(0.08, 10, 10);
              for (let i = -8; i <= 8; i++) {{
                const a = i * 0.48;
                const s1 = new THREE.Mesh(geoS, matA);
                s1.position.set(Math.cos(a) * 0.95, i * 0.14, Math.sin(a) * 0.95);
                const s2 = new THREE.Mesh(geoS, matB);
                s2.position.set(Math.cos(a + Math.PI) * 0.95, i * 0.14, Math.sin(a + Math.PI) * 0.95);
                g.add(s1, s2);
              }}
              g.rotation.z = 0.55;
            }} else {{
              const d = new THREE.Mesh(
                new THREE.DodecahedronGeometry(1.22, 0),
                new THREE.MeshBasicMaterial({{ color: 0x059669, wireframe: true, transparent: true, opacity: 0.52 }})
              );
              const r = new THREE.Mesh(
                new THREE.TorusGeometry(1.68, 0.024, 10, 64),
                new THREE.MeshBasicMaterial({{ color: 0x0284c7, transparent: true, opacity: 0.52 }})
              );
              r.rotation.x = Math.PI / 3;
              const core = new THREE.Mesh(
                new THREE.OctahedronGeometry(0.55, 0),
                new THREE.MeshBasicMaterial({{ color: 0x7c3aed, wireframe: true, transparent: true, opacity: 0.55 }})
              );
              g.add(d, r, core);
            }}

            let mx = 0, my = 0;
            wrap.addEventListener('mousemove', (e) => {{
              const r = wrap.getBoundingClientRect();
              mx = ((e.clientX - r.left) / r.width - 0.5) * 2;
              my = ((e.clientY - r.top) / r.height - 0.5) * 2;
            }});
            window.addEventListener('resize', () => {{
              const nw = wrap.clientWidth || 900, nh = wrap.clientHeight || 140;
              camera.aspect = nw / nh; camera.updateProjectionMatrix(); renderer.setSize(nw, nh);
            }});
            function anim() {{
              requestAnimationFrame(anim);
              g.rotation.y += 0.008;
              g.rotation.x += 0.003;
              g.position.x += ((4.55 + mx * 0.22) - g.position.x) * 0.06;
              g.position.y += ((-my * 0.14) - g.position.y) * 0.06;
              renderer.render(scene, camera);
            }}
            anim();
          }} catch (e) {{ fb.style.display = 'block'; }}
        }})();
      </script>
    </body>
    </html>
    """
    render_html_embed(banner_html, height=height)


# ---------------------------------------------------------------------------
# Prediction, Explainability & AI-Text Heuristic Engine
# ---------------------------------------------------------------------------

def predict_news(text: str, model, vectorizer) -> Dict:
    """Classify input text as REAL (0) or FAKE (1) and return probabilities."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]
    real_prob = float(proba[0])
    fake_prob = float(proba[1])
    pred_label = 1 if fake_prob >= 0.5 else 0
    confidence = max(real_prob, fake_prob)
    return {
        "label": pred_label,
        "label_name": "FAKE" if pred_label == 1 else "REAL",
        "real_prob": real_prob,
        "fake_prob": fake_prob,
        "confidence": confidence,
        "cleaned_text": cleaned,
    }


def explain_prediction(
    text: str,
    model,
    vectorizer,
    num_features: int = 12,
) -> Tuple[List[Tuple[str, float]], str]:
    """
    Explain why the classifier predicted FAKE or REAL using LIME (primary).
    Returns `(word, weight)` pairs where positive weight pushes toward FAKE (1)
    and negative weight pushes toward REAL (0), plus the method label used.
    """
    def predict_proba_fn(raw_texts: List[str]) -> np.ndarray:
        cleaned_batch = [clean_text(t) for t in raw_texts]
        return model.predict_proba(vectorizer.transform(cleaned_batch))

    if HAS_LIME:
        try:
            explainer = LimeTextExplainer(
                class_names=["REAL", "FAKE"],
                random_state=42,
                split_expression=r"\W+",
            )
            exp = explainer.explain_instance(
                text_instance=text,
                classifier_fn=predict_proba_fn,
                num_features=num_features,
                num_samples=250,
                labels=(1,),
            )
            weights = exp.as_list(label=1)
            filtered = [
                (str(w), float(score))
                for w, score in weights
                if abs(score) > 1e-4
                and len(str(w).strip()) > 2
                and str(w).lower() not in STOPWORDS
            ]
            if filtered:
                return filtered, "LIME Text Explainer"
        except Exception:
            pass

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    feature_names = vectorizer.get_feature_names_out()
    row = vec.tocoo()
    if hasattr(model, "coef_"):
        coef = model.coef_[0]
        contribs = [
            (str(feature_names[idx]), float(val * coef[idx]))
            for idx, val in zip(row.col, row.data)
        ]
    elif hasattr(model, "feature_log_prob_"):
        diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        contribs = [
            (str(feature_names[idx]), float(val * diff[idx]))
            for idx, val in zip(row.col, row.data)
        ]
    else:
        return [], "Unavailable"

    contribs.sort(key=lambda x: abs(x[1]), reverse=True)
    return contribs[:num_features], "TF-IDF Contribution Fallback"


def build_highlighted_html(text: str, word_weights: List[Tuple[str, float]]) -> str:
    """Highlight influential words inside the original article (red = FAKE, green = REAL)."""
    weight_map: Dict[str, float] = {}
    for term, weight in word_weights:
        for part in term.lower().split():
            if part not in weight_map or abs(weight) > abs(weight_map[part]):
                weight_map[part] = weight

    safe_parts: List[str] = []
    tokens = re.findall(r"[A-Za-z0-9']+|[^A-Za-z0-9']+", text)
    for tok in tokens:
        escaped = html.escape(tok)
        key = tok.lower().strip("'")
        if key in weight_map and tok.strip():
            w = weight_map[key]
            alpha = min(0.32, 0.12 + abs(w) * 1.1)
            if w > 0:
                safe_parts.append(
                    f'<span class="tok-fake" title="Pushes toward FAKE ({w:+.3f})" '
                    f'style="background:rgba(225,29,72,{alpha:.2f});">{escaped}</span>'
                )
            else:
                safe_parts.append(
                    f'<span class="tok-real" title="Pushes toward REAL ({w:+.3f})" '
                    f'style="background:rgba(5,150,105,{alpha:.2f});">{escaped}</span>'
                )
        else:
            safe_parts.append(escaped)

    return "".join(safe_parts).replace("\n", "<br>")


def _shannon_entropy(items: List[str]) -> float:
    """Compute normalized Shannon entropy (0..1) over a sequence of tokens."""
    if len(items) <= 1:
        return 0.5
    counts = Counter(items)
    total = len(items)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_ent = math.log2(len(counts)) if len(counts) > 1 else 1.0
    return float(entropy / max_ent) if max_ent > 0 else 0.5


def ai_text_score(text: str) -> Dict:
    """
    Estimate whether text looks AI-generated or human-written using simple,
    explainable stylometric heuristics (NOT a guarantee).
    """
    words = re.findall(r"[A-Za-z']+", text.lower())
    n_words = max(1, len(words))

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 3]
    sent_lengths = [len(re.findall(r"[A-Za-z']+", s)) for s in sentences]

    if len(sent_lengths) >= 2:
        mean_len = float(np.mean(sent_lengths))
        std_len = float(np.std(sent_lengths))
        cv = std_len / mean_len if mean_len > 0 else 0.5
    else:
        cv = 0.45
    uniformity_ai = float(np.clip(1.0 - (cv / 0.72), 0.05, 0.96))

    unique_words = len(set(words))
    ttr = unique_words / n_words
    if n_words >= 40:
        richness_ai = float(np.clip((0.72 - ttr) / 0.40, 0.05, 0.92))
    else:
        richness_ai = float(np.clip((0.84 - ttr) / 0.40, 0.10, 0.85))

    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    if bigrams:
        bg_counts = Counter(bigrams)
        repeated_bg = sum(c - 1 for c in bg_counts.values() if c > 1)
        bigram_rep_ratio = repeated_bg / len(bigrams)
    else:
        bigram_rep_ratio = 0.0
    starters = [s.split()[0].lower() for s in sentences if s.split()]
    starter_rep = 1.0 - (len(set(starters)) / len(starters)) if len(starters) >= 2 else 0.0
    repetition_ai = float(np.clip(bigram_rep_ratio * 2.8 + starter_rep * 0.55, 0.05, 0.95))

    expressive_marks = sum(text.count(ch) for ch in ['"', "'", "“", "”", "?", "!", "—", "-", "(", ")", ";", ":"])
    expr_rate = expressive_marks / n_words
    punct_ai = float(np.clip(1.0 - (expr_rate / 0.14), 0.08, 0.94))

    lower_text = text.lower()
    phrase_hits = [p for p in AI_TRANSITION_PHRASES if re.search(r"\b" + re.escape(p) + r"\b", lower_text)]
    phrase_density = len(phrase_hits) / max(1.0, len(sentences))
    word_ent = _shannon_entropy(words)
    perplexity_ai = float(np.clip(0.32 + phrase_density * 0.48 + max(0.0, word_ent - 0.92) * 1.4, 0.08, 0.98))

    raw_score = (
        0.26 * uniformity_ai
        + 0.14 * richness_ai
        + 0.14 * repetition_ai
        + 0.14 * punct_ai
        + 0.32 * perplexity_ai
    )
    score_pct = int(round(float(np.clip(raw_score * 100, 5, 95))))

    if score_pct >= 62:
        label = "Text looks AI-generated"
        bucket = "ai"
    elif score_pct <= 40:
        label = "Text looks human-written"
        bucket = "human"
    else:
        label = "Mixed / inconclusive writing style"
        bucket = "mixed"

    return {
        "score_pct": score_pct,
        "label": label,
        "bucket": bucket,
        "word_count": n_words,
        "sentence_count": len(sentences),
        "phrase_hits": phrase_hits,
        "features": [
            {
                "name": "Sentence Uniformity (Burstiness)",
                "score": int(round(uniformity_ai * 100)),
                "detail": f"CV = {cv:.2f} (lower = more uniform / AI-like)",
                "kind": "warn" if uniformity_ai >= 0.60 else "good",
            },
            {
                "name": "Perplexity / AI-Phrase Predictability",
                "score": int(round(perplexity_ai * 100)),
                "detail": f"{len(phrase_hits)} LLM-style phrase(s), entropy = {word_ent:.2f}",
                "kind": "warn" if perplexity_ai >= 0.60 else "good",
            },
            {
                "name": "Vocabulary Richness (TTR)",
                "score": int(round(richness_ai * 100)),
                "detail": f"Type-Token Ratio = {ttr:.2f} ({unique_words}/{n_words} unique words)",
                "kind": "warn" if richness_ai >= 0.60 else "good",
            },
            {
                "name": "Repetition Score",
                "score": int(round(repetition_ai * 100)),
                "detail": f"Bigram repeat rate = {bigram_rep_ratio*100:.1f}%",
                "kind": "warn" if repetition_ai >= 0.55 else "good",
            },
            {
                "name": "Punctuation Uniformity",
                "score": int(round(punct_ai * 100)),
                "detail": f"{expressive_marks} expressive mark(s) ({expr_rate*100:.1f} per 100 words)",
                "kind": "warn" if punct_ai >= 0.60 else "good",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Light-Theme Plotly Chart Builders
# ---------------------------------------------------------------------------

def make_gauge(value_pct: float, title: str, color: str) -> go.Figure:
    """Create a crisp light-theme Plotly radial gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value_pct,
        number={"suffix": "%", "font": {"size": 34, "color": "#0f172a", "family": "Orbitron, sans-serif"}},
        title={"text": title, "font": {"size": 14, "color": "#334155", "family": "Poppins, sans-serif"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8", "tickfont": {"color": "#475569", "size": 10}},
            "bar": {"color": color, "thickness": 0.30},
            "bgcolor": "#f1f5f9",
            "borderwidth": 1,
            "bordercolor": "rgba(2, 132, 199, 0.20)",
            "steps": [
                {"range": [0, 40], "color": "rgba(5, 150, 105, 0.12)"},
                {"range": [40, 60], "color": "rgba(217, 119, 6, 0.12)"},
                {"range": [60, 100], "color": "rgba(225, 29, 72, 0.12)"},
            ],
            "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.82, "value": value_pct},
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=255,
        margin=dict(l=38, r=38, t=48, b=18),
    )
    return fig


def make_explanation_bar(word_weights: List[Tuple[str, float]]) -> go.Figure:
    """Horizontal bar chart of top LIME/TF-IDF word weights (red=FAKE, green=REAL)."""
    ordered = sorted(word_weights, key=lambda x: abs(x[1]))
    words = [w for w, _ in ordered]
    scores = [s for _, s in ordered]
    colors = ["#e11d48" if s > 0 else "#059669" for s in scores]

    max_abs = max((abs(s) for s in scores), default=0.05)
    pad = max_abs * 0.48

    fig = go.Figure(go.Bar(
        x=scores,
        y=words,
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(15,23,42,0.12)", width=0.6)),
        text=[f"{s:+.3f}" for s in scores],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#0f172a", size=11),
        hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<br><i>(+ FAKE / − REAL)</i><extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248, 251, 255, 0.92)",
        font=dict(color="#0f172a", family="Poppins, sans-serif"),
        height=max(295, len(words) * 28 + 75),
        margin=dict(l=10, r=28, t=24, b=38),
        xaxis=dict(
            title=dict(text="Impact (+ pushes FAKE  |  − pushes REAL)", font=dict(color="#334155")),
            range=[-(max_abs + pad), max_abs + pad],
            tickfont=dict(color="#475569"),
            gridcolor="#e2e8f0",
            zeroline=True,
            zerolinecolor="#0284c7",
            zerolinewidth=1.6,
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(color="#0f172a")),
    )
    return fig


def render_animated_verdict(pred: Dict, ai_res: Dict) -> None:
    """Render the light-theme 3D-hover verdict card with rotating orbital badge & count-up tiles."""
    conf_pct = round(pred["confidence"] * 100, 1)
    is_uncertain = conf_pct < 60.0
    if is_uncertain:
        css_cls = "uncertain"
        headline = "UNCERTAIN"
        symbol = "?"
        verdict_phrase = f"Uncertain ({pred['label_name']} leaning)"
        badge_text = "Low Confidence — Verify Manually"
        accent_hex = "#d97706"
    elif pred["label"] == 1:
        css_cls = "fake"
        headline = "LIKELY FAKE"
        symbol = "!"
        verdict_phrase = "Likely FAKE"
        badge_text = "High Risk of Misinformation"
        accent_hex = "#e11d48"
    else:
        css_cls = "real"
        headline = "LIKELY REAL"
        symbol = "✓"
        verdict_phrase = "Likely REAL"
        badge_text = "Consistent with Real Journalism"
        accent_hex = "#059669"

    summary_line = (
        f"{verdict_phrase} · {conf_pct:.0f}% confidence · "
        f"{ai_res['label']} ({ai_res['score_pct']}% estimate)"
    )

    st.markdown(
        f"""
        <div class="verdict-wrap {css_cls}">
          <div class="verdict-inner">
            <div class="verdict-left">
              <div class="verdict-orb-stage">
                <div class="verdict-orb {css_cls}">{symbol}</div>
              </div>
              <div>
                <div style="font-size:0.73rem;letter-spacing:0.14em;color:#64748b;font-weight:600;text-transform:uppercase;">
                  Final AI Verdict
                </div>
                <div class="verdict-label {css_cls}">{headline}</div>
                <div class="verdict-summary">{html.escape(summary_line)}</div>
              </div>
            </div>
            <div style="text-align:right;">
              <div class="verdict-pill">{html.escape(badge_text)}</div>
              <div style="margin-top:0.55rem;font-size:0.85rem;color:#334155;">
                P(REAL): <b style="color:#059669;">{pred['real_prob']*100:.1f}%</b> &nbsp;|&nbsp;
                P(FAKE): <b style="color:#e11d48;">{pred['fake_prob']*100:.1f}%</b>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    countup_html = f"""
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&family=Poppins:wght@500;600&display=swap" rel="stylesheet">
      <style>
        * {{ box-sizing:border-box; margin:0; padding:0; }}
        body {{ background:transparent; font-family:'Poppins',sans-serif; padding: 4px 2px; }}
        .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; perspective:900px; }}
        .tile {{
          background: rgba(255,255,255,0.92);
          border: 1.2px solid rgba(2,132,199,0.20);
          border-radius: 15px;
          padding: 13px 10px;
          text-align: center;
          box-shadow: 0 6px 18px rgba(15,23,42,0.06);
          transition: transform .3s ease, border-color .3s ease, box-shadow .3s ease;
        }}
        .tile:hover {{
          transform: perspective(600px) rotateX(8deg) rotateY(-5deg) translateY(-3px);
          border-color: #0284c7;
          box-shadow: 0 12px 24px rgba(2,132,199,0.16);
        }}
        .val {{ font-family:'Orbitron',sans-serif; font-size:23px; font-weight:800; color:#0284c7; }}
        .lbl {{ font-size:10.5px; color:#64748b; text-transform:uppercase; letter-spacing:0.08em; margin-top:3px; font-weight:600; }}
      </style>
    </head>
    <body>
      <div class="grid">
        <div class="tile"><div class="val" id="c1" style="color:{accent_hex};">0%</div><div class="lbl">Confidence</div></div>
        <div class="tile"><div class="val" id="c2" style="color:#7c3aed;">0%</div><div class="lbl">AI-Text Estimate</div></div>
        <div class="tile"><div class="val" id="c3" style="color:#0284c7;">0</div><div class="lbl">Words Analyzed</div></div>
        <div class="tile"><div class="val" id="c4" style="color:#0891b2;">0</div><div class="lbl">Sentences</div></div>
      </div>
      <script>
        function countUp(id, target, suffix, dur) {{
          const el = document.getElementById(id);
          const start = performance.now();
          function frame(now) {{
            const p = Math.min((now - start) / dur, 1);
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = Math.round(target * eased) + suffix;
            if (p < 1) requestAnimationFrame(frame);
          }}
          requestAnimationFrame(frame);
        }}
        countUp('c1', {int(round(conf_pct))}, '%', 850);
        countUp('c2', {ai_res['score_pct']}, '%', 950);
        countUp('c3', {ai_res['word_count']}, '', 750);
        countUp('c4', {ai_res['sentence_count']}, '', 650);
      </script>
    </body>
    </html>
    """
    render_html_embed(countup_html, height=92)


# ---------------------------------------------------------------------------
# Export Helpers
# ---------------------------------------------------------------------------

def format_export_text(input_text: str, pred: Dict, ai_res: Dict, weights: List[Tuple[str, float]], method: str) -> str:
    """Build a clean plain-text analysis report for download."""
    lines = [
        "=" * 64,
        "AI FAKE NEWS & DEEPFAKE-TEXT DETECTOR — ANALYSIS REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 64,
        f"Verdict:           {pred['label_name']} ({pred['confidence']*100:.2f}% confidence)",
        f"P(REAL):           {pred['real_prob']*100:.2f}%",
        f"P(FAKE):           {pred['fake_prob']*100:.2f}%",
        f"AI-Text Estimate:  {ai_res['score_pct']}% — {ai_res['label']} (estimate only)",
        f"Explanation Mode:  {method}",
        "-" * 64,
        "TOP INFLUENTIAL WORDS (+ = FAKE, - = REAL):",
    ]
    for w, s in weights:
        lines.append(f"  - {w:<22} {s:+.4f}")
    lines.append("-" * 64)
    lines.append("AI-TEXT HEURISTIC BREAKDOWN:")
    for feat in ai_res["features"]:
        lines.append(f"  - {feat['name']}: {feat['score']}% ({feat['detail']})")
    lines.append("-" * 64)
    lines.append("INPUT TEXT EXCERPT:")
    lines.append(input_text.strip())
    lines.append("=" * 64)
    lines.append("Note: Automated estimates assist human verification; they do not replace fact-checking.")
    return "\n".join(lines)


def format_export_csv(input_text: str, pred: Dict, ai_res: Dict, weights: List[Tuple[str, float]]) -> str:
    """Build a single-row CSV export of the analysis result."""
    top_terms = "; ".join(f"{w}({s:+.3f})" for w, s in weights[:10])
    row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction": pred["label_name"],
        "confidence_pct": round(pred["confidence"] * 100, 2),
        "prob_real_pct": round(pred["real_prob"] * 100, 2),
        "prob_fake_pct": round(pred["fake_prob"] * 100, 2),
        "ai_text_estimate_pct": ai_res["score_pct"],
        "ai_text_label": ai_res["label"],
        "word_count": ai_res["word_count"],
        "top_influential_words": top_terms,
        "text_snippet": input_text.strip()[:300].replace("\n", " "),
    }])
    return row.to_csv(index=False)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_analyzer(model, vectorizer, metrics: Dict | None) -> None:
    """Home / Analyzer page: 3D hero, sample buttons, verdict card, LIME, AI-text score."""
    render_3d_hero(height=238)

    st.markdown("### 📝 Paste a News Headline or Article")

    if "article_text" not in st.session_state:
        st.session_state.article_text = ""

    def set_sample(content: str) -> None:
        st.session_state.article_text = content
        st.session_state.pop("last_analysis", None)

    b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.35, 0.8])
    with b1:
        st.button("🟢 Load Real Sample", width="stretch", on_click=set_sample, args=(SAMPLE_REAL,))
    with b2:
        st.button("🔴 Load Fake Sample", width="stretch", on_click=set_sample, args=(SAMPLE_FAKE,))
    with b3:
        st.button("🤖 Load AI-Style Sample", width="stretch", on_click=set_sample, args=(SAMPLE_AI_STYLE,))
    with b4:
        st.button("🗑️ Clear", width="stretch", on_click=set_sample, args=("",))

    article = st.text_area(
        "News text input",
        key="article_text",
        height=175,
        label_visibility="collapsed",
        placeholder="Paste a news article, paragraph, or headline (at least 10 words / 45 characters) here...",
    )

    c_info, c_btn = st.columns([3, 1.3])
    with c_info:
        cur_words = len(article.split())
        st.caption(f"📏 {len(article):,} characters · {cur_words:,} words  (Minimum recommended: {MIN_WORDS} words / {MIN_CHARS} chars)")
    with c_btn:
        analyze_clicked = st.button("⚡ ANALYZE NEWS", type="primary", width="stretch")

    if analyze_clicked:
        raw = article.strip()
        if not raw:
            st.warning("⚠️ Please paste a news headline or article before clicking **Analyze News**.")
            st.session_state.pop("last_analysis", None)
        elif len(raw) < MIN_CHARS or len(raw.split()) < MIN_WORDS:
            st.warning(
                f"⚠️ Input is too short for a reliable analysis ({len(raw)} chars, {len(raw.split())} words). "
                f"Please enter at least **{MIN_WORDS} words** (or **{MIN_CHARS} characters**)."
            )
            st.session_state.pop("last_analysis", None)
        else:
            with st.spinner("Running TF-IDF classifier, LIME explainability, and AI-text heuristics..."):
                try:
                    pred = predict_news(raw, model, vectorizer)
                    weights, method = explain_prediction(raw, model, vectorizer, num_features=12)
                    ai_res = ai_text_score(raw)
                    st.session_state["last_analysis"] = {
                        "text": raw,
                        "pred": pred,
                        "weights": weights,
                        "method": method,
                        "ai_res": ai_res,
                    }
                except Exception as exc:
                    st.error(f"An error occurred while analyzing the text: {exc}")
                    return

    analysis = st.session_state.get("last_analysis")
    if not analysis:
        if metrics:
            ds = metrics["dataset"]
            best = metrics["best_model"]
            acc = metrics["models"][best]["accuracy"] * 100
            st.markdown(
                f"""
                <div class="kpi-grid">
                  <div class="kpi-tile"><div class="kpi-value">{acc:.1f}%</div><div class="kpi-label">Test Accuracy</div></div>
                  <div class="kpi-tile"><div class="kpi-value" style="color:#7c3aed;">{ds['rows']:,}</div><div class="kpi-label">Training Articles</div></div>
                  <div class="kpi-tile"><div class="kpi-value" style="color:#0891b2;">{ds['vocab_size']:,}</div><div class="kpi-label">TF-IDF N-Grams</div></div>
                  <div class="kpi-tile"><div class="kpi-value" style="color:#db2777;">{best.split()[0]}</div><div class="kpi-label">Best Classifier</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    pred = analysis["pred"]
    ai_res = analysis["ai_res"]
    weights = analysis["weights"]
    method = analysis["method"]
    raw_text = analysis["text"]

    # 1. Final Verdict Card + 3D rotating badge + count-up tiles
    render_animated_verdict(pred, ai_res)

    # 2. Side-by-side Plotly gauges
    g1, g2 = st.columns(2)
    with g1:
        gauge_color = "#e11d48" if pred["label"] == 1 else "#059669"
        if pred["confidence"] < 0.60:
            gauge_color = "#d97706"
        st.plotly_chart(
            make_gauge(round(pred["confidence"] * 100, 1), f"Credibility Confidence ({pred['label_name']})", gauge_color),
            width="stretch",
        )
    with g2:
        ai_color = "#db2777" if ai_res["score_pct"] >= 62 else "#0284c7" if ai_res["score_pct"] <= 40 else "#d97706"
        st.plotly_chart(
            make_gauge(ai_res["score_pct"], "AI-Generated Text Estimate", ai_color),
            width="stretch",
        )

    # 3. Explainability Section
    st.markdown("### 🔎 Why Did the Model Decide This?")
    e1, e2 = st.columns([1.12, 1.0])
    with e1:
        st.markdown(
            f"""
            <div class="glass-card">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                <span style="font-weight:700;color:#0369a1;">Highlighted Article Text</span>
                <span style="font-size:0.75rem;color:#64748b;font-weight:500;">Method: {html.escape(method)}</span>
              </div>
              <div class="legend-row">
                <span><span class="legend-dot" style="background:#e11d48;"></span>Pushes toward <b>FAKE</b></span>
                <span><span class="legend-dot" style="background:#059669;"></span>Pushes toward <b>REAL</b></span>
              </div>
              <div class="explain-box">{build_highlighted_html(raw_text, weights)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown("<div style='font-weight:700;color:#0369a1;margin:0.35rem 0 0.25rem 0;'>Top Word Influence Scores</div>", unsafe_allow_html=True)
        if weights:
            st.plotly_chart(make_explanation_bar(weights), width="stretch")
        else:
            st.info("No strong individual token contributions detected for this input.")

    # 4. Deepfake-Text / AI-Generated Heuristic Breakdown
    st.markdown("### 🤖 AI-Generated Text Check (Explainable Heuristic Estimate)")
    bars_html = ""
    for feat in ai_res["features"]:
        score_col = "#e11d48" if feat["kind"] == "warn" else "#0284c7"
        bars_html += f"""
        <div class="metric-row">
          <div class="metric-head">
            <span><b style="color:#0f172a;">{html.escape(feat['name'])}</b> — <span class="muted">{html.escape(feat['detail'])}</span></span>
            <span style="font-weight:700;color:{score_col};">{feat['score']}%</span>
          </div>
          <div class="metric-track">
            <div class="metric-fill {feat['kind']}" style="width:{feat['score']}%;"></div>
          </div>
        </div>
        """

    phrase_note = (
        f"Detected LLM-style transition phrase(s): <b style='color:#6d28d9;'>{html.escape(', '.join(ai_res['phrase_hits']))}</b>."
        if ai_res["phrase_hits"]
        else "No common generic LLM transition phrases detected."
    )

    st.markdown(
        f"""
        <div class="glass-card">
          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.95rem;">
            <span style="font-size:1.04rem;font-weight:700;color:#0f172a;">
              Result: <span style="color:#7c3aed;">{html.escape(ai_res['label'])}</span>
              <span style="color:#0f172a;">({ai_res['score_pct']}%)</span>
            </span>
            <span style="font-size:0.8rem;color:#64748b;font-weight:500;">Higher % = more AI-like stylometric traits</span>
          </div>
          {bars_html}
          <div style="font-size:0.85rem;color:#334155;margin-top:0.55rem;">{phrase_note}</div>
          <div class="disclaimer-box">
            ⚠️ <b>Important:</b> This AI-generated score is a <b>stylometric estimate</b> based on sentence uniformity,
            vocabulary richness, repetition, punctuation patterns, and phrase predictability — it is <b>not a guarantee</b>.
            Highly edited human text or well-prompted AI text can fool heuristic checks.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Export buttons
    st.markdown("### 💾 Export Result")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download Result as CSV",
            data=format_export_csv(raw_text, pred, ai_res, weights),
            file_name="fake_news_analysis.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download Full Report as TXT",
            data=format_export_text(raw_text, pred, ai_res, weights, method),
            file_name="fake_news_analysis.txt",
            mime="text/plain",
            width="stretch",
        )


def page_model_insights(metrics: Dict | None) -> None:
    """Model Insights page with 3D torus-knot banner, comparison table, CM, ROC, top terms."""
    render_3d_section_banner(
        title="Model Insights & Evaluation",
        subtitle="Transparent comparison of three scikit-learn classifiers on an 80/20 stratified split with leak-free 5-fold cross-validation.",
        badge="● Performance Analytics & Diagnostics",
        scene_mode="knot",
    )

    if not metrics:
        st.error("Metrics file `models/metrics.json` not found. Run `python train_model.py` first.")
        return

    best_name = metrics["best_model"]
    best_m = metrics["models"][best_name]
    cv = metrics["cross_validation"]
    ds = metrics["dataset"]

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-tile"><div class="kpi-value" style="color:#7c3aed;">{best_name.split()[0]}</div><div class="kpi-label">Selected Best Model</div></div>
          <div class="kpi-tile"><div class="kpi-value">{best_m['accuracy']*100:.2f}%</div><div class="kpi-label">Test Accuracy</div></div>
          <div class="kpi-tile"><div class="kpi-value" style="color:#059669;">{best_m['f1']*100:.2f}%</div><div class="kpi-label">Test F1 Score</div></div>
          <div class="kpi-tile"><div class="kpi-value" style="color:#db2777;">{cv['accuracy_mean']*100:.2f}%</div><div class="kpi-label">5-Fold CV Accuracy</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rows = []
    for name, info in metrics["models"].items():
        rows.append({
            "Model": f"⭐ {name}" if name == best_name else name,
            "Accuracy (%)": round(info["accuracy"] * 100, 2),
            "Precision (%)": round(info["precision"] * 100, 2),
            "Recall (%)": round(info["recall"] * 100, 2),
            "F1 Score (%)": round(info["f1"] * 100, 2),
            "ROC AUC": info["roc_auc"],
        })
    comp_df = pd.DataFrame(rows)
    st.markdown("### Model Comparison Table")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    fig_comp = go.Figure()
    model_names = list(metrics["models"].keys())
    palette = {"accuracy": "#0284c7", "precision": "#7c3aed", "recall": "#db2777", "f1": "#059669"}
    for key, col in palette.items():
        fig_comp.add_trace(go.Bar(
            name=key.capitalize(),
            x=model_names,
            y=[round(metrics["models"][m][key] * 100, 2) for m in model_names],
            marker_color=col,
            text=[f"{metrics['models'][m][key]*100:.1f}%" for m in model_names],
            textposition="outside",
            textfont=dict(color="#0f172a"),
        ))
    min_val = min(metrics["models"][m]["f1"] * 100 for m in model_names)
    fig_comp.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.88)",
        font=dict(color="#0f172a", family="Poppins, sans-serif"),
        height=395,
        xaxis=dict(tickfont=dict(color="#0f172a", size=12)),
        yaxis=dict(range=[max(50, min_val - 8), 103], title=dict(text="Score (%)", font=dict(color="#334155")),
                   tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#0f172a")),
        margin=dict(l=46, r=20, t=46, b=42),
    )
    st.plotly_chart(fig_comp, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### Confusion Matrix ({best_name})")
        cm = np.array(best_m["confusion_matrix"])
        fig_cm = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted REAL (0)", "Predicted FAKE (1)"],
            y=["Actual REAL (0)", "Actual FAKE (1)"],
            colorscale=[[0, "#e0f2fe"], [0.5, "#7c3aed"], [1, "#0369a1"]],
            text=cm,
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=20, color="#0f172a"),
            showscale=True,
        ))
        fig_cm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.92)",
            font=dict(color="#0f172a", family="Poppins, sans-serif"),
            height=370,
            margin=dict(l=20, r=20, t=25, b=40),
            xaxis=dict(tickfont=dict(color="#0f172a")),
            yaxis=dict(autorange="reversed", tickfont=dict(color="#0f172a")),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with c2:
        st.markdown("### ROC Curves (All Models)")
        fig_roc = go.Figure()
        curve_colors = ["#0284c7", "#db2777", "#059669"]
        for i, (mname, minfo) in enumerate(metrics["models"].items()):
            fig_roc.add_trace(go.Scatter(
                x=minfo["roc_curve"]["fpr"],
                y=minfo["roc_curve"]["tpr"],
                mode="lines",
                name=f"{mname} (AUC={minfo['roc_auc']:.4f})",
                line=dict(color=curve_colors[i % len(curve_colors)], width=2.8),
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random Chance",
            line=dict(color="#94a3b8", width=1.6, dash="dash"),
        ))
        fig_roc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.90)",
            font=dict(color="#0f172a", family="Poppins, sans-serif"),
            height=370,
            xaxis=dict(title=dict(text="False Positive Rate", font=dict(color="#334155")),
                       tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            yaxis=dict(title=dict(text="True Positive Rate", font=dict(color="#334155")),
                       tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            legend=dict(x=0.30, y=0.05, bgcolor="rgba(255,255,255,0.90)", bordercolor="#cbd5e1", borderwidth=1, font=dict(color="#0f172a")),
            margin=dict(l=46, r=20, t=25, b=42),
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.markdown(f"### Top Predictive Words & Bigrams ({best_name})")
    t1, t2 = st.columns(2)
    top_real = metrics["top_indicators"]["real"][:15][::-1]
    top_fake = metrics["top_indicators"]["fake"][:15][::-1]

    with t1:
        fig_r = go.Figure(go.Bar(
            x=[abs(d["weight"]) for d in top_real],
            y=[d["term"] for d in top_real],
            orientation="h",
            marker_color="#059669",
        ))
        fig_r.update_layout(
            title=dict(text="Top REAL Indicators", font=dict(color="#0f172a")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=430, margin=dict(l=10, r=20, t=42, b=30),
            xaxis=dict(tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            yaxis=dict(tickfont=dict(color="#0f172a")),
        )
        st.plotly_chart(fig_r, width="stretch")

    with t2:
        fig_f = go.Figure(go.Bar(
            x=[abs(d["weight"]) for d in top_fake],
            y=[d["term"] for d in top_fake],
            orientation="h",
            marker_color="#e11d48",
        ))
        fig_f.update_layout(
            title=dict(text="Top FAKE Indicators", font=dict(color="#0f172a")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=430, margin=dict(l=10, r=20, t=42, b=30),
            xaxis=dict(tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            yaxis=dict(tickfont=dict(color="#0f172a")),
        )
        st.plotly_chart(fig_f, width="stretch")

    st.markdown("### 5-Fold Cross-Validation & Data Leakage Audit")
    leak_rows = [
        {"Token": k, "REAL Articles": v["real"], "FAKE Articles": v["fake"]}
        for k, v in metrics.get("leakage_audit", {}).items()
    ]
    cv_col, lk_col = st.columns(2)
    with cv_col:
        cv_df = pd.DataFrame({
            "Fold": [f"Fold {i+1}" for i in range(cv["folds"])],
            "Accuracy (%)": [round(v * 100, 2) for v in cv["accuracy_folds"]],
            "F1 Score (%)": [round(v * 100, 2) for v in cv["f1_folds"]],
        })
        st.dataframe(cv_df, width="stretch", hide_index=True)
        st.caption(
            f"Mean CV Accuracy: **{cv['accuracy_mean']*100:.2f}% ± {cv['accuracy_std']*100:.2f}%** · "
            f"Mean CV F1: **{cv['f1_mean']*100:.2f}% ± {cv['f1_std']*100:.2f}%** "
            f"(computed with a leak-free TF-IDF + classifier `Pipeline` over {ds['rows']:,} articles)."
        )
    with lk_col:
        if leak_rows:
            st.dataframe(pd.DataFrame(leak_rows), width="stretch", hide_index=True)
            st.caption("Wire-service tags like `(Reuters) -`, `AP`, and boilerplate credits were stripped before training. Residual mentions reflect news topics referencing outlets inside article bodies.")
        else:
            st.success("✅ No common publisher or wire-service leakage tokens remain in the cleaned dataset.")


def page_dataset_explorer(df: pd.DataFrame | None) -> None:
    """Dataset Explorer page with 3D helix banner, class balance, length dist, top words, rows."""
    render_3d_section_banner(
        title="Dataset Explorer",
        subtitle="Inspect the cleaned, balanced dataset.csv (text, label where 0 = REAL and 1 = FAKE).",
        badge="● Corpus Structure & Balance",
        scene_mode="helix",
    )

    if df is None or df.empty:
        st.error("`dataset.csv` not found. Run `python train_model.py` or provide `dataset.csv`.")
        return

    real_n = int((df["label"] == 0).sum())
    fake_n = int((df["label"] == 1).sum())
    size_mb = DATASET_PATH.stat().st_size / (1024 * 1024) if DATASET_PATH.exists() else 0.0

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-tile"><div class="kpi-value">{len(df):,}</div><div class="kpi-label">Total Articles</div></div>
          <div class="kpi-tile"><div class="kpi-value" style="color:#059669;">{real_n:,}</div><div class="kpi-label">REAL (label = 0)</div></div>
          <div class="kpi-tile"><div class="kpi-value" style="color:#e11d48;">{fake_n:,}</div><div class="kpi-label">FAKE (label = 1)</div></div>
          <div class="kpi-tile"><div class="kpi-value" style="color:#7c3aed;">{size_mb:.2f} MB</div><div class="kpi-label">CSV File Size</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_bal = go.Figure(go.Bar(
            x=["REAL (0)", "FAKE (1)"],
            y=[real_n, fake_n],
            marker_color=["#059669", "#e11d48"],
            text=[f"{real_n:,} ({real_n/len(df)*100:.1f}%)", f"{fake_n:,} ({fake_n/len(df)*100:.1f}%)"],
            textposition="outside",
            textfont=dict(color="#0f172a"),
        ))
        fig_bal.update_layout(
            title=dict(text="Class Distribution", font=dict(color="#0f172a")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=340,
            xaxis=dict(tickfont=dict(color="#0f172a")),
            yaxis=dict(range=[0, max(real_n, fake_n) * 1.18], tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            margin=dict(l=36, r=20, t=45, b=35),
        )
        st.plotly_chart(fig_bal, width="stretch")

    with c2:
        fig_len = go.Figure()
        fig_len.add_trace(go.Histogram(
            x=df.loc[df["label"] == 0, "word_count"],
            name="REAL", marker_color="#059669", opacity=0.68, nbinsx=35,
        ))
        fig_len.add_trace(go.Histogram(
            x=df.loc[df["label"] == 1, "word_count"],
            name="FAKE", marker_color="#e11d48", opacity=0.60, nbinsx=35,
        ))
        fig_len.update_layout(
            barmode="overlay",
            title=dict(text="Article Word-Count Distribution", font=dict(color="#0f172a")),
            xaxis=dict(title=dict(text="Words per Article", font=dict(color="#334155")), tickfont=dict(color="#475569")),
            yaxis=dict(title=dict(text="Count", font=dict(color="#334155")), tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=340,
            legend=dict(orientation="h", y=1.10, x=0.62, font=dict(color="#0f172a")),
            margin=dict(l=38, r=20, t=45, b=35),
        )
        st.plotly_chart(fig_len, width="stretch")

    st.markdown("### Most Frequent Cleaned Words by Class")

    @st.cache_data(show_spinner=False)
    def top_words_by_class(path_str: str, n_top: int = 18):
        local_df = pd.read_csv(path_str)
        out = {}
        for lbl, key in [(0, "real"), (1, "fake")]:
            subset = local_df[local_df["label"] == lbl]["text"].astype(str)
            subset = subset.sample(min(800, len(subset)), random_state=42)
            counter: Counter = Counter()
            for txt in subset:
                tokens = re.findall(r"[a-z]{3,}", txt.lower())
                counter.update(t for t in tokens if t not in STOPWORDS)
            out[key] = counter.most_common(n_top)
        return out

    tw = top_words_by_class(str(DATASET_PATH))
    w1, w2 = st.columns(2)
    with w1:
        items = tw["real"][::-1]
        fig_wr = go.Figure(go.Bar(x=[c for _, c in items], y=[w for w, _ in items], orientation="h", marker_color="#0284c7"))
        fig_wr.update_layout(
            title=dict(text="Top Words in REAL News", font=dict(color="#0f172a")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=420, margin=dict(l=10, r=20, t=42, b=30),
            xaxis=dict(tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            yaxis=dict(tickfont=dict(color="#0f172a")),
        )
        st.plotly_chart(fig_wr, width="stretch")
    with w2:
        items = tw["fake"][::-1]
        fig_wf = go.Figure(go.Bar(x=[c for _, c in items], y=[w for w, _ in items], orientation="h", marker_color="#db2777"))
        fig_wf.update_layout(
            title=dict(text="Top Words in FAKE News", font=dict(color="#0f172a")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.88)",
            font=dict(color="#0f172a"), height=420, margin=dict(l=10, r=20, t=42, b=30),
            xaxis=dict(tickfont=dict(color="#475569"), gridcolor="#e2e8f0"),
            yaxis=dict(tickfont=dict(color="#0f172a")),
        )
        st.plotly_chart(fig_wf, width="stretch")

    st.markdown("### Browse Sample Rows")
    fc1, fc2 = st.columns([1, 2])
    with fc1:
        label_filter = st.selectbox("Filter by class", ["All", "REAL (0)", "FAKE (1)"])
    with fc2:
        query = st.text_input("Keyword search (optional)", placeholder="e.g., election, climate, economy")

    view = df.copy()
    if label_filter == "REAL (0)":
        view = view[view["label"] == 0]
    elif label_filter == "FAKE (1)":
        view = view[view["label"] == 1]
    if query.strip():
        view = view[view["text"].str.contains(re.escape(query.strip()), case=False, na=False)]

    display_df = view[["label", "word_count", "text"]].head(20).copy()
    display_df["class"] = display_df["label"].map({0: "REAL", 1: "FAKE"})
    display_df["text"] = display_df["text"].str.slice(0, 260) + "..."
    st.dataframe(display_df[["class", "word_count", "text"]], width="stretch", hide_index=True)
    st.caption(f"Showing up to 20 of {len(view):,} matching articles.")


def page_about() -> None:
    """About & Ethics page with 3D dodecahedron banner, architecture, limits & disclaimer."""
    render_3d_section_banner(
        title="About & Responsible AI",
        subtitle="Understand the NLP pipeline, explainability design, honest limitations, and ethical safeguards.",
        badge="● Transparency & Media Literacy",
        scene_mode="shield",
    )

    st.markdown(
        """
        <div class="glass-card" style="margin:0.8rem 0 1rem 0;">
          <h3>Problem Statement</h3>
          <p style="color:#334155;line-height:1.68;">
            Online misinformation and rapidly improving generative-AI writing tools make it increasingly
            difficult for readers to distinguish credible journalism from fabricated or synthetic articles.
            Most automated detectors act as opaque "black boxes" that output a label with no explanation.
            This project combines classical NLP classification, <b>LIME explainability</b>, and transparent
            <b>stylometric AI-text heuristics</b> so users can see <i>why</i> an article was flagged.
          </p>
        </div>

        <div class="glass-card" style="margin-bottom:1rem;">
          <h3>How It Works</h3>
          <ol style="color:#334155;line-height:1.88;margin-left:1.25rem;">
            <li><b>Text Cleaning &amp; Leakage Removal:</b> Strips URLs, HTML tags, publisher wire tags (like <code>(Reuters) -</code>), special symbols, and stopwords.</li>
            <li><b>TF-IDF Vectorization:</b> Converts text into up to 20,000 weighted unigram &amp; bigram features using sublinear term-frequency scaling.</li>
            <li><b>Model Selection:</b> Compares Logistic Regression, Multinomial Naive Bayes, and Random Forest on an 80/20 stratified split, plus 5-fold cross-validation on the best model.</li>
            <li><b>LIME Explanation:</b> Perturbs words inside the submitted article to measure each word's exact push toward <b>FAKE</b> (red) or <b>REAL</b> (green).</li>
            <li><b>AI-Generated Text Estimate:</b> Scores sentence-length uniformity (burstiness), vocabulary richness (TTR), bigram/starter repetition, punctuation patterns, and predictability/LLM-transition phrasing.</li>
          </ol>
        </div>

        <div class="glass-card" style="margin-bottom:1rem;">
          <h3>Known Limitations</h3>
          <ul style="color:#334155;line-height:1.82;margin-left:1.25rem;">
            <li><b>Dataset &amp; Topic Scope:</b> Trained primarily on English political and general-news articles; accuracy may drop on breaking events, satire, or non-political topics.</li>
            <li><b>Writing Style ≠ Truth:</b> Linguistic models detect <i>patterns associated with</i> fake news — they do <b>not</b> verify real-world facts against live databases.</li>
            <li><b>AI-Text Heuristic Limits:</b> The deepfake-text score is an explainable <i>estimate</i>, not a forensic detector. Formal human writing can score high, and heavily edited AI text can appear human.</li>
            <li><b>Short Inputs:</b> Very short headlines lack sufficient context for reliable TF-IDF or stylometric scoring.</li>
          </ul>
        </div>

        <div class="disclaimer-box" style="font-size:0.92rem;padding:1rem 1.2rem;">
          ⚖️ <b>Ethics &amp; Responsible Use Notice:</b> This tool is built strictly for educational demonstration
          and media-literacy assistance. <b>It assists humans; it does not replace independent fact-checking.</b>
          Always cross-verify important claims using multiple reputable primary sources before sharing or acting on them.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Configure Streamlit page, load light-theme styles/models, and route navigation."""
    st.set_page_config(
        page_title="AI Fake News & Deepfake-Text Detector",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_css()

    model, vectorizer, metrics = load_artifacts()
    df = load_dataset_cached(str(DATASET_PATH))

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand-wrap">
              <div class="brand-prism">
                <div class="prism-cube">
                  <div class="prism-face pf1"></div><div class="prism-face pf2"></div>
                  <div class="prism-face pf3"></div><div class="prism-face pf4"></div>
                  <div class="prism-face pf5"></div><div class="prism-face pf6"></div>
                </div>
              </div>
              <div class="sidebar-brand">VERITY AI</div>
            </div>
            <div class="sidebar-sub">Fake News &amp; Deepfake-Text Detector<br>Explainable NLP Submission Project</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            [
                "🏠 Home / Analyzer",
                "📊 Model Insights",
                "🗂️ Dataset Explorer",
                "ℹ️ About & Ethics",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        if metrics:
            bm = metrics["best_model"]
            st.markdown(
                f"""
                <div class="sidebar-meta">
                  <b>Model:</b> {html.escape(bm)}<br>
                  <b>Test Acc:</b> {metrics['models'][bm]['accuracy']*100:.2f}%<br>
                  <b>F1 Score:</b> {metrics['models'][bm]['f1']*100:.2f}%<br>
                  <b>LIME:</b> {'Ready ✓' if HAS_LIME else 'Fallback'}<br>
                  <b>Dataset:</b> {metrics['dataset']['rows']:,} rows
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="disclaimer-box" style="font-size:0.75rem;margin-top:0.95rem;">'
            'Assists fact-checking — does not replace human judgment.</div>',
            unsafe_allow_html=True,
        )

    if model is None or vectorizer is None:
        st.error(
            "⚠️ Saved model files (`models/model.pkl`, `models/vectorizer.pkl`) were not found. "
            "Please run `python train_model.py` first to train and save the models."
        )
        st.stop()

    if page == "🏠 Home / Analyzer":
        page_analyzer(model, vectorizer, metrics)
    elif page == "📊 Model Insights":
        page_model_insights(metrics)
    elif page == "🗂️ Dataset Explorer":
        page_dataset_explorer(df)
    else:
        page_about()


if __name__ == "__main__":
    main()
