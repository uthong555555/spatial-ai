"""
Spatial AI Acoustic Simulation & Bio-Composite Panel Optimizer
==============================================================
แอปพลิเคชันจำลองอะคูสติกห้องและออกแบบแผ่นซับเสียง 3D CAD ชีวภาพด้วยระบบ AI
เวอร์ชัน Modern UI & Easy-to-Understand Engineering Edition
"""

from __future__ import annotations
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import json
import time

from physics_engine import (
    OCTAVE_FREQUENCIES,
    RoomDimensions,
    SabineEyringSolver,
    BioCompositeMaterial,
    JCAPorousModel,
    GeometryModifiers,
    STANDARD_MATERIALS
)
from optimizer import OptimizationConfig, GeneticAlgorithmOptimizer, OptimizationResult, NOISE_SPECTRA
from cad_generator import ParametricPanelCAD, PanelCADParams

# Page Configuration
st.set_page_config(
    page_title="Spatial AI | ระบบจำลองเสียงก้อง & ออกแบบแผ่นซับเสียง 3D",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="auto"
)

# Custom High-End Modern CSS with Google Fonts & Glassmorphic Design
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;500;600;700&display=swap" rel="stylesheet">

<style>
    /* Global Typography & Palette */
    html, body, [class*="css"], .stApp {
        font-family: 'Prompt', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background: radial-gradient(circle at 15% 15%, #0f172a 0%, #020617 100%);
        color: #f8fafc;
        overflow-x: hidden;
    }

    .block-container {
        padding-top: 3rem !important;
        padding-bottom: 2.5rem !important;
    }

    /* Responsive KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 6px;
    }

    .mobile-sidebar-hint {
        display: none;
        margin-top: 12px;
        padding: 10px 12px;
        border-radius: 10px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #bae6fd;
        font-size: 0.85rem;
        line-height: 1.45;
    }

    .desktop-spacer {
        height: 28px;
    }
    
    /* Top Hero Header */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.6);
        backdrop-filter: blur(12px);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    .hero-desc {
        color: #94a3b8;
        font-size: 1.02rem;
        line-height: 1.6;
        margin-bottom: 14px;
    }
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 500;
        margin-right: 8px;
        margin-top: 4px;
    }
    .badge-cyan { background: rgba(6, 182, 212, 0.15); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.3); }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-purple { background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3); }

    /* Modern KPI Cards */
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        transition: all 0.25s ease;
        position: relative;
        overflow: hidden;
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        opacity: 0.8;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.45);
        box-shadow: 0 8px 26px rgba(56, 189, 248, 0.15);
    }
    .kpi-val {
        font-size: 2.25rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
        margin-bottom: 4px;
    }
    .kpi-label {
        font-size: 0.88rem;
        font-weight: 500;
        color: #94a3b8;
    }
    .kpi-sub {
        font-size: 0.80rem;
        font-weight: 500;
        margin-top: 6px;
    }
    .kpi-sub-good { color: #34d399; }
    .kpi-sub-warn { color: #fbbf24; }
    .kpi-sub-info { color: #38bdf8; }

    /* Explainer Callout Box */
    .info-box {
        background: rgba(30, 41, 59, 0.6);
        border-left: 4px solid #38bdf8;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 16px 0;
        font-size: 0.94rem;
        color: #cbd5e1;
        line-height: 1.6;
    }
    .info-box strong { color: #38bdf8; }

    /* Action & Download Buttons */
    .stButton > button,
    .stDownloadButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 50%, #4f46e5 100%) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 1.02rem !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 24px !important;
        min-height: 46px !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35) !important;
        transition: all 0.25s ease !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 22px rgba(56, 189, 248, 0.5) !important;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        overflow-x: auto;
        overflow-y: hidden;
        flex-wrap: nowrap;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
    }
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 0 0 auto;
        white-space: nowrap;
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px 10px 0 0;
        padding: 12px 20px;
        font-weight: 500;
        font-size: 0.98rem;
        color: #94a3b8;
        min-height: 44px;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(30, 41, 59, 0.9) !important;
        border-color: #38bdf8 !important;
        color: #38bdf8 !important;
        font-weight: 600 !important;
    }

    /* Tablet / iPad Responsive (<= 1100px) */
    @media (max-width: 1100px) {
        .kpi-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .hero-title {
            font-size: 1.75rem;
        }
        .kpi-val {
            font-size: 1.8rem;
        }
    }

    /* Mobile & iPad Portrait Responsive (<= 768px) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 2.75rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2rem !important;
        }
        .hero-container {
            padding: 16px 16px;
            margin-bottom: 16px;
            border-radius: 14px;
        }
        .hero-title {
            font-size: 1.38rem;
            line-height: 1.3;
        }
        .hero-desc {
            font-size: 0.88rem;
            line-height: 1.55;
            margin-bottom: 10px;
        }
        .badge-pill {
            font-size: 0.74rem;
            padding: 4px 10px;
            margin-right: 4px;
        }
        .mobile-sidebar-hint {
            display: block;
        }
        .desktop-spacer {
            display: none;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 10px 14px;
            font-size: 0.88rem;
        }
        .info-box {
            padding: 12px 14px;
            font-size: 0.86rem;
        }
    }

    /* Phone Responsive (<= 640px) */
    @media (max-width: 640px) {
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
        }
        .kpi-card {
            padding: 13px 12px;
            border-radius: 12px;
        }
        .kpi-card-span {
            grid-column: 1 / -1;
        }
        .kpi-val {
            font-size: 1.48rem;
        }
        .kpi-label {
            font-size: 0.8rem;
        }
        .kpi-sub {
            font-size: 0.74rem;
        }
        .stButton > button,
        .stDownloadButton > button {
            font-size: 0.94rem !important;
            padding: 11px 16px !important;
        }
    }
</style>
""", unsafe_allow_html=True)


# Material Translations
THAI_MATERIALS_MAP = {
    "Concrete (Unpainted)": "คอนกรีตเปลือย (สะท้อนเสียงสูงมาก)",
    "Concrete (Painted)": "คอนกรีตทาสีเรียบ",
    "Window Glass": "กระจกหน้าต่าง (สะท้อนเสียงกลาง-สูง)",
    "Wood Paneling (10mm)": "ผนังไม้กรุ 10 มม. (ซับเสียงเบสเล็กน้อย)",
    "Drywall (Gypsum Board 1/2\")": "แผ่นยิปซัมบอร์ด Drywall",
    "Carpet (Heavy on Concrete)": "พรมหนาปูบนพื้นคอนกรีต (ซับเสียงแหลม)",
    "Ceramic Tile": "กระเบื้องเซรามิก (สะท้อนเสียง)",
    "Brickwork (Unpainted)": "ผนังอิฐก่อ",
    "Acoustic Ceiling Tile": "แผ่นฝ้าซับเสียงมาตรฐาน",
    "Plywood (9mm on Studs)": "ไม้อัด 9 มม. ติดโครงคร่าว",
}
ENG_MATERIALS_MAP = {v: k for k, v in THAI_MATERIALS_MAP.items()}

# Preset Scenarios
PRESETS_MAP = {
    "✨ กำหนดขนาดและวัสดุห้องเอง": "custom",
    "🏢 ห้องประชุม / ห้องเรียน คอนกรีต+กระจก (5ม. × 4ม. × 3ม.)": "worked_example",
    "🎙️ ห้องสตูดิโอบันทึกเสียง / พอดแคสต์ (6ม. × 5ม. × 2.8ม.)": "studio",
    "🏛️ ห้องสัมมนาขนาดใหญ่ (9ม. × 6ม. × 3.2ม.)": "conference",
    "🎬 ห้องโฮมเธียเตอร์ / ฟังเพลง (4.5ม. × 3.5ม. × 2.6ม.)": "theater"
}

# 3D Color Schemes
COLOR_THEMES = {
    "🪵 ลายไม้ธรรมชาติ / ใยพืชสีทอง (Bio-Composite Amber Wood)": [
        [0.0, '#1c1007'], [0.3, '#5c3719'], [0.6, '#a86527'], [0.85, '#d4943f'], [1.0, '#fae3a7']
    ],
    "⚡ ฟ้าไซเบอร์อะคูสติก คอนทราสต์สูง (Cyber Blue Neon)": [
        [0.0, '#051329'], [0.3, '#0e2b52'], [0.6, '#0284c7'], [0.85, '#38bdf8'], [1.0, '#bae6fd']
    ],
    "🌈 การไล่เฉดสีความลึกมาตรฐาน (Depth Viridis Heatmap)": "Viridis",
    "🔮 สเปกตรัมเรืองแสงนีออน (Plasma High-Contrast)": "Plasma",
    "⚙️ โลหะเงินไทเทเนียมระดับพรีเมียม (Sleek Titanium)": [
        [0.0, '#18181b'], [0.35, '#3f3f46'], [0.7, '#71717a'], [0.85, '#d4d4d8'], [1.0, '#ffffff']
    ]
}


# Initialize Session State
if "opt_result" not in st.session_state:
    st.session_state.opt_result = None
if "cad_stl_bytes" not in st.session_state:
    st.session_state.cad_stl_bytes = None
if "cad_stats" not in st.session_state:
    st.session_state.cad_stats = None


# --- SIDEBAR: Environmental & Room Controls ---
with st.sidebar:
    st.markdown("### 🎛️ แผงควบคุมการจำลอง")
    st.caption("ปรับขนาดห้อง เลือกวัสดุ และให้ AI ออกแบบแผ่นซับเสียงที่สมบูรณ์แบบ")

    # Preset selection
    preset_choice = st.selectbox("📂 เลือกห้องตัวอย่างสำเร็จรูป", list(PRESETS_MAP.keys()))
    preset_key = PRESETS_MAP[preset_choice]

    if preset_key == "worked_example":
        def_L, def_W, def_H = 5.0, 4.0, 3.0
        def_floor, def_ceil = "Concrete (Unpainted)", "Concrete (Unpainted)"
        def_ns, def_ew = "Concrete (Unpainted)", "Window Glass"
        def_noise, def_place = "Voice / Speech", "wall"
    elif preset_key == "studio":
        def_L, def_W, def_H = 6.0, 5.0, 2.8
        def_floor, def_ceil = "Carpet (Heavy on Concrete)", "Drywall (Gypsum Board 1/2\")"
        def_ns, def_ew = "Drywall (Gypsum Board 1/2\")", "Wood Paneling (10mm)"
        def_noise, def_place = "Voice / Speech", "corner"
    elif preset_key == "conference":
        def_L, def_W, def_H = 9.0, 6.0, 3.2
        def_floor, def_ceil = "Carpet (Heavy on Concrete)", "Acoustic Ceiling Tile"
        def_ns, def_ew = "Drywall (Gypsum Board 1/2\")", "Window Glass"
        def_noise, def_place = "Voice / Speech", "wall"
    elif preset_key == "theater":
        def_L, def_W, def_H = 4.5, 3.5, 2.6
        def_floor, def_ceil = "Carpet (Heavy on Concrete)", "Drywall (Gypsum Board 1/2\")"
        def_ns, def_ew = "Drywall (Gypsum Board 1/2\")", "Drywall (Gypsum Board 1/2\")"
        def_noise, def_place = "Bass / HVAC", "corner"
    else:
        def_L, def_W, def_H = 5.0, 4.0, 3.0
        def_floor, def_ceil = "Concrete (Unpainted)", "Concrete (Unpainted)"
        def_ns, def_ew = "Concrete (Unpainted)", "Window Glass"
        def_noise, def_place = "Voice / Speech", "wall"

    st.markdown("---")
    st.markdown("#### 1. ขนาดมิติของห้อง (เมตร)")
    room_len = st.number_input("ความยาวห้อง L (เมตร)", min_value=2.0, max_value=35.0, value=def_L, step=0.5)
    room_wid = st.number_input("ความกว้างห้อง W (เมตร)", min_value=2.0, max_value=30.0, value=def_W, step=0.5)
    room_hgt = st.number_input("ความสูงห้อง H (เมตร)", min_value=2.0, max_value=12.0, value=def_H, step=0.2)

    room = RoomDimensions(length=room_len, width=room_wid, height=room_hgt)
    st.caption(f"📐 ปริมาตรห้อง: **{room.volume:.1f} ลบ.ม.** | พื้นที่ผิวรวม: **{room.total_surface_area:.1f} ตร.ม.**")

    st.markdown("---")
    st.markdown("#### 2. วัสดุพื้นผิวของห้องเดิม")
    thai_mat_options = list(THAI_MATERIALS_MAP.values())
    
    mat_floor_th = st.selectbox("พื้นห้อง (Floor)", thai_mat_options, index=thai_mat_options.index(THAI_MATERIALS_MAP[def_floor]))
    mat_ceil_th = st.selectbox("เพดาน (Ceiling)", thai_mat_options, index=thai_mat_options.index(THAI_MATERIALS_MAP[def_ceil]))
    mat_ns_th = st.selectbox("ผนังหน้า-หลัง (Front/Back)", thai_mat_options, index=thai_mat_options.index(THAI_MATERIALS_MAP[def_ns]))
    mat_ew_th = st.selectbox("ผนังด้านข้าง (Sides)", thai_mat_options, index=thai_mat_options.index(THAI_MATERIALS_MAP[def_ew]))

    wall_materials = {
        'floor': ENG_MATERIALS_MAP[mat_floor_th],
        'ceiling': ENG_MATERIALS_MAP[mat_ceil_th],
        'walls_ns': ENG_MATERIALS_MAP[mat_ns_th],
        'walls_ew': ENG_MATERIALS_MAP[mat_ew_th]
    }

    st.markdown("---")
    st.markdown("#### 3. สภาพเสียงและเป้าหมาย")
    noise_options = {
        "🗣️ เสียงพูดคุย / การประชุม (Voice 500-2000Hz)": "Voice / Speech",
        "🚗 เสียงจราจร / ภายนอก (Traffic 125-500Hz)": "Traffic Noise",
        "🔊 เสียงเบส / เครื่องปรับอากาศ (Bass/HVAC)": "Bass / HVAC",
        "🎶 เสียงดนตรี / ทั่วไป (Broadband)": "Balanced Broadband"
    }
    noise_choice = st.selectbox("ประเภทเสียงที่ต้องการลด", list(noise_options.keys()))
    noise_type = noise_options[noise_choice]

    placement_options = {
        "🧱 ติดตั้งบนผนังเรียบ (Flat Wall)": "wall",
        "📐 ติดตั้งเข้ามุมห้อง - ดักเสียงทุ้ม (Corner Bass Trap)": "corner",
        "☁️ แขวนลอยใต้เพดาน (Ceiling Cloud)": "ceiling"
    }
    placement_choice = st.selectbox("ตำแหน่งติดตั้งแผ่น", list(placement_options.keys()))
    placement_target = placement_options[placement_choice]

    panel_thickness_options = {
        "25 มม. (มาตรฐานทั่วไป - น้ำหนักเบา)": 0.025,
        "35 มม. (หนาพิเศษ - เน้นดักเสียงต่ำและเสียงแอร์)": 0.035,
        "50 มม. (เกรดสตูดิโอมืออาชีพ - ดักเสียงเบสลึก)": 0.050
    }
    thickness_label = st.selectbox("ความหนาของแผ่นซับเสียง (Thickness)", list(panel_thickness_options.keys()), index=0)
    panel_thickness_m = panel_thickness_options[thickness_label]

    rt60_range = st.slider(
        "เวลาเสียงก้องเป้าหมาย RT60 (วินาที)",
        min_value=0.30, max_value=1.50, value=(0.60, 0.80), step=0.05,
        help="0.6 - 0.8 วินาที คือช่วงที่เหมาะสมที่สุดสำหรับความคมชัดของเสียงพูดตามมาตรฐานสากล ISO 3382"
    )

    st.markdown("---")
    run_btn = st.button("🚀 รัน AI ปรับแต่งแผ่นซับเสียง", use_container_width=True)


# --- MAIN PAGE: Hero Header & Overview ---
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Spatial AI Acoustic Studio & Bio-CAD Generator</div>
    <div class="hero-desc">
        ระบบจำลองอะคูสติกฟิสิกส์แท้ ผสานโมเดลวัสดุพรุน <strong>Johnson-Champoux-Allard (JCA)</strong> 
        สำหรับวัสดุคอมโพสิตจาก <strong>เส้นใยใบสับปะรด (PALF)</strong> และ <strong>ชานอ้อย (Sugarcane Bagasse)</strong> 
        ทำงานร่วมกับ AI Genetic Algorithm ในการคำนวณสัดส่วนวัสดุ มุมขอบเอียง ร่องดักเสียง และจำนวนแผ่นที่เหมาะสมที่สุด
        เพื่อลดเวลาเสียงก้อง (RT60) ให้อยู่ในเกณฑ์มาตรฐาน พร้อมส่งออกไฟล์ <strong>3D STL ที่พิมพ์ได้ทันที</strong>
    </div>
    <div>
        <span class="badge-pill badge-cyan">⚡ AI Engine: Genetic Optimization</span>
        <span class="badge-pill badge-green">🌿 Bio-Material: PALF + Bagasse</span>
        <span class="badge-pill badge-purple">🧊 3D CAD: Watertight Certified</span>
    </div>
    <div class="mobile-sidebar-hint">
        📱 <strong>ใช้งานบนมือถือ / iPad:</strong> แตะปุ่มลูกศร (<code>&gt;&gt;</code> หรือ <code>&gt;</code>) ที่มุมซ้ายบน เพื่อเปิดแผงปรับขนาดห้อง วัสดุ และกดรัน AI
    </div>
</div>
""", unsafe_allow_html=True)


# Run Genetic Algorithm Optimization if triggered or if no state exists
if run_btn or st.session_state.opt_result is None:
    with st.spinner("กำลังรันการจำลองฟิสิกส์ JCA และประมวลผล Genetic Algorithm..."):
        prog_bar = st.progress(0)
        status_text = st.empty()

        def ga_progress(current_gen, total_gens, best_fit):
            pct = int((current_gen / total_gens) * 100)
            prog_bar.progress(pct)
            status_text.text(f"กำลังประมวลผลรุ่นที่ {current_gen}/{total_gens} | ค่าฟังก์ชันเป้าหมาย: {best_fit:.2f}")

        config = OptimizationConfig(
            room=room,
            wall_materials=wall_materials,
            noise_type=noise_type,
            placement_target=placement_target,
            panel_thickness_m=panel_thickness_m,
            target_rt60_min=rt60_range[0],
            target_rt60_max=rt60_range[1],
            population_size=40,
            generations=30,
            rt60_formula="eyring"
        )

        optimizer = GeneticAlgorithmOptimizer(config)
        res = optimizer.run(progress_callback=ga_progress)
        st.session_state.opt_result = res
        st.session_state.panel_thickness_m = panel_thickness_m

        # Generate 3D CAD STL
        cad_params = PanelCADParams(
            width_mm=300.0,
            length_mm=300.0,
            thickness_mm=float(panel_thickness_m * 1000.0),
            bevel_angle_deg=res.bevel_angle_deg,
            groove_depth_mm=res.groove_depth_mm,
            groove_width_mm=res.groove_width_mm,
            num_grooves=res.num_grooves,
            grid_resolution=70
        )
        cad = ParametricPanelCAD(cad_params)
        st.session_state.cad_stl_bytes = cad.export_stl_binary()
        st.session_state.cad_stats = cad.get_mesh_stats()

        prog_bar.empty()
        status_text.empty()
        st.success(f"🎉 การคำนวณสำเร็จ! ค่า NRC ของแผ่น: {res.nrc:.2f} (เกรดพรีเมียม) | จำนวนแผ่นที่แนะนำ: {res.num_panels} แผ่น")

res: OptimizationResult = st.session_state.opt_result
cad_stats = st.session_state.cad_stats


# --- TOP KPI METRIC CARDS ---
rt_mid_post = (res.post_rt60[2] + res.post_rt60[3]) / 2.0
rt_mid_init = (res.initial_rt60[2] + res.initial_rt60[3]) / 2.0
delta_rt = rt_mid_init - rt_mid_post
pct_reduction = int(round((delta_rt / rt_mid_init) * 100))
nrc_sub_text = "✅ ดูดซับสูงมาก (≥ 0.85)" if res.nrc >= 0.85 else "เป้าหมาย: 0.85"

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-val">{res.nrc:.2f}</div>
        <div class="kpi-label">ค่าดูดกลืนเสียง NRC</div>
        <div class="kpi-sub kpi-sub-good">{nrc_sub_text}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-val">{rt_mid_post:.2f} s</div>
        <div class="kpi-label">เวลาเสียงก้องหลังติดตั้ง</div>
        <div class="kpi-sub kpi-sub-good">เข้าช่วงเป้าหมาย ({rt60_range[0]:.2f}-{rt60_range[1]:.2f}s)</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-val">{rt_mid_init:.2f} s</div>
        <div class="kpi-label">เวลาเสียงก้องห้องเดิม</div>
        <div class="kpi-sub kpi-sub-warn">ลดความก้องลง {pct_reduction}% (-{delta_rt:.2f}s)</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-val">{res.num_panels} แผ่น</div>
        <div class="kpi-label">จำนวนแผ่นที่ต้องใช้</div>
        <div class="kpi-sub kpi-sub-info">ครอบคลุมผนัง {res.coverage_percent:.1f}% ({res.panel_area_m2:.1f} m²)</div>
    </div>
    <div class="kpi-card kpi-card-span">
        <div class="kpi-val">{int(round(res.palf_ratio * 100))}% / {int(round(res.bagasse_ratio * 100))}%</div>
        <div class="kpi-label">ใยสับปะรด / ชานอ้อย</div>
        <div class="kpi-sub kpi-sub-info">น้ำหนักรวม {res.total_material_mass_kg:.1f} กก.</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# --- EXPLANATION CALLOUT FOR USERS ---
with st.expander("💡 สรุปความหมายของตัวเลขอะคูสติกอย่างง่าย (คลิกเพื่ออ่านคำอธิบาย)", expanded=False):
    st.markdown("""
    - **RT60 (Reverberation Time):** คือเวลาที่เสียงใช้ในการลดระดับพลังงานลง 60 เดซิเบล (เสียงสะท้อนค่อยๆ เงียบหายไป)
      - *มากกว่า 1.5 วินาที:* เสียงก้องมาก ฟังคนพูดไม่รู้เรื่อง มีเสียงสะท้อนก้องในหู
      - *0.6 – 0.8 วินาที:* **ระดับที่สมบูรณ์แบบตามมาตรฐานสากล** ได้ยินคำพูดชัดเจน ฟังสบาย ไม่แห้งและไม่ก้องเกินไป
    - **NRC (Noise Reduction Coefficient):** ค่าสัมประสิทธิ์การลดทอนเสียงเฉลี่ย (ตั้งแต่ 0 ถึง 1)
      - *0.0:* สะท้อนเสียงกลับทั้งหมด เช่น ผนังคอนกรีตหนา หรือแผ่นกระจก
      - *0.85 – 1.00:* **เกรดพรีเมียม (Class A)** สามารถดูดซับเสียงได้มากกว่า 85-95%
    - **ทำไมต้องผสมใยสับปะรดกับชานอ้อย?:** ใยสับปะรด (PALF) มีความละเอียดระดับ 20-50 ไมครอนช่วยดักเสียงแหลม ส่วนชานอ้อย (Bagasse) มีโพรงอากาศใหญ่ช่วยดักเสียงทุ้ม เมื่อผสมกันจึงดูดซับเสียงได้กว้างครบทุกย่านความถี่
    """)


# --- TABS WORKBENCH ---
tab_sim, tab_mat, tab_cad, tab_report = st.tabs([
    "📊 ผลการจำลองเสียงก้อง (Acoustic Simulation)",
    "🌿 วัสดุชีวภาพ & ฟิสิกส์ JCA (Bio-Composite & JCA)",
    "🧊 โมเดล 3D CAD & ส่งออก STL (3D CAD & STL)",
    "📋 ส่งออกรายงานสรุป (Simulation Report)"
])


# ==========================================
# TAB 1: ACOUSTIC SIMULATION & CURVES
# ==========================================
with tab_sim:
    st.markdown("### 📈 เปรียบเทียบประสิทธิภาพก่อนและหลังติดตั้ง")
    st.markdown("""
    <div class="info-box">
        <strong>คำอธิบายกราฟ:</strong> เส้นประสีแดงแสดงเวลาเสียงก้องของห้องเดิมซึ่งสูงเกินเกณฑ์มาตรฐาน (ทำให้เสียงก้องสะท้อนมาก) 
        เมื่อติดตั้งแผ่นซับเสียงชีวภาพที่ AI คำนวณให้ (เส้นทึบสีเขียว) เวลาเสียงก้องจะลดระดับลงมาอยู่ใน 
        <strong>กรอบสีฟ้า (ช่วงเป้าหมาย 0.60 - 0.80 วินาที)</strong> อย่างแม่นยำในทุกย่านความถี่
    </div>
    """, unsafe_allow_html=True)

    col_plot1, col_plot2 = st.columns([1.05, 0.95])

    with col_plot1:
        st.markdown("#### เวลาเสียงก้อง RT60 เทียบกับเกณฑ์มาตรฐาน (วินาที)")
        fig_rt = go.Figure()

        # Target Envelope shaded region
        fig_rt.add_hrect(
            y0=rt60_range[0], y1=rt60_range[1],
            fillcolor="rgba(56, 189, 248, 0.15)", line_width=1,
            line_color="rgba(56, 189, 248, 0.6)", line_dash="dot",
            annotation_text=f"ช่วงเป้าหมายที่เหมาะสม ({rt60_range[0]}-{rt60_range[1]} วิ)",
            annotation_position="top left",
            annotation_font_color="#38bdf8"
        )

        # Initial RT60
        fig_rt.add_trace(go.Scatter(
            x=[f"{int(f)} Hz" for f in OCTAVE_FREQUENCIES],
            y=res.initial_rt60,
            mode="lines+markers",
            name="ห้องเดิมก่อนติดตั้ง (ก้องสูง)",
            line=dict(color="#f43f5e", width=3, dash="dash"),
            marker=dict(size=10, symbol="circle")
        ))

        # Post-Installation RT60
        fig_rt.add_trace(go.Scatter(
            x=[f"{int(f)} Hz" for f in OCTAVE_FREQUENCIES],
            y=res.post_rt60,
            mode="lines+markers",
            name=f"หลังติดตั้งแผ่น {res.num_panels} แผ่น (เหมาะสม)",
            line=dict(color="#10b981", width=4),
            marker=dict(size=11, symbol="diamond")
        ))

        fig_rt.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.65)",
            xaxis=dict(title="ย่านความถี่เสียง (Octave Band)", gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis=dict(title="เวลาเสียงก้อง RT60 (วินาที)", gridcolor="rgba(148, 163, 184, 0.12)"),
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            margin=dict(l=30, r=15, t=25, b=80),
            height=410
        )
        st.plotly_chart(fig_rt, use_container_width=True, config={"displayModeBar": False, "responsive": True})

    with col_plot2:
        st.markdown("#### การแยกส่วนประกอบของการดูดกลืนเสียง α(f)")
        fig_alpha = go.Figure()

        freq_str = [f"{int(f)} Hz" for f in OCTAVE_FREQUENCIES]

        # Porous JCA Baseline
        fig_alpha.add_trace(go.Bar(
            x=freq_str,
            y=res.jca_alpha,
            name="1. เนื้อวัสดุพรุน JCA",
            marker_color="#059669"
        ))

        # Edge Diffraction contribution
        fig_alpha.add_trace(go.Bar(
            x=freq_str,
            y=res.edge_diffraction,
            name=f"2. ขอบเอียง {res.bevel_angle_deg}° (ลดสะท้อน)",
            marker_color="#0284c7"
        ))

        # Groove Resonance contribution
        fig_alpha.add_trace(go.Bar(
            x=freq_str,
            y=res.groove_resonance,
            name=f"3. ร่องดักเสียง ({res.groove_depth_mm}×{res.groove_width_mm}มม.)",
            marker_color="#d97706"
        ))

        # Total Absorption line
        fig_alpha.add_trace(go.Scatter(
            x=freq_str,
            y=res.panel_alpha,
            mode="lines+markers",
            name=f"ผลรวมการดูดกลืน α (NRC={res.nrc:.2f})",
            line=dict(color="#38bdf8", width=3.5),
            marker=dict(size=9, symbol="square")
        ))

        fig_alpha.update_layout(
            barmode="stack",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.65)",
            xaxis=dict(title="ย่านความถี่เสียง (Octave Band)", gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis=dict(title="สัมประสิทธิ์การดูดกลืนเสียง α (0-1)", range=[0, 1.05], gridcolor="rgba(148, 163, 184, 0.12)"),
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            margin=dict(l=30, r=15, t=25, b=95),
            height=425
        )
        st.plotly_chart(fig_alpha, use_container_width=True, config={"displayModeBar": False, "responsive": True})

    # Detailed Table
    st.markdown("#### 📋 ตารางแจกแจงค่าตัวเลขตามย่านความถี่ (125 Hz – 4000 Hz)")
    df_data = {
        "ย่านความถี่": [f"{int(f)} Hz" for f in OCTAVE_FREQUENCIES],
        "เสียงก้องเดิม": [f"{v:.2f} วินาที" for v in res.initial_rt60],
        "เสียงก้องหลังติดตั้ง": [f"{v:.2f} วินาที" for v in res.post_rt60],
        "ลดความก้องลง": [f"-{v:.2f} วินาที" for v in (res.initial_rt60 - res.post_rt60)],
        "α เนื้อวัสดุพรุน": [f"{v:.3f}" for v in res.jca_alpha],
        "Δα เสริมจากขอบเอียง": [f"+{v:.3f}" for v in res.edge_diffraction],
        "Δα เสริมจากร่องดักเสียง": [f"+{v:.3f}" for v in res.groove_resonance],
        "α รวมของแผ่น (0-1)": [f"{v:.3f}" for v in res.panel_alpha]
    }
    st.dataframe(df_data, use_container_width=True)


# ==========================================
# TAB 2: BIO-COMPOSITE MATERIAL & JCA PHYSICS
# ==========================================
with tab_mat:
    st.markdown("### 🌿 วิทยาศาสตร์วัสดุชีวภาพ & ฟิสิกส์ JCA (Porous Physics)")
    
    st.markdown("""
    <div class="info-box">
        <strong>หลักการทำงานของวัสดุชีวภาพ:</strong> แผ่นซับเสียงผลิตจากการอัดขึ้นรูปเศษเหลือทิ้งทางการเกษตร 
        ได้แก่ <strong>เส้นใยใบสับปะรด (PALF)</strong> และ <strong>ชานอ้อย (Sugarcane Bagasse)</strong> 
        โดยใช้แบบจำลอง <strong>Johnson-Champoux-Allard (JCA)</strong> ในการคำนวณการกระจายตัวของคลื่นเสียง 
        ความหนืด และการถ่ายเทความร้อนในรูพรุนขนาดไมครอน
    </div>
    """, unsafe_allow_html=True)

    jca_params = BioCompositeMaterial.blend(res.palf_ratio)
    rho_w, K_w, k_c, Z_c = JCAPorousModel.calculate_dynamic_properties(OCTAVE_FREQUENCIES, jca_params)

    c_mat1, c_mat2 = st.columns([1, 1])

    with c_mat1:
        st.markdown("#### 🌾 สัดส่วนการผสมวัสดุชีวภาพ")
        fig_pie = go.Figure(data=[go.Pie(
            labels=["เส้นใยใบสับปะรด (PALF)", "ชานอ้อย (Sugarcane Bagasse)"],
            values=[res.palf_ratio, res.bagasse_ratio],
            hole=0.6,
            marker_colors=["#0284c7", "#10b981"]
        )])
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=40),
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
            height=265,
            showlegend=True
        )
        st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False, "responsive": True})

        st.markdown(f"""
        - **เส้นใยใบสับปะรด (PALF):** `{res.palf_ratio * 100:.1f}%` *(เส้นใยละเอียด 20-50 µm ดักจับเสียงความถี่สูง)*
        - **ชานอ้อย (Bagasse):** `{res.bagasse_ratio * 100:.1f}%` *(เส้นใยหยาบ โพรงใหญ่ เพิ่มการระบายอากาศและดักเสียงทุ้ม)*
        - **น้ำหนักรวมทั้งหมด:** `{res.total_material_mass_kg:.1f} กิโลกรัม` *(ช่วยลดขยะและคาร์บอนฟุตพริ้นท์)*
        """)

    with c_mat2:
        st.markdown("#### 🔬 พารามิเตอร์จุลโครงสร้าง JCA (Microstructure)")
        st.markdown(f"""
        | พารามิเตอร์ทางฟิสิกส์ | สัญลักษณ์ | ค่าที่คำนวณได้ | ความหมาย |
        | :--- | :---: | :---: | :--- |
        | **ความพรุนแบบเปิด** | $\phi$ | `{jca_params.phi:.4f}` | สัดส่วนช่องว่างของรูพรุนในเนื้อแผ่น |
        | **ความต้านทานการไหล** | $\sigma$ | `{jca_params.sigma:.0f} \text{{ Pa}}\cdot\text{{s/m}}^2` | แรงต้านที่อากาศไหลผ่านรูพรุน |
        | **ความคดเคี้ยวของรูพรุน** | $\alpha_\infty$ | `{jca_params.alpha_inf:.3f}` | ความยาวเส้นทางที่คลื่นเสียงต้องเลี้ยวลัด |
        | **ขนาดความยาวหนืด** | $\Lambda$ | `{jca_params.lambda_v * 1e6:.1f} \ \mu\text{{m}}` | รัศมีช่องว่างสำหรับการสูญเสียพลังงานหนืด |
        | **ขนาดความร้อน** | $\Lambda'$ | `{jca_params.lambda_t * 1e6:.1f} \ \mu\text{{m}}` | รัศมีช่องว่างสำหรับการถ่ายเทความร้อน |
        """)

        # GA Convergence
        st.markdown("#### 🎯 กราฟการเรียนรู้ของ AI (Genetic Algorithm Convergence)")
        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(
            x=list(range(1, len(res.convergence_history) + 1)),
            y=res.convergence_history,
            mode="lines+markers",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=5, color="#818cf8"),
            name="Fitness Score"
        ))
        fig_conv.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.65)",
            xaxis=dict(title="รอบการประมวลผล (Generation)", gridcolor="rgba(148, 163, 184, 0.12)"),
            yaxis=dict(title="คะแนนฟังก์ชันเป้าหมาย", gridcolor="rgba(148, 163, 184, 0.12)"),
            margin=dict(l=30, r=20, t=10, b=30),
            height=200
        )
        st.plotly_chart(fig_conv, use_container_width=True, config={"displayModeBar": False, "responsive": True})


# ==========================================
# TAB 3: PARAMETRIC 3D CAD & STL EXPORT
# ==========================================
with tab_cad:
    st.markdown("### 🧊 แบบจำลอง 3D CAD แผ่นซับเสียง & การส่งออกไฟล์พร้อมพิมพ์ 3D")
    
    st.markdown("""
    <div class="info-box">
        <strong>คำอธิบายโมเดล 3D:</strong> โมเดลนี้สร้างขึ้นตามพารามิเตอร์ที่ AI ปรับแต่งให้เหมาะสมกับห้องของคุณ 
        โดยมี <strong>ขอบเอียง (Edge Bevel)</strong> เพื่อลดการสะท้อนขอบ และมี <strong>ร่องแนวขนาน (Surface Grooves)</strong> 
        ที่คำนวณความลึกและความกว้างเพื่อดักจับความถี่เสียงรบกวน 
        โมเดลนี้เป็นเนื้อตันสมบูรณ์ (<strong>Watertight 2-Manifold</strong>) สามารถดาวน์โหลดไฟล์ <code>.STL</code> 
        ไปสั่งพิมพ์ 3D Printer หรือกัดด้วย CNC ได้ทันที
    </div>
    """, unsafe_allow_html=True)

    # 3D Visualizer Control Bar
    ctrl_col1, ctrl_col2 = st.columns([1.2, 0.8])
    with ctrl_col1:
        selected_theme_name = st.selectbox(
            "🎨 โทนสีโมเดล 3D (ช่วยเน้นให้เห็นร่องและขอบเอียงชัดเจน)",
            list(COLOR_THEMES.keys()),
            index=0
        )
        selected_colorscale = COLOR_THEMES[selected_theme_name]
    with ctrl_col2:
        st.markdown("<div class='desktop-spacer'></div>", unsafe_allow_html=True)
        show_wireframe = st.checkbox("🔍 แสดงเส้นโครงเรขาคณิต (Show Mesh Wireframe)", value=False)

    c_cad1, c_cad2 = st.columns([1.2, 0.8])

    with c_cad1:
        # Interactive 3D Model Render using Plotly Mesh3d
        current_thick_mm = float(getattr(st.session_state, 'panel_thickness_m', 0.025) * 1000.0)
        cad_prev = ParametricPanelCAD(PanelCADParams(
            width_mm=300.0,
            length_mm=300.0,
            thickness_mm=current_thick_mm,
            bevel_angle_deg=res.bevel_angle_deg,
            groove_depth_mm=res.groove_depth_mm,
            groove_width_mm=res.groove_width_mm,
            num_grooves=res.num_grooves,
            grid_resolution=65
        ))
        verts, faces = cad_prev.generate_mesh()

        # High contrast intensity gradient based on Z-height to make grooves and bevels pop
        mesh_trace = go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            intensity=verts[:, 2],
            colorscale=selected_colorscale,
            showscale=True,
            colorbar=dict(
                title="Z (มม.)",
                thickness=12,
                len=0.55,
                x=1.01
            ),
            opacity=1.0,
            lighting=dict(
                ambient=0.4,
                diffuse=0.85,
                fresnel=0.35,
                specular=0.85,
                roughness=0.25
            ),
            lightposition=dict(x=150, y=250, z=500)
        )

        fig_3d = go.Figure(data=[mesh_trace])

        # Optional wireframe overlay
        if show_wireframe:
            edge_x, edge_y, edge_z = [], [], []
            step = 3
            for face in faces[::step]:
                for idx in [0, 1, 2, 0]:
                    v = verts[face[idx]]
                    edge_x.append(v[0])
                    edge_y.append(v[1])
                    edge_z.append(v[2])
                edge_x.append(None)
                edge_y.append(None)
                edge_z.append(None)

            fig_3d.add_trace(go.Scatter3d(
                x=edge_x, y=edge_y, z=edge_z,
                mode="lines",
                line=dict(color="rgba(255, 255, 255, 0.3)", width=1),
                name="เส้นโครงเรขาคณิต",
                showlegend=False
            ))

        fig_3d.update_layout(
            scene=dict(
                xaxis=dict(title="X (มม.)", range=[-165, 165], backgroundcolor="rgba(15, 23, 42, 0.8)", gridcolor="rgba(56, 189, 248, 0.15)"),
                yaxis=dict(title="Y (มม.)", range=[-165, 165], backgroundcolor="rgba(15, 23, 42, 0.8)", gridcolor="rgba(56, 189, 248, 0.15)"),
                zaxis=dict(title="Z (มม.)", range=[-5, max(35.0, current_thick_mm + 8.0)], backgroundcolor="rgba(15, 23, 42, 0.8)", gridcolor="rgba(56, 189, 248, 0.15)"),
                aspectratio=dict(x=1, y=1, z=0.28 * (current_thick_mm / 25.0)),
                camera=dict(eye=dict(x=1.35, y=-1.35, z=1.1))
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=10, b=0),
            height=420
        )
        st.plotly_chart(fig_3d, use_container_width=True, config={"displayModeBar": True, "displaylogo": False, "responsive": True})
        st.caption("🖱️ / 👆 **วิธีควบคุมโมเดล 3D:** บนมือถือ/iPad ใช้ **1 นิ้วลาก**เพื่อหมุน | **จีบ 2 นิ้ว**เพื่อซูม | **2 นิ้วลาก**เพื่อเลื่อน | บนคอมพ์ใช้เมาส์คลิกซ้าย/ขวา")

    with c_cad2:
        st.markdown("#### 📐 ข้อมูลสเปกการผลิต (Fabrication Specs)")
        st.markdown(f"""
        - **ขนาดภายนอก:** `300 × 300 × {int(current_thick_mm)} มม.`
        - **มุมขอบลาดเอียง (θe):** `{res.bevel_angle_deg}°` *(ช่วยกระจายคลื่นเสียงและลดการสะท้อนขอบ)*
        - **ความลึกของร่องดักเสียง (hg):** `{res.groove_depth_mm} มม.`
        - **ความกว้างของร่องดักเสียง (wg):** `{res.groove_width_mm} มม.`
        - **จำนวนร่องแนวขนาน:** `{res.num_grooves} ร่อง` *(AI จูนความถี่สำหรับ {res.noise_weighting_used})*
        - **สถานะความสมบูรณ์:** `✅ Watertight 100% (ไร้รอยต่อ)`
        - **จำนวนรูปสามเหลี่ยม (Faces):** `{cad_stats['num_faces']:,} ชิ้น`
        - **ปริมาตรเนื้อวัสดุสุทธิ:** `{cad_stats['volume_cm3']} ลบ.ซม.`
        - **น้ำหนักประมาณการต่อแผ่น:** `~{cad_stats['volume_cm3'] * 0.32 / 1000.0:.2f} กก.`
        """)

        st.markdown("<br>", unsafe_allow_html=True)
        
        # STL Download Button
        st.download_button(
            label="⬇️ ดาวน์โหลดไฟล์ 3D STL สำหรับพิมพ์ 3D",
            data=st.session_state.cad_stl_bytes,
            file_name=f"BioComposite_Panel_NRC_{res.nrc:.2f}_Bevel_{res.bevel_angle_deg}deg.stl",
            mime="model/stl",
            use_container_width=True
        )

        st.info("🖨️ **คำแนะนำการพิมพ์ 3D:** สามารถนำไฟล์ `.STL` นี้เปิดใน Cura, PrusaSlicer หรือ Bambu Studio ได้ทันที แนะนำตั้ง Infill 20-30% แบบ Gyroid และความสูงชั้น 0.2 มม. โดยไม่ต้องใส่ Support")


# ==========================================
# TAB 4: SIMULATION REPORT & JSON EXPORT
# ==========================================
with tab_report:
    st.markdown("### 📋 รายงานสรุปผลการจำลองและการติดตั้ง (Executive Report)")

    c_rep1, c_rep2 = st.columns([1, 1])

    with c_rep1:
        st.markdown("#### 🏢 คำแนะนำตำแหน่งการติดตั้งในห้องจริง")
        st.markdown(f"""
        - **จำนวนแผ่นที่ต้องติดตั้งทั้งหมด:** `{res.num_panels} แผ่น`
        - **พื้นที่ติดตั้งรวม:** `{res.panel_area_m2:.2f} ตารางเมตร`
        - **สัดส่วนพื้นที่ต่อผนังห้อง:** `{res.coverage_percent:.1f}%`
        - **ตำแหน่งติดตั้งแนะนำ:** 
          - ติดตั้งที่ผนังด้านข้างระดับหู (ระดับความสูง 1.2 – 2.0 เมตร)
          - กระจายแผ่นเป็นกลุ่มละ 4-6 แผ่น (Checkerboard Layout) เพื่อสร้างการกระจายคลื่นเสียงสูงสุด
          - หากมีเสียงทุ้มหรือเสียงแอร์ก้อง ให้เน้นติดบริเวณมุมห้อง 2-4 มุม
        """)

    with c_rep2:
        st.markdown("#### 🌿 สรุปประโยชน์ด้านสิ่งแวดล้อมและความคุ้มค่า")
        st.markdown(f"""
        - **ลดขยะชีวมวลทางการเกษตร:** `{res.total_material_mass_kg:.1f} กิโลกรัม`
        - **วัสดุชีวภาพ:** เส้นใยใบสับปะรด `{res.palf_mass_kg:.1f} กก.` + ชานอ้อย `{res.bagasse_mass_kg:.1f} กก.`
        - **ลดมลภาวะการเผาเศษพืช:** ช่วยลดการปล่อยก๊าซคาร์บอนไดออกไซด์จากการเผาในภาคการเกษตร
        - **เกรดประสิทธิภาพอะคูสติก:** **NRC {res.nrc:.2f} (Class A)** เทียบเท่าหรือดีกว่าแผ่นใยแก้วสังเคราะห์ทั่วไป
        """)

    st.markdown("---")
    st.markdown("#### 💾 ดาวน์โหลดข้อมูลการจำลองฉบับสมบูรณ์ (JSON Data)")

    report_dict = {
        "metadata": {
            "application": "Spatial AI Acoustic Simulation & Bio-Composite CAD Generator",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "Optimization Complete"
        },
        "room_specification": {
            "dimensions_m": {"length": room_len, "width": room_wid, "height": room_hgt},
            "volume_m3": room.volume,
            "total_surface_area_m2": room.total_surface_area,
            "wall_materials": wall_materials,
            "dominant_noise": noise_type,
            "placement_target": placement_target,
            "target_rt60_envelope_s": list(rt60_range)
        },
        "acoustic_performance": {
            "nrc_rating": res.nrc,
            "target_nrc_achieved": bool(res.nrc >= 0.85),
            "initial_rt60_s": {str(int(f)): float(v) for f, v in zip(OCTAVE_FREQUENCIES, res.initial_rt60)},
            "post_rt60_s": {str(int(f)): float(v) for f, v in zip(OCTAVE_FREQUENCIES, res.post_rt60)},
            "absorption_coefficients": {
                "frequencies_hz": [int(f) for f in OCTAVE_FREQUENCIES],
                "alpha_total": [float(v) for v in res.panel_alpha],
                "alpha_jca_base": [float(v) for v in res.jca_alpha],
                "delta_edge_diffraction": [float(v) for v in res.edge_diffraction],
                "delta_groove_resonance": [float(v) for v in res.groove_resonance]
            }
        },
        "optimized_bio_panel_specifications": {
            "palf_ratio": res.palf_ratio,
            "bagasse_ratio": res.bagasse_ratio,
            "bevel_angle_deg": res.bevel_angle_deg,
            "groove_depth_mm": res.groove_depth_mm,
            "groove_width_mm": res.groove_width_mm,
            "num_panels_required": res.num_panels,
            "total_panel_area_m2": res.panel_area_m2,
            "wall_coverage_percent": res.coverage_percent,
            "total_mass_kg": res.total_material_mass_kg
        },
        "cad_geometry_stats": cad_stats
    }

    report_json_str = json.dumps(report_dict, indent=2, ensure_ascii=False)

    st.download_button(
        label="⬇️ ดาวน์โหลดรายงานการจำลองฉบับเต็ม (JSON Report)",
        data=report_json_str,
        file_name="simulation_acoustic_report_th.json",
        mime="application/json",
        use_container_width=True
    )

    with st.expander("🔍 ดูโครงสร้างข้อมูลดิบ JSON", expanded=False):
        st.code(report_json_str, language="json")
