from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="VoIP QoS & Live MOS NOC",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #132238 0%, #0b111c 55%, #070b12 100%);
            color: #e6edf3;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(30, 58, 95, 0.55), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 18px 22px;
            margin-bottom: 16px;
        }
        .kpi-card {
            background: rgba(17, 24, 39, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 14px 16px;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
        }
        .kpi-value {
            font-size: 1.7rem;
            font-weight: 700;
            color: #f8fafc;
            margin-top: 2px;
        }
        .pill-good {
            background: rgba(16, 185, 129, 0.18);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.4);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pill-fair {
            background: rgba(245, 158, 11, 0.18);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.4);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pill-poor {
            background: rgba(239, 68, 68, 0.18);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.4);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "seed" not in st.session_state:
    st.session_state.seed = 42
if "history" not in st.session_state:
    st.session_state.history = []

GATEWAYS = [
    ("GW-LKO-01", "Lucknow", "G.711"),
    ("GW-BLR-02", "Bengaluru", "G.711"),
    ("GW-HZB-03", "Hazaribagh", "G.729"),
    ("GW-MUM-04", "Mumbai", "G.729"),
    ("GW-DEL-05", "Delhi NCR", "G.711"),
    ("GW-HYD-06", "Hyderabad", "G.729"),
]


def compute_e_model(delay_ms: float, jitter_ms: float, loss_pct: float, codec: str) -> tuple[float, float]:
    # Simplified ITU-T G.107 E-model inspired scoring for interactive simulation
    effective_delay = delay_ms + (2.0 * jitter_ms) + 10.0
    if effective_delay < 160:
        id_delay = 0.024 * effective_delay
    else:
        id_delay = 0.024 * effective_delay + 0.11 * (effective_delay - 160.0)

    codec_ie = 0.0 if codec == "G.711" else 11.0
    bpl = 25.1 if codec == "G.711" else 19.0
    ie_eff = codec_ie + (95.0 - codec_ie) * (loss_pct / (loss_pct + bpl))

    r_factor = float(np.clip(93.2 - id_delay - ie_eff, 0.0, 100.0))
    if r_factor <= 0:
        mos = 1.0
    elif r_factor >= 100:
        mos = 4.5
    else:
        mos = 1.0 + 0.035 * r_factor + r_factor * (r_factor - 60.0) * (100.0 - r_factor) * 7e-6
        mos = float(np.clip(mos, 1.0, 4.5))
    return round(r_factor, 1), round(mos, 2)


def generate_telemetry(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for gw, city, codec in GATEWAYS:
        delay = float(np.round(rng.uniform(38, 165), 1))
        jitter = float(np.round(rng.uniform(4.5, 34.0), 1))
        loss = float(np.round(rng.uniform(0.2, 4.2), 2))
        r_val, mos_val = compute_e_model(delay, jitter, loss, codec)

        if mos_val >= 4.0:
            status = "Good"
            action = "Healthy trunk"
        elif mos_val >= 3.6:
            status = "Fair"
            action = "Monitor jitter buffer"
        else:
            status = "Poor"
            action = "Check packet loss / codec fallback"

        rows.append(
            {
                "Gateway": gw,
                "Site": city,
                "Codec": codec,
                "Delay (ms)": delay,
                "Jitter (ms)": jitter,
                "Loss (%)": loss,
                "R-Factor": r_val,
                "MOS": mos_val,
                "Status": status,
                "Action": action,
            }
        )
    return pd.DataFrame(rows)


with st.sidebar:
    st.markdown("### NOC Controls")
    codec_filter = st.multiselect("Codecs", ["G.711", "G.729"], default=["G.711", "G.729"])
    status_filter = st.multiselect("Status", ["Good", "Fair", "Poor"], default=["Good", "Fair", "Poor"])
    mos_threshold = st.slider("Alert Threshold (MOS)", min_value=3.0, max_value=4.3, value=3.6, step=0.1)
    st.caption("ITU-T G.107 E-model simulation for gateway QA & viva demos.")

df_full = generate_telemetry(st.session_state.seed)
snapshot_time = datetime.now().strftime("%H:%M:%S")
if not st.session_state.history or st.session_state.history[-1]["seed"] != st.session_state.seed:
    st.session_state.history.append(
        {
            "seed": st.session_state.seed,
            "Time": snapshot_time,
            "Avg MOS": round(float(df_full["MOS"].mean()), 2),
            "Avg R-Factor": round(float(df_full["R-Factor"].mean()), 1),
        }
    )
    st.session_state.history = st.session_state.history[-20:]

col_title, col_btn = st.columns([4, 1.3])
with col_title:
    st.markdown(
        f"""
        <div class="hero-card">
            <div style="font-size:1.65rem;font-weight:700;">VoIP QoS &amp; Live MOS Monitoring Dashboard</div>
            <div style="color:#94a3b8;font-size:0.92rem;margin-top:4px;">
                ITU-T G.107 E-Model • Dynamic Gateway &amp; Codec Telemetry • Last Poll: <b>{snapshot_time}</b> (Seed #{st.session_state.seed})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_btn:
    st.write("")
    if st.button("Simulate Live Traffic", type="primary", use_container_width=True):
        st.session_state.seed += 1
        st.rerun()

df = df_full[df_full["Codec"].isin(codec_filter) & df_full["Status"].isin(status_filter)].copy()
if df.empty:
    st.warning("Filters ke hisaab se koi gateway match nahi hua. Sidebar mein filters reset kar.")
    st.stop()

avg_mos = df["MOS"].mean()
avg_r = df["R-Factor"].mean()
active_gw = len(df)
poor_alerts = int((df["MOS"] < mos_threshold).sum())

k1, k2, k3, k4 = st.columns(4)
for col, label, val in [
    (k1, "Avg MOS", f"{avg_mos:.2f}"),
    (k2, "Avg R-Factor", f"{avg_r:.1f}"),
    (k3, "Active Gateways", f"{active_gw}"),
    (k4, f"Alerts (< {mos_threshold:.1f})", f"{poor_alerts}"),
]:
    with col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
tab_overview, tab_trends, tab_inventory = st.tabs(["Overview & Charts", "Live Trend", "Gateway Table & Export"])

with tab_overview:
    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig_bar = px.bar(
            df,
            x="Gateway",
            y="MOS",
            color="Status",
            text="MOS",
            hover_data=["Site", "Codec", "Delay (ms)", "Jitter (ms)", "Loss (%)", "R-Factor"],
            color_discrete_map={"Good": "#10b981", "Fair": "#f59e0b", "Poor": "#ef4444"},
            title="MOS by Gateway & Codec",
        )
        fig_bar.add_hline(y=mos_threshold, line_dash="dash", line_color="#f87171", annotation_text="Alert Threshold")
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            font_color="#e6edf3",
            yaxis_range=[1.0, 4.6],
            margin=dict(t=48, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            df,
            x="Delay (ms)",
            y="Loss (%)",
            size="Jitter (ms)",
            color="MOS",
            hover_name="Gateway",
            color_continuous_scale="RdYlGn",
            range_color=[2.5, 4.4],
            title="Delay vs Packet Loss (Bubble = Jitter)",
        )
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            font_color="#e6edf3",
            margin=dict(t=48, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab_trends:
    hist_df = pd.DataFrame(st.session_state.history)
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=hist_df["Time"],
            y=hist_df["Avg MOS"],
            mode="lines+markers",
            name="Avg MOS",
            line=dict(color="#38bdf8", width=3),
        )
    )
    fig_line.add_hline(y=mos_threshold, line_dash="dot", line_color="#fbbf24", annotation_text="MOS Threshold")
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font_color="#e6edf3",
        yaxis_range=[2.0, 4.5],
        title="Rolling MOS History (Current Session)",
        margin=dict(t=48, b=20, l=10, r=10),
    )
    st.plotly_chart(fig_line, use_container_width=True)

with tab_inventory:
    st.dataframe(
        df.style.format({"Delay (ms)": "{:.1f}", "Jitter (ms)": "{:.1f}", "Loss (%)": "{:.2f}", "R-Factor": "{:.1f}", "MOS": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download QoS Snapshot (CSV)",
        data=csv_bytes,
        file_name=f"voip_qos_seed_{st.session_state.seed}.csv",
        mime="text/csv",
    )
