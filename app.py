from datetime import datetime
import time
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
            background: radial-gradient(circle at top left, #162844 0%, #0b111c 58%, #070b12 100%);
            color: #f8fafc;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(30, 58, 95, 0.65), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 16px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 14px;
            padding: 14px 16px;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #cbd5e1;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #ffffff;
            margin-top: 2px;
        }
        .score-box {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            padding: 16px;
        }
        div.stButton > button {
            background-color: #1e293b;
            color: #f8fafc !important;
            border: 1px solid rgba(148, 163, 184, 0.35);
            font-weight: 600;
        }
        div.stButton > button:hover {
            background-color: #334155;
            border-color: #38bdf8;
        }
        div.stButton > button[kind="primary"] {
            background-color: #e11d48;
            color: #ffffff !important;
            border: none;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

GATEWAYS = [
    ("GW-LKO-01", "Lucknow", "G.711"),
    ("GW-BLR-02", "Bengaluru", "G.711"),
    ("GW-HZB-03", "Hazaribagh", "G.729"),
    ("GW-MUM-04", "Mumbai", "G.729"),
    ("GW-DEL-05", "Delhi NCR", "G.711"),
    ("GW-HYD-06", "Hyderabad", "G.729"),
]


def compute_e_model(delay_ms: float, jitter_ms: float, loss_pct: float, codec: str) -> tuple[float, float]:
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


def make_call_record(call_num: int, rng: np.random.Generator, threshold: float, forced_gw: tuple | None = None) -> dict:
    gw, city, codec = forced_gw if forced_gw else GATEWAYS[int(rng.integers(0, len(GATEWAYS)))]
    delay = float(np.round(rng.uniform(28, 175), 1))
    jitter = float(np.round(rng.uniform(3.0, 36.0), 1))
    loss = float(np.round(rng.uniform(0.1, 4.5), 2))
    r_val, mos_val = compute_e_model(delay, jitter, loss, codec)

    if mos_val >= 4.0:
        status = "Good"
    elif mos_val >= threshold:
        status = "Fair"
    else:
        status = "Poor"

    return {
        "Call ID": f"CALL-{call_num:04d}",
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Gateway": gw,
        "Site": city,
        "Codec": codec,
        "Delay (ms)": delay,
        "Jitter (ms)": jitter,
        "Loss (%)": loss,
        "R-Factor": r_val,
        "MOS": mos_val,
        "Status": status,
    }


def style_fig(fig, title: str, height: int = 380):
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color="#f8fafc", size=16)),
        paper_bgcolor="rgba(15, 23, 42, 0.75)",
        plot_bgcolor="rgba(11, 17, 28, 0.85)",
        font=dict(color="#f8fafc", size=12),
        legend=dict(
            font=dict(color="#f8fafc"),
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="rgba(148, 163, 184, 0.3)",
            borderwidth=1,
        ),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff", bordercolor="#38bdf8"),
        height=height,
        margin=dict(t=52, b=28, l=16, r=16),
    )
    fig.update_xaxes(color="#e2e8f0", gridcolor="rgba(148, 163, 184, 0.14)", title_font=dict(color="#f8fafc"))
    fig.update_yaxes(color="#e2e8f0", gridcolor="rgba(148, 163, 184, 0.14)", title_font=dict(color="#f8fafc"))
    return fig


if "rng_seed" not in st.session_state:
    st.session_state.rng_seed = 100
if "call_counter" not in st.session_state:
    st.session_state.call_counter = 0
if "calls_df" not in st.session_state:
    rng_init = np.random.default_rng(st.session_state.rng_seed)
    init_rows = []
    for gw_info in GATEWAYS:
        st.session_state.call_counter += 1
        init_rows.append(make_call_record(st.session_state.call_counter, rng_init, 3.6, forced_gw=gw_info))
    st.session_state.calls_df = pd.DataFrame(init_rows)

with st.sidebar:
    st.markdown("### NOC Controls")
    mos_threshold = st.slider("Alert Threshold (MOS)", 3.0, 4.3, 3.6, 0.1)
    codec_filter = st.multiselect("Codecs", ["G.711", "G.729"], default=["G.711", "G.729"])
    status_filter = st.multiselect("Status", ["Good", "Fair", "Poor"], default=["Good", "Fair", "Poor"])
    view_mode = st.radio(
        "Display Mode",
        ["Score Cards", "Graphs", "Live Trend", "Call Logs (CDR)"],
        index=1,
    )
    auto_stream = st.toggle("Auto-stream (+1 call / 2s)", value=False)

st.markdown(
    """
    <div class="hero-card">
        <div style="font-size:1.65rem;font-weight:700;color:#ffffff;">VoIP QoS &amp; Live MOS Monitoring NOC</div>
        <div style="color:#cbd5e1;font-size:0.92rem;margin-top:4px;">
            1-Tap Call Generator • ITU-T G.107 E-Model • High-Contrast Telemetry &amp; CDR Inspector
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1-Tap Call Generator Bar
g1, g2, g3, g4, g5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.4])


def add_calls(count: int):
    new_rows = []
    for i in range(count):
        st.session_state.call_counter += 1
        local_rng = np.random.default_rng(st.session_state.rng_seed + st.session_state.call_counter * 17 + i)
        new_rows.append(make_call_record(st.session_state.call_counter, local_rng, mos_threshold))
    st.session_state.calls_df = pd.concat(
        [pd.DataFrame(new_rows), st.session_state.calls_df],
        ignore_index=True,
    ).head(500)


with g1:
    if st.button("+1 Call", use_container_width=True, type="primary"):
        add_calls(1)
        st.rerun()
with g2:
    if st.button("+10 Calls", use_container_width=True):
        add_calls(10)
        st.rerun()
with g3:
    if st.button("+50 Calls", use_container_width=True):
        add_calls(50)
        st.rerun()
with g4:
    if st.button("Clear Calls", use_container_width=True):
        st.session_state.calls_df = pd.DataFrame(columns=st.session_state.calls_df.columns)
        st.rerun()
with g5:
    st.caption(f"Total Logged: {len(st.session_state.calls_df)} calls (max 500)")

df_all = st.session_state.calls_df.copy()
if df_all.empty:
    st.info("No call logs yet. Click +1 Call or +10 Calls above to generate simulated traffic.")
    st.stop()


def classify_status(mos_val: float) -> str:
    if mos_val >= 4.0:
        return "Good"
    if mos_val >= mos_threshold:
        return "Fair"
    return "Poor"


df_all["Status"] = df_all["MOS"].apply(classify_status)
df = df_all[df_all["Codec"].isin(codec_filter) & df_all["Status"].isin(status_filter)].copy()
if df.empty:
    st.warning("No calls match the selected filters. Adjust filters in the sidebar.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
metrics = [
    (k1, "Avg MOS", f"{df['MOS'].mean():.2f}"),
    (k2, "Avg R-Factor", f"{df['R-Factor'].mean():.1f}"),
    (k3, "Filtered Calls", f"{len(df)}"),
    (k4, f"Poor (< {mos_threshold:.1f})", f"{int((df['MOS'] < mos_threshold).sum())}"),
]
for col, label, val in metrics:
    with col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

if view_mode == "Score Cards":
    selected_id = st.selectbox("Inspect Call ID", df["Call ID"].tolist())
    row = df[df["Call ID"] == selected_id].iloc[0]
    s1, s2, s3, s4, s5 = st.columns(5)
    for col, lbl, v in [
        (s1, "Gateway / Codec", f"{row['Gateway']} ({row['Codec']})"),
        (s2, "MOS / R-Factor", f"{row['MOS']:.2f} / {row['R-Factor']:.1f}"),
        (s3, "Delay", f"{row['Delay (ms)']:.1f} ms"),
        (s4, "Jitter", f"{row['Jitter (ms)']:.1f} ms"),
        (s5, "Packet Loss / Status", f"{row['Loss (%)']:.2f}% • {row['Status']}"),
    ]:
        with col:
            st.markdown(
                f'<div class="score-box"><div class="kpi-label">{lbl}</div><div style="font-size:1.2rem;font-weight:700;color:#fff;margin-top:4px;">{v}</div></div>',
                unsafe_allow_html=True,
            )

elif view_mode == "Graphs":
    gw_summary = (
        df.groupby(["Gateway", "Codec"], as_index=False)
        .agg({"MOS": "mean", "Delay (ms)": "mean", "Jitter (ms)": "mean", "Loss (%)": "mean", "Call ID": "count"})
        .rename(columns={"Call ID": "Calls"})
    )
    gw_summary["MOS"] = gw_summary["MOS"].round(2)
    gw_summary["Status"] = gw_summary["MOS"].apply(classify_status)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig_bar = px.bar(
            gw_summary,
            x="Gateway",
            y="MOS",
            color="Status",
            text="MOS",
            hover_data=["Codec", "Calls", "Delay (ms)", "Jitter (ms)", "Loss (%)"],
            color_discrete_map={"Good": "#10b981", "Fair": "#f59e0b", "Poor": "#ef4444"},
        )
        fig_bar.add_hline(y=mos_threshold, line_dash="dash", line_color="#f87171", annotation_text="Alert Threshold", annotation_font_color="#fecaca")
        fig_bar.update_traces(textfont_color="#ffffff", textposition="outside")
        fig_bar.update_yaxes(range=[1.0, 4.7])
        st.plotly_chart(style_fig(fig_bar, "Avg MOS by Gateway"), use_container_width=True)

    with c2:
        fig_scatter = px.scatter(
            df.head(120),
            x="Delay (ms)",
            y="Loss (%)",
            size="Jitter (ms)",
            color="MOS",
            hover_name="Call ID",
            color_continuous_scale="Turbo",
        )
        st.plotly_chart(style_fig(fig_scatter, "Delay vs Packet Loss (Recent Calls)"), use_container_width=True)

elif view_mode == "Live Trend":
    trend_df = df.iloc[::-1].copy()
    trend_df["Sequence"] = np.arange(1, len(trend_df) + 1)
    trend_df["Rolling MOS"] = trend_df["MOS"].rolling(min(10, len(trend_df))).mean().round(2)

    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=trend_df["Sequence"],
            y=trend_df["Rolling MOS"],
            mode="lines+markers",
            name="Rolling MOS (10-call)",
            line=dict(color="#38bdf8", width=3),
        )
    )
    fig_line.add_hline(y=mos_threshold, line_dash="dot", line_color="#fbbf24", annotation_text="MOS Threshold", annotation_font_color="#fde68a")
    fig_line.update_yaxes(range=[1.5, 4.6])
    st.plotly_chart(style_fig(fig_line, "Call Quality Trend"), use_container_width=True)

else:
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download CDR Calls (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="voip_calls_cdr.csv",
        mime="text/csv",
    )

if auto_stream:
    time.sleep(2)
    add_calls(1)
    st.rerun()
