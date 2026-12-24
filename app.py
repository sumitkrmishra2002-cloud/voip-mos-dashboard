import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="VoIP QoS & Live MOS Dashboard", layout="wide")
st.title("VoIP QoS & Live MOS Monitoring Dashboard")
st.caption("ITU-T G.107 E-Model | Dynamic Gateway & Codec (G.711 vs G.729) Simulation")

if "seed" not in st.session_state:
    st.session_state.seed = 42

if st.button("Simulate Live Traffic", type="primary"):
    st.session_state.seed += 1

rng = np.random.default_rng(st.session_state.seed)

gateways = [
    ("GW-LKO-01", "G.711"),
    ("GW-BLR-02", "G.711"),
    ("GW-HZB-03", "G.729"),
    ("GW-MUM-04", "G.729"),
    ("GW-DEL-05", "G.711"),
    ("GW-HYD-06", "G.729"),
]

rows = []
for gw, codec in gateways:
    delay = float(np.round(rng.uniform(35, 190), 1))
    loss = float(np.round(rng.uniform(0.1, 4.5), 2))
    jitter = float(np.round(rng.uniform(5, 35), 1))

    # Simplified ITU-T G.107 E-Model R-factor & MOS estimation
    id_delay = delay * 0.03 + jitter * 0.4
    ie_codec = 0.0 if codec == "G.711" else 11.0
    ie_loss = loss * (4.2 if codec == "G.711" else 3.1)
    r_factor = float(np.clip(93.2 - id_delay - ie_codec - ie_loss, 0, 100))

    if r_factor <= 0:
        mos = 1.0
    elif r_factor >= 100:
        mos = 4.5
    else:
        mos = 1.0 + 0.035 * r_factor + r_factor * (r_factor - 60.0) * (100.0 - r_factor) * 7e-6
    mos = float(np.clip(np.round(mos, 2), 1.0, 5.0))

    if mos >= 4.0:
        status = "Good"
    elif mos >= 3.5:
        status = "Fair"
    else:
        status = "Poor"

    rows.append({
        "Gateway": gw,
        "Codec": codec,
        "Delay (ms)": delay,
        "Jitter (ms)": jitter,
        "Loss (%)": loss,
        "R-Factor": round(r_factor, 1),
        "MOS": mos,
        "Status": status,
    })

df = pd.DataFrame(rows)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg MOS", f"{df['MOS'].mean():.2f}")
c2.metric("Avg R-Factor", f"{df['R-Factor'].mean():.1f}")
c3.metric("Active Gateways", len(df))
c4.metric("Poor Alerts", int((df["Status"] == "Poor").sum()))

st.dataframe(df, use_container_width=True, hide_index=True)

st.subheader("MOS by Gateway & Codec")
st.bar_chart(df.set_index("Gateway")["MOS"])
