import hashlib

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px


st.set_page_config(
    page_title="AI Crowd Counting",
    page_icon="\U0001F465",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root { --ink:#17223b; --muted:#64748b; --purple:#6941c6; --pink:#e54b9b; --teal:#17b8a6; --orange:#ff9a55; }
    .stApp {
        color:var(--ink);
        background:radial-gradient(ellipse at 0% 0%,#e8eaff 0,transparent 32%),
                   radial-gradient(ellipse at 100% 3%,#d9f7ff 0,transparent 30%),
                   linear-gradient(145deg,#f8f9ff 0%,#f3f7ff 48%,#fff7fb 100%);
    }
    [data-testid="stHeader"] {background:rgba(248,249,255,.82);}
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#22265a 0%,#363078 52%,#593c92 100%);
        border-right:1px solid rgba(255,255,255,.22);
    }
    [data-testid="stSidebar"] * {color:#f8f7ff !important;}
    [data-testid="stSidebar"] input {color:#17223b !important;}
    [data-testid="stSidebar"] [data-testid="stAlert"] {background:rgba(255,255,255,.12);}
    h1 {color:#25245d !important;font-weight:850 !important;letter-spacing:-.045em;}
    h2,h3 {color:#25245d !important;font-weight:750 !important;}
    p,label,[data-testid="stMarkdownContainer"] {color:#52617b;}
    [data-testid="stMetric"] {
        background:linear-gradient(145deg,#fff 0%,#f0f4ff 100%);
        padding:20px;border-radius:18px;border:1px solid #dfe5f8;
        box-shadow:0 12px 30px rgba(59,65,130,.10);
    }
    [data-testid="stMetricLabel"] {color:#67748c !important;font-weight:700;}
    [data-testid="stMetricValue"] {color:#6042bd !important;font-weight:850;}
    .stButton button {
        color:#fff;background:linear-gradient(100deg,#6246c7,#a64fd4 52%,#e84f91);
        border:0;border-radius:13px;width:100%;min-height:3.1rem;font-weight:800;
        box-shadow:0 10px 22px rgba(112,68,193,.24);transition:all .18s ease;
    }
    .stButton button:hover {color:#fff;border:0;transform:translateY(-2px);box-shadow:0 14px 26px rgba(112,68,193,.34);}
    [data-testid="stFileUploader"] section {background:#fff;border:1px dashed #8c76db;border-radius:16px;}
    [data-testid="stProgressBar"] > div > div {background:linear-gradient(90deg,#16b8a6,#5089ed,#a64fd4,#e84f91);}
    [data-testid="stAlert"] {border-radius:14px;}
    [data-testid="stImage"] img {border-radius:17px;box-shadow:0 12px 32px rgba(35,43,91,.14);}
    [data-testid="stVerticalBlockBorderWrapper"] {background:rgba(255,255,255,.78);border-radius:20px;border-color:#e4e8f5;box-shadow:0 10px 28px rgba(44,58,112,.07);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


st.sidebar.title("CROWD ANALYTICS")
st.sidebar.markdown("---")
st.sidebar.subheader("Settings")
capacity = st.sidebar.number_input("Venue capacity", min_value=1, value=200)
st.sidebar.info("Upload a crowd photograph to start AI analysis.")

st.markdown(
    """
    <div style="padding:30px 34px;margin:4px 0 24px;border-radius:24px;
    background:linear-gradient(110deg,#34317d 0%,#6851c8 48%,#dd4f9c 100%);
    box-shadow:0 18px 40px rgba(86,64,166,.23);">
      <div style="display:inline-block;padding:6px 12px;border-radius:99px;
      background:rgba(255,255,255,.16);color:#fff;font-size:12px;font-weight:800;
      letter-spacing:.12em;">STREAMLIT AI DASHBOARD</div>
      <h1 style="color:#fff!important;margin:12px 0 4px;font-size:38px;">
      AI Crowd Counting</h1>
      <p style="color:#f0edff!important;margin:0;font-size:16px;">
      Smart people detection, venue occupancy and crowd distribution at a glance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.15])

with left:
    st.subheader("Upload Crowd Image")
    uploaded = st.file_uploader(
        "Choose a crowd photograph", type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        image_id = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("image_id") != image_id:
            st.session_state["image_id"] = image_id
            st.session_state.pop("analysis", None)

        original = Image.open(uploaded).convert("RGB")
        st.image(original, use_container_width=True)

        if st.button("ANALYZE CROWD"):
            with st.spinner("YOLO AI is detecting people..."):
                model = load_model()
                results = model.predict(
                    np.array(original)[:, :, ::-1], classes=[0], conf=0.25, verbose=False
                )

                boxes = results[0].boxes
                count = len(boxes)
                confidence = (
                    boxes.conf.cpu().numpy() if count else np.array([])
                )
                coords = (
                    boxes.xyxy.cpu().numpy()
                    if count
                    else np.empty((0, 4))
                )
                annotated = results[0].plot()[:, :, ::-1]

                zones = {"Left": 0, "Center": 0, "Right": 0}
                width = original.width
                for x1, _y1, x2, _y2 in coords:
                    center_x = (x1 + x2) / 2
                    if center_x < width / 3:
                        zones["Left"] += 1
                    elif center_x < 2 * width / 3:
                        zones["Center"] += 1
                    else:
                        zones["Right"] += 1

                st.session_state["analysis"] = {
                    "count": count,
                    "confidence": confidence,
                    "image": annotated,
                    "zones": zones,
                }

with right:
    st.subheader("Occupancy Analysis")
    if "analysis" in st.session_state:
        data = st.session_state["analysis"]
        count = data["count"]
        occupancy = count / capacity * 100

        metric1, metric2 = st.columns(2)
        metric1.metric("TOTAL CROWD", count)
        metric2.metric("OCCUPANCY", f"{occupancy:.1f}%")

        if occupancy >= 80:
            st.error("HIGH CROWD ALERT")
            density = "High"
        elif occupancy >= 50:
            st.warning("MEDIUM CROWD")
            density = "Medium"
        else:
            st.success("LOW CROWD")
            density = "Low"

        st.write("Crowd Capacity Usage")
        st.progress(min(occupancy / 100, 1.0))
        st.metric("Crowd Density", density)
        st.write("Detection Confidence")
        avg_confidence = (
            float(np.mean(data["confidence"])) * 100 if count else 0
        )
        st.metric("Average Confidence", f"{avg_confidence:.1f}%")
    else:
        st.info("Upload an image and click ANALYZE CROWD to see results.")

st.markdown("---")
st.subheader("AI Person Detection")
if "analysis" in st.session_state:
    st.image(
        st.session_state["analysis"]["image"],
        caption="YOLOv8 - Detected People",
        use_container_width=True,
    )
else:
    st.info("Your AI-processed image will appear here.")

st.markdown("---")
st.subheader("Crowd Analytics")
if "analysis" in st.session_state:
    data = st.session_state["analysis"]
    graph1, graph2 = st.columns(2)

    with graph1:
        st.write("People Distribution by Zone")
        zone_df = pd.DataFrame(
            {"Zone": list(data["zones"]), "People": list(data["zones"].values())}
        )
        fig1 = px.bar(
            zone_df,
            x="Zone",
            y="People",
            color="Zone",
            color_discrete_sequence=["#32d6ff", "#a78bfa", "#fb7185"],
        )
        fig1.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
            font_color="#283452",
            showlegend=False,
        )
        st.plotly_chart(fig1, use_container_width=True)

    with graph2:
        st.write("Detection Confidence")
        if len(data["confidence"]):
            confidence_df = pd.DataFrame(
                {
                    "Person": range(1, len(data["confidence"]) + 1),
                    "Confidence (%)": data["confidence"] * 100,
                }
            )
            fig2 = px.bar(
                confidence_df,
                x="Person",
                y="Confidence (%)",
                color_discrete_sequence=["#32d6ff"],
            )
            fig2.update_layout(
                template="plotly_white",
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="rgba(255,255,255,0)",
                font_color="#283452",
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No people detected.")

    st.markdown("---")
    st.subheader("Crowd Distribution")
    zone1, zone2, zone3 = st.columns(3)
    zone1.metric("LEFT AREA", data["zones"]["Left"])
    zone2.metric("CENTER AREA", data["zones"]["Center"])
    zone3.metric("RIGHT AREA", data["zones"]["Right"])
else:
    st.info("Graphs will appear after image analysis.")

st.markdown("---")
st.caption("AI CROWD MONITORING | YOLOv8 | PYTORCH | STREAMLIT")


