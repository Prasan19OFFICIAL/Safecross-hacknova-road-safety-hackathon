import os
import pandas as pd
import streamlit as st

EVENTS_FILE = "events.csv"
REVIEW_OPTIONS = ["pending review", "confirmed concern", "false alert", "logged only"]

st.set_page_config(page_title="SafeCross Dashboard", layout="wide")
st.title("SafeCross dashboard")
st.caption(
    "Authority & traffic police monitoring prototype — no rider or pedestrian app is needed."
)

if not os.path.exists(EVENTS_FILE):
    st.info("No data yet. Run `python detector.py` first.")
    st.stop()

df = pd.read_csv(EVENTS_FILE)

# Backwards compatibility if an older CSV schema is present
if "vehicle_id" not in df.columns and "bike_id" in df.columns:
    df = df.rename(columns={"bike_id": "vehicle_id"})
if "vehicle_type" not in df.columns:
    df["vehicle_type"] = "vehicle"
if "fast" not in df.columns:
    df["fast"] = False
if "review_status" not in df.columns:
    df["review_status"] = df["result"].apply(
        lambda r: "pending review" if r == "did not slow" else "logged only"
    )
if "evidence_image" not in df.columns:
    df["evidence_image"] = ""
if "evidence_clip" not in df.columns:
    df["evidence_clip"] = ""

fast_bool = df["fast"].astype(str).str.lower().isin(["true", "1", "yes"])
flagged_mask = fast_bool | (df["result"] == "did not slow")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Warnings", len(df))
c2.metric("Fast vehicles", int(fast_bool.sum()))
c3.metric("Slowed", int((df["result"] == "slowed").sum()))
c4.metric("Did not slow", int((df["result"] == "did not slow").sum()))
c5.metric("Unknown", int((df["result"] == "unknown").sum()))

if len(df):
    left, right = st.columns(2)
    with left:
        st.subheader("Warning outcomes")
        st.bar_chart(df["result"].value_counts())
    with right:
        st.subheader("Vehicles warned")
        st.bar_chart(df["vehicle_type"].value_counts())

    st.subheader("All logged warnings")
    display_cols = [
        "time_s",
        "vehicle_id",
        "vehicle_type",
        "speed_before_px_s",
        "speed_after_px_s",
        "fast",
        "result",
        "review_status",
    ]
    st.dataframe(df[display_cols], width="stretch")

    st.subheader("Evidence queue — human officer review")
    st.info(
        "Prototype only: events flagged as **fast** or **did not slow** are saved locally "
        "for a human officer to inspect and reject false alerts. The system does **not** issue "
        "automatic fines, report drivers automatically, or read number plates."
    )

    flagged = df[flagged_mask]
    if len(flagged) == 0:
        st.success("No events flagged for human review in this clip.")
    else:
        for idx, row in flagged.iterrows():
            vid = row["vehicle_id"]
            vtype = row["vehicle_type"]
            t_s = row["time_s"]
            reason_parts = []
            if bool(fast_bool.loc[idx]):
                reason_parts.append("FAST")
            if row["result"] == "did not slow":
                reason_parts.append("did not slow")
            reason = " & ".join(reason_parts)
            current_status = str(row["review_status"])
            if current_status not in REVIEW_OPTIONS:
                current_status = "pending review"

            with st.expander(
                f"t={t_s}s | {vtype} #{vid} | {reason} | Status: {current_status}",
                expanded=(idx == flagged.index[0]),
            ):
                img_col, info_col = st.columns([3, 2])
                img_path = "" if pd.isna(row["evidence_image"]) else str(row["evidence_image"])
                clip_path = "" if pd.isna(row["evidence_clip"]) else str(row["evidence_clip"])

                with img_col:
                    if img_path and os.path.exists(img_path):
                        st.image(img_path, caption=f"Saved snapshot: {img_path}", width="stretch")
                    else:
                        st.caption("No snapshot saved for this event.")

                with info_col:
                    st.write(f"**Vehicle:** {vtype} (ID `{vid}`)")
                    st.write(f"**Speed before:** `{row['speed_before_px_s']}` px/s")
                    st.write(f"**Speed after:** `{row['speed_after_px_s']}` px/s")
                    st.write(f"**Fast warning:** `{bool(fast_bool.loc[idx])}`")
                    st.write(f"**Result:** `{row['result']}`")
                    if clip_path and os.path.exists(clip_path):
                        st.write(f"**Saved clip:** `{clip_path}`")

                    choice = st.selectbox(
                        "Officer review decision",
                        REVIEW_OPTIONS,
                        index=REVIEW_OPTIONS.index(current_status),
                        key=f"review_{idx}",
                    )
                    if st.button("Save decision", key=f"save_{idx}"):
                        df.at[idx, "review_status"] = choice
                        df.to_csv(EVENTS_FILE, index=False)
                        st.success(f"Saved `{choice}` for {vtype} #{vid}.")
                        st.rerun()

st.divider()
st.caption(
    "Limitations: Speeds are in screen pixels per second, not calibrated km/h. "
    "'Fast' reflects screen speed and is less reliable for vehicles coming directly toward the camera. "
    "The sound alarm plays on the laptop, not a physical traffic signal. "
    "This prototype processes recorded video (not a 24-hour live feed) and does not identify anyone."
)
st.caption(
    "Planned future scope: crossing risk ranking across multiple crossings, warning comparison "
    "(light, text, sound), calibrated speed (km/h), continuous live pilot, and legally approved "
    "officer-reviewed enforcement."
)
