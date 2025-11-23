import os
import json
import streamlit as st
import pandas as pd

from scoring import compute_scores   # imports your scoring engine


# --------------------------------------------------
# Page Setup
# --------------------------------------------------
st.set_page_config(page_title="Nirmaan Intro Scorer", layout="wide")
st.title("🎤 Nirmaan — Spoken Intro Scoring Tool")


# --------------------------------------------------
# Input Section
# --------------------------------------------------
st.header("📄 Transcript Input")

input_mode = st.radio("Choose input method:", ["Paste text", "Upload .txt"])

if input_mode == "Paste text":
    transcript = st.text_area("Paste transcript here:", height=220)
else:
    uploaded = st.file_uploader("Upload transcript (.txt)", type=["txt"])
    transcript = uploaded.read().decode("utf-8") if uploaded else ""


# --------------------------------------------------
# Score Button
# --------------------------------------------------
if st.button("🔍 Score Transcript"):

    if not transcript.strip():
        st.warning("Please enter a transcript.")
        st.stop()

    # Run scoring function
    results, final_score = compute_scores(transcript)

    # Convert list → DataFrame
    results_df = pd.DataFrame(results)

    # --------------------------------------------------
    # Final Score
    # --------------------------------------------------
    st.success(f"### ✅ Final Score: **{final_score}/100**")

    # --------------------------------------------------
    # Stable Table (NO shaking)
    # --------------------------------------------------

    def color_scores(val):
        if val >= 80:
            return "background-color: #d4f7d2;"   # green
        elif val >= 50:
            return "background-color: #fff3a6;"   # yellow
        else:
            return "background-color: #ffc7c7;"   # red

    styled = results_df.style.applymap(color_scores, subset=["score"])

    st.subheader("📊 Detailed Criterion Scores")

    st.dataframe(
        styled,
        hide_index=True,
        use_container_width=True,
        height=360  # <-- keeps table stable, NO shaking
    )

    # --------------------------------------------------
    # JSON Output (Visible on SAME page)
    # --------------------------------------------------
    output_json = {
        "final_score": int(final_score),
        "details": results
    }

    st.subheader("🧾 JSON Output")

    st.code(json.dumps(output_json, indent=4), language="json")

    # --------------------------------------------------
    # Save JSON to file
    # --------------------------------------------------
    os.makedirs("outputs", exist_ok=True)

    with open("outputs/result.json", "w") as f:
        json.dump(output_json, f, indent=4)

    st.info("📁 JSON saved as: `outputs/result.json`")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption("Built by Vidhi Chandrayan for Nirmaan AI Case Study")
