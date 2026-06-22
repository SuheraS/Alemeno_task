"""Streamlit UI for the image color analysis prototype."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from color_analysis import (
    COLOR_NAMES,
    compute_distribution,
    load_image,
    plot_results,
    recolor_image,
)


st.set_page_config(page_title="Image Color Analysis Tool", layout="wide")

st.title("Image Color Analysis Tool")
st.subheader("Upload an image to analyze pixel-level color distribution")

uploaded_file = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_rgb = load_image(uploaded_file)
    original_pil = Image.fromarray(image_rgb)

    st.image(original_pil, caption="Uploaded image preview", use_container_width=True)

    analyze_clicked = st.button("Analyze Image", type="primary")

    if analyze_clicked:
        distribution = compute_distribution(image_rgb)
        recolored_rgb = recolor_image(image_rgb)

        st.markdown("### Color Breakdown")
        table_rows = [
            {
                "Color": name,
                "Pixels": distribution.counts[name],
                "Percentage": round(distribution.percentages[name], 2),
            }
            for name in COLOR_NAMES
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown("### Visual Results")
        col_original, col_recolored = st.columns(2)
        with col_original:
            st.image(original_pil, caption="Original Image", use_container_width=True)
        with col_recolored:
            st.image(recolored_rgb, caption="Recolored Image", use_container_width=True)

        st.markdown("### Bar Chart")
        fig = plot_results(image_rgb, distribution, show=False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        csv_data = pd.DataFrame(table_rows).to_csv(index=False).encode("utf-8")
        json_data = json.dumps(table_rows, indent=2).encode("utf-8")

        download_col_csv, download_col_json = st.columns(2)
        with download_col_csv:
            st.download_button(
                label="Download CSV",
                data=csv_data,
                file_name="color_distribution.csv",
                mime="text/csv",
            )
        with download_col_json:
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name="color_distribution.json",
                mime="application/json",
            )
else:
    st.info("Upload an image to begin the analysis.")
