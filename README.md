# Image Color Analysis Tool

A lightweight local prototype for analyzing an image's pixel-level color distribution across 11 predefined color categories in CIELAB space.

## Features

- Upload a JPG or PNG image
- Analyze pixels using fixed LAB color centroids
- View percentage breakdown for White, Black, Red, Green, Yellow, Blue, Brown, Purple, Pink, Orange, and Gray
- See the original image and a recolored preview side by side
- Download results as CSV or JSON

## Project Files

- `app.py` - Streamlit UI
- `color_analysis.py` - Core image analysis logic
- `requirements.txt` - Python dependencies

## Setup

Install dependencies in your local environment:

```bash
pip install -r requirements.txt
```

If you are using the provided virtual environment on Windows, activate it first and then install packages if needed.

## Run the App

Start the local UI with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Notes

- The output is deterministic for the same input image.
- No database, authentication, or external services are required.
- The analysis is based on Euclidean distance in LAB color space.
