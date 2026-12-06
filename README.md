# Podcast emotion trends (Streamlit)

Upload a CSV of a transcribed podcast episode (columns `start_s` in seconds and `transcript`). The app embeds every
clip with `intfloat/multilingual-e5-base`, predicts one of 12 emotions per clip with a small attention model that also
reads the 2 neighbouring clips on each side, and shows a table (downloadable as CSV), a 5-minute emotion-trend graph and a
per-clip timeline.

Files: `app.py` (the app), `ctx_model.py` (model code), `emotion_model.pt` (trained weights, about 2 MB),
`requirements.txt`. The e5 encoder is downloaded from Hugging Face on first start. No data, audio or labels are stored here.

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
