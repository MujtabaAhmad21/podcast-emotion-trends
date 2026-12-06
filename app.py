"""Emotion trends for a transcribed podcast episode (Streamlit app).

Upload a CSV with at least the columns `start_s` (seconds from the start of the episode) and `transcript`.
Pipeline: multilingual-e5-base embeds every clip -> context model (each clip attends over its 2 neighbours on each
side) predicts one of 12 emotions per clip -> table, 5-minute trend graph and per-clip timeline.
Only code and trained weights live in this repository; no project data.
"""
import io
import os
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

from ctx_model import Ctx, predict, window_index

HERE = Path(__file__).parent
REQUIRED = ["start_s", "transcript"]
BIN_SECONDS = 300
BATCH = 32
torch.set_num_threads(max(1, (os.cpu_count() or 2)))
EMOTION_COLOURS = {"neutral": "#bbbbbb", "anger": "#d62728", "happy": "#ff7f0e", "hopeful": "#2ca02c", "sad": "#1f77b4",
                   "sarcastic": "#8c564b", "contempt": "#9467bd", "excited": "#e377c2", "surprise": "#bcbd22",
                   "sympathetic": "#17becf", "disgust": "#000080", "fear": "#ffd700"}

st.set_page_config(page_title="Podcast emotion trends", layout="wide")


@st.cache_resource(show_spinner="Loading the models (first start downloads the encoder, about 1 GB)...")
def load_models():
    ck = torch.load(HERE / "emotion_model.pt", weights_only=True, map_location="cpu")
    tok = AutoTokenizer.from_pretrained(ck["encoder"])
    enc = AutoModel.from_pretrained(ck["encoder"]).eval()
    ctx = Ctx(enc.config.hidden_size, len(ck["classes"]), ck["k"], ck["variant"])
    ctx.load_state_dict(ck["state"])
    ctx.eval()
    return ck, tok, enc, ctx


def has_text(s):
    """same rule as in training: at least 20% of the non-space characters must be letters"""
    t = s.replace(" ", "")
    return len(t) > 0 and sum(ch.isalpha() for ch in t) / len(t) >= 0.2


@torch.inference_mode()
def embed(texts, ck, tok, enc, progress):
    """mean-pooled multilingual-e5 embeddings, longest texts last so batches have little padding"""
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), enc.config.hidden_size), dtype=np.float32)
    for b, i in enumerate(range(0, len(order), BATCH)):
        ix = order[i:i + BATCH]
        batch = tok([ck["prefix"] + texts[j] for j in ix], padding=True, truncation=True, max_length=ck["max_len"],
                    return_tensors="pt")
        h = enc(**batch).last_hidden_state
        m = batch["attention_mask"].unsqueeze(-1).float()
        out[ix] = ((h * m).sum(1) / m.sum(1)).numpy()
        progress(min(1.0, (i + BATCH) / len(order)))
    return out


def run_pipeline(df, progress):
    ck, tok, enc, ctx = load_models()
    df = df.sort_values("start_s").reset_index(drop=True)
    texts = df["transcript"].fillna("").astype(str).str.strip().tolist()
    ok = np.array([has_text(t) for t in texts])
    emb = np.zeros((len(df), enc.config.hidden_size), dtype=np.float32)
    if ok.any():
        emb[ok] = embed([t for t, o in zip(texts, ok) if o], ck, tok, enc, progress)
    x = torch.tensor(np.vstack([(emb - ck["mean"].numpy()) / ck["scale"].numpy(),
                                np.zeros((1, emb.shape[1]))]).astype(np.float32))
    nbr = window_index(np.zeros(len(df), dtype=int), ok, ck["k"])      # one episode: neighbours = adjacent clips
    probs = np.zeros((len(df), len(ck["classes"])), dtype=np.float32)
    probs[ok] = predict(ctx, x, nbr, np.where(ok)[0])
    res = pd.DataFrame({"clip": np.arange(1, len(df) + 1), "start_s": df["start_s"],
                        "start_min": (df["start_s"] / 60).round(2), "transcript": texts})
    res["predicted_emotion"] = np.where(ok, np.array(ck["classes"])[probs.argmax(1)], "(no usable text)")
    res["confidence"] = np.where(ok, probs.max(1), np.nan).round(3)
    for k, c in enumerate(ck["classes"]):
        res[f"p_{c}"] = probs[:, k].round(3)
    return res, ck["classes"], int((~ok).sum())


def read_upload(file):
    raw = file.read() if hasattr(file, "read") else Path(file).read_bytes()
    try:
        return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        st.error("The file is not UTF-8 text. Please save the CSV as UTF-8 (Urdu text needs it).")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        st.error(f"The file could not be read as a CSV: {e}")
    return None


st.title("Podcast emotion trends")
st.caption("Upload a transcribed episode (CSV). The model reads the text of each clip, with its neighbouring clips as "
           "context, and predicts one of 12 emotions. It sees text only, not the voice, so most clips are predicted "
           "'neutral' and rare emotions are often missed.")
with st.sidebar:
    st.header("Input format")
    st.markdown("CSV with at least:\n- `start_s`: seconds from the start of the episode\n- `transcript`: the clip text (UTF-8)\n\n"
                "Other columns are ignored. Nothing you upload is stored.")

uploaded = st.file_uploader("Episode CSV", type="csv")
# local testing only: APP_LOCAL_TEST_CSV=/path/to/file.csv behaves like an upload (not set on the deployed app)
source = uploaded or (os.environ.get("APP_LOCAL_TEST_CSV") or None)

if source is not None:
    df = read_upload(source)
    if df is not None:
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            st.error(f"Missing required column(s): {', '.join('`' + c + '`' for c in missing)}. "
                     f"The file has: {', '.join('`' + str(c) + '`' for c in df.columns)}.")
        elif df.empty:
            st.error("The file has a header but no rows.")
        else:
            df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
            bad = int(df["start_s"].isna().sum())
            if bad:
                st.warning(f"{bad} row(s) have a non-numeric `start_s` and were dropped.")
                df = df.dropna(subset=["start_s"])
            if df.empty:
                st.error("No row has a valid `start_s`.")
                st.stop()
            if len(df) > 600:
                st.warning(f"{len(df)} clips is long for the free server; this may take several minutes.")
            bar, status = st.progress(0.0, text="Embedding the clips..."), st.empty()
            t0 = time.time()
            res, classes, n_skipped = run_pipeline(df, lambda f: bar.progress(f, text=f"Embedding the clips... {f:.0%}"))
            bar.empty()
            status.success(f"Done: {len(res)} clips in {time.time() - t0:.0f} s.")
            if n_skipped:
                st.warning(f"{n_skipped} clip(s) have no usable text and were not classified.")

            st.subheader("1. Predictions per clip")
            show = res[["clip", "start_min", "predicted_emotion", "confidence", "transcript"]]
            st.dataframe(show, width="stretch", height=300, hide_index=True)
            st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                               "emotion_predictions.csv", "text/csv")

            used = res[res.predicted_emotion != "(no usable text)"].copy()
            used["bin"] = (used["start_s"] // BIN_SECONDS).astype(int)
            share = pd.crosstab(used["bin"], used["predicted_emotion"], normalize="index").reindex(columns=classes, fill_value=0)
            long = share.reset_index().melt("bin", var_name="emotion", value_name="share")
            long["minutes"] = long["bin"].map(lambda b: f"{b * 5}-{b * 5 + 5}")
            st.subheader("2. Emotion trend: share of clips per 5-minute bin")
            order = [c for c in classes]
            st.altair_chart(alt.Chart(long).mark_bar().encode(
                x=alt.X("minutes:N", sort=alt.EncodingSortField("bin"), title="minutes from the start"),
                y=alt.Y("share:Q", title="share of clips", stack="normalize"),
                color=alt.Color("emotion:N", scale=alt.Scale(domain=order, range=[EMOTION_COLOURS[c] for c in order])),
                order=alt.Order("emotion:N"), tooltip=["minutes", "emotion", alt.Tooltip("share:Q", format=".0%")]),
                width="stretch")
            nn = long[long.emotion != "neutral"].groupby(["bin", "minutes"], as_index=False)["share"].sum()
            st.altair_chart(alt.Chart(nn).mark_line(point=True, color="black").encode(
                x=alt.X("minutes:N", sort=alt.EncodingSortField("bin"), title="minutes from the start"),
                y=alt.Y("share:Q", title="non-neutral share", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=["minutes", alt.Tooltip("share:Q", format=".0%")]).properties(height=320, title="Non-neutral share of clips (all emotions except neutral)"),
                width="stretch")

            st.subheader("3. Per-clip emotion timeline")
            st.altair_chart(alt.Chart(used).mark_circle(size=70).encode(
                x=alt.X("start_min:Q", title="minutes from the start"),
                y=alt.Y("predicted_emotion:N", sort=classes, title=None),
                color=alt.Color("predicted_emotion:N", scale=alt.Scale(domain=order, range=[EMOTION_COLOURS[c] for c in order]), legend=None),
                tooltip=["clip", "start_min", "predicted_emotion", "confidence", "transcript"]).properties(height=330),
                width="stretch")
else:
    st.info("Upload a CSV to start.")
