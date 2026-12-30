import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
TARGET = "Stable"
TURUNAN = ["FreqDeviation(Hz)", "ReactiveRatio"]

st.set_page_config(page_title="Prediksi Stabilitas Jaringan", page_icon="⚡", layout="wide")


@st.cache_resource
def muat(versi_berkas):
    # versi_berkas (waktu ubah file) membuat cache diperbarui saat model diganti
    model = joblib.load(BASE / "model.joblib")
    meta = json.loads((BASE / "metadata.json").read_text())
    return model, meta


def tambah_turunan(df):
    """Hitung fitur turunan dengan rumus yang sama seperti pada data latih."""
    df = df.copy()
    df["FreqDeviation(Hz)"] = (df["Frequency(Hz)"] - 50).abs()
    df["ReactiveRatio"] = df["ReactivePower(MVAR)"] / df["ActivePower(MW)"].where(df["ActivePower(MW)"] != 0)
    return df.replace([np.inf, -np.inf], np.nan)


def siapkan_batch(data, fitur, stats):
    """Ubah CSV menjadi input model; kembalikan juga jumlah nilai bermasalah."""
    wajib = [f for f in fitur if f not in TURUNAN]
    angka = data[wajib].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
    X = tambah_turunan(angka)[fitur]
    kosong = int(X.isna().sum().sum())
    # Diperiksa pada semua fitur, termasuk fitur turunan
    luar = int(sum((X[f].lt(stats[f]["min"]) | X[f].gt(stats[f]["max"])).sum() for f in fitur))
    return X, kosong, luar


st.title("⚡ Klasifikasi Stabilitas Jaringan Listrik")

if not (BASE / "model.joblib").exists() or not (BASE / "metadata.json").exists():
    st.error("model.joblib dan metadata.json harus berada satu folder dengan app.py.")
    st.stop()

model, meta = muat(tuple((BASE / n).stat().st_mtime for n in ("model.joblib", "metadata.json")))
fitur, stats = meta["features"], meta["stats"]
indeks_stabil = list(model.classes_).index(1)

with st.sidebar:
    st.header("Informasi Model")
    st.write(f"**Algoritma:** {meta['model_name']}")
    for nama, nilai in meta["metrics"].items():
        st.write(f"{nama}: **{nilai:.3f}**")
    st.caption("Skor dihitung pada data uji. Hasil aplikasi bukan pengganti analisis teknisi.")

tab1, tab2 = st.tabs(["Input Manual", "Unggah CSV"])

with tab1:
    nilai = {}
    kolom = st.columns(3)
    input_fitur = [f for f in fitur if f not in TURUNAN]
    for i, f in enumerate(input_fitur):
        s = stats[f]
        nilai[f] = kolom[i % 3].number_input(
            f, min_value=s["min"], max_value=s["max"], value=s["median"],
            step=(s["max"] - s["min"]) / 100, format="%.3f",
            help=f"Rentang data latih: {s['min']:g} sampai {s['max']:g}",
        )

    X_input = tambah_turunan(pd.DataFrame([nilai]))[fitur]
    st.caption(
        f"Dihitung otomatis: FreqDeviation = {X_input['FreqDeviation(Hz)'][0]:.3f} Hz, "
        f"ReactiveRatio = {X_input['ReactiveRatio'][0]:.3f}"
    )

    if st.button("Prediksi", type="primary"):
        pred = int(model.predict(X_input)[0])
        p_stabil = float(model.predict_proba(X_input)[0, indeks_stabil])
        # Kelas mengikuti model.predict; pada SVM probabilitas bisa sedikit berbeda arah
        if pred == 1:
            st.success("✅ Jaringan diprediksi STABIL")
        else:
            st.error("⚠️ Jaringan diprediksi TIDAK STABIL")
        a, b = st.columns(2)
        a.metric("Skor Stabil", f"{p_stabil:.1%}")
        b.metric("Skor Tidak Stabil", f"{1 - p_stabil:.1%}")
        st.caption("Skor adalah estimasi model, bukan peluang pasti kondisi jaringan.")
        luar_turunan = [f for f in TURUNAN if not stats[f]["min"] <= X_input[f][0] <= stats[f]["max"]]
        if luar_turunan:
            st.warning("Di luar rentang data latih: " + ", ".join(luar_turunan))

with tab2:
    wajib = [f for f in fitur if f not in TURUNAN]
    st.write("Kolom wajib: " + ", ".join(f"`{f}`" for f in wajib))
    berkas = st.file_uploader("Unggah file CSV", type="csv")
    if berkas is not None:
        try:
            data = pd.read_csv(berkas)
            kurang = [f for f in wajib if f not in data.columns]
            if kurang:
                st.error("Kolom tidak ditemukan: " + ", ".join(kurang))
            elif data.empty:
                st.warning("File tidak berisi data.")
            else:
                X_batch, kosong, luar = siapkan_batch(data, fitur, stats)
                if kosong:
                    st.warning(f"{kosong} nilai kosong, tak hingga, atau tak terhitung; diisi median data latih.")
                if luar:
                    st.warning(f"{luar} nilai berada di luar rentang data latih, hasilnya kurang dapat diandalkan.")
                hasil = data.copy()
                hasil["Prediksi"] = pd.Series(model.predict(X_batch), index=data.index).map({1: "Stabil", 0: "Tidak Stabil"})
                hasil["Skor_Stabil"] = model.predict_proba(X_batch)[:, indeks_stabil].round(4)
                st.dataframe(hasil)
                st.write(hasil["Prediksi"].value_counts())
                st.download_button("Unduh hasil", hasil.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as e:
            st.error(f"File tidak dapat diproses: {e}")
