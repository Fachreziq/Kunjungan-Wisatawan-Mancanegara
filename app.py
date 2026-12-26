import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="EDA Journal Wisman", layout="wide")
st.title("EDA Time Series: Kunjungan Wisman ke Indonesia")
st.caption("Fadhly Muhammad Fachrezi (301240001) · Sumber: BPS")


@st.cache_data
def muat():
    d = pd.read_csv("data/wisman_bulanan.csv", parse_dates=["tanggal"], index_col="tanggal")
    return d["jumlah_kunjungan"].asfreq("MS")


semua = muat()
awal, akhir = st.sidebar.slider("Rentang tahun", 2008, 2026, (2008, 2026))
model = st.sidebar.radio("Model dekomposisi", ["multiplicative", "additive"])
window = st.sidebar.slider("Window rolling (bulan)", 3, 24, 12)
y = semua[str(awal):str(akhir)]

st.subheader("Data dan rolling statistics")
st.line_chart(pd.DataFrame({"Asli": y, "Rolling mean": y.rolling(window).mean(),
                            "Rolling std": y.rolling(window).std()}))

if len(y) < 36:
    st.warning("Pilih minimal 3 tahun untuk dekomposisi dan uji ADF.")
    st.stop()

st.subheader("Dekomposisi")
fig = seasonal_decompose(y, model=model, period=12).plot()
fig.set_size_inches(11, 8)
st.pyplot(fig)
plt.close(fig)

st.subheader("Uji Augmented Dickey-Fuller")
for nama, x in {"Data asli": y, "Log + differencing 1": np.log(y).diff()}.items():
    p = adfuller(x.dropna(), autolag="AIC")[1]
    st.write(f"**{nama}**: p-value = {p:.4f} ({'tolak' if p < 0.05 else 'gagal tolak'} H0 akar unit)")
st.info("Hasil ADF pada data yang memuat patahan pandemi perlu dibaca bersama grafik.")
