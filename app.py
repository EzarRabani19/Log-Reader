import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import grey_opening, median_filter

st.set_page_config(page_title="Well Log Curve Digitizer", layout="wide")
st.title("Wireline Well Log Curve Digitizer (GR / DT / RHOB / NPHI)")
st.caption("Crop tepat di dalam 1 track kurva (buang header atas & angka kedalaman), lalu hapus garis grid.")

# ==========================================
# FUNGSI EKSTRAKSI KURVA WELL LOG
# ==========================================
def digitize_well_log_track(
    img_pil,
    crop_box,
    ink_thresh,
    v_grid_len,
    h_grid_len,
    smooth_win,
    trace_mode
):
    # 1. Crop tepat pada area track kurva
    cropped = img_pil.crop(crop_box).convert("RGB")
    arr = np.array(cropped, dtype=np.float32)
    h, w, _ = arr.shape

    # 2. Grayscale & Binarisasi (Tinta hitam = 1, Background putih = 0)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    binary = (gray < ink_thresh).astype(np.uint8)

    # 3. Hapus garis grid vertikal & horizontal penuh tanpa menghapus kurva yang berbelok
    # Kernel vertikal panjang hanya menyapu garis lurus tegak (grid track)
    v_k = min(int(v_grid_len), max(2, h - 1))
    h_k = min(int(h_grid_len), max(2, w - 1))

    v_lines = grey_opening(binary, size=(v_k, 1)) if v_k > 1 else np.zeros_like(binary)
    h_lines = grey_opening(binary, size=(1, h_k)) if h_k > 1 else np.zeros_like(binary)

    clean_curve_mask = np.clip(binary - v_lines - h_lines, 0, 1)

    # Hapus 3 piksel paling kiri & kanan agar garis bingkai track tidak ikut terbaca
    if w > 10:
        clean_curve_mask[:, :3] = 0
        clean_curve_mask[:, -3:] = 0

    # 4. Lacak posisi X kurva di setiap baris Y
    x_raw = np.full(h, np.nan, dtype=float)
    for y in range(h):
        xs = np.where(clean_curve_mask[y, :] > 0)[0]
        if len(xs) > 0:
            if trace_mode == "Median Piksel Gelap (Paling Stabil)":
                x_raw[y] = np.median(xs)
            elif trace_mode == "Tepi Kanan Kurva (Max Peak)":
                x_raw[y] = np.percentile(xs, 90)
            else:
                x_raw[y] = np.percentile(xs, 10)

    # Interpolasi baris yang sempat kosong (karena terpotong garis horizontal atau celah log)
    valid = ~np.isnan(x_raw)
    if np.any(valid):
        y_idx = np.arange(h)
        x_interp = np.interp(y_idx, y_idx[valid], x_raw[valid])
    else:
        x_interp = np.full(h, w / 2.0)

    # 5. Redam sisa lonjakan grid tipis dengan Median Filter
    k_smooth = max(1, int(smooth_win))
    if k_smooth % 2 == 0:
        k_smooth += 1
    x_clean = median_filter(x_interp, size=k_smooth)

    return cropped, clean_curve_mask, x_clean

# ==========================================
# FUNGSI EKSPOR LAS 2.0
# ==========================================
def create_las_file(depths, values, well_name, curve_name, curve_unit, step):
    lines = [
        "~VERSION INFORMATION",
        " VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP.                   NO : ONE LINE PER DEPTH STEP",
        "~WELL INFORMATION",
        f" STRT.M        {depths[0]:10.4f} : START DEPTH",
        f" STOP.M        {depths[-1]:10.4f} : STOP DEPTH",
        f" STEP.M        {step:10.4f} : STEP",
        " NULL.           -999.2500 : NULL VALUE",
        f" WELL.         {well_name:<12} : WELL NAME",
        "~CURVE INFORMATION",
        " DEPT.M                     : DEPTH",
        f" {curve_name:<10}.{curve_unit:<15} : DIGITIZED CURVE",
        "~ASCII LOG DATA"
    ]
    for d, v in zip(depths, values):
        lines.append(f" {d:10.4f} {v:10.4f}")
    return "\n".join(lines)

# ==========================================
# SIDEBAR PARAMETER
# ==========================================
with st.sidebar:
    st.header("1. Upload Gambar Well Log")
    uploaded_file = st.file_uploader("Upload gambar log (PNG/JPG)", type=["png", "jpg", "jpeg"])

    st.header("2. Kalibrasi Skala Kurva & Kedalaman")
    well_name = st.text_input("Nama Sumur", value="WELL-01")
    curve_name = st.text_input("Nama Kurva (misal: GR, DT, RHOB)", value="GR")
    curve_unit = st.text_input("Satuan (misal: API, us/ft, g/cm3)", value="API")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        scale_left = st.number_input("Skala Kiri Track", value=0.0, step=10.0)
        top_depth = st.number_input("Top Depth (m)", value=1500.0, step=10.0)
    with col_s2:
        scale_right = st.number_input("Skala Kanan Track", value=150.0, step=10.0)
        base_depth = st.number_input("Base Depth (m)", value=1600.0, step=10.0)

    sample_step = st.number_input("Step Kedalaman (m)", value=0.1524, min_value=0.01, step=0.05, format="%.4f")

    st.header("3. Pembersih Grid & Pelacak Kurva")
    ink_thresh = st.slider("Threshold Gelap Tinta (0-255)", 30, 230, 145, help="Turunkan jika garis grid abu-abu ikut terbaca; naikkan jika garis kurva terputus.")
    v_grid_len = st.slider("Hapus Garis Grid Vertikal (px)", 5, 200, 65, help="Panjang garis tegak lurus yang dianggap grid.")
    h_grid_len = st.slider("Hapus Garis Grid Horizontal (px)", 5, 150, 35, help="Panjang garis mendatar yang dianggap grid.")
    smooth_win = st.slider("Smoothing Kurva (px)", 1, 21, 5, step=2)
    trace_mode = st.selectbox(
        "Mode Pelacakan Piksel Kurva",
        [
            "Median Piksel Gelap (Paling Stabil)",
            "Tepi Kanan Kurva (Max Peak)",
            "Tepi Kiri Kurva (Min Peak)"
        ]
    )

# ==========================================
# MAIN INTERFACE
# ==========================================
if uploaded_file is not None:
    img_pil = Image.open(uploaded_file)
    img_w, img_h = img_pil.size

    st.subheader("Langkah 1: Crop Tepat di Dalam 1 Track (Potong Header Atas & Track Sebelah)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_left_pct = st.slider("Batas Kiri Track (%)", 0.0, 98.0, 12.0, step=0.5)
    with c2:
        x_right_pct = st.slider("Batas Kanan Track (%)", 2.0, 100.0, 38.0, step=0.5)
    with c3:
        y_top_pct = st.slider("Batas Atas (Di Bawah Header, %)", 0.0, 98.0, 8.0, step=0.5)
    with c4:
        y_bot_pct = st.slider("Batas Bawah Log (%)", 2.0, 100.0, 98.0, step=0.5)

    left_px = int(img_w * min(x_left_pct, x_right_pct - 1.0) / 100.0)
    right_px = int(img_w * max(x_right_pct, x_left_pct + 1.0) / 100.0)
    top_px = int(img_h * min(y_top_pct, y_bot_pct - 1.0) / 100.0)
    bot_px = int(img_h * max(y_bot_pct, y_top_pct + 1.0) / 100.0)

    cropped_img, clean_mask, x_clean = digitize_well_log_track(
        img_pil=img_pil,
        crop_box=(left_px, top_px, right_px, bot_px),
        ink_thresh=ink_thresh,
        v_grid_len=v_grid_len,
        h_grid_len=h_grid_len,
        smooth_win=smooth_win,
        trace_mode=trace_mode
    )

    crop_h, crop_w = clean_mask.shape

    # Konversi koordinat piksel X ke nilai skala log (misal 0 - 150 API)
    x_norm = np.clip(x_clean / max(1.0, float(crop_w - 1)), 0.0, 1.0)
    curve_values_px = scale_left + x_norm * (scale_right - scale_left)

    # Resampling ke interval kedalaman
    pixel_depths = np.linspace(top_depth, base_depth, crop_h)
    target_depths = np.arange(top_depth, base_depth + sample_step * 0.5, sample_step)
    resampled_values = np.interp(target_depths, pixel_depths, curve_values_px)

    # ==========================================
    # VISUALISASI 3 PANEL VERIFIKASI
    # ==========================================
    st.subheader("Langkah 2: Verifikasi Hasil Pembacaan Kurva")
    fig, axes = plt.subplots(1, 3, figsize=(13, 8))

    # Panel 1: Gambar Crop + Garis Merah Hasil Digitasi
    axes[0].imshow(cropped_img, aspect="auto")
    axes[0].plot(x_clean, np.arange(crop_h), color="red", linewidth=1.4, label="Hasil Baca")
    axes[0].set_title("1. Overlay pada Gambar Asli", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Piksel X")
    axes[0].set_ylabel("Piksel Y")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: Mask Kurva Setelah Grid Dihapus
    axes[1].imshow(clean_mask, cmap="gray", aspect="auto")
    axes[1].set_title("2. Isolasi Kurva (Tanpa Grid)", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Piksel X")
    axes[1].set_yticks([])

    # Panel 3: Kurva Digital Terskala
    axes[2].plot(resampled_values, target_depths, color="#1B4F72", linewidth=1.3)
    axes[2].set_ylim(base_depth, top_depth)
    axes[2].set_xlim(min(scale_left, scale_right), max(scale_left, scale_right))
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].set_title(f"3. Kurva Digital {curve_name} ({curve_unit})", fontweight="bold", fontsize=10)
    axes[2].set_xlabel(f"{curve_name} ({curve_unit})")
    axes[2].set_ylabel("Depth (m)")

    plt.tight_layout()
    st.pyplot(fig)

    # ==========================================
    # TABEL & DOWNLOAD
    # ==========================================
    df_out = pd.DataFrame({
        "DEPTH": np.round(target_depths, 4),
        curve_name: np.round(resampled_values, 4)
    })

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button(
            label=f"Download {curve_name} (.CSV)",
            data=df_out.to_csv(index=False).encode("utf-8"),
            file_name=f"{well_name}_{curve_name}.csv",
            mime="text/csv"
        )
    with col_d2:
        las_str = create_las_file(target_depths, resampled_values, well_name, curve_name, curve_unit, sample_step)
        st.download_button(
            label=f"Download {curve_name} (.LAS 2.0)",
            data=las_str.encode("utf-8"),
            file_name=f"{well_name}_{curve_name}.las",
            mime="text/plain"
        )
else:
    st.info("Upload gambar wireline well log di sidebar kiri untuk mulai mendigitasi kurva.")
