import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from scipy.ndimage import grey_opening, label, median_filter
import io

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Stratigraphic Log Digitizer (log-reader)",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Stratigraphic Column & Lithology Log Digitizer")
st.caption("Digitasi foto kolom litologi / log stratigrafi menjadi profil besar butir, segmen lapisan, dan ekspor CSV / LAS 2.0.")

# ==========================================
# SKEMA LITOLOGI & GRAIN SIZE (WENTWORTH)
# ==========================================
LITHO_CLASSES = [
    {"name": "Clay / Shale", "code": 1, "min_gs": 0.0, "max_gs": 0.20, "color": "#7F8C8D", "hatch": "--"},
    {"name": "Siltstone", "code": 2, "min_gs": 0.20, "max_gs": 0.35, "color": "#95A5A6", "hatch": ".."},
    {"name": "Very Fine - Fine Sand", "code": 3, "min_gs": 0.35, "max_gs": 0.55, "color": "#F7DC6F", "hatch": "..."},
    {"name": "Medium - Coarse Sand", "code": 4, "min_gs": 0.55, "max_gs": 0.78, "color": "#F1C40F", "hatch": "o."},
    {"name": "Conglomerate / Gravel", "code": 5, "min_gs": 0.78, "max_gs": 1.01, "color": "#E67E22", "hatch": "OO"},
]

def classify_lithology(gs_val):
    for item in LITHO_CLASSES:
        if item["min_gs"] <= gs_val < item["max_gs"]:
            return item
    return LITHO_CLASSES[-1]

# ==========================================
# FUNGSI PEMROSESAN GAMBAR (MURNI SCIPY/NUMPY)
# ==========================================
def process_log_image(
    img_pil,
    crop_box,
    thresh_offset,
    grid_len,
    smooth_win,
    min_obj_ratio
):
    # 1. Crop gambar sesuai koordinat ROI (left, top, right, bottom)
    cropped = img_pil.crop(crop_box).convert("RGB")
    arr = np.array(cropped, dtype=np.float32)
    h, w, _ = arr.shape

    # 2. Konversi ke Grayscale & Binarisasi Adaptif
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    base_thresh = np.percentile(gray, 35) + thresh_offset
    binary = (gray < base_thresh).astype(np.uint8)  # 1 = tinta gelap, 0 = kertas putih

    # 3. Hapus Garis Grid Vertikal & Horizontal (Morphological Opening)
    if grid_len > 1:
        v_kernel = min(int(grid_len), max(2, h - 1))
        h_kernel = min(int(grid_len), max(2, w - 1))
        v_lines = grey_opening(binary, size=(v_kernel, 1))
        h_lines = grey_opening(binary, size=(1, h_kernel))
        clean_bin = np.clip(binary - v_lines - h_lines, 0, 1)
    else:
        clean_bin = binary.copy()

    # 4. Isolasi Komponen Utama (Connected Components) untuk buang teks & noise
    labeled_arr, num_features = label(clean_bin)
    mask_kurva = np.zeros_like(clean_bin)
    min_height = h * min_obj_ratio

    for region_id in range(1, num_features + 1):
        ys, xs = np.where(labeled_arr == region_id)
        if len(ys) > 50 and (ys.max() - ys.min()) >= min_height:
            mask_kurva[ys, xs] = 1

    # Fallback jika filter terlalu ketat sehingga mask kosong
    if np.sum(mask_kurva) == 0:
        mask_kurva = clean_bin

    # 5. Ekstraksi Profil X Terluar (Rightmost Pixel) per Baris Y
    x_raw = np.zeros(h, dtype=float)
    valid_mask = np.zeros(h, dtype=bool)

    for y in range(h):
        dark_xs = np.where(mask_kurva[y, :] > 0)[0]
        if len(dark_xs) > 0:
            # Ambil persentil 98 dari piksel gelap agar outlier 1-2 piksel terabaikan
            x_raw[y] = np.percentile(dark_xs, 98)
            valid_mask[y] = True

    # Interpolasi baris yang kosong (misal terpotong garis horizontal)
    if np.any(valid_mask):
        y_indices = np.arange(h)
        x_raw = np.interp(y_indices, y_indices[valid_mask], x_raw[valid_mask])

    # 6. Median Filter untuk meredam lonjakan sisa grid/batas lapisan
    k_size = max(1, int(smooth_win))
    if k_size % 2 == 0:
        k_size += 1
    x_smooth = median_filter(x_raw, size=k_size)

    return cropped, binary, mask_kurva, x_raw, x_smooth

# ==========================================
# FUNGSI SEGMENTASI BATAS LAPISAN
# ==========================================
def segment_beds(depths, gs_norm, sensitivity, min_bed_thick):
    n = len(depths)
    if n < 3:
        return []

    # Hitung gradien perubahan grain size terhadap kedalaman
    grad = np.abs(np.gradient(gs_norm))
    threshold_grad = np.percentile(grad, 100 - sensitivity)
    threshold_grad = max(threshold_grad, 0.015)

    # Deteksi puncak perubahan tajam sebagai kandidat batas lapisan
    boundary_indices = [0]
    for i in range(1, n - 1):
        if grad[i] >= threshold_grad and grad[i] >= grad[i - 1] and grad[i] >= grad[i + 1]:
            if abs(depths[i] - depths[boundary_indices[-1]]) >= min_bed_thick:
                boundary_indices.append(i)
    boundary_indices.append(n - 1)

    beds = []
    for idx in range(len(boundary_indices) - 1):
        i_start = boundary_indices[idx]
        i_end = boundary_indices[idx + 1]
        if i_end <= i_start:
            continue

        top_d = round(float(depths[i_start]), 2)
        base_d = round(float(depths[i_end]), 2)
        thick = round(abs(base_d - top_d), 2)
        if thick <= 0:
            continue

        seg_gs = gs_norm[i_start:i_end + 1]
        mean_gs = float(np.mean(seg_gs))
        gs_top = float(seg_gs[0])
        gs_base = float(seg_gs[-1])

        # Interpretasi tren suksesi vertikal (fining vs coarsening upward)
        diff = gs_top - gs_base
        if diff < -0.08:
            trend = "Fining Upward"
        elif diff > 0.08:
            trend = "Coarsening Upward"
        else:
            trend = "Blocky / Aggradational"

        litho = classify_lithology(mean_gs)
        beds.append({
            "Bed_No": len(beds) + 1,
            "Top_Depth": top_d,
            "Base_Depth": base_d,
            "Thickness": thick,
            "Lithology": litho["name"],
            "Litho_Code": litho["code"],
            "Mean_GrainSize_Norm": round(mean_gs, 3),
            "Vertical_Trend": trend,
            "Color": litho["color"],
            "Hatch": litho["hatch"]
        })

    return pd.DataFrame(beds)

# ==========================================
# FUNGSI EKSPOR LAS 2.0
# ==========================================
def generate_las_string(depths, gs_norm, litho_codes, well_name, step_val):
    top_d = depths[0]
    stop_d = depths[-1]
    lines = [
        "~VERSION INFORMATION",
        " VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP.                   NO : ONE LINE PER DEPTH STEP",
        "~WELL INFORMATION",
        f" STRT.M        {top_d:10.4f} : START DEPTH",
        f" STOP.M        {stop_d:10.4f} : STOP DEPTH",
        f" STEP.M        {step_val:10.4f} : STEP",
        " NULL.           -999.2500 : NULL VALUE",
        f" WELL.         {well_name:<12} : WELL / SECTION NAME",
        "~CURVE INFORMATION",
        " DEPT.M                     : DEPTH",
        " GSIZE.UNIT                 : NORMALIZED GRAIN SIZE (0=CLAY, 1=GRAVEL)",
        " LITHO.CODE                 : LITHOLOGY CODE (1=CLAY, 2=SILT, 3=F-SAND, 4=C-SAND, 5=GRAVEL)",
        "~ASCII LOG DATA"
    ]
    for d, g, c in zip(depths, gs_norm, litho_codes):
        lines.append(f" {d:10.4f} {g:10.4f} {int(c):10d}")
    return "\n".join(lines)

# ==========================================
# SIDEBAR: INPUT & PARAMETER KALIBRASI
# ==========================================
with st.sidebar:
    st.header("1. Upload Gambar Log")
    uploaded_file = st.file_uploader("Upload foto/scan log stratigrafi (PNG/JPG)", type=["png", "jpg", "jpeg"])

    st.header("2. Kalibrasi Kedalaman")
    well_name = st.text_input("Nama Sumur / Lintasan", value="OUTCROP-01")
    top_depth = st.number_input("Kedalaman Atas (Top Depth, m)", value=0.0, step=0.5)
    base_depth = st.number_input("Kedalaman Bawah (Base Depth, m)", value=20.0, step=0.5)
    sample_step = st.number_input("Interval Sampling (m)", value=0.05, min_value=0.01, max_value=1.0, step=0.01)

    st.header("3. Filter Pembersih Grid & Teks")
    thresh_offset = st.slider("Threshold Kontras Tinta", -60, 60, 0, help="Geser ke kanan jika garis kurva terputus; ke kiri jika background kotor.")
    grid_len = st.slider("Panjang Filter Hapus Grid (px)", 0, 120, 45, help="Menghapus garis kotak grid vertikal & horizontal tipis.")
    min_obj_ratio = st.slider("Filter Tinggi Objek Utama", 0.02, 0.50, 0.12, step=0.02, help="Membuang teks/huruf kecil di luar kurva utama.")
    smooth_win = st.slider("Smoothing Lonjakan Kurva (px)", 1, 35, 9, step=2, help="Meredam lonjakan tajam akibat batas lapisan.")

    st.header("4. Segmentasi Lapisan")
    bed_sensitivity = st.slider("Sensitivitas Batas Lapisan (%)", 2, 30, 10)
    min_bed_thick = st.number_input("Tebal Lapisan Minimum (m)", value=0.25, min_value=0.05, step=0.05)

# ==========================================
# LOGIKA UTAMA APLIKASI
# ==========================================
if uploaded_file is not None:
    img_pil = Image.open(uploaded_file)
    img_w, img_h = img_pil.size

    st.subheader("Area Pemotongan (Cropping ROI) & Kalibrasi Skala Butir")
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        x_min_pct = st.slider("Batas Kiri Kolom (Clay / Base, %)", 0, 95, 10)
    with col_c2:
        x_max_pct = st.slider("Batas Kanan Maks (Gravel, %)", 5, 100, 90)
    with col_c3:
        y_min_pct = st.slider("Batas Atas Log (Top, %)", 0, 95, 5)
    with col_c4:
        y_max_pct = st.slider("Batas Bawah Log (Base, %)", 5, 100, 95)

    # Validasi koordinat crop
    left_px = int(img_w * min(x_min_pct, x_max_pct - 2) / 100.0)
    right_px = int(img_w * max(x_max_pct, x_min_pct + 2) / 100.0)
    top_px = int(img_h * min(y_min_pct, y_max_pct - 2) / 100.0)
    bottom_px = int(img_h * max(y_max_pct, y_min_pct + 2) / 100.0)

    crop_box = (left_px, top_px, right_px, bottom_px)

    # Jalankan image processing bersih
    cropped_img, binary_img, mask_kurva, x_raw, x_smooth = process_log_image(
        img_pil=img_pil,
        crop_box=crop_box,
        thresh_offset=thresh_offset,
        grid_len=grid_len,
        smooth_win=smooth_win,
        min_obj_ratio=min_obj_ratio
    )

    crop_h, crop_w = mask_kurva.shape

    # Normalisasi profil X ke skala Grain Size (0.0 - 1.0)
    x_baseline = np.percentile(x_smooth, 2)
    x_peak = max(np.percentile(x_smooth, 99), x_baseline + 5.0)
    gs_pixel_norm = np.clip((x_smooth - x_baseline) / (x_peak - x_baseline), 0.0, 1.0)

    # Resampling ke grid kedalaman tetap (Depth Grid)
    pixel_depths = np.linspace(top_depth, base_depth, crop_h)
    if base_depth >= top_depth:
        target_depths = np.arange(top_depth, base_depth + sample_step * 0.5, sample_step)
        gs_resampled = np.interp(target_depths, pixel_depths, gs_pixel_norm)
    else:
        target_depths = np.arange(top_depth, base_depth - sample_step * 0.5, -sample_step)
        gs_resampled = np.interp(target_depths[::-1], pixel_depths[::-1], gs_pixel_norm[::-1])[::-1]

    # Segmentasi lapisan otomatis
    df_beds = segment_beds(target_depths, gs_resampled, bed_sensitivity, min_bed_thick)

    # Mapping kode litologi per kedalaman
    litho_codes = np.array([classify_lithology(g)["code"] for g in gs_resampled])

    # ==========================================
    # VISUALISASI 4 PANEL (DIAGNOSTIK & HASIL)
    # ==========================================
    st.subheader("Perbandingan Hasil Pembacaan & Rekonstruksi Kolom")
    fig, axes = plt.subplots(
        1, 4,
        figsize=(14, 8),
        gridspec_kw={"width_ratios": [1.2, 1.2, 1.3, 1.5]}
    )

    # Panel 1: Gambar Crop Asli + Overlay Kurva Terbaca
    axes[0].imshow(cropped_img, aspect="auto")
    axes[0].plot(x_smooth, np.arange(crop_h), color="red", linewidth=1.8, label="Kurva Terbaca")
    axes[0].set_title("1. Crop Asli & Overlay", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Piksel X")
    axes[0].set_ylabel("Piksel Y")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: Mask Bersih (Setelah Hapus Grid & Teks)
    axes[1].imshow(mask_kurva, cmap="gray", aspect="auto")
    axes[1].plot(x_smooth, np.arange(crop_h), color="cyan", linewidth=1.5)
    axes[1].set_title("2. Mask Bersih (Tanpa Grid/Teks)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Piksel X")
    axes[1].set_yticks([])

    # Panel 3: Kurva Grain Size Digital
    axes[2].plot(gs_resampled, target_depths, color="#1F618D", linewidth=1.8)
    axes[2].fill_betweenx(target_depths, 0, gs_resampled, color="#AED6F1", alpha=0.45)
    axes[2].set_ylim(max(top_depth, base_depth), min(top_depth, base_depth))
    axes[2].set_xlim(0, 1.05)
    axes[2].set_xticks([0.1, 0.28, 0.45, 0.66, 0.9])
    axes[2].set_xticklabels(["Cl", "Sl", "fS", "cS", "Gr"], fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].set_title("3. Kurva Besar Butir", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Kedalaman (m)")

    # Panel 4: Rekonstruksi Kolom Stratigrafi Digital
    ax_col = axes[3]
    if not df_beds.empty:
        for _, row in df_beds.iterrows():
            y_top = min(row["Top_Depth"], row["Base_Depth"])
            height_bed = abs(row["Base_Depth"] - row["Top_Depth"])
            width_bed = max(0.15, row["Mean_GrainSize_Norm"])

            rect = patches.Rectangle(
                (0, y_top),
                width_bed,
                height_bed,
                linewidth=0.8,
                edgecolor="black",
                facecolor=row["Color"],
                hatch=row["Hatch"]
            )
            ax_col.add_patch(rect)

    ax_col.set_ylim(max(top_depth, base_depth), min(top_depth, base_depth))
    ax_col.set_xlim(0, 1.05)
    ax_col.set_xticks([0.1, 0.28, 0.45, 0.66, 0.9])
    ax_col.set_xticklabels(["Cl", "Sl", "fS", "cS", "Gr"], fontsize=8)
    ax_col.set_title("4. Kolom Litologi Digital", fontsize=10, fontweight="bold")
    ax_col.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig)

    # ==========================================
    # TABEL LAPISAN & EKSPOR DATA
    # ==========================================
    st.subheader("Tabel Interpretasi Lapisan (Editable)")
    if not df_beds.empty:
        display_cols = ["Bed_No", "Top_Depth", "Base_Depth", "Thickness", "Lithology", "Mean_GrainSize_Norm", "Vertical_Trend"]
        edited_df = st.data_editor(df_beds[display_cols], use_container_width=True, num_rows="dynamic")

        col_dl1, col_dl2, col_dl3 = st.columns(3)

        # Ekspor 1: Tabel Lapisan CSV
        csv_beds = edited_df.to_csv(index=False).encode("utf-8")
        with col_dl1:
            st.download_button(
                label="Download Tabel Lapisan (.CSV)",
                data=csv_beds,
                file_name=f"{well_name}_bed_interpretation.csv",
                mime="text/csv"
            )

        # Ekspor 2: Kurva Kontinu CSV
        df_curve = pd.DataFrame({
            "Depth_m": np.round(target_depths, 4),
            "Normalized_GrainSize": np.round(gs_resampled, 4),
            "Litho_Code": litho_codes
        })
        csv_curve = df_curve.to_csv(index=False).encode("utf-8")
        with col_dl2:
            st.download_button(
                label="Download Log Kontinu (.CSV)",
                data=csv_curve,
                file_name=f"{well_name}_continuous_log.csv",
                mime="text/csv"
            )

        # Ekspor 3: LAS 2.0
        las_content = generate_las_string(target_depths, gs_resampled, litho_codes, well_name, sample_step)
        with col_dl3:
            st.download_button(
                label="Download Log Standar (.LAS 2.0)",
                data=las_content.encode("utf-8"),
                file_name=f"{well_name}.las",
                mime="text/plain"
            )
    else:
        st.warning("Tidak ada segmen lapisan yang terdeteksi. Coba turunkan 'Tebal Lapisan Minimum' atau naikkan 'Sensitivitas Batas Lapisan'.")

else:
    st.info("Silakan upload gambar/foto log stratigrafi di sidebar sebelah kiri untuk memulai digitasi.")
