import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from scipy.ndimage import uniform_filter, median_filter

st.set_page_config(page_title="ML Well Log Digitizer", layout="wide")
st.title("ML-Based Wireline Well Log Digitizer")
st.caption("Unsupervised K-Means Pixel Classification + Viterbi Dynamic Programming Curve Tracer.")

# ==========================================
# 1. PURE NUMPY K-MEANS CLUSTERING
# ==========================================
def numpy_kmeans(features, n_clusters=4, max_iter=25, seed=42):
    rng = np.random.default_rng(seed)
    n_samples, n_features = features.shape

    # Subsample maks 15.000 piksel untuk training centroid agar super cepat
    if n_samples > 15000:
        sample_idx = rng.choice(n_samples, size=15000, replace=False)
        train_data = features[sample_idx]
    else:
        train_data = features

    # Inisialisasi centroid berbasis kuantil luminance agar stabil & deterministik
    lum = train_data[:, 3]
    quantiles = np.linspace(0.05, 0.95, n_clusters)
    centers = np.zeros((n_clusters, n_features), dtype=np.float32)
    for k, q in enumerate(quantiles):
        idx = int(np.argmin(np.abs(lum - np.quantile(lum, q))))
        centers[k] = train_data[idx]

    # Iterasi Lloyd's K-Means
    for _ in range(max_iter):
        dists = np.linalg.norm(train_data[:, None, :] - centers[None, :, :], axis=2)
        labels_train = np.argmin(dists, axis=1)

        new_centers = np.copy(centers)
        for k in range(n_clusters):
            cluster_pts = train_data[labels_train == k]
            if len(cluster_pts) > 0:
                new_centers[k] = cluster_pts.mean(axis=0)

        if np.allclose(centers, new_centers, atol=1e-4):
            centers = new_centers
            break
        centers = new_centers

    # Prediksi klaster untuk seluruh piksel gambar
    full_dists = np.linalg.norm(features[:, None, :] - centers[None, :, :], axis=2)
    full_labels = np.argmin(full_dists, axis=1)
    return full_labels, centers, full_dists

# ==========================================
# 2. ML PIXEL CLASSIFIER + VITERBI CURVE TRACER
# ==========================================
def ml_digitize_track(img_pil, crop_box, continuity_weight, smooth_win):
    cropped = img_pil.crop(crop_box).convert("RGB")
    arr = np.array(cropped, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Ekstraksi 7 fitur per piksel:
    # R, G, B, Luminance, Kontras Lokal 7x7, Kepadatan Garis Vertikal & Horizontal
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    local_mean = uniform_filter(gray, size=7)
    local_contrast = gray - local_mean

    v_density = uniform_filter(1.0 - gray, size=(25, 1))
    h_density = uniform_filter(1.0 - gray, size=(1, 25))

    features = np.stack([
        arr[:, :, 0],
        arr[:, :, 1],
        arr[:, :, 2],
        gray,
        local_contrast,
        v_density,
        h_density
    ], axis=-1).reshape(-1, 7)

    # Jalankan K-Means Clustering (4 Klaster)
    labels, centers, full_dists = numpy_kmeans(features, n_clusters=4)

    # Identifikasi klaster tinta kurva (paling gelap + kontras lokal negatif kuat)
    curve_scores = -centers[:, 3] - 1.5 * centers[:, 4] - 0.5 * (centers[:, 5] + centers[:, 6])
    curve_cluster = int(np.argmax(curve_scores))

    # Peta probabilitas piksel kurva berbasis jarak Gaussian ke centroid kurva
    dist_to_curve = full_dists[:, curve_cluster]
    prob_map = np.exp(-dist_to_curve * 4.0).reshape(h, w)
    ml_mask = (labels.reshape(h, w) == curve_cluster).astype(np.uint8)

    # Nolkan 3 piksel pinggir kiri/kanan agar garis bingkai track tidak terbaca
    if w > 12:
        prob_map[:, :3] = 0.0
        prob_map[:, -3:] = 0.0
        ml_mask[:, :3] = 0
        ml_mask[:, -3:] = 0

    # ==========================================
    # VITERBI DYNAMIC PROGRAMMING OPTIMAL PATH
    # ==========================================
    cost_matrix = -prob_map
    dp = np.zeros((h, w), dtype=np.float32)
    backtrack = np.zeros((h, w), dtype=np.int32)
    dp[0, :] = cost_matrix[0, :]

    max_step = max(8, int(w * 0.12))

    for y in range(1, h):
        prev_dp = dp[y - 1, :]
        for x in range(w):
            x_start = max(0, x - max_step)
            x_end = min(w, x + max_step + 1)
            candidates = np.arange(x_start, x_end)

            trans_penalty = continuity_weight * (np.abs(candidates - x) / float(w)) ** 1.5
            total_costs = prev_dp[candidates] + trans_penalty

            best_idx = int(np.argmin(total_costs))
            dp[y, x] = cost_matrix[y, x] + total_costs[best_idx]
            backtrack[y, x] = candidates[best_idx]

    # Backtracking jalur optimal
    x_path = np.zeros(h, dtype=float)
    x_path[-1] = float(np.argmin(dp[-1, :]))
    for y in range(h - 2, -1, -1):
        x_path[y] = float(backtrack[y + 1, int(x_path[y + 1])])

    k_s = max(1, int(smooth_win))
    if k_s % 2 == 0:
        k_s += 1
    x_smooth = median_filter(x_path, size=k_s)

    return cropped, ml_mask, prob_map, x_smooth

# ==========================================
# 3. FUNGSI EKSPOR LAS 2.0
# ==========================================
def build_las_2(depths, values, well_name, curve_name, unit, step):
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
        f" {curve_name:<10}.{unit:<15} : ML DIGITIZED CURVE",
        "~ASCII LOG DATA"
    ]
    for d, v in zip(depths, values):
        lines.append(f" {d:10.4f} {v:10.4f}")
    return "\n".join(lines)

# ==========================================
# 4. SIDEBAR KONTROL
# ==========================================
with st.sidebar:
    st.header("1. Upload Gambar Log")
    uploaded_file = st.file_uploader("Upload gambar well log (PNG/JPG)", type=["png", "jpg", "jpeg"])

    st.header("2. Skala Track & Kedalaman")
    well_name = st.text_input("Nama Sumur", value="WELL-01")
    curve_name = st.text_input("Nama Kurva", value="GR")
    curve_unit = st.text_input("Satuan Kurva", value="API")

    c_s1, c_s2 = st.columns(2)
    with c_s1:
        scale_left = st.number_input("Skala Kiri", value=0.0, step=10.0)
        top_depth = st.number_input("Top Depth (m)", value=1500.0, step=10.0)
    with c_s2:
        scale_right = st.number_input("Skala Kanan", value=150.0, step=10.0)
        base_depth = st.number_input("Base Depth (m)", value=1600.0, step=10.0)

    sample_step = st.number_input("Interval Step (m)", value=0.1524, min_value=0.01, step=0.05, format="%.4f")

    st.header("3. Parameter Model ML Tracer")
    continuity_weight = st.slider(
        "Kekakuan Kontinuitas Kurva (Viterbi Penalty)",
        min_value=0.2,
        max_value=8.0,
        value=2.2,
        step=0.2,
        help="Semakin besar nilainya, kurva semakin menolak loncat ke angka/grid yang terpisah."
    )
    smooth_win = st.slider("Smoothing Halus (px)", 1, 15, 3, step=2)

# ==========================================
# 5. INTERFACE UTAMA
# ==========================================
if uploaded_file is not None:
    img_pil = Image.open(uploaded_file)
    img_w, img_h = img_pil.size

    st.subheader("Langkah 1: Posisikan Kotak Merah Tepat di Dalam 1 Track Kurva")
    col_sl1, col_sl2, col_sl3, col_sl4 = st.columns(4)
    with col_sl1:
        x_left_pct = st.slider("Kiri Track (%)", 0.0, 98.0, 16.5, step=0.5)
    with col_sl2:
        x_right_pct = st.slider("Kanan Track (%)", 2.0, 100.0, 35.0, step=0.5)
    with col_sl3:
        y_top_pct = st.slider("Atas Track (Bawah Header, %)", 0.0, 98.0, 10.5, step=0.5)
    with col_sl4:
        y_bot_pct = st.slider("Bawah Track (%)", 2.0, 100.0, 98.0, step=0.5)

    left_px = int(img_w * min(x_left_pct, x_right_pct - 1.0) / 100.0)
    right_px = int(img_w * max(x_right_pct, x_left_pct + 1.0) / 100.0)
    top_px = int(img_h * min(y_top_pct, y_bot_pct - 1.0) / 100.0)
    bot_px = int(img_h * max(y_bot_pct, y_top_pct + 1.0) / 100.0)

    col_prev, col_res = st.columns([1, 2.3])

    with col_prev:
        st.markdown("**Preview Area Crop (Kotak Merah)**")
        fig_prev, ax_prev = plt.subplots(figsize=(4.5, 7))
        ax_prev.imshow(img_pil)
        rect = patches.Rectangle(
            (left_px, top_px),
            right_px - left_px,
            bot_px - top_px,
            linewidth=2.0,
            edgecolor="red",
            facecolor="none"
        )
        ax_prev.add_patch(rect)
        ax_prev.set_title("Pastikan kotak merah di dalam 1 track", fontsize=9)
        ax_prev.axis("off")
        st.pyplot(fig_prev)

    with col_res:
        st.markdown("**Hasil Klasifikasi Piksel ML & Jalur Kurva Optimal**")
        with st.spinner("Menjalankan K-Means Pixel Classification & Viterbi Curve Tracing..."):
            cropped_img, ml_mask, prob_map, x_smooth = ml_digitize_track(
                img_pil=img_pil,
                crop_box=(left_px, top_px, right_px, bot_px),
                continuity_weight=continuity_weight,
                smooth_win=smooth_win
            )

        crop_h, crop_w = ml_mask.shape
        x_norm = np.clip(x_smooth / max(1.0, float(crop_w - 1)), 0.0, 1.0)
        curve_vals = scale_left + x_norm * (scale_right - scale_left)

        pixel_depths = np.linspace(top_depth, base_depth, crop_h)
        target_depths = np.arange(top_depth, base_depth + sample_step * 0.5, sample_step)
        resampled_vals = np.interp(target_depths, pixel_depths, curve_vals)

        fig_out, axes = plt.subplots(1, 3, figsize=(11, 7))

        axes[0].imshow(cropped_img, aspect="auto")
        axes[0].plot(x_smooth, np.arange(crop_h), color="red", linewidth=1.5, label="ML Curve")
        axes[0].set_title("1. Overlay Kurva ML", fontsize=9.5, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=8)

        axes[1].imshow(prob_map, cmap="inferno", aspect="auto")
        axes[1].set_title("2. ML Curve Probability", fontsize=9.5, fontweight="bold")
        axes[1].set_yticks([])

        axes[2].plot(resampled_vals, target_depths, color="#154360", linewidth=1.4)
        axes[2].set_ylim(base_depth, top_depth)
        axes[2].set_xlim(min(scale_left, scale_right), max(scale_left, scale_right))
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].set_title(f"3. Digital {curve_name} ({curve_unit})", fontsize=9.5, fontweight="bold")
        axes[2].set_ylabel("Depth (m)")

        plt.tight_layout()
        st.pyplot(fig_out)

    # ==========================================
    # 6. EKSPOR DATA
    # ==========================================
    st.subheader("Langkah 2: Download Hasil Digitasi")
    df_export = pd.DataFrame({
        "DEPTH": np.round(target_depths, 4),
        curve_name: np.round(resampled_vals, 4)
    })

    c_d1, c_d2 = st.columns(2)
    with c_d1:
        st.download_button(
            label=f"Download {curve_name} (.CSV)",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name=f"{well_name}_{curve_name}_ML.csv",
            mime="text/csv"
        )
    with c_d2:
        las_text = build_las_2(target_depths, resampled_vals, well_name, curve_name, curve_unit, sample_step)
        st.download_button(
            label=f"Download {curve_name} (.LAS 2.0)",
            data=las_text.encode("utf-8"),
            file_name=f"{well_name}_{curve_name}_ML.las",
            mime="text/plain"
        )
else:
    st.info("Upload gambar wireline well log di sidebar kiri untuk memulai digitasi berbasis Machine Learning.")import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from scipy.ndimage import uniform_filter, median_filter

st.set_page_config(page_title="ML Well Log Digitizer", layout="wide")
st.title("ML-Based Wireline Well Log Digitizer")
st.caption("Klasifikasi piksel otomatis (K-Means Clustering) + pelacakan jalur kurva optimal (Dynamic Programming).")

# ==========================================
# 1. ML PIXEL CLASSIFIER + OPTIMAL PATH TRACER
# ==========================================
def ml_digitize_track(img_pil, crop_box, continuity_weight, smooth_win):
    cropped = img_pil.crop(crop_box).convert("RGB")
    arr = np.array(cropped, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Ekstraksi fitur per piksel untuk Machine Learning:
    # Fitur 1-3: R, G, B
    # Fitur 4: Luminance (kegelapan)
    # Fitur 5: Kontras lokal terhadap lingkungan 5x5 (membedakan kurva tajam vs bayangan/grid)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    local_mean = uniform_filter(gray, size=7)
    local_contrast = gray - local_mean

    # Fitur 6: Kepadatan vertikal & horizontal lokal (grid lurus vs kurva berbelok)
    v_density = uniform_filter(1.0 - gray, size=(25, 1))
    h_density = uniform_filter(1.0 - gray, size=(1, 25))

    features = np.stack([
        arr[:, :, 0],
        arr[:, :, 1],
        arr[:, :, 2],
        gray,
        local_contrast,
        v_density,
        h_density
    ], axis=-1).reshape(-1, 7)

    # Unsupervised ML: Clustering piksel ke 4 klaster
    # (Background putih, Grid abu-abu terang, Grid/Teks sedang, Tinta Kurva Pekat)
    kmeans = MiniBatchKMeans(n_clusters=4, random_state=42, batch_size=2048, n_init=3)
    labels = kmeans.fit_predict(features)

    # Identifikasi klaster mana yang merupakan tinta kurva paling gelap & tajam
    centers = kmeans.cluster_centers_
    # Skor kurva = gelap (luminance rendah) + kontras lokal negatif kuat + bukan garis grid horizontal/vertikal panjang
    curve_scores = -centers[:, 3] - 1.5 * centers[:, 4] - 0.5 * (centers[:, 5] + centers[:, 6])
    curve_cluster = int(np.argmax(curve_scores))

    # Hitung probabilitas (soft score) setiap piksel sebagai bagian dari kurva
    dist_to_curve = np.linalg.norm(features - centers[curve_cluster], axis=1)
    prob_map = np.exp(-dist_to_curve * 4.0).reshape(h, w)

    # Mask biner klaster kurva untuk visualisasi diagnostik
    ml_mask = (labels.reshape(h, w) == curve_cluster).astype(np.uint8)

    # Hapus 3 piksel pinggir kiri/kanan agar garis bingkai track tidak dipilih
    if w > 12:
        prob_map[:, :3] = 0.0
        prob_map[:, -3:] = 0.0
        ml_mask[:, :3] = 0
        ml_mask[:, -3:] = 0

    # ==========================================
    # DYNAMIC PROGRAMMING (VITERBI OPTIMAL CURVE TRACING)
    # ==========================================
    # Mencari jalur X(y) dari atas ke bawah yang memaksimalkan probabilitas piksel kurva
    # sekaligus meminimalkan lompatan mendadak ke angka/grid yang terpisah.
    cost_matrix = -prob_map  # Semakin tinggi probabilitas kurva, semakin rendah cost
    dp = np.zeros((h, w), dtype=np.float32)
    backtrack = np.zeros((h, w), dtype=np.int32)

    dp[0, :] = cost_matrix[0, :]

    # Jendela pencarian per langkah Y (membatasi kecepatan lompatan horizontal)
    max_step = max(8, int(w * 0.12))
    x_grid = np.arange(w)

    for y in range(1, h):
        prev_dp = dp[y - 1, :]
        for x in range(w):
            x_start = max(0, x - max_step)
            x_end = min(w, x + max_step + 1)
            candidates = np.arange(x_start, x_end)

            # Penalti jarak horizontal agar kurva tidak loncat ke angka/grid di jauh sana
            trans_penalty = continuity_weight * (np.abs(candidates - x) / float(w)) ** 1.5
            total_costs = prev_dp[candidates] + trans_penalty

            best_idx = int(np.argmin(total_costs))
            dp[y, x] = cost_matrix[y, x] + total_costs[best_idx]
            backtrack[y, x] = candidates[best_idx]

    # Backtracking jalur optimal dari bawah ke atas
    x_path = np.zeros(h, dtype=float)
    x_path[-1] = float(np.argmin(dp[-1, :]))
    for y in range(h - 2, -1, -1):
        x_path[y] = float(backtrack[y + 1, int(x_path[y + 1])])

    # Smoothing akhir ringan
    k_s = max(1, int(smooth_win))
    if k_s % 2 == 0:
        k_s += 1
    x_smooth = median_filter(x_path, size=k_s)

    return cropped, ml_mask, prob_map, x_smooth

# ==========================================
# 2. FUNGSI EKSPOR LAS 2.0
# ==========================================
def build_las_2(depths, values, well_name, curve_name, unit, step):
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
        f" {curve_name:<10}.{unit:<15} : ML DIGITIZED CURVE",
        "~ASCII LOG DATA"
    ]
    for d, v in zip(depths, values):
        lines.append(f" {d:10.4f} {v:10.4f}")
    return "\n".join(lines)

# ==========================================
# 3. SIDEBAR KONTROL
# ==========================================
with st.sidebar:
    st.header("1. Upload Gambar Log")
    uploaded_file = st.file_uploader("Upload gambar well log (PNG/JPG)", type=["png", "jpg", "jpeg"])

    st.header("2. Skala Track & Kedalaman")
    well_name = st.text_input("Nama Sumur", value="WELL-01")
    curve_name = st.text_input("Nama Kurva", value="GR")
    curve_unit = st.text_input("Satuan Kurva", value="API")

    c_s1, c_s2 = st.columns(2)
    with c_s1:
        scale_left = st.number_input("Skala Kiri", value=0.0, step=10.0)
        top_depth = st.number_input("Top Depth (m)", value=1500.0, step=10.0)
    with c_s2:
        scale_right = st.number_input("Skala Kanan", value=150.0, step=10.0)
        base_depth = st.number_input("Base Depth (m)", value=1600.0, step=10.0)

    sample_step = st.number_input("Interval Step (m)", value=0.1524, min_value=0.01, step=0.05, format="%.4f")

    st.header("3. Parameter Model ML Tracer")
    continuity_weight = st.slider(
        "Kekakuan Kontinuitas Kurva (Viterbi Penalty)",
        min_value=0.2,
        max_value=8.0,
        value=2.2,
        step=0.2,
        help="Semakin besar nilainya, kurva semakin menolak loncat ke angka/grid yang terpisah."
    )
    smooth_win = st.slider("Smoothing Halus (px)", 1, 15, 3, step=2)

# ==========================================
# 4. INTERFACE UTAMA
# ==========================================
if uploaded_file is not None:
    img_pil = Image.open(uploaded_file)
    img_w, img_h = img_pil.size

    st.subheader("Langkah 1: Posisikan Kotak Merah Tepat di Dalam 1 Track Kurva")
    col_sl1, col_sl2, col_sl3, col_sl4 = st.columns(4)
    with col_sl1:
        x_left_pct = st.slider("Kiri Track (%)", 0.0, 98.0, 16.5, step=0.5)
    with col_sl2:
        x_right_pct = st.slider("Kanan Track (%)", 2.0, 100.0, 35.0, step=0.5)
    with col_sl3:
        y_top_pct = st.slider("Atas Track (Bawah Header, %)", 0.0, 98.0, 10.5, step=0.5)
    with col_sl4:
        y_bot_pct = st.slider("Bawah Track (%)", 2.0, 100.0, 98.0, step=0.5)

    left_px = int(img_w * min(x_left_pct, x_right_pct - 1.0) / 100.0)
    right_px = int(img_w * max(x_right_pct, x_left_pct + 1.0) / 100.0)
    top_px = int(img_h * min(y_top_pct, y_bot_pct - 1.0) / 100.0)
    bot_px = int(img_h * max(y_bot_pct, y_top_pct + 1.0) / 100.0)

    # Tampilkan Preview Full Image dengan Kotak Merah ROI + Hasil ML berdampingan
    col_prev, col_res = st.columns([1, 2.3])

    with col_prev:
        st.markdown("**Preview Area Crop (Kotak Merah)**")
        fig_prev, ax_prev = plt.subplots(figsize=(4.5, 7))
        ax_prev.imshow(img_pil)
        rect = patches.Rectangle(
            (left_px, top_px),
            right_px - left_px,
            bot_px - top_px,
            linewidth=2.0,
            edgecolor="red",
            facecolor="none"
        )
        ax_prev.add_patch(rect)
        ax_prev.set_title("Pastikan kotak merah di dalam 1 track", fontsize=9)
        ax_prev.axis("off")
        st.pyplot(fig_prev)

    with col_res:
        st.markdown("**Hasil Klasifikasi Piksel ML & Jalur Kurva Optimal**")
        with st.spinner("Menjalankan K-Means Pixel Classification & Viterbi Curve Tracing..."):
            cropped_img, ml_mask, prob_map, x_smooth = ml_digitize_track(
                img_pil=img_pil,
                crop_box=(left_px, top_px, right_px, bot_px),
                continuity_weight=continuity_weight,
                smooth_win=smooth_win
            )

        crop_h, crop_w = ml_mask.shape
        x_norm = np.clip(x_smooth / max(1.0, float(crop_w - 1)), 0.0, 1.0)
        curve_vals = scale_left + x_norm * (scale_right - scale_left)

        pixel_depths = np.linspace(top_depth, base_depth, crop_h)
        target_depths = np.arange(top_depth, base_depth + sample_step * 0.5, sample_step)
        resampled_vals = np.interp(target_depths, pixel_depths, curve_vals)

        fig_out, axes = plt.subplots(1, 3, figsize=(11, 7))

        # 1. Overlay jalur optimal pada gambar asli
        axes[0].imshow(cropped_img, aspect="auto")
        axes[0].plot(x_smooth, np.arange(crop_h), color="red", linewidth=1.5, label="ML Curve")
        axes[0].set_title("1. Overlay Kurva ML", fontsize=9.5, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=8)

        # 2. Peta Probabilitas Piksel Kurva (Output K-Means)
        axes[1].imshow(prob_map, cmap="inferno", aspect="auto")
        axes[1].set_title("2. ML Curve Probability", fontsize=9.5, fontweight="bold")
        axes[1].set_yticks([])

        # 3. Kurva Digital Akhir
        axes[2].plot(resampled_vals, target_depths, color="#154360", linewidth=1.4)
        axes[2].set_ylim(base_depth, top_depth)
        axes[2].set_xlim(min(scale_left, scale_right), max(scale_left, scale_right))
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].set_title(f"3. Digital {curve_name} ({curve_unit})", fontsize=9.5, fontweight="bold")
        axes[2].set_ylabel("Depth (m)")

        plt.tight_layout()
        st.pyplot(fig_out)

    # ==========================================
    # 5. EKSPOR DATA
    # ==========================================
    st.subheader("Langkah 2: Download Hasil Digitasi")
    df_export = pd.DataFrame({
        "DEPTH": np.round(target_depths, 4),
        curve_name: np.round(resampled_vals, 4)
    })

    c_d1, c_d2 = st.columns(2)
    with c_d1:
        st.download_button(
            label=f"Download {curve_name} (.CSV)",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name=f"{well_name}_{curve_name}_ML.csv",
            mime="text/csv"
        )
    with c_d2:
        las_text = build_las_2(target_depths, resampled_vals, well_name, curve_name, curve_unit, sample_step)
        st.download_button(
            label=f"Download {curve_name} (.LAS 2.0)",
            data=las_text.encode("utf-8"),
            file_name=f"{well_name}_{curve_name}_ML.las",
            mime="text/plain"
        )
else:
    st.info("Upload gambar wireline well log di sidebar kiri untuk memulai digitasi berbasis Machine Learning.")
