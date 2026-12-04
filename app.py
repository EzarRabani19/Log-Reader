import cv2
import numpy as np

# 1. Ubah ke binary (asumsi tinta hitam di atas kertas putih -> invert jadi putih di atas hitam)
gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 2. Deteksi & hapus garis vertikal tipis (grid X)
# Kernel panjang vertikal (misal tinggi 40px, lebar 1px) hanya menangkap garis lurus tegak
vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
detected_v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

# Deteksi & hapus garis horizontal tipis (grid Y / batas lapisan tipis)
horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
detected_h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

# Kurangi gambar binary dengan garis grid yang terdeteksi
clean_binary = cv2.subtract(binary, detected_v_lines)
clean_binary = cv2.subtract(clean_binary, detected_h_lines)
