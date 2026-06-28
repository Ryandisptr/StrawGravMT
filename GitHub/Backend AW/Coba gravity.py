"""
Script Sederhana untuk Inversi Gravity 2D (Synthetic Example)
-----------------------------------------------------------
Script ini mendemonstrasikan proses inversi gravity dari awal hingga akhir:
1. Membuat model sintetik (Grid 2D).
2. Menghitung respon forward gravity (Data Sintetik).
3. Melakukan inversi untuk mendapatkan kembali model densitas.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from dataclasses import dataclass

# Kita import fungsi forward modeling yang sudah ada (supaya tidak code ulang)
# Pastikan file forward_grav_qiang2023.py ada di folder yang sama
try:
    from forward_grav_qiang2023 import build_gravity_kernel, dpred_mgal
except ImportError:
    print("Error: File forward_grav_qiang2023.py tidak ditemukan. Pastikan file tersebut ada.")
    exit()

def main():
    # =========================================================================
    # 1. SETUP GRID & GEOMETRI
    # =========================================================================
    print("1. Menyiapkan Grid dan Geometri...")
    
    # Grid Parameter (dalam meter)
    x_min, x_max = 0, 2000      # Panjang profil 2 km
    z_min, z_max = 0, 1000      # Kedalaman 1 km
    nx = 50                     # Jumlah sel arah x
    nz = 20                     # Jumlah sel arah z
    
    # Membuat edges grid
    grid_x = np.linspace(x_min, x_max, nx + 1)
    grid_z = np.linspace(z_min, z_max, nz + 1)
    
    # Lokasi titik ukur (stasiun) di permukaan (z=0)
    # Kita buat stasiun di tengah-tengah setiap sel x
    x_obs = (grid_x[:-1] + grid_x[1:]) / 2.0
    
    # Lebar model dalam arah Y (asumsi 2.5D, misal strike length tak hingga atau panjang)
    # Untuk 2D murni biasanya dianggap sangat panjang, di sini kita pakai nilai besar
    y_width = 100000.0  
    
    # =========================================================================
    # 2. MODEL SINTETIK (TRUE MODEL)
    # =========================================================================
    print("2. Membuat Model Sintetik...")
    
    nC = nx * nz  # Total jumlah cell
    rho_true = np.zeros(nC)
    
    # Kita buat anomali kotak di tengah
    # Cari indeks i, j untuk sebuah kotak
    # Misal anomali ada di x=800-1200m, z=400-600m
    
    dx = (x_max - x_min) / nx
    dz = (z_max - z_min) / nz
    
    # Reshape rho sementara ke (nz, nx) untuk memudahkan pengisian
    rho_2d = rho_true.reshape((nz, nx))
    
    # Fill anomaly
    ix_start = int(800 / dx)
    ix_end = int(1200 / dx)
    iz_start = int(400 / dz)
    iz_end = int(600 / dz)
    
    rho_2d[iz_start:iz_end, ix_start:ix_end] = 1000.0  # Densitas kontras 1000 kg/m3 (1 g/cc)
    
    # Kembalikan ke bentuk 1D array
    rho_true = rho_2d.flatten()
    
    # =========================================================================
    # 3. FORWARD MODELING (HITUNG G)
    # =========================================================================
    print("3. Menghitung Matriks Sensitivitas (G)...")
    
    # Menggunakan fungsi dari forward_grav_qiang2023.py
    # Ini akan mengembalikan objek yang berisi matriks Kernel Gz (dan Gx)
    # Kita hanya pakai komponen vertikal (Gz)
    kernel = build_gravity_kernel(x_obs, grid_x, grid_z, y_width)
    G = kernel.Kz  # Matriks G (N_data x N_model)
    
    # G harus dikali konstanta konversi agar unitnya sesuai (biasanya mGal)
    # Di forward_grav_qiang2023, Kz sudah dalam satuan SI (m/s^2 per kg/m^3 ???)
    # Mari kita cek output dpred_mgal
    
    # Hitung data sintetik
    # d_pred sudah dalam mGal karena fungsi dpred_mgal melakukan konversi * 1e5
    _, d_true = dpred_mgal(kernel, rho_true)
    
    # Tambahkan noise random
    np.random.seed(42)
    noise_std = 0.5  # 0.05 mGal noise
    noise = np.random.randn(len(d_true)) * noise_std
    d_obs = d_true + noise
    
    print(f"   Jumlah Data: {len(d_obs)}")
    print(f"   Jumlah Model Parameter: {nC}")
    
    # Untuk inversi, kita perlu G yang konsisten dengan unit d_obs.
    # dpred_mgal mengalikan hasil Kz @ m dengan 1e5.
    # Jadi matriks G efektif kita adalah:
    G_eff = G * 1e5  # Konversi ke unit mGal / (kg/m3)
    
    # =========================================================================
    # 4. INVERSI (INVERSION)
    # =========================================================================
    print("4. Melakukan Inversi...")
    
    # Inversi gravity adalah masalah "ill-posed" (tak tentu).
    # Kita meminimalkan fungsi tujuan:
    # Phi = || Gm - d ||^2 + alpha * || Wm ||^2
    # Di mana W adalah matriks regularisasi (kekasaran/smoothness).
    
    # A. Depth Weighting (Agar anomali tidak menumpuk di permukaan)
    # Gravity meluruh dengan 1/r^2, jadi sel permukaan sensitivitasnya tinggi sekali.
    # Kita bobot agar sel dalam punya kesempatan muncul.
    # Weighting sederhana: w_j = (sum(G_ij^2))^(beta/2) typically beta=0.5~1.0
    # Untuk penyederhanaan di script 'Coba' ini, kita skip depth weighting yang kompleks,
    # tapi kita pakai regularization smoothness yang kuat.
    
    # Bisa juga pakai depth weighting sederhana berdasarkan kedalaman sel.
    z_centers = (grid_z[:-1] + grid_z[1:]) / 2.0
    # (nz, nx) array of depths
    depths = np.repeat(z_centers[:, np.newaxis], nx, axis=1).flatten()
    z0 = 0.0
    # Depth weighting function w(z) = 1 / (z + z0)^beta
    # Biasanya dipakai di G, tapi di Tikhonov standard sering kali kita masukkan ke Regularisasi.
    # Atau kita pre-condition G.
    
    # Simplest approach for learning: Tikhonov Regularization (Damping/Smallness + Smoothness)
    # Matriks operator turunan (Smoothness)
    
    # Kita buat matriks identitas untuk Damping (Smallness)
    # min ||m||^2
    I = sp.eye(nC)
    
    # Kita buat operator smoothness (Turunan 1st derivative)
    # Untuk grid 2D, kita butuh turunan arah x dan arah z.
    # Agar simple, kita pakai Damping saja (Smallness) dulu,
    # ATAU kita pakai Laplacian smoothness jika user ingin hasil "smooth".
    # Mari pakai Damping sederhana terlebih dahulu agar kodenya mudah dipahami,
    # tapi karena gravity butuh smoothness, hasilnya mungkin agak kasar tanpa Laplacian.
    # OK, kita akan pakai operator "Smoothness" sederhana.
    
    # Fungsi pembantu membuat operator turunan 1D
    def make_derivative_matrix(n):
        # Matriks (n-1) x n
        return sp.diags([-1, 1], [0, 1], shape=(n-1, n))

    # Operator arah X
    Dx_1d = make_derivative_matrix(nx)
    Dx = sp.kron(sp.eye(nz), Dx_1d) # Perluas ke seluruh grid
    
    # Operator arah Z
    Dz_1d = make_derivative_matrix(nz)
    Dz = sp.kron(Dz_1d, sp.eye(nx)) # Perluas
    
    # Gabung operator regularisasi
    # Kita ingin meminimalkan variasi: ||Dx m||^2 + ||Dz m||^2
    # Stack matrix R = [Dx; Dz]
    R = sp.vstack([Dx, Dz])
    
    # Hyperparameter Alpha (trade-off)
    # Semakin besar alpha, model semakin smooth, fitting data berkurang.
    alpha = 50.0 
    
    # Susun Sistem Persamaan Linear Augmented untuk Least Squares
    # min || G m - d ||^2 + alpha^2 || R m ||^2
    # Bentuk matriks [ G      ] m = [ d ]
    #                [ alpha*R]     [ 0 ]
    
    zeros_reg = np.zeros(R.shape[0])
    
    A_aug = sp.vstack([G_eff, alpha * R])
    b_aug = np.concatenate([d_obs, zeros_reg])
    
    print(f"   Ukuran Matriks A_aug: {A_aug.shape}")
    
    # Solver LSQR
    # LSQR efisien untuk matriks sparse besar
    result = lsqr(A_aug, b_aug, show=False, iter_lim=1000, damp=0.0)
    rho_recovered = result[0]
    
    # =========================================================================
    # 5. PLOTTING
    # =========================================================================
    print("5. Visualisasi Hasil...")
    
    plt.figure(figsize=(10, 8))
    
    # Plot 1: Data Fit
    plt.subplot(3, 1, 1)
    plt.plot(x_obs, d_obs, 'ko', label='Observed Data', markersize=4)
    # Hitung respon dari model hasil
    d_calc = G_eff @ rho_recovered
    plt.plot(x_obs, d_calc, 'r-', label='Calculated Data')
    plt.legend()
    plt.title("Gravity Data Fit")
    plt.ylabel("mGal")
    plt.grid(True, alpha=0.3)
    
    # Plot 2: True Model
    plt.subplot(3, 1, 2)
    plt.imshow(rho_true.reshape(nz, nx), aspect='auto', 
               extent=[x_min, x_max, z_max, z_min], cmap='jet')
    plt.colorbar(label="Density ($kg/m^3$)")
    plt.title("True Synthetic Model")
    plt.ylabel("Depth (m)")
    
    # Plot 3: Recovered Model
    plt.subplot(3, 1, 3)
    plt.imshow(rho_recovered.reshape(nz, nx), aspect='auto', 
               extent=[x_min, x_max, z_max, z_min], cmap='jet')
    plt.colorbar(label="Density ($kg/m^3$)")
    plt.title(f"Recovered Model (alpha={alpha})")
    plt.xlabel("Distance (m)")
    plt.ylabel("Depth (m)")
    
    plt.tight_layout()
    plt.savefig("hasil_inversi_sederhana.png")
    plt.show()
    print("Selesai. Gambar tersimpan di 'hasil_inversi_sederhana.png'")

if __name__ == "__main__":
    main()
