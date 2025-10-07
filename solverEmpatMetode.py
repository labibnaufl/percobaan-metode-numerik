import numpy as np
import math

print("Nama : Naufal Labib Nugroho")
print("NIM : 21120123130109")
print("Kelas : Metode Numerik C")

# ========================================
# DEFINISI FUNGSI SISTEM PERSAMAAN
# ========================================
# f1(x,y) = x^2 + xy - 10 = 0
# f2(x,y) = y + 3xy^2 - 57 = 0

def f1(x, y):
    """Fungsi pertama: f1(x,y) = x^2 + xy - 10"""
    return x**2 + x*y - 10

def f2(x, y):
    """Fungsi kedua: f2(x,y) = y + 3xy^2 - 57"""
    return y + 3*x*y**2 - 57

# ========================================
# FUNGSI ITERASI (NIMx = 1)
# ========================================
# g1A: x = (10 - x^2)/y
# g2B: y = sqrt((57 - y)/(3x))

def g1A(x, y):
    """Fungsi iterasi g1A untuk x"""
    return (10 - x**2) / y

def g2B(x, y_old):
    """Fungsi iterasi g2B untuk y
    Note: y_old adalah nilai y dari iterasi sebelumnya"""
    return math.sqrt((57 - y_old) / (3 * x))


# METODE 1: JACOBI

def jacobi_method(x0, y0, epsilon, max_iter=100):
    """
    Metode Jacobi: Gunakan nilai LAMA untuk hitung semua nilai baru
    
    Parameters:
    - x0, y0: tebakan awal
    - epsilon: toleransi error
    - max_iter: maksimum iterasi
    """
    print("\n" + "="*70)
    print("METODE JACOBI (dengan g1A dan g2B)")
    print("="*70)
    print(f"{'Iter':<6} {'x':<12} {'y':<12} {'|Δx|':<12} {'|Δy|':<12}")
    print("-"*70)
    
    x_old, y_old = x0, y0
    iteration_data = []
    
     # cetak iterasi awal
    print(f"{0:<6} {x_old:<12.6f} {y_old:<12.6f} {0:<12.6f} {0:<12.6f}")
    iteration_data.append([0, x_old, y_old, 0, 0])
    
     # mulai iterasi
    for i in range(1, max_iter + 1):
        try:
            # Jacobi → pakai nilai lama untuk semua perhitungan
            x_new = g1A(x_old, y_old)
            y_new = g2B(x_old, y_old)
        except (ValueError, ZeroDivisionError) as e:
            print(f"❌ Terjadi error pada iterasi ke-{i}: {e}")
            print("→ Solusi divergen atau keluar dari domain fungsi.")
            return None, None, i, iteration_data

        # hitung galat
        delta_x = abs(x_new - x_old)
        delta_y = abs(y_new - y_old)

        # tampilkan hasil tiap iterasi
        print(f"{i:<6} {x_new:<12.6f} {y_new:<12.6f} {delta_x:<12.6f} {delta_y:<12.6f}")
        iteration_data.append([i, x_new, y_new, delta_x, delta_y])

        # cek konvergensi
        if delta_x < epsilon and delta_y < epsilon:
            print(f"\n✅ Konvergen pada iterasi ke-{i}")
            print(f"x = {x_new:.10f}, y = {y_new:.10f}")
            print(f"Verifikasi: f1 = {f1(x_new, y_new):.2e}, f2 = {f2(x_new, y_new):.2e}")
            return x_new, y_new, i, iteration_data

        # update nilai lama untuk iterasi berikutnya
        x_old, y_old = x_new, y_new

    print(f"\n⚠️ Tidak konvergen setelah {max_iter} iterasi.")
    return x_new, y_new, max_iter, iteration_data
        


# METODE 2: GAUSS-SEIDEL

def seidel_method(x0, y0, epsilon, max_iter=100):
    """
    Metode Gauss-Seidel: Gunakan nilai TERBARU yang sudah dihitung
    
    Parameters:
    - x0, y0: tebakan awal
    - epsilon: toleransi error
    - max_iter: maksimum iterasi
    """
    print("\n" + "="*70)
    print("METODE GAUSS-SEIDEL (dengan g1A dan g2B)")
    print("="*70)
    print(f"{'Iter':<6} {'x':<12} {'y':<12} {'|Δx|':<12} {'|Δy|':<12}")
    print("-"*70)
    
    x_old, y_old = x0, y0
    iteration_data = []
    
    # Simpan data iterasi 0
    print(f"{0:<6} {x_old:<12.6f} {y_old:<12.6f} {0:<12.6f} {0:<12.6f}")
    iteration_data.append([0, x_old, y_old, 0, 0])
    
    for i in range(1, max_iter + 1):
        # SEIDEL: Gunakan nilai TERBARU
        x_new = g1A(x_old, y_old)  # hitung x baru
        y_new = g2B(x_new, y_old)  # pakai x_new (nilai terbaru!)
        
        # Hitung galat
        delta_x = abs(x_new - x_old)
        delta_y = abs(y_new - y_old)
        
        print(f"{i:<6} {x_new:<12.6f} {y_new:<12.6f} {delta_x:<12.6f} {delta_y:<12.6f}")
        iteration_data.append([i, x_new, y_new, delta_x, delta_y])
        
        # Cek konvergensi
        if delta_x < epsilon and delta_y < epsilon:
            print(f"\nKonvergen pada iterasi {i}")
            print(f"Solusi: x = {x_new:.10f}, y = {y_new:.10f}")
            print(f"Verifikasi: f1 = {f1(x_new, y_new):.2e}, f2 = {f2(x_new, y_new):.2e}")
            return x_new, y_new, i, iteration_data
        
        # Update untuk iterasi berikutnya
        x_old, y_old = x_new, y_new
    
    print(f"\nTidak konvergen setelah {max_iter} iterasi")
    return x_new, y_new, max_iter, iteration_data


# METODE 3: NEWTON-RAPHSON
def newton_raphson_method(x0, y0, epsilon, max_iter=100):
    """
    Metode Newton-Raphson: Menggunakan Jacobian matrix
    
    Formula: [x_new, y_new] = [x_old, y_old] - J^(-1) * [f1, f2]
    
    Jacobian Matrix J:
    J = [∂f1/∂x  ∂f1/∂y]
        [∂f2/∂x  ∂f2/∂y]
    """
    print("\n" + "="*70)
    print("METODE NEWTON-RAPHSON")
    print("="*70)
    print(f"{'Iter':<6} {'x':<12} {'y':<12} {'|Δx|':<12} {'|Δy|':<12}")
    print("-"*70)
    
    x_old, y_old = x0, y0
    iteration_data = []
    
    # Simpan data iterasi 0
    print(f"{0:<6} {x_old:<12.6f} {y_old:<12.6f} {0:<12.6f} {0:<12.6f}")
    iteration_data.append([0, x_old, y_old, 0, 0])
    
    for i in range(1, max_iter + 1):
        # Hitung nilai fungsi
        f1_val = f1(x_old, y_old)
        f2_val = f2(x_old, y_old)
        
        # Hitung Jacobian matrix
        # ∂f1/∂x = 2x + y
        # ∂f1/∂y = x
        # ∂f2/∂x = 3y^2
        # ∂f2/∂y = 1 + 6xy
        
        df1_dx = 2*x_old + y_old
        df1_dy = x_old
        df2_dx = 3*y_old**2
        df2_dy = 1 + 6*x_old*y_old
        
        # Buat Jacobian matrix
        J = np.array([[df1_dx, df1_dy],
                      [df2_dx, df2_dy]])
        
        # Vektor fungsi
        F = np.array([f1_val, f2_val])
        
        # Solve: J * delta = -F
        # delta = -J^(-1) * F
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            print("Error: Jacobian singular!")
            return x_old, y_old, i, iteration_data
        
        # Update nilai
        x_new = x_old + delta[0]
        y_new = y_old + delta[1]
        
        # Hitung galat
        delta_x = abs(delta[0])
        delta_y = abs(delta[1])
        
        print(f"{i:<6} {x_new:<12.6f} {y_new:<12.6f} {delta_x:<12.6f} {delta_y:<12.6f}")
        iteration_data.append([i, x_new, y_new, delta_x, delta_y])
        
        # Cek konvergensi
        if delta_x < epsilon and delta_y < epsilon:
            print(f"\nKonvergen pada iterasi {i}")
            print(f"Solusi: x = {x_new:.10f}, y = {y_new:.10f}")
            print(f"Verifikasi: f1 = {f1(x_new, y_new):.2e}, f2 = {f2(x_new, y_new):.2e}")
            return x_new, y_new, i, iteration_data
        
        # Update untuk iterasi berikutnya
        x_old, y_old = x_new, y_new
    
    print(f"\nTidak konvergen setelah {max_iter} iterasi")
    return x_new, y_new, max_iter, iteration_data


# METODE 4: SECANT

def secant_method(x0, y0, epsilon, max_iter=100):
    """
    Metode Secant: Aproksimasi Jacobian dengan finite difference
    
    Tidak perlu hitung turunan analitik, tapi butuh evaluasi fungsi lebih banyak
    """
    print("\n" + "="*70)
    print("METODE SECANT")
    print("="*70)
    print(f"{'Iter':<6} {'x':<12} {'y':<12} {'|Δx|':<12} {'|Δy|':<12}")
    print("-"*70)
    
    x_old, y_old = x0, y0
    iteration_data = []
    
    # Simpan data iterasi 0
    print(f"{0:<6} {x_old:<12.6f} {y_old:<12.6f} {0:<12.6f} {0:<12.6f}")
    iteration_data.append([0, x_old, y_old, 0, 0])
    
    # Parameter untuk finite difference
    h = 1e-6
    
    for i in range(1, max_iter + 1):
        # Hitung nilai fungsi di titik saat ini
        f1_val = f1(x_old, y_old)
        f2_val = f2(x_old, y_old)
        
        # Aproksimasi Jacobian dengan finite difference
        # ∂f1/∂x ≈ (f1(x+h, y) - f1(x, y)) / h
        df1_dx = (f1(x_old + h, y_old) - f1_val) / h
        df1_dy = (f1(x_old, y_old + h) - f1_val) / h
        df2_dx = (f2(x_old + h, y_old) - f2_val) / h
        df2_dy = (f2(x_old, y_old + h) - f2_val) / h
        
        # Buat Jacobian matrix
        J = np.array([[df1_dx, df1_dy],
                      [df2_dx, df2_dy]])
        
        # Vektor fungsi
        F = np.array([f1_val, f2_val])
        
        # Solve: J * delta = -F
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            print("Error: Jacobian singular!")
            return x_old, y_old, i, iteration_data
        
        # Update nilai
        x_new = x_old + delta[0]
        y_new = y_old + delta[1]
        
        # Hitung galat
        delta_x = abs(delta[0])
        delta_y = abs(delta[1])
        
        print(f"{i:<6} {x_new:<12.6f} {y_new:<12.6f} {delta_x:<12.6f} {delta_y:<12.6f}")
        iteration_data.append([i, x_new, y_new, delta_x, delta_y])
        
        # Cek konvergensi
        if delta_x < epsilon and delta_y < epsilon:
            print(f"\nKonvergen pada iterasi {i}")
            print(f"Solusi: x = {x_new:.10f}, y = {y_new:.10f}")
            print(f"Verifikasi: f1 = {f1(x_new, y_new):.2e}, f2 = {f2(x_new, y_new):.2e}")
            return x_new, y_new, i, iteration_data
        
        # Update untuk iterasi berikutnya
        x_old, y_old = x_new, y_new
    
    print(f"\nTidak konvergen setelah {max_iter} iterasi")
    return x_new, y_new, max_iter, iteration_data


# PROGRAM UTAMA
if __name__ == "__main__":
    # Parameter
    x0 = 1.5
    y0 = 3.5
    epsilon = 0.000001
    
    print("="*70)
    print("PENYELESAIAN SISTEM PERSAMAAN NONLINEAR")
    print(f"f1(x,y) = x² + xy - 10 = 0")
    print(f"f2(x,y) = y + 3xy² - 57 = 0")
    print(f"\nTebakan awal: x0 = {x0}, y0 = {y0}")
    print(f"Toleransi: ε = {epsilon}")
    print(f"NIMx = 1 → Kombinasi: g1A dan g2B")
    print("="*70)
    
    # Jalankan semua metode
    results = {}
    
    # 1. Jacobi
    x_jacobi, y_jacobi, iter_jacobi, data_jacobi = jacobi_method(x0, y0, epsilon)
    results['Jacobi'] = {'x': x_jacobi, 'y': y_jacobi, 'iter': iter_jacobi}
    
    # 2. Gauss-Seidel
    x_seidel, y_seidel, iter_seidel, data_seidel = seidel_method(x0, y0, epsilon)
    results['Seidel'] = {'x': x_seidel, 'y': y_seidel, 'iter': iter_seidel}
    
    # 3. Newton-Raphson
    x_newton, y_newton, iter_newton, data_newton = newton_raphson_method(x0, y0, epsilon)
    results['Newton-Raphson'] = {'x': x_newton, 'y': y_newton, 'iter': iter_newton}
    
    # 4. Secant
    x_secant, y_secant, iter_secant, data_secant = secant_method(x0, y0, epsilon)
    results['Secant'] = {'x': x_secant, 'y': y_secant, 'iter': iter_secant}
    
    # ========================================
    # RINGKASAN HASIL
    # ========================================
    print("\n" + "="*70)
    print("RINGKASAN HASIL")
    print("="*70)
    print(f"{'Metode':<20} {'x':<15} {'y':<15} {'Iterasi':<10}")
    print("-"*70)
    
    for method, result in results.items():
      x_val = result.get('x')
      y_val = result.get('y')
      iter_val = result.get('iter')

      # kalau gagal konvergen (x atau y None)
      if x_val is None or y_val is None:
         print(f"{method:<20} {'Divergen':<15} {'Divergen':<15} {iter_val:<10}")
      else:
         print(f"{method:<20} {x_val:<15.10f} {y_val:<15.10f} {iter_val:<10}")