import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy import stats

# 1. Tính tính duy nhất trung bình từ một mảng các chỉ số cột (phi)
@njit
def get_avg_uniqueness_numba(indM, phi, num_bars, col_sums):
    c = np.zeros(num_bars, dtype=np.float64)
    n = len(phi)
    for k in range(n):
        col = phi[k]
        for r in range(num_bars):
            c[r] += indM[r, col]

    total_avg_u = 0.0
    for k in range(n):
        col = phi[k]
        u_sum = 0.0
        for r in range(num_bars):
            if indM[r, col] > 0.0:
                u_sum += 1.0 / c[r]
        total_avg_u += u_sum / col_sums[col]

    return total_avg_u / n

# 2. Thuật toán Sequential Bootstrap tối ưu (cập nhật vector c tăng dần)
@njit
def seq_bootstrap_numba(indM, num_bars, num_obs, col_sums):
    c = np.zeros(num_bars, dtype=np.float64)
    phi = np.empty(num_obs, dtype=np.int32)
    probs = np.empty(num_obs, dtype=np.float64)

    for step in range(num_obs):
        prob_sum = 0.0
        for j in range(num_obs):
            u_sum = 0.0
            for r in range(num_bars):
                if indM[r, j] > 0.0:
                    u_sum += 1.0 / (c[r] + 1.0)
            avg_u = u_sum / col_sums[j]
            probs[j] = avg_u
            prob_sum += avg_u

        # Rút ngẫu nhiên theo phân phối xác suất probs (Inverse Transform Sampling)
        r_val = np.random.random() * prob_sum
        cum = 0.0
        chosen = num_obs - 1
        for j in range(num_obs):
            cum += probs[j]
            if r_val <= cum:
                chosen = j
                break

        phi[step] = chosen
        for r in range(num_bars):
            c[r] += indM[r, chosen]

    return phi

# 3. Vòng lặp Monte Carlo chạy song song đa luồng bằng prange
@njit(parallel=True)
def run_mc_numba(num_obs=10, num_bars=100, max_h=5, num_iters=1_000_000):
    std_u_arr = np.empty(num_iters, dtype=np.float64)
    seq_u_arr = np.empty(num_iters, dtype=np.float64)
    total_bars = num_bars + max_h  # Đảm bảo không bị tràn chỉ số khi ix + h

    for it in prange(num_iters):
        indM = np.zeros((total_bars, num_obs), dtype=np.float64)
        col_sums = np.empty(num_obs, dtype=np.float64)

        # Sinh ngẫu nhiên t1 và dựng thẳng ma trận indM (tương đương Snippet 4.7)
        for i in range(num_obs):
            t0 = np.random.randint(0, num_bars)
            t1 = t0 + np.random.randint(1, max_h)  # độ dài h thuộc [1, max_h - 1]
            for r in range(t0, t1 + 1):
                indM[r, i] = 1.0
            col_sums[i] = float(t1 - t0 + 1)

        # Standard Bootstrap
        phi_std = np.empty(num_obs, dtype=np.int32)
        for i in range(num_obs):
            phi_std[i] = np.random.randint(0, num_obs)
        std_u_arr[it] = get_avg_uniqueness_numba(indM, phi_std, total_bars, col_sums)

        # Sequential Bootstrap
        phi_seq = seq_bootstrap_numba(indM, total_bars, num_obs, col_sums)
        seq_u_arr[it] = get_avg_uniqueness_numba(indM, phi_seq, total_bars, col_sums)

    return std_u_arr, seq_u_arr

# --- CHẠY THỬ NGHIỆM ---
if __name__ == "__main__":
    NUM_OBS = 10
    NUM_BARS = 100
    MAX_H = 5
    NUM_ITERS = 1_000_000  # 1E6 vòng lặp như trong sách

    # Warm-up nhỏ để Numba biên dịch trước (chỉ tốn ~1s)
    _ = run_mc_numba(NUM_OBS, NUM_BARS, MAX_H, 10)

    start = time.time()
    std_u, seq_u = run_mc_numba(NUM_OBS, NUM_BARS, MAX_H, NUM_ITERS)
    elapsed = time.time() - start

    print(f"Hoàn thành {NUM_ITERS:,} vòng lặp trong {elapsed:.2f} giây!\n")

    df = pd.DataFrame({'stdU': std_u, 'seqU': seq_u})
    print(df.describe())

    # Kiểm định ANOVA (như trong sách)
    f_stat, p_val = stats.f_oneway(std_u, seq_u)
    print(f"\nANOVA: F-statistic = {f_stat:.2f}, p-value = {p_val:.2e}")

    # Vẽ biểu đồ Histogram (tái tạo Hình 4.2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    axes[0].hist(std_u, bins=30, density=True, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].set_title(f'Standard Bootstrap\n(Median: {np.median(std_u):.3f})')
    axes[0].set_xlabel('Average Uniqueness')
    axes[0].set_ylabel('Density')

    axes[1].hist(seq_u, bins=30, density=True, color='darkorange', edgecolor='black', alpha=0.7)
    axes[1].set_title(f'Sequential Bootstrap\n(Median: {np.median(seq_u):.3f})')
    axes[1].set_xlabel('Average Uniqueness')

    plt.tight_layout()
    plt.show()