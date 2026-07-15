```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import time
from tqdm import tqdm

# ==========================================
# 1. 物理常数与核心引擎 (NO 模式)
# ==========================================
DM2_21 = 7.42e-5
# 【NO 模式】大气质量平方差为正值
DM2_31 = 2.515e-3 

E_NU = 1.0
CONV = 1.27
# 【NO 模式】Delta CP 最佳拟合值约为 197 度
DELTA_CP = np.radians(197.0)

# 实验观测值 (NuFIT 5.2) [Theta12, Theta13, Theta23]
EXP_THETA = [33.41, 8.58, 49.1]

# 积分设置
L_MAX = 200000.0   
NUM_STEPS = 1200   
L_GRID = np.linspace(0, L_MAX, NUM_STEPS)

# 预计算相位
PHASES_FIXED = np.zeros((3, NUM_STEPS), dtype=complex)
PHASES_FIXED[0, :] = 1.0
PHASES_FIXED[1, :] = np.exp(-1j * CONV * DM2_21 * L_GRID / E_NU)
PHASES_FIXED[2, :] = np.exp(-1j * CONV * DM2_31 * L_GRID / E_NU)

# Qutrit 算符
omega = np.exp(2j * np.pi / 3)
Z_op = np.diag([1, omega, omega**2])
X_op = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex)
PAULI_TENSOR = np.zeros((9, 3, 3), dtype=complex)
idx = 0
for a in range(3):
    for b in range(3):
        PAULI_TENSOR[idx] = np.linalg.matrix_power(X_op, a) @ np.linalg.matrix_power(Z_op, b)
        idx += 1

# 12 个稳定器初态
basis = np.eye(3, dtype=complex)
w = omega
inv_sqrt3 = 1/np.sqrt(3)
stabilizers = [
    basis[:,0], basis[:,1], basis[:,2],
    inv_sqrt3*(basis[:,0]+basis[:,1]+basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+basis[:,2])
]
STAB_MATRIX = np.array(stabilizers).T 

# ==========================================
# 2. 计算函数
# ==========================================
def calculate_magic_core(t12, t13, t23):
    s12, c12 = np.sin(t12), np.cos(t12)
    s13, c13 = np.sin(t13), np.cos(t13)
    s23, c23 = np.sin(t23), np.cos(t23)
    phase = np.exp(1j * DELTA_CP)
    conj_phase = np.conj(phase)
    
    # 构造 PMNS 矩阵
    U = np.array([
        [c12*c13,                s12*c13,                 s13*conj_phase],
        [-s12*c23 - c12*s23*s13*phase, c12*c23 - s12*s23*s13*phase, s23*c13],
        [s12*s23 - c12*c23*s13*phase, -c12*s23 - s12*c23*s13*phase, c23*c13]
    ], dtype=complex)
    
    psi_m0 = U.conj().T @ STAB_MATRIX 
    psi_traj_m = psi_m0[:, :, np.newaxis] * PHASES_FIXED[:, np.newaxis, :]
    psi_traj_f = np.einsum('ij, jkn -> ikn', U, psi_traj_m)
    
    expectations = np.einsum('vkn, puv, ukn -> pkn', np.conj(psi_traj_f), PAULI_TENSOR, psi_traj_f)
    sum_p4 = np.sum(np.abs(expectations)**4, axis=0) 
    magics = -np.log(np.maximum(sum_p4/3.0, 1e-15)) / np.log(3.0)
    return np.mean(magics)

def objective_wrapper(params):
    return -calculate_magic_core(params[0], params[1], params[2])

# ==========================================
# 3. 执行块
# ==========================================
if __name__ == "__main__":
    MAX_ITER = 40
    print("🚀 开始全局搜索 (NO 模式, 约束 Theta12 <= 45°)...")
    print(f"参数设置: Delta_m2_31={DM2_31:.2e}, Delta_CP={np.degrees(DELTA_CP):.1f}°")
    
    # 【核心修改】定义边界约束
    # 索引0对应Theta12: 限制在 [0, pi/4] 即 [0, 45度]
    # 索引1,2对应Theta13,23: 限制在 [0, pi/2] 即 [0, 90度]
    BOUNDS = [(0, np.pi/4), (0, np.pi/2), (0, np.pi/2)]
    
    pbar = tqdm(total=MAX_ITER, desc="寻优进度")
    
    def cb(xk, convergence=None):
        pbar.update(1)
        m = calculate_magic_core(xk[0], xk[1], xk[2])
        pbar.set_postfix({"Max Magic": f"{m:.5f}"})

    start = time.time()
    res = differential_evolution(
        objective_wrapper,
        bounds=BOUNDS, # 应用约束边界
        maxiter=MAX_ITER,
        popsize=15,
        callback=cb,
        polish=True
    )
    pbar.close()

    opt = np.degrees(res.x)
    max_magic = -res.fun
    
    # 计算实验值的 Magic
    exp_rad = np.radians(EXP_THETA)
    exp_magic = calculate_magic_core(exp_rad[0], exp_rad[1], exp_rad[2])

    print(f"\n✅ 计算完成！耗时: {time.time()-start:.1f}s")
    print(f"--- 结果统计 ---")
    print(f"{'Parameter':<15} | {'Theory Max':<15} | {'Experiment':<15}")
    print("-" * 50)
    print(f"{'Theta 12':<15} | {opt[0]:.4f}°       | {EXP_THETA[0]:.4f}°")
    print(f"{'Theta 13':<15} | {opt[1]:.4f}°       | {EXP_THETA[1]:.4f}°")
    print(f"{'Theta 23':<15} | {opt[2]:.4f}°       | {EXP_THETA[2]:.4f}°")
    print("-" * 50)
    print(f"{'Magic Value':<15} | {max_magic:.6f}        | {exp_magic:.6f}")
    print(f"实验值是理论最大值的: {exp_magic/max_magic:.2%}")

    # ==========================================
    # 4. 生成截面图
    # ==========================================
    print("\n📊 正在生成景观图 (全景扫描 0-90°)...")
    res_grid = 40
    # 绘图时依然扫描到 90 度以展示完整景观，但红星会被约束在左侧
    axis = np.linspace(0, 90, res_grid)
    X, Y = np.meshgrid(axis, axis)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plane 1: 12-13 (固定 23)
    Z1 = np.array([[calculate_magic_core(np.radians(t12), np.radians(t13), res.x[2]) 
                    for t12 in axis] for t13 in axis])
    # Plane 2: 12-23 (固定 13)
    Z2 = np.array([[calculate_magic_core(np.radians(t12), res.x[1], np.radians(t23)) 
                    for t12 in axis] for t23 in axis])
    # Plane 3: 13-23 (固定 12)
    Z3 = np.array([[calculate_magic_core(res.x[0], np.radians(t13), np.radians(t23)) 
                    for t13 in axis] for t23 in axis])

    plots = [
        (Z1, "Theta 12", "Theta 13", opt[0], opt[1], EXP_THETA[0], EXP_THETA[1]), 
        (Z2, "Theta 12", "Theta 23", opt[0], opt[2], EXP_THETA[0], EXP_THETA[2]), 
        (Z3, "Theta 13", "Theta 23", opt[1], opt[2], EXP_THETA[1], EXP_THETA[2])
    ]
    
    for i, (zi, xl, yl, px, py, ex, ey) in enumerate(plots):
        cp = axes[i].contourf(X, Y, zi, levels=40, cmap='magma')
        fig.colorbar(cp, ax=axes[i], label='Average Magic')
        
        # 标记理论最大值
        axes[i].scatter(px, py, color='cyan', marker='*', s=250, 
                        edgecolors='white', linewidth=1.5, label='Theory Max', zorder=10)
        
        # 标记实验值
        axes[i].scatter(ex, ey, color='white', marker='X', s=120, 
                        edgecolors='black', linewidth=1.5, label='Experiment', zorder=10)
        
        # 【新增】画出 Theta12 = 45度的边界线
        if xl == "Theta 12":
            axes[i].axvline(45, color='white', linestyle='--', alpha=0.6, label='Constraint 45°')
        if yl == "Theta 12":
            axes[i].axhline(45, color='white', linestyle='--', alpha=0.6, label='Constraint 45°')

        axes[i].set_xlabel(xl + " (deg)")
        axes[i].set_ylabel(yl + " (deg)")
        axes[i].set_title(f"Plane {xl}-{yl}")
        
        if i == 0:
            axes[i].legend(loc='upper right', framealpha=0.9)

    plt.suptitle(f"NO Magic Landscape (Theta12 <= 45° Constraint)\nExp vs Theory", fontsize=14)
    plt.tight_layout()
    plt.show()
```


```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import time
from tqdm import tqdm

# ==========================================
# 1. 物理常数与核心引擎 (IO 模式)
# ==========================================
DM2_21 = 7.42e-5

# IO 模式: 大气质量平方差为负值
DM2_31 = -2.49e-3 

E_NU = 1.0
CONV = 1.27

# IO 模式: Delta CP 最佳拟合值约为 286 度
DELTA_CP = np.radians(286.0)

# 实验观测值 (NuFIT 5.2 / PDG) [Theta12, Theta13, Theta23]
EXP_THETA = [33.41, 8.58, 49.1]

# 积分设置
L_MAX = 200000.0   
NUM_STEPS = 1200   
L_GRID = np.linspace(0, L_MAX, NUM_STEPS)

# 预计算相位
PHASES_FIXED = np.zeros((3, NUM_STEPS), dtype=complex)
PHASES_FIXED[0, :] = 1.0
PHASES_FIXED[1, :] = np.exp(-1j * CONV * DM2_21 * L_GRID / E_NU)
PHASES_FIXED[2, :] = np.exp(-1j * CONV * DM2_31 * L_GRID / E_NU)

# Qutrit 算符
omega = np.exp(2j * np.pi / 3)
Z_op = np.diag([1, omega, omega**2])
X_op = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex)
PAULI_TENSOR = np.zeros((9, 3, 3), dtype=complex)
idx = 0
for a in range(3):
    for b in range(3):
        PAULI_TENSOR[idx] = np.linalg.matrix_power(X_op, a) @ np.linalg.matrix_power(Z_op, b)
        idx += 1

# 12 个稳定器初态
basis = np.eye(3, dtype=complex)
w = omega
inv_sqrt3 = 1/np.sqrt(3)
stabilizers = [
    basis[:,0], basis[:,1], basis[:,2],
    inv_sqrt3*(basis[:,0]+basis[:,1]+basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+basis[:,1]+w**2*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w*basis[:,1]+w*basis[:,2]),
    inv_sqrt3*(basis[:,0]+w**2*basis[:,1]+basis[:,2])
]
STAB_MATRIX = np.array(stabilizers).T 

# ==========================================
# 2. 计算函数
# ==========================================
def calculate_magic_core(t12, t13, t23):
    s12, c12 = np.sin(t12), np.cos(t12)
    s13, c13 = np.sin(t13), np.cos(t13)
    s23, c23 = np.sin(t23), np.cos(t23)
    phase = np.exp(1j * DELTA_CP)
    conj_phase = np.conj(phase)
    
    # 构造 PMNS 矩阵
    U = np.array([
        [c12*c13,                s12*c13,                 s13*conj_phase],
        [-s12*c23 - c12*s23*s13*phase, c12*c23 - s12*s23*s13*phase, s23*c13],
        [s12*s23 - c12*c23*s13*phase, -c12*s23 - s12*c23*s13*phase, c23*c13]
    ], dtype=complex)
    
    psi_m0 = U.conj().T @ STAB_MATRIX 
    psi_traj_m = psi_m0[:, :, np.newaxis] * PHASES_FIXED[:, np.newaxis, :]
    psi_traj_f = np.einsum('ij, jkn -> ikn', U, psi_traj_m)
    
    expectations = np.einsum('vkn, puv, ukn -> pkn', np.conj(psi_traj_f), PAULI_TENSOR, psi_traj_f)
    sum_p4 = np.sum(np.abs(expectations)**4, axis=0) 
    magics = -np.log(np.maximum(sum_p4/3.0, 1e-15)) / np.log(3.0)
    return np.mean(magics)

def objective_wrapper(params):
    return -calculate_magic_core(params[0], params[1], params[2])

# ==========================================
# 3. 执行块
# ==========================================
if __name__ == "__main__":
    MAX_ITER = 40
    print("🚀 开始全局搜索 (IO 模式)...")
    print(f"参数设置: Delta_m2_31={DM2_31}, Delta_CP={np.degrees(DELTA_CP):.1f}°")
    print("映射关系: [0]->Theta12, [1]->Theta13, [2]->Theta23")
    
    pbar = tqdm(total=MAX_ITER, desc="寻优进度")
    
    def cb(xk, convergence=None):
        pbar.update(1)
        m = calculate_magic_core(xk[0], xk[1], xk[2])
        pbar.set_postfix({"Max Magic": f"{m:.5f}"})

    start = time.time()
    res = differential_evolution(
        objective_wrapper,
        bounds=[(0, np.pi/2)]*3,
        maxiter=MAX_ITER,
        popsize=15,
        callback=cb,
        polish=True
    )
    pbar.close()

    opt = np.degrees(res.x)
    max_magic = -res.fun
    
    # 计算实验值的 Magic
    exp_rad = np.radians(EXP_THETA)
    exp_magic = calculate_magic_core(exp_rad[0], exp_rad[1], exp_rad[2])

    print(f"\n✅ IO模式计算完成！耗时: {time.time()-start:.1f}s")
    print(f"--- 结果统计 ---")
    print(f"{'Parameter':<15} | {'Theory Max':<15} | {'Experiment':<15}")
    print("-" * 50)
    print(f"{'Theta 12':<15} | {opt[0]:.4f}°       | {EXP_THETA[0]:.4f}°")
    print(f"{'Theta 13':<15} | {opt[1]:.4f}°       | {EXP_THETA[1]:.4f}°")
    print(f"{'Theta 23':<15} | {opt[2]:.4f}°       | {EXP_THETA[2]:.4f}°")
    print("-" * 50)
    print(f"{'Magic Value':<15} | {max_magic:.6f}        | {exp_magic:.6f}")
    print(f"实验值是理论最大值的: {exp_magic/max_magic:.2%}")

    # ==========================================
    # 4. 生成截面图 (包含实验值)
    # ==========================================
    print("\n📊 正在生成景观图...")
    res_grid = 40
    axis = np.linspace(0, 90, res_grid)
    X, Y = np.meshgrid(axis, axis)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plane 1: 12-13 (固定 23)
    Z1 = np.array([[calculate_magic_core(np.radians(t12), np.radians(t13), res.x[2]) 
                    for t12 in axis] for t13 in axis])
    # Plane 2: 12-23 (固定 13)
    Z2 = np.array([[calculate_magic_core(np.radians(t12), res.x[1], np.radians(t23)) 
                    for t12 in axis] for t23 in axis])
    # Plane 3: 13-23 (固定 12)
    Z3 = np.array([[calculate_magic_core(res.x[0], np.radians(t13), np.radians(t23)) 
                    for t13 in axis] for t23 in axis])

    # 列表包含: [Z数据, X轴名, Y轴名, 理论X, 理论Y, 实验X, 实验Y]
    plots = [
        (Z1, "Theta 12", "Theta 13", opt[0], opt[1], EXP_THETA[0], EXP_THETA[1]), 
        (Z2, "Theta 12", "Theta 23", opt[0], opt[2], EXP_THETA[0], EXP_THETA[2]), 
        (Z3, "Theta 13", "Theta 23", opt[1], opt[2], EXP_THETA[1], EXP_THETA[2])
    ]
    
    for i, (zi, xl, yl, px, py, ex, ey) in enumerate(plots):
        cp = axes[i].contourf(X, Y, zi, levels=40, cmap='magma')
        fig.colorbar(cp, ax=axes[i], label='Average Magic')
        
        # 标记理论最大值
        axes[i].scatter(px, py, color='cyan', marker='*', s=250, 
                        edgecolors='white', linewidth=1.5, label='Theory Max', zorder=10)
        
        # 标记实验值
        axes[i].scatter(ex, ey, color='white', marker='X', s=120, 
                        edgecolors='black', linewidth=1.5, label='Experiment', zorder=10)
        
        axes[i].set_xlabel(xl + " (deg)")
        axes[i].set_ylabel(yl + " (deg)")
        axes[i].set_title(f"Plane {xl}-{yl}")
        
        if i == 0: # 只在第一张图显示图例，避免拥挤
            axes[i].legend(loc='upper right', framealpha=0.9)

    plt.suptitle(f"IO Magic Landscape ($\\delta_{{CP}}={np.degrees(DELTA_CP):.0f}^\\circ$)\nExp vs Theory", fontsize=14)
    plt.tight_layout()
    plt.show()
```
