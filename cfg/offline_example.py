# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Qianyv-Li8262
"""
离线渲染配置文件(示例)
复制为 cfg/offline.py 并修改为你自己的参数,该文件已被 .gitignore 忽略。
"""

import numpy as np

# ========== 分辨率 ==========
w, h = 4096, 2160

# ========== CUDA 线程块 ==========
block_x, block_y = 32, 8

# ========== 传感器像素间距 (mm) ==========
# physwidth = w * PIXEL_PITCH, physheight = h * PIXEL_PITCH
PIXEL_PITCH = 0.002

# ========== 相机位置 ==========
cam_pos_init = np.array([21.81, -77.54, 14.45], dtype=np.float32)

# ========== 相机朝向 ==========
cam_yaw   = -11.49
cam_pitch = -0.38
cam_roll  = -0.2

# ========== 焦距 ==========
focal_length = 6

# CUDA Kerr 只追踪外视界以外的光线，开启时优先于施瓦西积分器。
# 盘沿负 φ 旋转，负自旋顺行，正自旋逆行。散射表须匹配自旋。
USE_KERR = False
KERR_A = -0.99  # [-1, 1]，正向沿 +z

# ========== 光线步进 ==========
step    = 0.02   # 步长
maxstep = 32000 if USE_KERR else 4000

# ========== 超采样 ==========
SSAA_COUNT = 256  # 每像素采样数

# ========== 模拟时间 ==========
start_t      = 20.5   # 起始坐标时
total_frames = 1      # 总帧数
d_tau        = 0.1    # render_single: 每帧相机固有时间间隔；坐标时由自由落体同步推进

# ========== 相机初速 (beta=v/c，依次沿相机前/右/上方向) ==========
# render_single 从 cam_pos_init 以此初速自由落体；全为0表示从静止释放。
vx, vy, vz = 0.1574, 0.5873, 0

# ========== 文件路径(相对于项目根目录) ==========
skybox_path         = 'assets/starmap_random_2020_16k.exr'
prebaked_disk_path  = 'cache/kerr/disk_native34_coefficients.npy' if USE_KERR else 'cache/disk_native34_coefficients.npy'
# 用 python tools/prebake_disk_noise_npgs.py 生成旧厚云团后，可切换为
# 同时设置 DISK_COEFFICIENTS=False、OPACITY_CHANGE=True
# prebaked_disk_path = 'cache/prebaked_disk_clouds.npy'
color_lut_path      = 'cache/color_lut2.npy'
kernel_path         = 'krnls/disk.cu'
bloom_kernel_path   = 'krnls/bloom.cu'
output_dir          = 'output_frames'

# ========== 编译开关 ==========
# CUDA 默认用 Verlet，沿用 RK2 的盘内步长。两项都关时用 RK2。
# USE_RK4 优先，保留原来的 5 倍步长。CPU 忽略 USE_VERLET。
USE_VERLET        = True
USE_RK4           = False
NO_DEPTH_JITTER   = True
RAND_SAMP_DISK    = True
NO_BKGD_DOPPLER   = False
PHOTON_RING_OPT = False  # 缩小光子球附近的积分步长
ACCRE_DISK_DOPPLER_FOLLOW_BKGD = False  # 吸积盘使用与背景相同的 RGB 频移方法
OPACITY_CHANGE    = False  # 旧材质选项；DISK_COEFFICIENTS=True 时由新缓存直接提供消光
USE_ACES          = True
NOT_USE_S_CURVE   = False
BLOOM_THRESHOLD   = 7.0

# 3+4+5消光 + main温度扰动；修改 cfg/disk_material.json 后重新烘焙
DISK_COEFFICIENTS = True
SKYBOX_SCALE = 330.0  # 原离线星空曝光33的10倍

# 可选 GPU 双纹理循环；B 用 tools/prebake_native34.py --seed 2718281 单独生成。
# 必须在此处设置周期。时间使用 M=c=1 下的坐标时，reference 是纹理年龄。
DISK_LOOP_PERIOD = 0.0  # 0 关闭；试验值 40，此时每层年龄在 reference±20 间变化
DISK_LOOP_REFERENCE_TIME = 20.0
DISK_LOOP_EPOCH = 0.0  # A 在发光时刻 epoch 达到最大权重；B 错开半周期
DISK_LOOP_TEXTURE_B = 'cache/kerr/disk_native34_b.npy' if USE_KERR else 'cache/disk_native34_b.npy'
CAMERA_MOTION = 'free_fall'  # 壁纸改为 static，并设置 vx=vy=vz=0

# Offline GPU scattering. Keep the path when toggling OPEN_SCATTER.
OPEN_SCATTER = False
SCATTER_TABLE = None
