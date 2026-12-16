# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Qianyv-Li8262
'''
This script is only for finding a good position to make pictures.
I don't know the way to do temporal antialiasing(I'm a noob!)when the disk is moving so I give up real-time rendering and turned to offline rendering.
'''

import argparse

parser = argparse.ArgumentParser(description='Real-time CUDA/OpenGL black hole preview')
parser.add_argument('--scatter', action='store_true', help='Load SCATTER_TABLE from cfg/offline.py')
args = parser.parse_args()

import numpy as np
import cupy as cp
import cv2
import time
from helpers.cuda_tex import *
from scatter_table import configured_table
from helpers.disk_cache import load_disk_cache, disk_half_extent, validate_disk_loop_pair
from helpers.skybox import read_skybox_bgr
import glfw
import os, sys
from helpers.zero_copy_window import ZeroCopyWindow
from cfg import offline as cfg

if args.scatter and not getattr(cfg, 'SCATTER_TABLE', None):
    parser.error('--scatter requires SCATTER_TABLE in cfg/offline.py')

base_path = os.path.dirname(os.path.abspath(__file__))
disk_a_path = os.path.join(base_path, cfg.prebaked_disk_path)
loop_period = float(cfg.DISK_LOOP_PERIOD)
loop_reference_time = float(getattr(cfg, 'DISK_LOOP_REFERENCE_TIME', 20.0))
loop_epoch = float(getattr(cfg, 'DISK_LOOP_EPOCH', 0.0))
if not np.isfinite([loop_period, loop_reference_time, loop_epoch]).all() or loop_period < 0:
    raise ValueError('Disk loop times must be finite and period must be nonnegative (0 disables loop)')
disk_loop = loop_period > 0
disk_coefficients = bool(getattr(cfg, 'DISK_COEFFICIENTS', False))
if disk_loop:
    if not disk_coefficients:
        raise ValueError('Disk loop requires DISK_COEFFICIENTS=True')
    disk_b_config = getattr(cfg, 'DISK_LOOP_TEXTURE_B', None)
    if not disk_b_config:
        raise ValueError('Set DISK_LOOP_TEXTURE_B to a separately baked coefficient texture')
    disk_b_path = os.path.join(base_path, disk_b_config)
    disk_extent = validate_disk_loop_pair(disk_a_path, disk_b_path)
else:
    disk_extent = disk_half_extent(disk_a_path)

img_file_path = os.path.join(base_path, cfg.skybox_path)
img_bgr = read_skybox_bgr(img_file_path)

if img_bgr is None:
    raise SystemExit(f'错误：无法加载天空盒 {img_file_path}')

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)*float(getattr(cfg, 'SKYBOX_SCALE', 330.0))
img_float = cp.asarray(img_rgb.astype(np.float32))
del img_rgb
img_rgba = cp.zeros((*img_float.shape[:2], 4), dtype=cp.float16)
img_rgba[:, :, :3] = img_float
tex_handle = create_texture_array_2d(img_rgba, 4, (1, 1, 1, 1), True)
# The texture owns its CUDA array; release staging buffers before loading A/B.
del img_bgr, img_float, img_rgba
cp.get_default_memory_pool().free_all_blocks()

print('正在加载预烘焙吸积盘纹理...')
prebaked_data = load_disk_cache(disk_a_path, coefficients=disk_coefficients)
disk_dtype = cp.float32 if disk_coefficients else cp.float16
tex_prebaked = create_texture_array_3d(cp.asarray(prebaked_data, dtype=disk_dtype),
                                       4, (0, 0, 1, 1, 1), is_half=not disk_coefficients)
del prebaked_data
if disk_loop:
    prebaked_b = load_disk_cache(disk_b_path, coefficients=True)
    tex_prebaked_b = create_texture_array_3d(cp.asarray(prebaked_b, dtype=cp.float32),
                                           4, (0, 0, 1, 1, 1), is_half=False)
    del prebaked_b
    print(f'  A/B loop ready: period={loop_period:g} M, reference={loop_reference_time:g} M, epoch={loop_epoch:g} M')
cp.get_default_memory_pool().free_all_blocks()

colorlut_file_path = os.path.join(base_path, cfg.color_lut_path)
lut_color = cp.load(colorlut_file_path).astype(cp.float16)

lut_rgba = cp.zeros((*lut_color.shape[:2], 4), dtype=cp.float16)
lut_rgba[:, :, :3] = lut_color
tex_handle_color = create_texture_array_2d(lut_rgba, 4, (1, 1, 1, 1), True)

print('正在编译 CUDA kernel...')
kernel_path = os.path.join(base_path, "krnls", "disk.cu")
# kernel_path = os.path.join(base_path, "glm_wish_coding_try1.cu")
with open(kernel_path, "r", encoding="utf-8") as f:
    cuda_source = f.read()

include_dir = os.path.dirname(os.path.abspath(kernel_path)) 
compile_opts = [f'-DDISK_HALF_EXTENT={disk_extent}f', '-use_fast_math',
                f'-I{os.path.join(base_path, "krnls")}', '-lineinfo',
                '-DNO_DEPTH_JITTER', '-DRAND_SAMP_DISK']
if getattr(cfg, 'USE_KERR', False):
    spin = float(cfg.KERR_A)
    if not -1 <= spin <= 1:
        raise ValueError('KERR_A must be in [-1, 1]')
    compile_opts.extend(('-DUSE_KERR', f'-DKERR_A=({spin}f)'))
elif cfg.USE_RK4:
    compile_opts.append('-DUSE_RK4')
elif getattr(cfg, 'USE_VERLET', True):
    compile_opts.append('-DUSE_VERLET')
if disk_coefficients:
    compile_opts.append('-DDISK_COEFFICIENTS')
if getattr(cfg, 'OPACITY_CHANGE', False):
    compile_opts.append('-DOPACITY_CHANGE')
if getattr(cfg, 'PHOTON_RING_OPT', False):
    compile_opts.append('-DPHOTON_RING_OPT')
if getattr(cfg, 'ACCRE_DISK_DOPPLER_FOLLOW_BKGD', False):
    compile_opts.append('-DACCRE_DISK_DOPPLER_FOLLOW_BKGD')
if disk_loop:
    compile_opts.append('-DDISK_LOOP')
scatter_table = configured_table(cfg, enabled=args.scatter)
if scatter_table:
    compile_opts.extend(scatter_table.options)
module = cp.RawModule(code=cuda_source, options=tuple(compile_opts))
trace_rays_kernel = module.get_function("blackholekernel")

bloom_path = os.path.join(base_path, "krnls", "bloom.cu")
with open(bloom_path, "r", encoding="utf-8") as f:
    bloom_source = f.read()
# bloom_module = cp.RawModule(code=bloom_source, options=('-use_fast_math',f'-I{os.path.join(base_path, "krnls")}',))
# 编译开关: -DUSE_ACES 切换色调映射, -DUSE_S_CURVE 切换S曲线对比度
bloom_module = cp.RawModule(code=bloom_source, options=('-use_fast_math',f'-I{os.path.join(base_path, "krnls")}','-DUSE_ACES',))
gaussH = bloom_module.get_function("gaussianBlurH")
gaussW = bloom_module.get_function("gaussianBlurW")
bloom = bloom_module.get_function("compositeBloom")
bright = bloom_module.get_function("extractBright")
downsample2x = bloom_module.get_function("downsample2x")

# 超参数与窗口初始化
w = 1600
h = round(w * cfg.h / cfg.w)
# Keep the offline sensor size/FOV at the smaller interactive resolution.
physwidth = float(cfg.w * cfg.PIXEL_PITCH)
physheight = float(cfg.h * cfg.PIXEL_PITCH)

cam_pos = np.array(cfg.cam_pos_init, dtype=np.float32, copy=True)


cam_yaw, cam_pitch, cam_roll = float(cfg.cam_yaw), float(cfg.cam_pitch), float(cfg.cam_roll)
focal_length = float(cfg.focal_length)

move_speed = 0.05
turn_speed = 0.01
focus_speed = 1.02
jitnum = 1

window = ZeroCopyWindow(w, h, 'Real-time Viewfinder')

# ==================== [静态缓冲区配置与 Union 纹理创建] ====================
# 1. 核心光追输出缓冲区 (Surface)
frame_intermediate_result = cp.empty((h, w, 4), dtype=cp.float32)
frame_inter_tex, frame_inter_surf = create_texture_surface_union_2d(frame_intermediate_result, 4, (1, 1, 0, 1))

# 2. 高亮区域缓冲区
bright_buf = cp.zeros((h, w, 4), dtype=cp.float32)
bright_buf_tex, bright_buf_surf = create_texture_surface_union_2d(bright_buf, 4, (1, 1, 0, 1))

target_size = 8
num_levels = int(np.round(np.log2(min(w, h) / target_size)))
num_levels = max(1, num_levels)
# blur_scale = (np.float32(w / 4096.0) - 1) * 1.5 + 1
blur_scale=1

down_texs = []
down_surfs = []
down_resolutions = []
curr_w, curr_h = w, h
for i in range(num_levels):
    curr_w = max(1, curr_w // 2)
    curr_h = max(1, curr_h // 2)
    buf = cp.zeros((curr_h, curr_w, 4), dtype=cp.float32)
    buf_tex, buf_surf = create_texture_surface_union_2d(buf, 4, (1, 1, 1, 1))
    down_resolutions.append((curr_w, curr_h))
    down_texs.append(buf_tex)
    down_surfs.append(buf_surf)

tmp_texs = []
tmp_surfs = []
for i in range(num_levels):
    curr_w, curr_h = down_resolutions[i]
    tmp_buf = cp.zeros((curr_h, curr_w, 4), dtype=cp.float32)
    t_tex, t_surf = create_texture_surface_union_2d(tmp_buf, 4, (1, 1, 1, 1))
    tmp_texs.append(t_tex)
    tmp_surfs.append(t_surf)

tex_ptrs = [tex.ptr for tex in down_texs]
tex_group = cp.array(tex_ptrs, dtype=cp.uint64)

bloom_threshold = np.float32(getattr(cfg, 'BLOOM_THRESHOLD', 7.0))

block_x, block_y = 32, 8
ray_step, ray_budget = (cfg.step, cfg.maxstep) if getattr(cfg, 'USE_KERR', False) else (0.1, 2000)
grid_x = (w + block_x - 1) // block_x
grid_y = (h + block_y - 1) // block_y

# 【最终输出静态线性缓冲】:1D uint8 数组,与 PBO 完全契合
static_output_buf = cp.empty((h * w * 4), dtype=cp.uint8)

# ==================== [录制直通后处理 CUDA Graph] ====================
print('\n正在录制后处理 CUDA Graph...')
capture_stream = cp.cuda.Stream(non_blocking=True)
with capture_stream:
    capture_stream.begin_capture()

    # 【重要改动】:直接把光追生成的纹理 frame_inter_tex 喂给提取器,摒弃断层的累加器
    bright(
        (grid_x, grid_y), (block_x, block_y),
        (
            cp.uint64(frame_inter_tex.ptr),
            cp.uint64(bright_buf_surf.ptr),
            cp.int32(w), cp.int32(h),
            cp.float32(1.0),
            cp.float32(bloom_threshold)
        )
    )

    prev_tex_ptr = bright_buf_tex.ptr
    for i in range(num_levels):
        out_w, out_h = down_resolutions[i]
        grid_out_x = (out_w + block_x - 1) // block_x
        grid_out_y = (out_h + block_y - 1) // block_y

        downsample2x(
            (grid_out_x, grid_out_y), (block_x, block_y),
            (cp.uint64(prev_tex_ptr), cp.uint64(down_surfs[i].ptr), cp.int32(out_w), cp.int32(out_h))
        )
        gaussH(
            (grid_out_x, grid_out_y), (block_x, block_y),
            (cp.uint64(tmp_surfs[i].ptr), cp.int32(out_w), cp.int32(out_h), cp.uint64(tex_ptrs[i]), cp.float32(blur_scale))
        )
        gaussW(
            (grid_out_x, grid_out_y), (block_x, block_y),
            (cp.uint64(down_surfs[i].ptr), cp.int32(out_w), cp.int32(out_h), cp.uint64(tmp_texs[i].ptr), cp.float32(blur_scale))
        )
        prev_tex_ptr = cp.uint64(tex_ptrs[i])

    # 混合原图 (frame_inter_tex) 与 Bloom,并输出到线性静态缓冲
    bloom(
        (grid_x, grid_y), (block_x, block_y),
        (
            static_output_buf,
            cp.int32(w), cp.int32(h),
            cp.uint64(frame_inter_tex.ptr),
            tex_group,
            cp.int32(num_levels),
            cp.int32(w), cp.int32(h)
        )
    )

    postprocess_graph = capture_stream.end_capture()
print('  后处理 CUDA Graph 录制完成')
# ======================================================================

tot_pixels = w * h
frames = 1
world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

def update_camera_vectors(yaw, pitch, roll):
    fwd_x = np.cos(yaw) * np.cos(pitch)
    fwd_y = np.sin(yaw) * np.cos(pitch)
    fwd_z = np.sin(pitch)
    fwd = np.array([fwd_x, fwd_y, fwd_z], dtype=np.float32)
    fwd /= np.linalg.norm(fwd)
    
    right0 = np.cross(fwd, world_up)
    right_norm = np.linalg.norm(right0)
    right0 = right0 / right_norm if right_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    
    up0 = np.cross(right0, fwd)
    up0 /= np.linalg.norm(up0)
    
    right = right0 * np.cos(roll) + up0 * np.sin(roll)
    up = up0 * np.cos(roll) - right0 * np.sin(roll)
    return fwd, right, up

fwd, right, up = update_camera_vectors(cam_yaw, cam_pitch, cam_roll)

t = float(cfg.start_t)
vx, vy, vz = float(cfg.vx), float(cfg.vy), float(cfg.vz)
# Leave one float32 step below 1 for the kernel's rounded sum of squares.
beta_squared_limit = np.nextafter(np.float32(1), np.float32(0))
velocity_rejected = False
# 创建高效异步的主渲染流
render_stream = cp.cuda.Stream(non_blocking=True)

while not window.should_close():
    camera_moved = False
    fine_move = (glfw.KEY_LEFT_SHIFT in window.key_pressed or
                 glfw.KEY_RIGHT_SHIFT in window.key_pressed)
    current_move_speed = move_speed * (0.1 if fine_move else 1.0)
    
    if glfw.KEY_W in window.key_pressed: cam_pos += fwd * current_move_speed; camera_moved = True
    if glfw.KEY_S in window.key_pressed: cam_pos -= fwd * current_move_speed; camera_moved = True
    if glfw.KEY_D in window.key_pressed: cam_pos += right * current_move_speed; camera_moved = True
    if glfw.KEY_A in window.key_pressed: cam_pos -= right * current_move_speed; camera_moved = True
    if glfw.KEY_UP in window.key_pressed: cam_pos += up * current_move_speed; camera_moved = True
    if glfw.KEY_DOWN in window.key_pressed: cam_pos -= up * current_move_speed; camera_moved = True
    if glfw.KEY_E in window.key_pressed: cam_yaw -= turn_speed; camera_moved = True
    if glfw.KEY_Q in window.key_pressed: cam_yaw += turn_speed; camera_moved = True
    if glfw.KEY_R in window.key_pressed: cam_pitch += turn_speed; camera_moved = True
    if glfw.KEY_F in window.key_pressed: cam_pitch -= turn_speed; camera_moved = True
    if glfw.KEY_Z in window.key_pressed: cam_roll -= turn_speed; camera_moved = True
    if glfw.KEY_C in window.key_pressed: cam_roll += turn_speed; camera_moved = True
    if glfw.KEY_G in window.key_pressed: focal_length /= focus_speed; camera_moved = True
    if glfw.KEY_T in window.key_pressed: focal_length *= focus_speed; camera_moved = True
    if glfw.KEY_I in window.key_pressed: vx+=0.01
    if glfw.KEY_K in window.key_pressed: vx-=0.01
    if glfw.KEY_J in window.key_pressed: vy-=0.01
    if glfw.KEY_L in window.key_pressed: vy+=0.01
    if glfw.KEY_U in window.key_pressed: vz+=0.01
    if glfw.KEY_N in window.key_pressed: vz-=0.01
    if glfw.KEY_1 in window.key_pressed: vx=0
    if glfw.KEY_2 in window.key_pressed: vy=0
    if glfw.KEY_3 in window.key_pressed: vz=0

    if camera_moved:
        frames = 1
        cam_pitch = np.clip(cam_pitch, -np.pi/2 + 0.001, np.pi/2 - 0.001)
        fwd, right, up = update_camera_vectors(cam_yaw, cam_pitch, cam_roll)

    speed_squared = vx*vx + vy*vy + vz*vz
    velocity_valid = speed_squared < 1.0
    if velocity_valid:
        beta = np.array((vx, vy, vz), dtype=np.float32)
        velocity_valid = np.dot(beta, beta) < beta_squared_limit

    if velocity_valid:
        # 光追写入 Surface，再执行 Bloom 后处理。
        with render_stream:
            kernel_args = (
                cp.uint64(frame_inter_surf.ptr), cp.uint64(tex_handle.ptr), cp.uint64(tex_prebaked.ptr), cp.uint64(tex_handle_color.ptr), cp.float32(t),
                cp.float32(cam_pos[0]), cp.float32(cam_pos[1]), cp.float32(cam_pos[2]),
                cp.float32(fwd[0]), cp.float32(fwd[1]), cp.float32(fwd[2]),
                cp.float32(right[0]), cp.float32(right[1]), cp.float32(right[2]),
                cp.float32(up[0]), cp.float32(up[1]), cp.float32(up[2]),
                *beta,
                cp.int32(w), cp.int32(h),
                cp.float32(physwidth), cp.float32(physheight), cp.float32(focal_length), cp.float32(ray_step), cp.int32(ray_budget), cp.int32(jitnum), cp.int32(frames)
            )
            if disk_loop:
                # Same ABI and retarded-time turnover as the offline renderer.
                kernel_args = kernel_args[:-1] + (
                    cp.uint64(tex_prebaked_b.ptr), cp.float32(loop_period),
                    cp.float32(loop_reference_time), cp.float32(loop_epoch),
                ) + kernel_args[-1:]
            if scatter_table:
                kernel_args = kernel_args[:-1] + scatter_table.args + kernel_args[-1:]
            trace_rays_kernel((grid_x, grid_y), (block_x, block_y), kernel_args)
            postprocess_graph.launch(stream=render_stream)
        render_stream.synchronize()
    elif not velocity_rejected:
        print(f'警告：相机速度超出 CUDA 光追允许的范围（β²={speed_squared:.9g}）。'
              '画面保持全黑，请调低或重置速度。', file=sys.stderr)
    velocity_rejected = not velocity_valid
    
    # 3. 映射 PBO,进行内存级极速复刻
    current_frame_pbo = window.map_pbo()
    
    if velocity_valid:
        current_frame_pbo[:] = static_output_buf
    else:
        current_frame_pbo.fill(0)
        current_frame_pbo[3::4] = 255
        cp.cuda.get_current_stream().synchronize()
    
    # 4. 解除映射并由 OpenGL 画在屏幕上
    window.unmap_and_draw()

    t += 0.5
    frames += 1
    
    if frames % 10 == 0 or camera_moved:
        print(f"CamPos: [{cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f}] | Pitch: {cam_pitch:.3f} | Yaw: {cam_yaw:.3f} | Roll: {cam_roll:.3f} | Focus: {focal_length:.3f} | V_vec: {vx:.2f} {vy:.2f} {vz:.2f}")

window.destroy()
print('Done.')
