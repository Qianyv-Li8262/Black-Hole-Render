# SPDX-License-Identifier: GPL-3.0-or-later
"""Check A/B rendering through the frame-parallel entry point."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

try:
    import cfg.offline  # noqa: F401  (local, Git-ignored settings)
except ModuleNotFoundError as exc:
    if exc.name != 'cfg.offline':
        raise
    # A fresh clone has no cfg/offline.py. These tests patch every setting
    # they rely on, so the tracked example is a sufficient stand-in.
    import cfg.offline_example
    sys.modules['cfg.offline'] = cfg.offline_example
    cfg.offline = cfg.offline_example
import render_hybrid as hybrid

ROOT = Path(__file__).resolve().parents[1]
try:
    GPU_AVAILABLE = hybrid.cp is not None and hybrid.cp.cuda.runtime.getDeviceCount() > 0
except RuntimeError:
    GPU_AVAILABLE = False


class HybridLoopTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'temp').mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=ROOT / 'temp')
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)

    def test_two_workers_assign_frames_once_and_resume_with_loop_metadata(self):
        claims = []
        barrier = threading.Barrier(2)
        def worker(gpu_id, scheduler, time_step, output_dir):
            first = scheduler.claim()
            if first is None:
                return
            barrier.wait(timeout=10)
            frame = first
            while frame is not None:
                claims.append((gpu_id, frame, hybrid.cfg.start_t+(frame-1)*time_step))
                (output_dir / f'frame_{frame:05d}.png').write_bytes(b'rendered')
                scheduler.finish(frame)
                frame = scheduler.claim()
        cuda = MagicMock()
        cuda.cuda.runtime.getDeviceCount.return_value = 2
        with patch.multiple(hybrid.cfg, DISK_LOOP_PERIOD=40., DISK_COEFFICIENTS=True,
                            DISK_LOOP_TEXTURE_B='cache/disk_native34_b.npy',
                            kernel_path='krnls/disk.cu', output_dir=str(self.output),
                            total_frames=6, start_t=7.), \
                patch.object(hybrid, 'cp', cuda), patch.object(hybrid, 'worker', worker), \
                patch.object(sys, 'argv', ['render_hybrid.py', '--gpus', 'all', '--time-step', '.5']):
            self.assertEqual(hybrid.main(), 0)
            self.assertEqual(sorted(frame for _, frame, _ in claims), list(range(1, 7)))
            self.assertEqual({gpu for gpu, _, _ in claims}, {0, 1})
            for _, frame, time in claims:
                self.assertEqual(time, 7+(frame-1)*.5)
            manifest = json.loads(next(self.output.glob('run_*.json')).read_text())
            self.assertTrue(manifest['disk_loop']['enabled'])
            self.assertEqual(manifest['summary']['done'], 6)
            self.assertEqual(hybrid.main(), 0)
            self.assertEqual(len(claims), 6)

    def test_cpu_worker_is_rejected_before_initialization(self):
        with patch.multiple(hybrid.cfg, DISK_LOOP_PERIOD=40., DISK_COEFFICIENTS=True,
                            kernel_path='krnls/disk.cu'), \
                patch.object(hybrid.cfg, 'OPEN_SCATTER', False, create=True), \
                patch.object(sys, 'argv', ['render_hybrid.py', '--use-cpu', '--cpu-cores', '1']):
            with self.assertRaises(SystemExit) as error:
                hybrid.main()
            self.assertEqual(error.exception.code, 2)

    def test_interrupted_png_write_is_not_mistaken_for_a_finished_frame(self):
        path = self.output / 'frame_00001.png'
        image = np.zeros((2, 4, 3), np.uint8)
        def truncated(name, _):
            Path(name).write_bytes(b'half a PNG')
            raise KeyboardInterrupt
        with patch.object(hybrid.cv2, 'imwrite', truncated), self.assertRaises(KeyboardInterrupt):
            hybrid.write_frame(path, image)
        self.assertEqual(hybrid.FrameScheduler(1, self.output, False).summary()['pending'], 1)
        hybrid.write_frame(path, image)
        self.assertEqual(cv2.imread(str(path)).shape, (2, 4, 3))
        self.assertEqual([item.name for item in self.output.iterdir()], ['frame_00001.png'])

    def test_ctrl_c_stops_after_the_current_frame_and_records_it(self):
        started, release, claims = threading.Event(), threading.Event(), []
        def worker(gpu_id, scheduler, time_step, output_dir):
            while (frame := scheduler.claim()) is not None:
                claims.append(frame)
                started.set()
                release.wait(timeout=10)
                scheduler.finish(frame)
        real_join, real_stop = threading.Thread.join, hybrid.FrameScheduler.stop
        def join(thread, timeout=None):
            if not release.is_set():
                self.assertTrue(started.wait(timeout=10))
                raise KeyboardInterrupt
            real_join(thread, timeout)
        def stop(scheduler):
            real_stop(scheduler)
            release.set()
        cuda = MagicMock()
        cuda.cuda.runtime.getDeviceCount.return_value = 1
        with patch.multiple(hybrid.cfg, DISK_LOOP_PERIOD=0., output_dir=str(self.output), total_frames=50), \
                patch.object(hybrid, 'cp', cuda), patch.object(hybrid, 'worker', worker), \
                patch.object(threading.Thread, 'join', join), \
                patch.object(hybrid.FrameScheduler, 'stop', stop), \
                patch.object(sys, 'argv', ['render_hybrid.py', '--time-step', '.5']):
            self.assertEqual(hybrid.main(), 130)
        self.assertEqual(claims, [1])
        manifest = json.loads(next(self.output.glob('run_*.json')).read_text())
        self.assertEqual(manifest['status'], 'interrupted')
        self.assertEqual(manifest['summary'], dict(pending=49, running=0, done=1, failed=0))

    def test_skybox_rejects_png(self):
        sky = self.output / 'sky.png'
        self.assertTrue(cv2.imwrite(str(sky), np.zeros((2, 4, 3), np.uint8)))
        with self.assertRaisesRegex(ValueError, 'OpenEXR'):
            hybrid.read_skybox_bgr(sky)

    @unittest.skipUnless(GPU_AVAILABLE, 'CuPy and CUDA required')
    def test_actual_gpu_renderer_closes_out_of_order_loop_frames_and_falls_back(self):
        import OpenEXR

        sky = self.output / 'sky.exr'
        black = np.zeros((2, 4), np.float32)
        with OpenEXR.File({}, {channel: black for channel in 'RGB'}) as exr:
            exr.write(str(sky))
        lut = self.output / 'color.npy'
        np.save(lut, np.ones((2, 16, 3), np.float32))
        paths = []
        for seed, (name, emission) in enumerate([('a', .04), ('b', .14)]):
            path = self.output / (name+'.npy')
            texture = np.empty((8, 16, 32, 4), np.float32)
            texture[...] = (.02, 4500., emission, 0.)
            np.save(path, texture)
            path.with_suffix('.json').write_text(json.dumps(
                dict(format='native34-coefficients-v1', vertical_half_extent=3.5,
                     settings={'resolution': [8, 16, 32]}, noise_seed=seed,
                     physics_lut_sha256='test-physics', core_profile_sha256='test-core')))
            paths.append(str(path))
        settings = dict(w=16, h=16, block_x=8, block_y=8, skybox_path=str(sky),
                        SKYBOX_SCALE=1., prebaked_disk_path=paths[0], DISK_LOOP_TEXTURE_B=paths[1],
                        color_lut_path=str(lut), DISK_COEFFICIENTS=True, DISK_LOOP_PERIOD=40.,
                        DISK_LOOP_REFERENCE_TIME=20., DISK_LOOP_EPOCH=0., start_t=7., total_frames=3,
                        cam_pos_init=np.array([40., 0., 0.]), cam_yaw=np.pi, cam_pitch=0., cam_roll=0.,
                        vx=0., vy=0., vz=0., PIXEL_PITCH=.0001, focal_length=4., step=.01,
                        maxstep=10000, SSAA_COUNT=2, USE_RK4=False, NO_DEPTH_JITTER=False,
                        RAND_SAMP_DISK=True, NO_BKGD_DOPPLER=True,
                        kernel_path='krnls/disk.cu', bloom_kernel_path='krnls/bloom.cu')
        cp = hybrid.cp
        with patch.multiple(hybrid.cfg, **settings), \
                patch.object(hybrid.cfg, 'OPEN_SCATTER', False, create=True), cp.cuda.Device(0):
            renderer = hybrid.GpuRenderer(0, 20., self.output)
            def render(frame):
                renderer.render_frame(frame)
                hdr = np.empty((16, 16, 4), np.float32)
                renderer.frame_inter_tex.ResDesc.cuArr.copy_to(hdr.reshape(16, 64))
                self.assertTrue(np.isfinite(hdr).all())
                return hdr
            # Simulate arbitrary frame ownership/completion order.
            endpoint, midpoint, initial = render(3), render(2), render(1)
            np.testing.assert_allclose(endpoint, initial, rtol=3e-6, atol=2e-6)
            self.assertGreater(float(np.max(np.abs(midpoint-initial))), 1e-4)
            self.assertEqual(len(renderer.static_kernel_args), 33)
            del renderer
            hybrid.cfg.DISK_LOOP_PERIOD = 0.
            renderer = hybrid.GpuRenderer(0, 20., self.output)
            self.assertEqual(len(renderer.static_kernel_args), 29)
            render(1)


if __name__ == '__main__':
    unittest.main()
