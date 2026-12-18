# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Qianyv-Li8262
from __future__ import annotations

import platform
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import render_cpu


def synthetic_textures() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:16, 0:32].astype(np.float32)
    background = np.empty((16, 32, 4), dtype=np.float32)
    background[..., 0] = x / 31.0
    background[..., 1] = y / 15.0
    background[..., 2] = (x + 2.0 * y) / 61.0
    background[..., 3] = 1.0

    radius, height, azimuth = np.mgrid[0:12, 0:8, 0:32].astype(np.float32)
    disk = np.empty((12, 8, 32, 4), dtype=np.float32)
    disk[..., 0] = 0.08 + radius / 120.0
    disk[..., 1] = 3500.0 + radius * 350.0 + height * 20.0
    disk[..., 2] = 0.03 + azimuth / 640.0
    disk[..., 3] = np.clip((azimuth + height) / 40.0, 0.0, 1.0)

    lut_x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    color_lut = np.empty((2, 64, 4), dtype=np.float32)
    color_lut[..., 0] = lut_x
    color_lut[..., 1] = np.sqrt(lut_x)
    color_lut[..., 2] = 1.0 - 0.5 * lut_x
    color_lut[..., 3] = 1.0
    return background, disk, color_lut


def test_params(flags: render_cpu.RenderFlag, maxstep: int = 320) -> render_cpu.RenderParams:
    forward, right, up = render_cpu._camera_vectors(-10.7, -0.02, -0.4)
    return render_cpu.RenderParams(
        time=20.0,
        camera_position=(14.4, -66.0, 0.0),
        forward=forward,
        right=right,
        up=up,
        physwidth=3.2,
        physheight=2.0,
        focal_length=4.0,
        step=0.02,
        maxstep=maxstep,
        jitternum=1,
        frames=1,
        flags=flags,
    )


def clear_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sky = np.ones((4, 8, 4), dtype=np.float32)
    lut = np.ones((2, 8, 4), dtype=np.float32)
    empty = np.zeros((8, 8, 8, 4), dtype=np.float32)
    empty[..., 1] = 5000.0
    return sky, empty, lut


def shadow_params(radius: float, flags: render_cpu.RenderFlag) -> render_cpu.RenderParams:
    """Look at the hole, with the focal length scaled to keep its apparent size."""
    position = np.array((28.0, -44.0, 9.0))
    position *= radius / np.linalg.norm(position)
    x, y, z = position
    forward, right, up = render_cpu._camera_vectors(np.arctan2(-y, -x), np.arctan2(-z, np.hypot(x, y)), 0.0)
    return render_cpu.RenderParams(
        time=0.0, camera_position=tuple(position), forward=forward, right=right, up=up,
        physwidth=3.2, physheight=1.8, focal_length=0.1 * radius, step=0.02, maxstep=4000,
        jitternum=1, flags=flags | render_cpu.RenderFlag.DISK_COEFFICIENTS,
    )


class CameraOutsideEscapeRadiusTests(unittest.TestCase):
    def test_shadow_survives_beyond_the_escape_radius(self) -> None:
        native = render_cpu._native_module()
        for backend in ("_render_new_scalar_reference", "render_new"):
            pixels = []
            for radius in (130.0, 150.0, 200.0):
                params = shadow_params(radius, render_cpu.RenderFlag(0))._native()
                image = getattr(native, backend)(160, 90, *clear_scene(), params, 32, 8, 0)
                pixels.append(int((image[..., 0] < 0.5).sum()))
            with self.subTest(backend=backend, pixels=pixels):
                self.assertGreater(pixels[0], 1000)
                np.testing.assert_allclose(pixels, pixels[0], rtol=0.03)


class ConfigFlagTests(unittest.TestCase):
    def test_every_cpu_switch_reaches_the_kernel(self) -> None:
        base = dict(NO_DEPTH_JITTER=True, NO_BKGD_DOPPLER=True)
        self.assertEqual(render_cpu.flags_from_config(SimpleNamespace(**base)), 0)
        self.assertEqual(
            render_cpu.flags_from_config(SimpleNamespace()),
            render_cpu.RenderFlag.DEPTH_JITTER | render_cpu.RenderFlag.BACKGROUND_DOPPLER,
        )
        for name, flag in (
            ("PHOTON_RING_OPT", render_cpu.RenderFlag.PHOTON_RING_OPTIMIZATION),
            ("ACCRE_DISK_DOPPLER_FOLLOW_BKGD", render_cpu.RenderFlag.DISK_DOPPLER_FOLLOW_BACKGROUND),
            ("USE_RK4", render_cpu.RenderFlag.USE_RK4),
        ):
            self.assertEqual(render_cpu.flags_from_config(SimpleNamespace(**base, **{name: True})), flag)

    def test_kerr_config_is_rejected(self) -> None:
        offline = SimpleNamespace(USE_KERR=True, DISK_LOOP_PERIOD=0.0)
        with patch.dict(sys.modules, {"cfg.offline": offline}), patch("cfg.offline", offline, create=True):
            with self.assertRaisesRegex(ValueError, "Kerr"):
                render_cpu.run_full_resolution_low_ssaa_test()


class Avx2RendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.background, cls.disk, cls.color_lut = synthetic_textures()
        cls.native = render_cpu._native_module()
        if platform.machine().lower() not in {"x86_64", "amd64", "i386", "i686", "x86"}:
            # The portable build has no packet backends; x86 without AVX2 still fails below.
            raise unittest.SkipTest("AVX2 packet backends are x86-only")

    def render_pair(self, params: render_cpu.RenderParams, width: int = 19, height: int = 11):
        native_params = params._native()
        scalar_start = time.perf_counter()
        scalar = self.native._render_new_scalar_reference(
            width, height, self.background, self.disk, self.color_lut, native_params, 13, 5, 1
        )
        scalar_seconds = time.perf_counter() - scalar_start
        avx_start = time.perf_counter()
        avx2 = self.native.render_new(
            width, height, self.background, self.disk, self.color_lut, native_params, 13, 5, 1
        )
        avx_seconds = time.perf_counter() - avx_start
        return scalar, avx2, scalar_seconds, avx_seconds

    def test_avx2_is_available(self) -> None:
        self.assertTrue(render_cpu.avx2_supported())

    def test_avx512_probe_is_safe_on_every_machine(self) -> None:
        self.assertIsInstance(render_cpu.avx512_supported(), bool)

    def test_packet_matches_scalar_with_partial_packets_and_tiles(self) -> None:
        scalar, avx2, _, _ = self.render_pair(test_params(render_cpu.RenderFlag(0), maxstep=160))
        self.assertTrue(np.isfinite(avx2).all())
        np.testing.assert_allclose(avx2, scalar, rtol=2e-4, atol=2e-5)

    def test_packet_matches_scalar_with_active_features(self) -> None:
        flags = (
            render_cpu.RenderFlag.DEPTH_JITTER
            | render_cpu.RenderFlag.RAND_SAMP_DISK
            | render_cpu.RenderFlag.OPACITY_CHANGE
            | render_cpu.RenderFlag.BACKGROUND_DOPPLER
            | render_cpu.RenderFlag.PHOTON_RING_OPTIMIZATION
        )
        scalar, avx2, _, _ = self.render_pair(test_params(flags))
        self.assertTrue(np.isfinite(avx2).all())
        np.testing.assert_allclose(avx2, scalar, rtol=3e-3, atol=2e-4)

    def test_rk4_packet_matches_scalar(self) -> None:
        flags = render_cpu.RenderFlag.USE_RK4 | render_cpu.RenderFlag.DEPTH_JITTER
        scalar, avx2, _, _ = self.render_pair(test_params(flags, maxstep=80))
        self.assertTrue(np.isfinite(avx2).all())
        np.testing.assert_allclose(avx2, scalar, rtol=5e-4, atol=5e-5)

    def test_captured_lanes_stay_captured_while_the_packet_runs(self) -> None:
        # White sky, empty disk: every pixel is sky (1) or shadow (0). Packets on
        # the shadow edge keep stepping long after some of their rays fell in.
        sky, empty, lut = clear_scene()
        for flags in (render_cpu.RenderFlag(0), render_cpu.RenderFlag.USE_RK4):
            params = shadow_params(53.0, flags)._native()
            args = (160, 90, sky, empty, lut, params, 32, 8, 0)
            scalar = self.native._render_new_scalar_reference(*args)[..., 0]
            self.assertGreater(int((scalar < 0.5).sum()), 1000)
            for backend in ("render_new", "_render_new_avx2_accurate", "_render_new_avx2_full_math"):
                with self.subTest(flags=flags, backend=backend):
                    packet = getattr(self.native, backend)(*args)[..., 0]
                    np.testing.assert_allclose(packet, scalar, atol=1e-5)

    def test_dark_material_blocks_background_without_emitting(self) -> None:
        background = np.ones((4, 8, 4), dtype=np.float32)
        disk = np.zeros((8, 8, 8, 4), dtype=np.float32)
        disk[..., 0] = 0.5
        disk[..., 1] = 1500.0
        disk[..., 3] = 1.0
        lut = np.ones((2, 8, 4), dtype=np.float32)
        params = render_cpu.RenderParams(
            time=0.0,
            camera_position=(12.0, 0.0, 12.0),
            forward=(0.0, 0.0, -1.0),
            right=(1.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            physwidth=0.02,
            physheight=0.02,
            focal_length=2.0,
            step=0.02,
            maxstep=4000,
            jitternum=1,
            flags=render_cpu.RenderFlag.OPACITY_CHANGE,
        )._native()
        dark = self.native.render_new(3, 3, background, disk, lut, params, 3, 3, 1)
        self.assertLess(float(dark[..., :3].max()), 0.02)
        self.assertGreater(float(dark[..., :3].min()), 0.0)

        # Changing emission must leave background transmission unchanged.
        black = np.zeros_like(background)
        unlit = self.native.render_new(3, 3, black, disk, lut, params, 3, 3, 1)
        disk[..., 2] = 0.2
        lit_white = self.native.render_new(3, 3, background, disk, lut, params, 3, 3, 1)
        lit_black = self.native.render_new(3, 3, black, disk, lut, params, 3, 3, 1)
        np.testing.assert_allclose((lit_white - lit_black)[..., :3], (dark - unlit)[..., :3], atol=2e-6)

        params.flags = 0
        disk[..., 2] = 0.0
        legacy = self.native.render_new(3, 3, background, disk, lut, params, 3, 3, 1)
        np.testing.assert_allclose(legacy[..., :3], 1.0, atol=1e-6)

    def test_full_rgba8_pipeline_with_multiple_workers(self) -> None:
        output = render_cpu.render_rgba8_new(
            17,
            9,
            self.background,
            self.disk,
            self.color_lut,
            test_params(render_cpu.RenderFlag.DEPTH_JITTER, maxstep=80),
            tile_size=(7, 4),
            workers=2,
        )
        self.assertEqual(output.shape, (9, 17, 4))
        self.assertEqual(output.dtype, np.uint8)
        self.assertTrue(np.all(output[..., 3] == 255))

    def test_full_avx2_math_matches_accurate_disk_path(self) -> None:
        params = render_cpu.RenderParams(
            time=20.0,
            camera_position=(0.0, -20.0, 0.0),
            forward=(0.0, 1.0, 0.0),
            right=(1.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0),
            physwidth=2.0,
            physheight=1.0,
            focal_length=4.0,
            step=0.02,
            maxstep=160,
            jitternum=1,
            frames=1,
            flags=(
                render_cpu.RenderFlag.RAND_SAMP_DISK
                | render_cpu.RenderFlag.OPACITY_CHANGE
                | render_cpu.RenderFlag.DISK_DOPPLER_FOLLOW_BACKGROUND
            ),
        )._native()
        accurate = self.native._render_new_avx2_accurate(
            67, 39, self.background, self.disk, self.color_lut, params, 32, 8, 1
        )
        full_avx2 = self.native.render_new(
            67, 39, self.background, self.disk, self.color_lut, params, 32, 8, 1
        )
        self.assertTrue(np.isfinite(full_avx2).all())
        np.testing.assert_allclose(full_avx2, accurate, rtol=2e-5, atol=2e-6)

    def test_full_avx2_math_rgba8_matches_accurate_pipeline(self) -> None:
        params = test_params(
            render_cpu.RenderFlag.DEPTH_JITTER
            | render_cpu.RenderFlag.RAND_SAMP_DISK
            | render_cpu.RenderFlag.BACKGROUND_DOPPLER,
            maxstep=180,
        )
        accurate = self.native._render_rgba8_new_avx2_accurate(
            33, 19, self.background, self.disk, self.color_lut, params._native(), 16, 7, 2, 12.0, True, False
        )
        full_avx2 = render_cpu.render_rgba8_new(
            33, 19, self.background, self.disk, self.color_lut, params, tile_size=(16, 7), workers=2
        )
        np.testing.assert_array_equal(full_avx2, accurate)


if __name__ == "__main__":
    unittest.main()
