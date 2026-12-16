# SPDX-License-Identifier: GPL-3.0-or-later
"""Actual CUDA renderer checks, including an analytic radial light-delay oracle."""
from pathlib import Path
import unittest
import numpy as np
from helpers.camera_motion import StaticCamera

ROOT = Path(__file__).resolve().parents[1]
try:
    import cupy as cp
    from helpers.cuda_tex import (create_texture_array_2d, create_texture_array_3d,
                                  create_texture_surface_union_2d)
    GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except (ImportError, RuntimeError):
    GPU_AVAILABLE = False


class StaticCameraTests(unittest.TestCase):
    def test_supported_observer_preserves_position_and_proper_clock(self):
        camera = StaticCamera((40., 0., 0.), (0., 0., 0.), np.eye(3), 7.)
        for _ in range(120):
            camera.advance(40 / 120 * 79 / 81)
        np.testing.assert_array_equal(camera.position, [40, 0, 0])
        np.testing.assert_array_equal(camera.velocity, [0, 0, 0])
        self.assertAlmostEqual(camera.time, 47., places=11)
        self.assertAlmostEqual(camera.proper_time, 40 * 79 / 81, places=11)
        with self.assertRaisesRegex(ValueError, 'requires'):
            StaticCamera((40., 0., 0.), (.1, 0., 0.), np.eye(3))


@unittest.skipUnless(GPU_AVAILABLE, 'CuPy and CUDA required')
class DiskLoopTests(unittest.TestCase):
    integrator_options = ()

    @classmethod
    def setUpClass(cls):
        options = ('-use_fast_math', f'-I{ROOT / "krnls"}', '-DDISK_COEFFICIENTS',
                   '-DNO_DEPTH_JITTER', '-DNO_BKGD_DOPPLER') + cls.integrator_options
        source = (ROOT / 'krnls/disk.cu').read_text(encoding='utf-8')
        cls.normal = cp.RawModule(code=source, options=options)
        cls.loop = cp.RawModule(code=source, options=options + ('-DDISK_LOOP',))
        cls.normal.compile()
        cls.loop.compile()

    @staticmethod
    def material(temperature=3500., emission=.04, extinction=.02, patterned=False):
        disk = np.empty((8, 4, 64, 4), np.float32)
        disk[...] = (extinction, temperature, emission, 0)
        if patterned:
            phi = (np.arange(64) + .5) / 64 * 2 * np.pi
            disk[..., 0] *= 1 + .6 * np.cos(phi)
            disk[..., 2] *= 1 + .8 * np.sin(3 * phi)
        return disk

    def render(self, a, b=None, time=7., period=40., epoch=0., step=.005, colored=False,
               impact=0., background=0., view_sine=None, pole=False, maxstep=100000):
        sky = create_texture_array_2d(cp.full((2, 4, 4), background, cp.float32), 4, (1, 1, 1, 1))
        ta = create_texture_array_3d(cp.asarray(a), 4, (0, 0, 1, 1, 1))
        tb = create_texture_array_3d(cp.asarray(b), 4, (0, 0, 1, 1, 1)) if b is not None else None
        lut = np.ones((2, 256, 4), np.float32)
        if colored:
            x = np.linspace(0, 1, 256, dtype=np.float32)
            lut[..., 0], lut[..., 1], lut[..., 2] = x*x, np.sqrt(x), 1-x
        color = create_texture_array_2d(cp.asarray(lut), 4, (1, 1, 1, 1))
        out_tex, out_surface = create_texture_surface_union_2d(cp.zeros((1, 1, 4), cp.float32), 4, (1, 1, 0, 1))
        args = [np.uint64(out_surface.ptr), np.uint64(sky.ptr), np.uint64(ta.ptr), np.uint64(color.ptr)]
        # At the static observer, impact parameter = r * n(r) * sin(angle).
        n = (1 + .5/40)**3 / (1 - .5/40)
        s = impact / (40*n) if view_sine is None else view_sine
        c = np.sqrt(1 - s*s)
        axes = (40, 0, 0, -c, s, 0, s, c, 0, 0, 0, 1)
        if pole:
            axes = (0, 0, 40, 0, s, -c, 0, c, s, -1, 0, 0)
        args += [np.float32(v) for v in (time, *axes, 0, 0, 0)]
        args += [np.int32(1), np.int32(1)]
        args += [np.float32(v) for v in (1e-8, 1e-8, 2, step)]
        args += [np.int32(maxstep), np.int32(1)]
        if tb is not None:
            args += [np.uint64(tb.ptr), np.float32(period), np.float32(20), np.float32(epoch)]
        args += [np.int32(1)]
        module = self.loop if tb is not None else self.normal
        module.get_function('blackholekernel')((1, 1), (1, 1), tuple(args))
        cp.cuda.Stream.null.synchronize()
        result = np.empty((1, 1, 4), np.float32)
        out_tex.ResDesc.cuArr.copy_to(result.reshape(1, 4))
        self.assertTrue(np.isfinite(result).all())
        return result[0, 0, :3]

    def test_capture_and_escape_straddle_photon_sphere(self):
        vacuum = self.material(emission=0., extinction=0.)
        critical = 3*np.sqrt(3.)
        for offset, expected in [(-.003, 0.), (.003, 1.)]:
            rgb = self.render(vacuum, step=.02, impact=critical+offset, background=1.)
            np.testing.assert_allclose(rgb, expected, atol=1e-6)

    def test_period_closes_with_independent_clouds_and_negative_emission_times(self):
        a = self.material(patterned=True)
        b = self.material(7000., .09, .06, patterned=True)
        for time in (-83.25, 0., 7., 27.5):
            np.testing.assert_allclose(self.render(a, b, time), self.render(a, b, time+40), rtol=3e-6, atol=2e-7)
        self.assertGreater(float(np.max(np.abs(self.render(a, b, 7)-self.render(a, b, 27)))), 1e-3)

    def test_complementary_populations_mix_emitted_rgb_before_transfer(self):
        hot = self.material(12000., .04, .02)
        cold = self.material(1500., .04, .02)
        # Equal extinction makes the transport linear in emitted RGB. This
        # identity fails if temperatures or finished images are blended instead.
        expected = self.render(hot, colored=True) + self.render(cold, colored=True)
        mixed = self.render(hot, cold, 7., colored=True) + self.render(hot, cold, 27., colored=True)
        np.testing.assert_allclose(mixed, expected, rtol=8e-6, atol=2e-7)

    def test_retarded_turnover_matches_analytic_schwarzschild_radial_ray(self):
        a = self.material(emission=.04, extinction=0)
        b = self.material(emission=0, extinction=0)
        r = np.linspace(np.sqrt(24.4974), 35., 200001)
        # Radial null dt/dr=n=(1+1/(2r))^3/(1-1/(2r)).
        def primitive(x):
            return x - 2*np.log(x) + 1/(4*x) + 4*np.log(2*x-1)
        delay = primitive(40.) - primitive(r)
        td = (2*r+1)/np.sqrt(1+4*r*r-8*r)
        g = (81/79)/td
        dl_dr = (1-(.5/r)**2)*td
        q = np.mod((7-delay)/40+.5, 1)
        wa = .5-.5*np.cos(2*np.pi*q)
        expected = np.trapezoid(.04*g**4*dl_dr*wa, r)
        simultaneous = np.trapezoid(.04*g**4*dl_dr, r) * (.5+.5*np.cos(2*np.pi*7/40))
        actual = self.render(a, b, 7., step=.001)
        np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=2e-6)
        self.assertGreater(abs(float(actual[0])-simultaneous), .05)

    def test_temporal_join_has_no_jump(self):
        a = self.material(patterned=True)
        b = self.material(7000., .09, .06, patterned=True)
        coarse = np.max(np.abs(self.render(a, b, .2) - self.render(a, b, -.2)))
        fine = np.max(np.abs(self.render(a, b, .1) - self.render(a, b, -.1)))
        self.assertLess(float(fine), float(coarse)*.65 + 8e-6)
        self.assertLess(float(fine), .01)


class VerletDiskLoopTests(DiskLoopTests):
    integrator_options = ('-DUSE_VERLET',)


class KerrZeroSpinTests(DiskLoopTests):
    integrator_options = ('-DUSE_KERR', '-DKERR_A=0.0f')

    def test_equatorial_capture_edges_and_axis(self):
        vacuum = self.material(emission=0., extinction=0.)
        for a in (-.99, .99):
            options = ('-use_fast_math', f'-I{ROOT / "krnls"}', '-DDISK_COEFFICIENTS',
                       '-DNO_DEPTH_JITTER', '-DNO_BKGD_DOPPLER', '-DUSE_KERR', f'-DKERR_A=({a}f)')
            source = (ROOT / 'krnls/disk.cu').read_text(encoding='utf-8')
            self.normal = cp.RawModule(code=source, options=options)
            r = 41+(1-a*a)/160
            G = r*r+a*a+2*a*a/r
            alpha = np.sqrt((r*r-2*r+a*a)/G)
            omega = 2*a/(r*G)
            for sign in (-1, 1):
                # Double root of the equatorial radial potential.
                rp = 2*(1+np.cos(2/3*np.arccos(-sign*a)))
                for offset, expected in [(-.005, 0.), (.005, 1.)]:
                    L = a+sign*(rp**1.5+offset)
                    sine = -alpha*L/((1-omega*L)*np.sqrt(G))
                    with self.subTest(a=a, L=L):
                        rgb = self.render(vacuum, step=.02, view_sine=sine, background=1.)
                        np.testing.assert_allclose(rgb, expected, atol=1e-6)
            for sine, expected in [(0., 0.), (.2, 1.)]:
                rgb = self.render(vacuum, step=.02, view_sine=sine, pole=True, background=1.)
                np.testing.assert_allclose(rgb, expected, atol=1e-6)
            np.testing.assert_array_equal(self.render(vacuum, view_sine=.2, background=1., maxstep=1), 0.)

    def test_signed_isco_and_negative_phi_kepler_law(self):
        probe = r'''
        extern "C" __global__ void orbit(float *out) {
            float a = KERR_A;
            float rho = kerr_inner_radius();
            float r = rho+1.0f+(1.0f-a*a)*0.25f/rho;
            float td, pd, beta;
            kerr_orbit(r,0.0f,rho,&td,&pd,&beta);
            out[0] = r;
            out[1] = -pd/td;
            out[2] = beta;
            float3 q, v;
            float e, L, Q;
            kerr_launch(make_float3(rho,0,0),make_float3(0,1,0),&q,&v,&e,&L,&Q);
            out[3] = e;
            out[4] = td*e+pd*L;
        }
        '''
        source = (ROOT / 'krnls/disk.cu').read_text(encoding='utf-8') + probe
        out = cp.empty(5, cp.float32)
        for a in (-.99, 0., .99):
            options = ('-use_fast_math', f'-I{ROOT / "krnls"}', '-DUSE_KERR', f'-DKERR_A=({a}f)')
            cp.RawModule(code=source, options=options).get_function('orbit')((1,), (1,), (out,))
            r, omega, beta, energy, local_energy = out.get().astype(float)
            # Independent marginal-stability condition for the negative-phi branch.
            self.assertAlmostEqual(r*r - 6*r - 8*a*np.sqrt(r) - 3*a*a, 0., delta=2e-5)
            self.assertAlmostEqual(omega, -1/(r**1.5-a), delta=3e-7)
            self.assertTrue(-1 < beta < 0)
            self.assertGreater(local_energy, 0.)
            if a < 0:
                self.assertLess(r, 2.)
                self.assertLess(energy, 0.)
            if a > 0:
                self.assertGreater(r, 6.)


if __name__ == '__main__':
    unittest.main()
