# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Qianyv-Li8262
"""Timelike camera geodesics in (quasi-)isotropic coordinates, M=c=1.

ds^2=-alpha^2 dt^2+B^2 dx.dx, alpha=(1-u)/(1+u), B=(1+u)^2, u=1/(2r).
Metric: https://www.einsteintoolkit.org/thornguide/EinsteinInitialData/IDAnalyticBH/documentation.html
Beta is measured by a local static observer in camera forward/right/up axes,
matching blackholekernel. Camera axes stay fixed in world coordinates.
"""

import math
import numpy as np


def camera_basis(yaw, pitch, roll):
    """Return the renderer's forward/right/up convention, including at poles."""
    if not np.isfinite([yaw, pitch, roll]).all():
        raise ValueError('Camera angles must be finite')
    forward = np.array([math.cos(yaw)*math.cos(pitch),
                        math.sin(yaw)*math.cos(pitch), math.sin(pitch)])
    right = np.cross(forward, [0., 0., 1.])
    norm = np.linalg.norm(right)
    right = right/norm if norm > 1e-12 else np.array([math.sin(yaw), -math.cos(yaw), 0.])
    up = np.cross(right, forward)
    return (forward, right*math.cos(roll) + up*math.sin(roll),
            up*math.cos(roll) - right*math.sin(roll))


class FreeFallCamera:
    """Evolve position, canonical momentum p, and coordinate time with RK4.

    gamma=sqrt(1+p.p/B^2), dx/dtau=p/B^2,
    dp/dtau=-gamma^2 grad(log alpha)+(gamma^2-1) grad(log B),
    dt/dtau=gamma/alpha. Substeps shrink near the horizon. The stop radius
    matches the ray kernel's existing cutoff, outside the chart singularity.
    """

    stop_radius = 0.55

    def __init__(self, position, velocity, basis, start_time=0.0, spin=None):
        self.spin = spin
        if spin is not None:
            if not -1 <= spin <= 1:
                raise ValueError('KERR_A must be in [-1, 1]')
            self.stop_radius = .5*math.sqrt(1-spin*spin) + .05
        position = np.array(position, dtype=np.float64, copy=True)
        velocity = np.asarray(velocity, dtype=np.float64)
        self.basis = np.asarray(basis, dtype=np.float64).T.copy()
        if position.shape != (3,) or velocity.shape != (3,):
            raise ValueError('Camera position and velocity must have three components')
        if (not np.isfinite(position).all() or not np.isfinite(velocity).all()
                or not math.isfinite(start_time)):
            raise ValueError('Camera position, velocity, and time must be finite')
        if (self.basis.shape != (3, 3) or not np.isfinite(self.basis).all()
                or not np.allclose(self.basis.T @ self.basis, np.eye(3), atol=1e-7)):
            raise ValueError('Camera basis must be orthonormal')
        radius = np.linalg.norm(position)
        speed2 = float(velocity @ velocity)
        if radius <= self.stop_radius:
            raise ValueError(f'Initial camera radius must be greater than {self.stop_radius:g}')
        if speed2 >= 1:
            raise ValueError('Initial camera speed must be below light speed (beta < 1)')
        B = (1 + 0.5/radius)**2
        momentum = B / math.sqrt(1-speed2) * (self.basis @ velocity)
        if spin is not None:
            # ZAMO spatial scale factors in the meridional and azimuthal directions.
            r = radius+1+(1-spin*spin)/4/radius
            s2 = (position[0]**2+position[1]**2)/radius**2
            S = r*r+spin*spin*(1-s2)
            G = r*r+spin*spin+2*r*spin*spin*s2/S
            ep = np.array([-position[1], position[0], 0.])
            if s2 > 0:
                ep /= radius*math.sqrt(s2)
            u = self.basis @ velocity / math.sqrt(1-speed2)
            momentum = (math.sqrt(S)*u + (math.sqrt(G)-math.sqrt(S))*(ep@u)*ep)/radius
        self._state = np.r_[position, momentum, float(start_time)]
        self.proper_time = 0.0
        self.stopped = False

    @property
    def position(self):
        return self._state[:3].copy()

    @property
    def time(self):
        return float(self._state[6])

    @property
    def velocity(self):
        """Return local beta in the camera axes (ZAMO frame for Kerr)."""
        radius = np.linalg.norm(self._state[:3])
        B = (1 + 0.5/radius)**2
        p = self._state[3:6]
        if self.spin is not None:
            x, y, z = self._state[:3]
            a2 = self.spin**2
            r = radius+1+(1-a2)/4/radius
            S = r*r+a2*(z/radius)**2
            G = r*r+a2+2*r*a2*(x*x+y*y)/(radius**2*S)
            ep = np.array([-y, x, 0.])
            if x*x+y*y > 0:
                ep /= math.hypot(x, y)
            u = radius*(p/math.sqrt(S) + (1/math.sqrt(G)-1/math.sqrt(S))*(ep@p)*ep)
            return self.basis.T @ u / math.sqrt(1+u@u)
        gamma = math.sqrt(1 + float(p @ p)/(B*B))
        return self.basis.T @ (p/(B*gamma))

    def _rates(self, state):
        x, p = state[:3], state[3:6]
        radius = np.linalg.norm(x)
        if self.spin is not None:
            # H = alpha*gamma + omega*L. Cartesian derivatives avoid pole singularities.
            a = self.spin
            a2 = a*a
            mu = x[2]/radius
            n = x/radius
            dmu = (np.array([0., 0., 1.])-mu*n)/radius
            r = radius+1+(1-a2)/4/radius
            dr = (1-(1-a2)/4/radius**2)*n
            D = r*r-2*r+a2
            S = r*r+a2*mu*mu
            dS = 2*r*dr+2*a2*mu*dmu
            G = r*r+a2+2*a2*r*(1-mu*mu)/S
            dG = 2*r*dr+2*a2*((1-mu*mu)*(dr-r*dS/S)-2*r*mu*dmu)/S
            alpha = math.sqrt(D/G)
            dlog_alpha = (r-1)*dr/D-.5*dG/G
            omega = 2*a*r/(S*G)
            domega = omega*(dr/r-dS/S-dG/G)
            # gamma^2 = 1 + U |p|^2 + V L^2
            U = radius**2/S
            V = -a2*(1+2*r/S)/(G*S)
            dU = U*(2*n/radius-dS/S)
            dV = -2*a2*(dr-r*dS/S)/(G*S*S)-V*(dG/G+dS/S)
            axis = np.array([-x[1], x[0], 0.])
            L = axis@p
            gamma2 = 1+U*(p@p)+V*L*L
            dt = math.sqrt(gamma2)/alpha
            spin_rate = V*L+omega*dt
            dx = U*p+spin_rate*axis
            dp = -.5*((p@p)*dU+L*L*dV)-gamma2*dlog_alpha-L*dt*domega
            dp += spin_rate*np.array([-p[1], p[0], 0.])
            return np.r_[dx, dp, dt]
        u = 0.5/radius
        B = (1+u)**2
        alpha = (1-u)/(1+u)
        p2 = float(p @ p)/(B*B)
        gamma2 = 1+p2
        grad_log_alpha = x/(radius**3*(1-u*u))
        grad_log_B = -x/(radius**3*(1+u))
        return np.r_[p/(B*B), -gamma2*grad_log_alpha + p2*grad_log_B,
                     math.sqrt(gamma2)/alpha]

    def _rk4(self, state, dtau):
        k1 = self._rates(state)
        k2 = self._rates(state + 0.5*dtau*k1)
        k3 = self._rates(state + 0.5*dtau*k2)
        k4 = self._rates(state + dtau*k3)
        return state + (dtau/6)*(k1 + 2*k2 + 2*k3 + k4)

    def advance(self, d_tau):
        """Advance by camera proper time; return False on the stop boundary."""
        if not math.isfinite(d_tau) or d_tau < 0:
            raise ValueError('d_tau must be finite and nonnegative')
        if self.stopped:
            return False
        remaining = float(d_tau)
        while remaining > 0:
            radius = np.linalg.norm(self._state[:3])
            B = (1+0.5/radius)**2
            p = self._state[3:6]
            gamma = math.sqrt(1+float(p @ p)/(B*B))
            dtau = min(remaining, 0.05, 0.1*(radius-self.stop_radius+.05)*B/gamma)
            candidate = self._rk4(self._state, dtau)
            if np.linalg.norm(candidate[:3]) <= self.stop_radius:
                # Locate the cutoff before feeding an invalid camera to CUDA.
                low, high = 0.0, dtau
                for _ in range(40):
                    middle = (low+high)/2
                    if np.linalg.norm(self._rk4(self._state, middle)[:3]) > self.stop_radius:
                        low = middle
                    else:
                        high = middle
                self._state = self._rk4(self._state, low)
                self.proper_time += low
                self.stopped = True
                return False
            self._state = candidate
            self.proper_time += dtau
            remaining = max(0.0, remaining-dtau)
        return True


class StaticCamera(FreeFallCamera):
    """Supported observer at fixed coordinates; not a free-fall trajectory.

    d_tau remains camera proper time, so dt/dtau=1/alpha at this radius.
    A nonzero local velocity would contradict the fixed worldline.
    """

    def __init__(self, position, velocity, basis, start_time=0.0, spin=None):
        super().__init__(position, velocity, basis, start_time, spin)
        if np.any(np.asarray(velocity) != 0):
            raise ValueError('Static camera requires vx=vy=vz=0')
        u = 0.5 / np.linalg.norm(self.position)
        self.coordinate_rate = (1 + u) / (1 - u)
        if spin is not None:
            # Fixed BL azimuth requires a velocity opposite the local frame dragging.
            x, y, z = self.position
            rho = np.linalg.norm(self.position)
            r = rho+1+(1-spin*spin)/4/rho
            S = r*r+spin*spin*(z/rho)**2
            if S <= 2*r:
                raise ValueError('Static Kerr camera must lie outside the ergosphere')
            self.coordinate_rate = 1/math.sqrt(1-2*r/S)
            self._state[3:6] = -2*spin*r*self.coordinate_rate/(S*rho*rho)*np.array([-y, x, 0.])

    def advance(self, d_tau):
        if not math.isfinite(d_tau) or d_tau < 0:
            raise ValueError('d_tau must be finite and nonnegative')
        self._state[6] += d_tau * self.coordinate_rate
        self.proper_time += d_tau
        return True
