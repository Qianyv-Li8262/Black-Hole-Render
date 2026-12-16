// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// G=c=M=1. Positive spin is about +z. External positions use quasi-isotropic
// radius rho. q has BL radius r and untwisted azimuth psi = phi - chi.
#ifndef KERR_A
#define KERR_A 0.99f
#endif
static_assert(KERR_A >= -1.0f && KERR_A <= 1.0f, "KERR_A must be in [-1, 1]");

// Equatorial ISCO for the existing negative-phi disk. Relative spin is -a.
// Convert Boyer-Lindquist radius to the cache's quasi-isotropic radius.
static __device__ __forceinline__ float kerr_inner_radius()
{
    const double a = KERR_A;
    double z1 = 1.0+cbrt(1.0-a*a)*(cbrt(1.0+a)+cbrt(1.0-a));
    double z2 = sqrt(3.0*a*a+z1*z1);
    double r = 3.0+z2+copysign(sqrt(fmax(0.0,(3.0-z1)*(3.0+z1+2.0*z2))),a);
    return (float)(0.5*(r-1.0+sqrt(fmax(0.0,r*r-2.0*r+a*a))));
}

// Incoming future photon of unit ZAMO energy. Return the positive scale used
// for all momenta. Inside the ergosphere E_inf can be zero or negative.
static __device__ __forceinline__ float kerr_launch(float3 pos, float3 dir, float3 *q, float3 *v,
                                                     float *e, float *L, float *Q)
{
    const float a = KERR_A, a2 = a*a;
    float rho = length(pos);
    float r = rho + 1.0f + (1.0f-a2)*0.25f/rho;
    float3 er = pos/rho;
    float xy = sqrtf(pos.x*pos.x + pos.y*pos.y);
    float3 ep = xy > 0.0f ? make_float3(-pos.y/xy, pos.x/xy, 0.0f) : make_float3(0, 1, 0);
    float3 et = cross(ep, er);
    float st = xy/rho, ct = er.z;
    float sigma = r*r + a2*ct*ct;
    float delta = (r-1.0f)*(r-1.0f)-(1.0f-a2);
    float G = r*r + a2 + 2.0f*r*a2*st*st/sigma;
    float lp = sqrtf(G)*(dir*ep);
    float E = sqrtf(delta/G) + (2.0f*a*r/(sigma*G))*st*lp;
    float scale = fmaxf(E,0.5f);
    *e = E >= 0.5f ? 1.0f : 2.0f*E;
    float pt = (dir*et)*sqrtf(sigma)/scale;
    lp /= scale; // L/sin(theta) stays finite on the axis.
    *L = st*lp;
    *Q = pt*pt + ct*ct*(lp*lp-a2*(*e)*(*e));
    *q = er*r;
    *v = er*(-(dir*er)*sqrtf(sigma*delta)/(scale*r*r)) - (et*pt + ep*lp)/r;
    return scale;
}

// d ell = r^2 d tau for reverse Mino time tau. Return acceleration and
// (d chi/d ell, d delay/d ell). No radial/polar turning-point sign switches.
// Gralla & Lupsasca, arXiv:1910.12881, Eqs. (1)-(9).
static __device__ __forceinline__ float3 kerr_rhs(float3 q, float e, float L, float Q, float k3,
                                                   float *r, float2 *rates)
{
    const float a = KERR_A, a2 = a*a;
    float radius = length(q);
    float u = 1.0f/radius, u2 = u*u, u4 = u2*u2;
    float b = (2.0f*a2*(Q-e*e*q.z*q.z)*u2 - k3*u)*u4;
    float c = b-a2*e*e*u4;
    // Inner trial stages are discarded before their BL rates can be used.
    float dr = radius-1.0f;
    float f = (2.0f*radius*e-a*L)/fmaxf(dr*dr-(1.0f-a2), 1.e-20f);
    *r = radius;
    *rates = make_float2(-a*u2*f, e*(1.0f + a2*q.z*q.z*u4) + 2.0f*u*(e+f));
    return make_float3(c*q.x, c*q.y, b*q.z);
}

// Preserve the disk's negative-phi rotation and cylindrical texture law.
// Use the equatorial Kepler rate at the same cylindrical rho, normalize U
// at the actual height. td = U^t, pd = -U^phi, beta is relative to the ZAMO.
static __device__ __forceinline__ void kerr_orbit(float r, float ct, float cyl, float *td,
                                                   float *pd, float *beta)
{
    const float a = KERR_A, a2 = a*a;
    float R = cyl + 1.0f + (1.0f-a2)*0.25f/cyl;
    float rate = 1.0f/(R*sqrtf(R) - a);
    float st2 = 1.0f-ct*ct;
    float sigma = r*r+a2*ct*ct;
    float G = r*r+a2+2.0f*r*a2*st2/sigma;
    float alpha = sqrtf(((r-1.0f)*(r-1.0f)-(1.0f-a2))/G);
    float omega = 2.0f*a*r/(sigma*G);
    *beta = -(rate+omega)*sqrtf(G*st2)/alpha;
    *td = rsqrtf(1.0f-(*beta)*(*beta))/alpha;
    *pd = rate*(*td);
}

#ifdef DISK_SCATTER
// Project the future photon onto the local cylindrical basis. The conserved L
// already includes the azimuthal shift. chi rotates the lookup position only.
static __device__ __forceinline__ void kerr_scatter_add(float4 *emission, const cudaTextureObject_t *tables,
    float3 q, float3 v, float L, float radial_uv, float height, float azimuth, float beta,
    float extinction, float g4, float albedo)
{
    if (!tables || extinction <= 0.0f || albedo == 0.0f) return;
    const float a = KERR_A, a2 = a*a;
    float r = length(q), xy = sqrtf(q.x*q.x+q.y*q.y);
    float st = xy/r, ct = q.z/r;
    float sigma = r*r+a2*ct*ct, delta = (r-1.0f)*(r-1.0f)-(1.0f-a2);
    float G = r*r+a2+2.0f*r*a2*st*st/sigma;
    float vc = (q.x*v.x+q.y*v.y)/xy;
    float pr = -(st*vc+ct*v.z)*r*r*rsqrtf(sigma*delta);
    float pt = -(ct*vc-st*v.z)*r*rsqrtf(sigma);
    float pp = L/(st*sqrtf(G));
    float3 local = normalize(make_float3(st*pr+ct*pt, pp, ct*pr-st*pt));
    float3 uvw = make_float3(azimuth*0.159154943f, height/(2.0f*DISK_HALF_EXTENT)+0.5f, radial_uv);
    float3 light = scatter_lookup(tables, uvw, scatter_boost_dir(local, beta));
    float strength = extinction*albedo*g4;
    emission->x = fmaf(light.x, strength, emission->x);
    emission->y = fmaf(light.y, strength, emission->y);
    emission->z = fmaf(light.z, strength, emission->z);
}
#endif
