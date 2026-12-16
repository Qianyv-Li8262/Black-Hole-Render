// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Offline all-sky probes use disk.cu's isotropic coordinates and |p_t|=1.
// The material is stationary during a solve, so only (x,p) need advancing.
#if !defined(USE_VERLET) && !defined(USE_KERR)
__device__ __forceinline__ void bake_rhs(float3 x, float3 p, float3 &dx, float3 &dp)
{
    float r = length(x), u = 0.5f/r, a = 1.0f+u, h = r-0.5f;
    float a2 = a*a;
    dx = p / (a2*a2);
    dp = x * (-a*(2.0f-u)/(h*h*h));
}

__device__ __forceinline__ void bake_step(float3 &x, float3 &p, float step)
{
    float r = length(x);
    float zone = 1.0f;
    if (r > 4.5f && r < 37.0f && fabsf(x.z) < DISK_HALF_EXTENT + 0.5f)
        zone = 0.05f + 0.0375f*x.z*x.z;
    float h = step * fminf(50.0f, fmaxf(0.005f, r-0.54f)) * zone;
#ifdef PHOTON_RING_OPT
    float dist = fabsf(r-1.866025f);
    h *= 0.05f + 0.95f*dist/(dist+0.12f);
#endif
    float3 k1, j1, k2, j2;
#ifdef USE_RK4
    h *= 5.0f;
#endif
    bake_rhs(x, p, k1, j1);
    bake_rhs(x+k1*(0.5f*h), p+j1*(0.5f*h), k2, j2);
#ifdef USE_RK4
    float3 k3, j3, k4, j4;
    bake_rhs(x+k2*(0.5f*h), p+j2*(0.5f*h), k3, j3);
    bake_rhs(x+k3*h, p+j3*h, k4, j4);
    x = x + (k1 + (k2+k3)*2.0f + k4)*(h/6.0f);
    p = p + (j1 + (j2+j3)*2.0f + j4)*(h/6.0f);
#else
    x = x + k2*h;
    p = p + j2*h;
#endif
    float u = 0.5f/length(x), a = 1.0f + u;
    p = normalize(p) * (a*a*a/(1.0f-u));
}
#endif

struct bake_scene {
    cudaTextureObject_t disk, color;
    float time;
#ifdef DISK_LOOP
    cudaTextureObject_t disk_b;
    float time_a, time_b, weight_a;
#endif
};

__device__ __forceinline__ float4 bake_read(cudaTextureObject_t disk, float azimuth, float rot, float v, float w)
{
    return tex3D<float4>(disk, fast_mod2pi(azimuth+rot)*0.159154943f, v, w);
}

__device__ __forceinline__ float4 bake_light(float4 material, float g, float g4, cudaTextureObject_t color)
{
#ifdef ACCRE_DISK_DOPPLER_FOLLOW_BKGD
    float4 rgb = tex2D<float4>(color, (material.y-510.0f)/20000.0f, 0.5f);
    float3 shifted = rgb_three_line_frequency_shift(make_float3(rgb.x, rgb.y, rgb.z), g) * (material.z*g);
    return make_float4(shifted.x, shifted.y, shifted.z, 0.0f);
#else
    float x = 0.25f*(log2f(fmaxf(material.y*g,1.e-12f))-13.f);
    float j = material.z*g4;
    return make_float4(j,j*x,j*x*x,j*x*x*x);
#endif
}

__device__ __forceinline__ float4 bake_sample(const bake_scene &scene, float3 pos, float w, float azimuth,
                                              float omega, float g, float g4, float &extinction)
{
    float v = pos.z/(2.0f*DISK_HALF_EXTENT)+0.5f;
#ifdef DISK_LOOP
    float4 a = bake_read(scene.disk, azimuth, omega*scene.time_a, v, w);
    float4 b = bake_read(scene.disk_b, azimuth, omega*scene.time_b, v, w);
    extinction = scene.weight_a*a.x + (1.0f-scene.weight_a)*b.x;
    return bake_light(a, g, g4, scene.color)*scene.weight_a + bake_light(b, g, g4, scene.color)*(1.0f-scene.weight_a);
#else
    float4 a = bake_read(scene.disk, azimuth, omega*scene.time, v, w);
    extinction = a.x;
    return bake_light(a, g, g4, scene.color);
#endif
}

#ifdef USE_KERR
// Frozen probes track the azimuthal twist, but no retarded time.
__device__ float4 bake_integrate(float3 q, float3 v, float e, float L, float Q, float inner, float receiver_energy,
                                const bake_scene &scene, const cudaTextureObject_t *previous,
                                float albedo, float step, int maxstep, bool &exhausted)
{
    const float a = KERR_A, a2 = a*a;
    const float horizon = 1.0f+sqrtf(1.0f-a2);
    const float outer = 141.0f+(1.0f-a2)/560.0f;
    float k3 = 3.0f*(Q+(L-a*e)*(L-a*e));
    float2 rates;
    float r, chi = 0.0f, tau = 0.0f;
    float3 acc = kerr_rhs(q,e,L,Q,k3,&r,&rates);
    float4 sum = make_float4(0,0,0,0);
    exhausted = false;
    for (int s = 0; s < maxstep; ++s) {
        // The cached disk uses quasi-isotropic coordinates. Match RK2's
        // affine sampling budget there, including its reduced midplane step.
        float rho = 0.5f*(r-1.0f + sqrtf((r-1.0f)*(r-1.0f)-(1.0f-a2)));
        float height = q.z*(rho/r);
        float edge = sqrtf(1225.0f + DISK_HALF_EXTENT*DISK_HALF_EXTENT);
        // Keep a vacuum gap between the horizon and a rapidly rotating inner disk.
        float guard = inner-fminf(0.45f,0.2f*(inner-0.5f*(horizon-1.0f)));
        bool near_disk = rho > guard && rho < fmaxf(37.0f,edge+0.5f) && fabsf(height) < DISK_HALF_EXTENT+0.5f;
        float h;
        if (near_disk) {
            float u2 = 1.0f/(r*r);
            // Extend the original affine budget below rho=4.5 without a zero at 0.54.
            float dr = fmaxf(rho-0.54f,0.88f*fmaxf(rho,0.02f));
            h = step*dr*(0.05f+0.0375f*height*height)/(1.0f+a2*q.z*q.z*u2*u2);
        } else {
            // Limit the vacuum step before crossing the texture envelope.
            // Bound |v| over r_trial >= r/2, including highly bent rays.
            float gap = fmaxf(fmaxf(inner-rho, rho-edge), fabsf(height)-DISK_HALF_EXTENT);
            if (rho <= guard) gap = inner+1.0f+(1.0f-a2)*0.25f/fmaxf(inner,1.e-10f)-r;
            float w = 2.0f/r, b = 1.0f+a2*w*w;
            float inv_speed = rsqrtf(e*e*b*b+(2.0f/3.0f)*k3*w*w*w);
            h = 5.0f*step*fminf(50.0f,r)*fminf(1.0f,r/5.5f);
            h = fminf(h, fminf(0.8f*gap,0.5f*r)*inv_speed);
#ifdef PHOTON_RING_OPT
            if (r < 4.5f) {
                float dist = fabsf(q*v);
                h *= 0.05f+0.95f*dist/(dist+0.12f);
            }
#endif
        }
        float3 start = q;
        float chi0 = chi;
        float3 chord;
        if (near_disk) {
            // Velocity Verlet. One new field evaluation per volume segment.
            chord = fma_3s3(acc,0.5f*h,v);
            q = fma_3s3(chord,h,q);
            float2 next;
            acc = kerr_rhs(q,e,L,Q,k3,&r,&next);
            if (!(r > horizon)) return sum;
            v = fma_3s3(acc,0.5f*h,chord);
            chi += 0.5f*h*(rates.x+next.x);
            rates = next;
        } else {
            // Fourth-order Runge-Kutta-Nystrom. A trial may cross the
            // horizon before the corrected endpoint does. Retry that step.
            for (;;) {
                float rb, rc;
                float2 gb, gc;
                float3 qb = fma_3s3(fma_3s3(acc,0.25f*h,v),0.5f*h,q);
                float3 ab = kerr_rhs(qb,e,L,Q,k3,&rb,&gb);
                float3 qc = fma_3s3(fma_3s3(ab,0.5f*h,v),h,q);
                float3 ac = kerr_rhs(qc,e,L,Q,k3,&rc,&gc);
                float3 end = fma_3s3(fma_3s3(acc+2.0f*ab,h/6.0f,v),h,q);
                float2 next;
                float3 last = kerr_rhs(end,e,L,Q,k3,&r,&next);
                if (!(r > horizon)) break;
                if (rb <= horizon || rc <= horizon) {
                    h *= 0.5f;
                    continue;
                }
                q = end;
                v = fma_3s3(acc+4.0f*ab+ac,h/6.0f,v);
                chi += (h/6.0f)*(rates.x+4.0f*gb.x+gc.x);
                acc = last;
                rates = next;
                break;
            }
            if (!isfinite(r)) return make_float4(r,r,r,r);
            if (r <= horizon || r >= outer) return sum;
            continue;
        }
        float3 sample_q = (q+start)*0.5f;
        float sample_r = length(sample_q);
        float ct = sample_q.z/sample_r;
        float scale = 0.5f*(sample_r-1.0f+sqrtf((sample_r-1.0f)*(sample_r-1.0f)-(1.0f-a2)))/sample_r;
        float3 mid = sample_q*scale;
        float rho2 = mid.x*mid.x+mid.y*mid.y;
        if (rho2 > inner*inner && rho2 < 1225.0f && fabsf(mid.z) < DISK_HALF_EXTENT) {
            float cyl = sqrtf(rho2), azimuth = atan2f(mid.y,mid.x)+0.5f*(chi0+chi);
            float td, pd, beta, extinction;
            kerr_orbit(sample_r,ct,cyl,&td,&pd,&beta);
            float energy = td*e+pd*L;
            float g = fmaxf(receiver_energy/energy,0.01f);
            float g4 = g*g*g*g;
            float radial_uv = (cyl-inner)/(35.0f-inner);
            float4 emission = bake_sample(scene,mid,radial_uv,azimuth,pd/td,g,g4,extinction);
            if (previous && extinction > 0.f && albedo > 0.f) {
                float4 light = kerr_scatter_light(previous,sample_q,chord,L,radial_uv,mid.z,azimuth,beta);
                emission = emission + scatter_shift(light,g,g4)*(extinction*albedo);
            }
            float dl = h*(1.0f+a2*ct*ct/(sample_r*sample_r))*energy;
            float weight = bh_transfer::emission_weight(tau,extinction,dl);
            sum = sum + emission*weight;
        }
    }
    exhausted = true;
    return sum;
}
#else
__device__ float4 bake_integrate(float3 pos, float3 p, float receiver_energy, const bake_scene &scene,
                                 const cudaTextureObject_t *previous, float albedo,
                                 float step, int maxstep, bool &exhausted)
{
    float lz = pos.x*p.y - pos.y*p.x;
    float4 sum = make_float4(0,0,0,0);
    float tau = 0.0f;
    exhausted = false;
#ifdef USE_VERLET
    // Cache the initial radial force. Frozen probes don't need a light-delay clock.
    float r = length(pos);
    float u = 0.5f/r, a = 1.0f+u, t = r-0.5f;
    float a2 = a*a, a4 = a2*a2;
    float inv4 = 1.0f/a4;
    float force = -a4*a*(2.0f-u)/(t*t*t);
#endif
    for (int s = 0; s < maxstep; ++s) {
        float3 start = pos;
#ifdef USE_VERLET
        float zone = 1.0f;
        if (r > 4.5f && r < 37.0f && fabsf(pos.z) < DISK_HALF_EXTENT + 0.5f)
            zone = 0.05f + 0.0375f*pos.z*pos.z;
        float h = step * fminf(50.0f, fmaxf(0.005f, r-0.54f)) * zone;
#ifdef PHOTON_RING_OPT
        float dist = fabsf(r-1.866025f);
        h *= 0.05f + 0.95f*dist/(dist+0.12f);
#endif
        // Convert the RK2 affine step to optical parameter, then kick, drift, kick.
        h *= inv4;
        float3 p_half = fma_3s3(pos, 0.5f*h*force, p);
        pos = fma_3s3(p_half, h, pos);
        r = length(pos);
        if (r < 0.55f) return sum;

        u = 0.5f/r;
        a = 1.0f+u;
        t = r-0.5f;
        a2 = a*a;
        a4 = a2*a2;
        inv4 = 1.0f/a4;
        force = -a4*a*(2.0f-u)/(t*t*t);
        p = fma_3s3(pos, 0.5f*h*force, p_half);
#else
        bake_step(pos, p, step);
        float r = length(pos);
#endif
        float3 mid = (pos+start)*0.5f;
        float rho2 = mid.x*mid.x + mid.y*mid.y;
        if (rho2 > 24.4974f && rho2 < 1225.0f && fabsf(mid.z) < DISK_HALF_EXTENT) {
            float rho = sqrtf(rho2), azimuth = atan2f(mid.y, mid.x);
            float td, pd;
            tdpd(rho, &td, &pd);
            float energy = td - pd*lz;
            float g = fmaxf(fabsf(receiver_energy/energy), 0.01f), g4 = g*g*g*g;
            float extinction;
            float4 emission = bake_sample(scene, mid, (rho-4.9495f)/30.0505f, azimuth, pd/td, g, g4, extinction);
            if (previous && extinction > 0.f && albedo > 0.f) {
                float4 light = scatter_light(previous,mid,pos-start,rho,azimuth,td,pd);
                emission = emission + scatter_shift(light,g,g4)*(extinction*albedo);
            }
            float dl = bh_transfer::comoving_path_length(length(pos-start), 0.5f/length(mid), energy);
            float weight = bh_transfer::emission_weight(tau, extinction, dl);
            sum = sum + emission*weight;
        }
        if (!isfinite(r)) return make_float4(r,r,r,r);
        if (r < 0.55f || r > 140.0f) return sum;
    }
    exhausted = true;
    return sum;
}
#endif
