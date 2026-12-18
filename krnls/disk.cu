// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Qianyv-Li8262
#include "cuda_vec_math_utils.cuh"
#include "radiative_transfer.h"
#ifndef DISK_HALF_EXTENT
#define DISK_HALF_EXTENT 2.5f
#endif
#ifdef DISK_LOOP
#ifndef DISK_COEFFICIENTS
#error DISK_LOOP requires independent emission/extinction coefficients
#endif
#endif

__device__ __forceinline__ float3 boost(float3 b, float3 vec, float gamma)
{
    float len2 = b.x * b.x + b.y * b.y + b.z * b.z;
    if (len2 < 1e-12f) {
        return vec;
    }
    float3 bnor = b * rsqrtf(len2);
    float3 vv = vec + (gamma - 1.0f) * (bnor * vec) * bnor;
    return vv;
}

__device__ __forceinline__ float tdot(float r)
{
    return (2.0f * r + 1.0f) / sqrtf(1.0f + 4.0f * r * r - 8.0f * r);
}

__device__ __forceinline__ float phidot(float r)
{
    float a = r * sqrtf(r);
    float b = sqrtf(1.0f + 4.0f * r * r - 8.0f * r);
    return 8.0f * a / b / (2.0f * r + 1.0f) / (2.0f * r + 1.0f);
}
__device__ __forceinline__ float3 KelvinToRgb(float Kelvin)
{
    if (Kelvin < 400.01f)
        return make_float3(0.0f, 0.0f, 0.0f);

    // Teef 转换公式
    float Teff = (Kelvin - 6500.0f) / (6500.0f * Kelvin * 2.2f);
    float3 RgbColor;
    RgbColor.x = __expf(2.05539304e4f * Teff); // Red
    RgbColor.y = __expf(2.63463675e4f * Teff); // Green
    RgbColor.z = __expf(3.30145739e4f * Teff); // Blue

    float max_c = fmaxf(fmaxf(1.5f * RgbColor.x, RgbColor.y), RgbColor.z);
    float BrightnessScale = 1.0f / max_c;

    if (Kelvin < 1000.0f) {
        BrightnessScale *= (Kelvin - 400.0f) / 600.0f;
    }
    return RgbColor * BrightnessScale;
}
__device__ __forceinline__ unsigned int pcg_hash(unsigned int input)
{
    unsigned int state = input * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float rand_float(unsigned int seed)
{
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return (float)seed / 4294967296.0f;
}

__device__ __forceinline__ float2 hammersley(int i, int jitternum, unsigned int pixel_idx, unsigned int pixel_idy,
                                             unsigned int frames)
{
    float h_x = (float)i / (float)jitternum;
    unsigned int reversed = __brev(i);
    float h_y = (float)reversed * 2.3283064365386963e-10f;

    float shift_x = rand_float(pixel_idx ^ pcg_hash(pixel_idy) ^ (frames * 1919810));
    float shift_y = rand_float(pixel_idy ^ pcg_hash(pixel_idx * 114514) ^ (frames * 1919810));

    float j_x = h_x + shift_x;
    j_x = j_x - floorf(j_x);

    float j_y = h_y + shift_y;
    j_y = j_y - floorf(j_y);

    return make_float2(j_x, j_y);
}

__device__ float4 disk_emission_dep(float temp, float intensity, cudaTextureObject_t lut_color)
{

    float4 color = tex2D<float4>(lut_color, (temp - 510.0f) / 20000.0f, 0.5f);

    return make_float4(color.x * intensity, color.y * intensity, color.z * intensity, 1.0f);
}
__device__ float4 disk_emission(float temp, float intensity)
{

    float3 color = KelvinToRgb(temp);

    return make_float4(color.x * intensity, color.y * intensity, color.z * intensity, 1.0f);
}
__device__ __forceinline__ void tdpd(float r, float *td, float *pd)
{
    float r2 = r * r;
    float sqrt_term = sqrtf(1.0f + 4.0f * r2 - 8.0f * r);
    float denom = 2.0f * r + 1.0f;

    *td = denom / sqrt_term;

    float a = r * sqrtf(r);
    *pd = 8.0f * a / (sqrt_term * denom * denom);
}
__device__ __forceinline__ float fast_mod2pi(float val)
{
    return val - floorf(val * 0.159154943f) * 6.283185307f;
}

__device__ __forceinline__ float smoothstepf(float edge0, float edge1, float x)
{
    float t = __saturatef((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float visible_weight_soft(float lambda_nm)
{

    float low = smoothstepf(330.0f, 410.0f, lambda_nm);
    float high = 1.0f - smoothstepf(740.0f, 850.0f, lambda_nm);
    return low * high;
}

__device__ __forceinline__ float3 lerp3(float3 a, float3 b, float t)
{
    return a * (1.0f - t) + b * t;
}

__device__ __forceinline__ float3 wavelength_to_rgb(float lambda_nm)
{

    const float UV_FADE0 = 330.0f;
    const float UV_FADE1 = 410.0f;

    const float IR_FADE0 = 720.0f;
    const float IR_FADE1 = 860.0f;
    float uv_to_visible = smoothstepf(UV_FADE0, UV_FADE1, lambda_nm);
    float visible_to_ir = smoothstepf(IR_FADE0, IR_FADE1, lambda_nm);

    float uv_weight = 1.0f - uv_to_visible;
    float ir_weight = visible_to_ir;
    float visible_weight = uv_to_visible * (1.0f - visible_to_ir);

    float l = fminf(fmaxf(lambda_nm, 380.0f), 780.0f);

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;

    if (l < 440.0f) {
        r = -(l - 440.0f) / 60.0f;
        g = 0.0f;
        b = 1.0f;
    } else if (l < 490.0f) {
        r = 0.0f;
        g = (l - 440.0f) / 50.0f;
        b = 1.0f;
    } else if (l < 510.0f) {
        r = 0.0f;
        g = 1.0f;
        b = -(l - 510.0f) / 20.0f;
    } else if (l < 580.0f) {
        r = (l - 510.0f) / 70.0f;
        g = 1.0f;
        b = 0.0f;
    } else if (l < 645.0f) {
        r = 1.0f;
        g = -(l - 645.0f) / 65.0f;
        b = 0.0f;
    } else {
        r = 1.0f;
        g = 0.0f;
        b = 0.0f;
    }

    float edge_factor;
    if (l < 420.0f) {
        edge_factor = 0.3f + 0.7f * (l - 380.0f) / 40.0f;
    } else if (l <= 700.0f) {
        edge_factor = 1.0f;
    } else {
        edge_factor = 0.3f + 0.7f * (780.0f - l) / 80.0f;
    }

    float3 visible_rgb = make_float3(r, g, b) * edge_factor;

    const float3 uv_color = make_float3(0.55f, 0.0f, 1.0f); // 紫色
    const float3 ir_color = make_float3(1.0f, 0.0f, 0.0f);  // 红色

    // 如果你觉得太亮,可以整体降一点:
    const float outside_strength = 0.45f;

    float3 outside_uv = uv_color * outside_strength;
    float3 outside_ir = ir_color * outside_strength;

    float3 out = visible_rgb * visible_weight + outside_uv * uv_weight + outside_ir * ir_weight;

    return out;
}

__device__ __forceinline__ float3 rgb_three_line_frequency_shift(float3 rgb, float g)
{
    g = fmaxf(g, 1e-6f);

    const float lambda_R = 700.0f;
    const float lambda_G = 546.1f;
    const float lambda_B = 435.8f;

    float lR = lambda_R / g;
    float lG = lambda_G / g;
    float lB = lambda_B / g;

    float3 cR = wavelength_to_rgb(lR);
    float3 cG = wavelength_to_rgb(lG);
    float3 cB = wavelength_to_rgb(lB);

    constexpr float green_leaks_to_red = (546.1f - 510.0f) / 70.0f; // ≈ 0.515714
    constexpr float blue_leaks_to_red = (440.0f - 435.8f) / 60.0f;  // ≈ 0.070000

    float3 coeff;
    coeff.y = rgb.y;
    coeff.z = rgb.z;
    coeff.x = rgb.x - green_leaks_to_red * rgb.y - blue_leaks_to_red * rgb.z;

    float3 out = coeff.x * cR + coeff.y * cG + coeff.z * cB;

    float g2 = g * g;
    float g3 = g2 * g;

    out = out * g3;
    out.x = fmaxf(out.x, 0.0f);
    out.y = fmaxf(out.y, 0.0f);
    out.z = fmaxf(out.z, 0.0f);

    return out;
}

#ifdef DISK_SCATTER
#include "scatter/scatter_sh.cuh"

// One leg, from the scattering fluid to either the next probe or the camera.
// x=log2(T/8192 K)/4. Each M_k=sum(I*x^k) translates by x -> x+log2(g)/4.
// Do not clamp temperatures or collapse the mixture to RGB between bounces.
static __device__ __forceinline__ float4 scatter_shift(float4 m, float g, float g4)
{
#ifdef ACCRE_DISK_DOPPLER_FOLLOW_BKGD
    float3 rgb = make_float3(fmaxf(m.x,0.f), fmaxf(m.y,0.f), fmaxf(m.z,0.f));
    float3 c = rgb_three_line_frequency_shift(rgb,g)*g;
    return make_float4(c.x,c.y,c.z,0);
#else
    if (m.x <= 0.f) return make_float4(0,0,0,0);
    float d = 0.25f*log2f(g);
    return make_float4(m.x, m.y+d*m.x,
        m.z+d*(2.f*m.y+d*m.x),
        m.w+d*(3.f*m.z+d*(3.f*m.y+d*m.x)))*g4;
#endif
}

// Two-point Gaussian quadrature in log temperature, exact for a mixture of
// two temperatures. A single line (or roundoff at zero variance) needs one tap.
static __device__ __forceinline__ float4 scatter_color(float4 m, cudaTextureObject_t lut)
{
#ifdef ACCRE_DISK_DOPPLER_FOLLOW_BKGD
    return m;
#else
    if (m.x <= 0.f) return make_float4(0,0,0,0);
    float inv = 1.f/m.x, mean = m.y*inv;
    float var = m.z*inv - mean*mean;
    if (var <= 1.e-6f)
        return disk_emission_dep(fmaxf(1000.f,exp2f(13.f+4.f*mean)), m.x, lut);
    float third = m.w*inv - mean*(mean*mean + 3.f*var);
    float h = 0.5f*third/var;
    float d = sqrtf(h*h+var);
    float w = __saturatef(0.5f+0.5f*h/d);
    // Quantized near-monochromatic moments can give an outlying node with
    // negligible weight. Above 20510 K the disk texture already clamps.
    float lo = fmaxf(1000.f,exp2f(fminf(15.f,13.f+4.f*(mean+h-d))));
    float hi = fmaxf(1000.f,exp2f(fminf(15.f,13.f+4.f*(mean+h+d))));
    return disk_emission_dep(lo,m.x*w,lut) + disk_emission_dep(hi,m.x*(1.f-w),lut);
#endif
}
#endif

#ifdef USE_KERR
#include "kerr.cuh"
#elif defined(USE_VERLET) + defined(USE_RK2) + defined(USE_RK4) > 1
#error "Select only one disk integrator"
#endif

#if defined(USE_VERLET) && !defined(USE_KERR)
// In optical parameter s, dx/ds = p and dp/ds = grad(n^2)/2 = force * x.
// Cache the endpoint for the next kick and for ds/dlambda = (1+u)^-4.
static __device__ __forceinline__ void verlet_geometry(float r, float &inv4, float &n, float &force)
{
    float u = 0.5f / r;
    float b = 1.0f + u;
    float b2 = b * b;
    float b4 = b2 * b2;
    float t = r - 0.5f;
    inv4 = 1.0f / b4;
    n = b2 * b / (1.0f - u);
    force = -b4 * b * (2.0f - u) / (t * t * t);
}
#endif

extern "C" __global__ void
blackholekernel(cudaSurfaceObject_t raw_img, cudaTextureObject_t tex_obj, cudaTextureObject_t prebaked_disk,
                cudaTextureObject_t lut_color, const float time, const float cam_pos_x, const float cam_pos_y,
                const float cam_pos_z, const float fwd_x, const float fwd_y, const float fwd_z, const float right_x,
                const float right_y, const float right_z, const float up_x, const float up_y, const float up_z,
                const float vfwd, const float vright, const float vup, const int imgwidth, const int imgheight,
                const float physwidth, const float physheight, const float focal_length, const float step,
                const int maxstep, const int jitternum,
#ifdef DISK_LOOP
                cudaTextureObject_t prebaked_disk_b, const float loop_period,
                const float loop_reference_time, const float loop_epoch,
#endif
#ifdef DISK_SCATTER
                const cudaTextureObject_t *scatter_tables, float scatter_albedo,
#endif
                const int frames

)
{

    float3 fwd = make_float3(fwd_x, fwd_y, fwd_z);
    float3 right = make_float3(right_x, right_y, right_z);
    float3 up = make_float3(up_x, up_y, up_z);

    float3 beta = make_float3(vfwd, vright, vup);
    float gamma = rsqrtf(1 - (beta.x * beta.x + beta.y * beta.y + beta.z * beta.z));
    int pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel_idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (pixel_idx >= imgwidth || pixel_idy >= imgheight)
        return;
#ifdef DISK_LOOP
    // Remove whole observer periods first for stable t versus t+T evaluation.
    // The FULL light delay is still subtracted separately at each ray sample.
    double loop_time = double(time) - double(loop_epoch);
    loop_time -= floor(loop_time / double(loop_period)) * double(loop_period);
#endif
    float4 buffer = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float jitterx;
    float jittery;
    float physical_x;
    float physical_y;
#ifdef USE_KERR
    const float a = KERR_A, a2 = a*a;
    const float horizon = 1.0f + sqrtf(1.0f-a2);
    const float outer = 141.0f + (1.0f-a2)/560.0f;
    const float inner = kerr_inner_radius();
#else
    float3 cam_pos = make_float3(cam_pos_x, cam_pos_y, cam_pos_z);
    float r = length(cam_pos);
    float u = 1.0f / (2.0f * r);
    float upl = 1.0f + u;
    float umi = 1.0f - u;
    float factor = upl / umi;
    float n = upl * upl * upl / umi;
    float3 beta_global = beta.x * fwd + beta.y * right + beta.z * up;
    float3 e0 = beta_global * gamma / (upl * upl);
    float3 e1_fwd = boost(beta, make_float3(1.0f, 0.0f, 0.0f), gamma);
    e1_fwd = (e1_fwd.x * fwd + e1_fwd.y * right + e1_fwd.z * up) / (upl * upl);
    float3 e2_right = boost(beta, make_float3(0.0f, 1.0f, 0.0f), gamma);
    e2_right = (e2_right.x * fwd + e2_right.y * right + e2_right.z * up) / (upl * upl);
    float3 e3_up = boost(beta, make_float3(0.0f, 0.0f, 1.0f), gamma);
    e3_up = (e3_up.x * fwd + e3_up.y * right + e3_up.z * up) / (upl * upl);
#endif
    for (int i = 0; i < jitternum; ++i) {

        float2 jit = hammersley(i, jitternum, (unsigned int)pixel_idx, (unsigned int)pixel_idy, 1);
        jitterx = jit.x;
        jittery = jit.y;
        physical_x = (((float)pixel_idx + jitterx) / (float)imgwidth - 0.5f) * physwidth;
        physical_y = (((float)pixel_idy + jittery) / (float)imgheight - 0.5f) * physheight;
        float3 cam_pos = make_float3(cam_pos_x, cam_pos_y, cam_pos_z);
        float delta_t = 0.0f;

        // float r_pixel = sqrtf(physical_x * physical_x + physical_y * physical_y);
        // float theta = r_pixel / focal_length;
        // float sin_theta, cos_theta;
        // sincosf(theta, &sin_theta, &cos_theta);
        // float c_phi = 0.0f;
        // float s_phi = 0.0f;
        // if (r_pixel > 1e-6f) {
        //     c_phi = physical_x / r_pixel;
        //     s_phi = physical_y / r_pixel;
        // }
        // float3 tmp1 = make_float3(cos_theta, (sin_theta * c_phi), -(sin_theta * s_phi));
        float3 tmp1 = normalize(make_float3(focal_length, physical_x, -physical_y));
#ifndef NO_DEPTH_JITTER
        unsigned int depth_seed = pcg_hash(pixel_idx ^ pcg_hash(pixel_idy ^ pcg_hash(i ^ pcg_hash(frames))));
        float depth_jitter = (float)depth_seed / 4294967296.0f;
#endif

#ifdef USE_KERR
        // Boost the incoming photon from camera axes into the ZAMO frame.
        float3 local = gamma*beta - boost(beta,tmp1,gamma);
        float3 incoming = normalize(local.x*fwd + local.y*right + local.z*up);
        float3 q, v;
        float e, L, Q, r;
        if (length(cam_pos) <= 0.5f*(horizon-1.0f)) continue;
        float norm = kerr_launch(cam_pos,incoming,&q,&v,&e,&L,&Q);
        float camera_energy = 1.0f/(gamma*(1.0f-beta*tmp1)*norm);
        float k3 = 3.0f*(Q+(L-a*e)*(L-a*e));
        float2 rates;
        float3 acc = kerr_rhs(q,e,L,Q,k3,&r,&rates);
        if (!(r > horizon)) continue;
        float chi = 0.0f;
        float4 accumulated_color = make_float4(0,0,0,0);
        bool flag = true;
        for (int s = 0; s < maxstep && flag; ++s) {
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
#ifndef NO_DEPTH_JITTER
            if (s == 0) h *= 1.0f - 0.5f*depth_jitter;
#endif
            float3 start = q;
            float chi0 = chi;
            float t0 = delta_t;
            float3 chord;
            if (near_disk) {
                // Velocity Verlet. One new field evaluation per volume segment.
                chord = fma_3s3(acc,0.5f*h,v);
                q = fma_3s3(chord,h,q);
                float2 next;
                acc = kerr_rhs(q,e,L,Q,k3,&r,&next);
                if (!(r > horizon)) break;
                v = fma_3s3(acc,0.5f*h,chord);
                chi += 0.5f*h*(rates.x+next.x);
                delta_t += 0.5f*h*(rates.y+next.y);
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
                    delta_t += (h/6.0f)*(rates.y+4.0f*gb.y+gc.y);
                    acc = last;
                    rates = next;
                    break;
                }
                if (!(r > horizon) || (r >= outer && q*v >= 0.0f)) break;
                continue;
            }
#ifdef RAND_SAMP_DISK
            float f = rand_float(pcg_hash(pixel_idx ^ pcg_hash(pixel_idy ^ pcg_hash(s ^ pcg_hash(i)))));
#else
            float f = 0.5f;
#endif
            float3 sample_q = fma_3s3(q-start,f,start);
            float sample_r = length(sample_q);
            float z_cos = sample_q.z/sample_r;
            float scale = 0.5f*(sample_r-1.0f+sqrtf((sample_r-1.0f)*(sample_r-1.0f)-(1.0f-a2)))/sample_r;
            float3 temp = sample_q*scale;
            float t_use = t0 + f*(delta_t-t0);
#else
        float r = length(cam_pos);
        float u = 1.0f / (2.0f * r);
        float upl = 1.0f + u;
        float umi = 1.0f - u;
        float factor = upl / umi;
        float3 d = normalize(tmp1.x * e1_fwd + tmp1.y * e2_right + tmp1.z * e3_up - 1.0f * e0);
#ifndef NO_DEPTH_JITTER
        cam_pos = cam_pos + d * (depth_jitter * fmaxf((r - 1.5f), 0.0f) / 10.0f * step);
#ifdef USE_VERLET
        r = length(cam_pos);
#endif
#endif
#ifdef USE_VERLET
        float inv4, n, force;
        verlet_geometry(r, inv4, n, force);
#else
        float n = upl * upl * upl / umi;
#endif
        float3 p = d * n;
        float3 p_init = p;
        float lz = cam_pos.x * p.y - cam_pos.y * p.x;
        bool flag = true;
        // xyz: integrated radiance; w: accumulated optical depth (not alpha).
        float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int s = 0; s < maxstep && flag; ++s) {
            float3 prev_pos = cam_pos;
            float prev_dt = delta_t;

#ifdef USE_RK4 // This is the RK4 method
            // step1
            float rmhalf = r - 0.5f;
            float g = -fmaxf(0.0f, upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf));
            float uplsq = upl * upl;
            float uu = 1.0f / (uplsq * uplsq);
            float3 k11 = p * uu;
            float3 k12 = g * cam_pos;
            float k_t1 = uplsq / (umi * umi);

            // calc step length
            bool in_disk_volume = (r > 4.5f && r < (DISK_HALF_EXTENT > 2.5f ? 37.0f : 27.0f) && fabsf(cam_pos.z) < (DISK_HALF_EXTENT + 0.5f));
            float zone_multiplier = in_disk_volume ? (0.05f + 0.15f * (cam_pos.z * cam_pos.z * 0.25f)) : 1.0f;
            float current_step =
                step * fminf(50.0f, fmaxf(0.005f, r - 0.54f)) * zone_multiplier * 5.0f; // 这里RK4放宽步长为5倍
#ifdef PHOTON_RING_OPT
            float dist_to_ps = fabsf(r - 1.866025f);
            float ps_multiplier = 0.05f + 0.95f * (dist_to_ps / (dist_to_ps + 0.12f));
            current_step *= ps_multiplier;
#endif
            // step2
            float stephalf = current_step * 0.5f;
            float3 pos_tmp = cam_pos + (stephalf)*k11;
            r = length(pos_tmp);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            rmhalf = r - 0.5f;
            g = -fmaxf(0.0f, upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf));
            uplsq = upl * upl;
            uu = 1.0f / (uplsq * uplsq);
            float3 k21 = (p + (stephalf)*k12) * uu;
            float3 k22 = pos_tmp * g;
            float k_t2 = uplsq / (umi * umi);

            // step3
            pos_tmp = cam_pos + (stephalf)*k21;
            r = length(pos_tmp);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            rmhalf = r - 0.5f;
            g = -fmaxf(0.0f, upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf));
            uplsq = upl * upl;
            uu = 1.0f / (uplsq * uplsq);
            float3 k31 = (p + (stephalf)*k22) * uu;
            float3 k32 = pos_tmp * g;
            float k_t3 = uplsq / (umi * umi);

            // step4
            pos_tmp = cam_pos + current_step * k31;
            r = length(pos_tmp);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            rmhalf = r - 0.5f;
            g = -fmaxf(0.0f, upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf));
            uplsq = upl * upl;
            uu = 1.0f / (uplsq * uplsq);
            float3 k41 = (p + current_step * k32) * uu;
            float3 k42 = pos_tmp * g;
            float k_t4 = uplsq / (umi * umi);

            // concat results and update var
            stephalf = current_step * 0.16666666667f;
            cam_pos = cam_pos + (stephalf) * (k11 + k41 + 2.0f * k21 + 2.0f * k31);
            p = p + (stephalf) * (k12 + k42 + 2.0f * k22 + 2.0f * k32);
            delta_t += stephalf * (k_t1 + k_t4 + 2.0f * k_t2 + 2.0f * k_t3);

            // epilogues
            r = length(cam_pos);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            n = upl * upl * upl / umi;
            p = normalize(p) * n;
#else
            // RK2 and Verlet share the same affine step budget, including inside the disk.
            bool in_disk_volume = (r > 4.5f && r < 37.0f && fabsf(cam_pos.z) < (DISK_HALF_EXTENT + 0.5f));
            float zone_multiplier = in_disk_volume ? (0.05f + 0.15f * (cam_pos.z * cam_pos.z * 0.25f)) : 1.0f;
            float current_step = step * fminf(50.0f, fmaxf(0.005f, r - 0.54f)) * zone_multiplier;
#ifdef PHOTON_RING_OPT
            float dist_to_ps = fabsf(r - 1.866025f);
            float ps_multiplier = 0.05f + 0.95f * (dist_to_ps / (dist_to_ps + 0.12f));
            current_step *= ps_multiplier;
#endif

#ifdef USE_VERLET
            float h = current_step * inv4;
            float3 p_half = fma_3s3(cam_pos, 0.5f * h * force, p);
            cam_pos = fma_3s3(p_half, h, cam_pos);
            r = length(cam_pos);
            if (r < 0.55f)
                break;

            float n0 = n;
            verlet_geometry(r, inv4, n, force);
            p = fma_3s3(cam_pos, 0.5f * h * force, p_half);
            // Discrete optical action: chord kinetic term + trapezoidal n^2 term.
            delta_t += 0.25f * h * (2.0f * (p_half * p_half) + n0 * n0 + n * n);
#else // RK2 (also the fallback for callers without an integrator macro)
            // step 1
            float rmhalf = r - 0.5f;
            float g = -upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf);
            float uplsq = upl * upl;
            float uu = 1.0f / (uplsq * uplsq);
            float3 k11 = p * uu;
            float3 k12 = g * cam_pos;

            // step 2
            float stephalf = current_step * 0.5f;
            float3 pos_tmp = cam_pos + (stephalf)*k11;
            r = length(pos_tmp);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            rmhalf = r - 0.5f;
            g = -upl * (2.0f - u) / (rmhalf * rmhalf * rmhalf);
            uplsq = upl * upl;
            uu = 1.0f / (uplsq * uplsq);
            float3 k21 = (p + (stephalf)*k12) * uu;
            float3 k22 = pos_tmp * g;
            float k_t2 = uplsq / (umi * umi);

            cam_pos = cam_pos + (current_step) * (k21);
            p = p + (current_step) * (k22);
            delta_t += current_step * k_t2;
            r = length(cam_pos);
            u = 1.0f / (2.0f * r);
            upl = 1.0f + u;
            umi = 1.0f - u;
            n = upl * upl * upl / umi;
            p = normalize(p) * n;
#endif
#endif
#ifdef RAND_SAMP_DISK
            float rand = rand_float(pcg_hash(pixel_idx ^ pcg_hash(pixel_idy ^ pcg_hash(s ^ pcg_hash(i)))));
            // float3 temp = make_float3((cam_pos.x * rand + prev_pos.x * (1.0f - rand)),
            //                           (cam_pos.y * rand + prev_pos.y * (1.0f - rand)), 0.0f);
            float3 temp = cam_pos * rand + prev_pos * (1.0f - rand);
            float t_use = (delta_t * rand + prev_dt * (1.0f - rand));
#else
            float3 temp = (cam_pos + prev_pos) * 0.5f;
            float t_use = (prev_dt + delta_t) * 0.5f;
#endif
#endif // USE_KERR
            float r_disk_sq = temp.x * temp.x + temp.y * temp.y;
#ifdef USE_KERR
            bool indisk = (r_disk_sq > inner*inner && r_disk_sq < 1225.0f && fabsf(temp.z) < DISK_HALF_EXTENT);
#else
            bool indisk = (r_disk_sq > 24.4974f && r_disk_sq < 1225.0f && fabsf(temp.z) < DISK_HALF_EXTENT);
#endif

            if (indisk) {
                float r_disk = sqrtf(r_disk_sq); // 差动旋转

                float td, pd;
#ifdef USE_KERR
                float fluid_beta;
                float radial_uv = (r_disk-inner)/(35.0f-inner);
                kerr_orbit(sample_r,z_cos,r_disk,&td,&pd,&fluid_beta);
#else
                float radial_uv = (r_disk-4.9495f)/30.0505f;
                tdpd(r_disk, &td, &pd);
#endif
#ifdef DISK_LOOP
                // All clocks use coordinate M units. Turnover AND rotation
                // refer to this emission event, including its light delay.
                double cycle = (loop_time - double(t_use)) / double(loop_period) + 0.5;
                double qa = cycle - floor(cycle);
                double qb = qa + 0.5;
                qb -= floor(qb);
                float ta = float(double(loop_reference_time) + double(loop_period) * (qa - 0.5));
                float tb = float(double(loop_reference_time) + double(loop_period) * (qb - 0.5));
                float wa = 0.5f - 0.5f * cosf(float(6.283185307179586 * qa));
                float wb = 1.0f - wa; // zero weight AND slope hide each reset
                float rot = pd * ta / td;
#else
                float rot = pd * (time - t_use) / td;
#endif

                float azimuth = atan2f(temp.y, temp.x);
#ifdef USE_KERR
                azimuth += chi0 + f*(chi-chi0);
#endif
                float phi_final = azimuth + rot;
                phi_final = fast_mod2pi(phi_final);

                float4 parameters = tex3D<float4>(prebaked_disk,
                                                  phi_final * 0.15915494f,        // x → phi
                                                  (temp.z / DISK_HALF_EXTENT) / 2 + 0.5f,     // y → z
                                                  radial_uv);

#ifdef DISK_LOOP
                float phi_b = fast_mod2pi(azimuth + pd * tb / td);
                float4 parameters_b = tex3D<float4>(prebaked_disk_b, phi_b * 0.15915494f,
                    (temp.z / DISK_HALF_EXTENT) / 2 + 0.5f, radial_uv);
                // Same physical bulk velocity for both pattern populations.
                parameters.x = wa * parameters.x + wb * parameters_b.x;
#endif

#ifdef USE_KERR
                float energy = td*e + pd*L;
                float g = fmaxf(camera_energy/energy,0.01f);
                float g4 = g*g*g*g;
                float fluid_step = h*(1.0f+a2*z_cos*z_cos/(sample_r*sample_r))*energy;
#else
                float g = fmaxf((fabsf((factor * gamma + p_init * e0) / (td - pd * lz)) - 1.0f) * 1.0f + 1.0f, 0.01f);
                float g4 = g * g * g * g;
                float step_len = length(cam_pos - prev_pos);
                float fluid_step = bh_transfer::comoving_path_length(step_len, 0.5f / length(temp), td - pd * lz);
#endif
#if defined(DISK_COEFFICIENTS)
                float step_opacity=fmaxf(parameters.x,0.0f)*fluid_step;
#elif defined(OPACITY_CHANGE)
                // w is the baked cold-core fraction (zero in legacy textures).
                // The local cloud mask controls opacity independently of color.
                float cold_fraction = __saturatef(parameters.w);
                float opacity_scale = 0.6f + 8.4f * cold_fraction;
                float step_opacity = fmaxf(parameters.x, 0.0f) * opacity_scale * fluid_step;
#else
                // Legacy appearance mode additionally couples opacity to brightness.
                float kzg4 = 2.0f * parameters.z;
                float step_opacity = fmaxf(parameters.x, 0.0f) * 1.7f * fluid_step *
                                     bh_transfer::absorbed_fraction(kzg4 * kzg4);
#endif
#ifndef ACCRE_DISK_DOPPLER_FOLLOW_BKGD // DO NOT USE UNLESS U KNOW WHAT UR DOING
                float4 emission = disk_emission_dep(fmaxf(parameters.y * g, 1000.0f), parameters.z * g4, lut_color);
#ifdef DISK_LOOP
                float4 emission_b = disk_emission_dep(fmaxf(parameters_b.y * g, 1000.0f), parameters_b.z * g4, lut_color);
                emission = emission * wa + emission_b * wb;
#endif
#else
                float4 color = tex2D<float4>(lut_color, (parameters.y - 510.0f) / 20000.0f, 0.5f);
                // rgb_three_line_frequency_shift already includes g^3.
                float intensity = parameters.z * g;
                float3 rgb = make_float3(color.x, color.y, color.z);
                float3 shifted_rgb = rgb_three_line_frequency_shift(rgb, g);
                float4 emission = make_float4(shifted_rgb.x * intensity, shifted_rgb.y * intensity, shifted_rgb.z * intensity, 1.0f);
#ifdef DISK_LOOP
                float4 color_b = tex2D<float4>(lut_color, (parameters_b.y - 510.0f) / 20000.0f, 0.5f);
                float3 shifted_b = rgb_three_line_frequency_shift(make_float3(color_b.x, color_b.y, color_b.z), g);
                float intensity_b = parameters_b.z * g;
                float4 emission_b = make_float4(shifted_b.x * intensity_b, shifted_b.y * intensity_b, shifted_b.z * intensity_b, 1.0f);
                emission = emission * wa + emission_b * wb;
#endif
#endif

#if defined(OPACITY_CHANGE) && !defined(DISK_COEFFICIENTS)
                // Keep j = 1.7 * density * intensity independent of opacity_scale.
                // emission is the source function j / sigma, integrated below.
                emission = emission * (1.7f / opacity_scale);
#endif

#ifdef DISK_COEFFICIENTS
#ifdef DISK_SCATTER
                if (scatter_tables && parameters.x > 0.f && scatter_albedo > 0.f) {
#ifdef USE_KERR
                    float4 light = kerr_scatter_light(scatter_tables,sample_q,chord,L,radial_uv,temp.z,azimuth,fluid_beta);
#else
                    float4 light = scatter_light(scatter_tables,temp,cam_pos-prev_pos,r_disk,azimuth,td,pd);
#endif
                    float4 scattered = scatter_color(scatter_shift(light,g,g4),lut_color);
                    emission = emission + scattered*(parameters.x*scatter_albedo);
                }
#endif
                float weight=bh_transfer::emission_weight(accumulated_color.w,parameters.x,fluid_step);
#else
                float weight = bh_transfer::segment_weight(accumulated_color.w, step_opacity);
#endif
                accumulated_color.x = __fmaf_rn(emission.x, weight, accumulated_color.x);
                accumulated_color.y = __fmaf_rn(emission.y, weight, accumulated_color.y);
                accumulated_color.z = __fmaf_rn(emission.z, weight, accumulated_color.z);
#ifdef OPACITY_CHANGE
                constexpr float optical_depth_cutoff = 9.21034037f; // T < 1e-4
#else
                constexpr float optical_depth_cutoff = 4.60517019f; // T < 0.01
#endif
#ifndef DISK_COEFFICIENTS
                if (accumulated_color.w > optical_depth_cutoff) {
                    flag = false;
                }
#endif
            }

#ifndef USE_KERR
            // Beyond the outer radius only outgoing rays have escaped: the camera may sit there.
            if (r < 0.55f || (r > 140.0f && cam_pos * p >= 0.0f)) {
                flag = false;
            }
#endif
            // if (pixel_idx == 2000 && pixel_idy == 1500){
            //     printf("Debug,xyz: %f,%f,%f,step: %f,indisk:%d,steps:
            //     %d,buffer1:%f\n",cam_pos.x,cam_pos.y,cam_pos.z,current_step,indisk,s,accumulated_color.x);
            // }
        }

        float4 color;
#ifdef USE_KERR
        // Only escaped rays see the sky. Capture and step exhaustion keep foreground light.
        if (r >= outer && isfinite(r) && e > 0.0f) {
            float delta = r*r-2.0f*r+a2;
            float3 tangent = v + rates.x*make_float3(-q.y,q.x,0.0f);
            tangent = tangent + q*((rsqrtf(delta)-1.0f/r)*(q*v)/r);
            float sn, cs;
            sincosf(chi,&sn,&cs);
            float3 final_dir = normalize(make_float3(cs*tangent.x-sn*tangent.y,
                                                     sn*tangent.x+cs*tangent.y,tangent.z));
#else
        if (r >= 0.55f && !isnan(r)) {

            float3 final_dir = normalize(p);
#endif

            float phi = atan2f(final_dir.y, -final_dir.x);
            float theta = asinf(-final_dir.z);

            float tex_u = phi * 0.1591549f + 0.5f;
            float tex_v = theta * 0.3183099f + 0.5f;

            float4 bkgd = tex2D<float4>(tex_obj, tex_u, tex_v);
#ifndef NO_BKGD_DOPPLER
            // 静止无穷远星空的频移因子。
            // 你的 p_init 是反向追踪动量,所以这里和吸积盘 numerator 保持一致。
#ifdef USE_KERR
            float g_sky = camera_energy/e;
#else
            float g_sky = factor * gamma + p_init * e0;
#endif
            g_sky = fabsf(g_sky);
            // 避免极端数值。
            // 波长本身已经 clamp 到 [380,780],
            // 但 g^3 亮度仍可能爆,所以这里可以给一个上限。
            // 如果你希望完全物理夸张,可以删掉 fminf。
            g_sky = fmaxf(g_sky, 1e-4f);
            g_sky = fminf(g_sky, 20.0f);
            // 如果 tex_obj 已经是 linear RGB,直接使用。
            // 如果 tex_obj 是普通 sRGB 贴图,理论上应该先 sRGB -> linear。
            float3 bkgd_rgb = make_float3(bkgd.x, bkgd.y, bkgd.z);
            // 三谱线艺术化频移
            float3 shifted_rgb = rgb_three_line_frequency_shift(bkgd_rgb, g_sky);
            bkgd.x = shifted_rgb.x;
            bkgd.y = shifted_rgb.y;
            bkgd.z = shifted_rgb.z;
            // float g3 = g_sky * g_sky * g_sky;
            // bkgd.x = bkgd_rgb.x * g3;
            // bkgd.y = bkgd_rgb.y * g3;
            // bkgd.z = bkgd_rgb.z * g3;
#endif

            color = accumulated_color + bkgd * __expf(-accumulated_color.w);

        } else {

            color = accumulated_color;
        }

        buffer = buffer + color;
    }
    buffer = buffer * (1.0f / (float)jitternum);
    // int pixel_index = (pixel_idy * imgwidth + pixel_idx);
    surf2Dwrite<float4>(make_float4(buffer.x, buffer.y, buffer.z, 0.0), raw_img, pixel_idx * sizeof(float4), pixel_idy);
}
