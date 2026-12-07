#include "models/common/sampler.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace h3::model {
namespace {

constexpr int k_threads = 256;

__device__ float blend(float a, float p, float b, float q) { return __fadd_rn(__fmul_rn(a, p), __fmul_rn(b, q)); }

__device__ __forceinline__ float effective_mask(float m, std::size_t i, std::size_t video_floats, float diff_threshold) {
  if (diff_threshold >= 0.f && i < video_floats) return (m > 1e-6f && m > diff_threshold) ? 1.f : 0.f;
  return m;
}

__global__ void mask_input_kernel(const float* __restrict__ x, const float* __restrict__ noise,
                                  const float* __restrict__ clean, const float* __restrict__ mask,
                                  float* __restrict__ x_in, std::size_t video_floats, std::size_t floats, float aug,
                                  float audio_factor, float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
  const float injected =
      i < video_floats ? blend(aug, clean[i], 1.f - aug, noise[i]) : __fmul_rn(clean[i], audio_factor);
  x_in[i] = blend(x[i], m, injected, 1.f - m);
}

__global__ void mask_output_kernel(const float* __restrict__ clean, const float* __restrict__ mask,
                                   float* __restrict__ denoised, std::size_t video_floats, std::size_t floats,
                                   float diff_threshold) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float m = effective_mask(mask[i], i, video_floats, diff_threshold);
    denoised[i] = blend(denoised[i], m, clean[i], 1.f - m);
  }
}

__global__ void step_lcm_kernel(const float* __restrict__ denoised, const float* __restrict__ noise,
                                float* __restrict__ x, std::size_t floats, float sigma_next) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) x[i] = blend(sigma_next, noise[i], 1.f - sigma_next, denoised[i]);
}

__global__ void step_euler_kernel(const float* __restrict__ denoised, float* __restrict__ x, std::size_t floats,
                                  float sigma, float dt) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float v = __fdiv_rn(__fsub_rn(x[i], denoised[i]), sigma);
    x[i] = __fadd_rn(x[i], __fmul_rn(dt, v));
  }
}

__global__ void cfg_combine_kernel(float* __restrict__ cond, const float* __restrict__ uncond, float cfg_scale,
                                   std::size_t floats) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < floats) {
    const float diff = __fsub_rn(cond[i], uncond[i]);
    cond[i] = __fadd_rn(uncond[i], __fmul_rn(cfg_scale, diff));
  }
}

__global__ void step_er_sde_kernel(const float* __restrict__ denoised, const float* __restrict__ step_noise,
                                   float* __restrict__ x, float* __restrict__ old_denoised,
                                   float* __restrict__ old_denoised_d, std::size_t floats, steps::ErSdeCoeffs c) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= floats) return;
  const float d = denoised[i];
  float x_new = __fadd_rn(__fmul_rn(c.c_x, x[i]), __fmul_rn(c.c_d, d));
  if (c.stage >= 2) {
    const float d1 = __fmul_rn(__fsub_rn(d, old_denoised[i]), c.inv_dl1);
    x_new = __fadd_rn(x_new, __fmul_rn(c.c_d1, d1));
    if (c.stage >= 3) {
      const float d2 = __fmul_rn(__fsub_rn(d1, old_denoised_d[i]), c.inv_dl2);
      x_new = __fadd_rn(x_new, __fmul_rn(c.c_d2, d2));
    }
    old_denoised_d[i] = d1;
  }
  if (c.c_noise > 0.f && step_noise != nullptr) {
    x_new = __fadd_rn(x_new, __fmul_rn(c.c_noise, step_noise[i]));
  }
  x[i] = x_new;
  old_denoised[i] = d;
}

void copy_floats(const float* from, float* to, std::size_t floats, cudaStream_t stream) {
  if (from != to && floats > 0)
    CUDA_CHECK(cudaMemcpyAsync(to, from, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

}

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold) {
  if (mask == nullptr) return copy_floats(x, x_in, floats, stream);
  if (floats == 0) return;
  mask_input_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      x, noise, clean, mask, x_in, video_floats, floats, aug, audio_factor, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold, std::size_t video_floats) {
  if (mask == nullptr || floats == 0) return;
  mask_output_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      clean, mask, denoised, video_floats, floats, diff_threshold);
  CUDA_CHECK(cudaGetLastError());
}

void lcm(const float* denoised, const float* step_noise, float* x, std::size_t floats, float sigma_next,
         cudaStream_t stream) {
  if (sigma_next <= 0.f) return copy_floats(denoised, x, floats, stream);
  if (floats == 0) return;
  step_lcm_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(denoised, step_noise, x, floats, sigma_next);
  CUDA_CHECK(cudaGetLastError());
}

void euler(const float* denoised, float* x, std::size_t floats, float sigma, float sigma_next, cudaStream_t stream) {
  if (sigma_next <= 0.f || sigma <= 0.f) return copy_floats(denoised, x, floats, stream);
  if (floats == 0) return;
  const float dt = sigma_next - sigma;
  step_euler_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(denoised, x, floats, sigma, dt);
  CUDA_CHECK(cudaGetLastError());
}

ErSdeCoeffs er_sde_coeffs(const float* sigmas, int step, int stage_idx, float shift_video, float s_noise) {
  ErSdeCoeffs c{};
  if (sigmas[step + 1] <= 0.f) {
    c.stage = 0;
    return c;
  }
  auto sigma_adj = [&](int k) -> double {
    double s = double(sigmas[k]);
    if (k == 0 && s >= 1.0) {
      const double sh = (shift_video > 0.f) ? double(shift_video) : 1.0;
      const double t = 1.0 - 1e-4;
      s = sh * t / (1.0 + (sh - 1.0) * t);
    }
    if (s >= 1.0 - 1e-7) s = 1.0 - 1e-7;
    if (s < 1e-7) s = 1e-7;
    return s;
  };
  auto er_lambda = [&](int k) -> double {
    const double s = sigma_adj(k);
    return s / (1.0 - s);
  };
  auto noise_scaler = [](double lam) -> double {
    return lam * (std::exp(std::pow(lam, 0.3)) + 10.0);
  };

  const double s_cur = sigma_adj(step);
  const double s_nxt = sigma_adj(step + 1);
  const double lam_s = s_cur / (1.0 - s_cur);
  const double lam_t = s_nxt / (1.0 - s_nxt);
  const double alpha_s = 1.0 - s_cur;
  const double alpha_t = 1.0 - s_nxt;
  const double r_alpha = alpha_t / alpha_s;
  const double ns_s = noise_scaler(lam_s);
  const double ns_t = noise_scaler(lam_t);
  const double r = ns_t / ns_s;

  c.stage = std::min(3, std::max(0, stage_idx) + 1);
  if (step < 1) c.stage = std::min(c.stage, 1);
  if (step < 2) c.stage = std::min(c.stage, 2);
  c.c_x = float(r_alpha * r);
  c.c_d = float(alpha_t * (1.0 - r));

  if (c.stage >= 2) {
    const double lam_prev1 = er_lambda(step - 1);
    const double dl1 = lam_s - lam_prev1;
    if (std::abs(dl1) <= 1e-12) {
      c.stage = 1;
    } else {
      constexpr int k_points = 200;
      const double dt = lam_t - lam_s;
      const double h = -dt / double(k_points);
      double s_int = 0.0, su_int = 0.0;
      for (int p = 0; p < k_points; ++p) {
        const double lp = lam_t + double(p) * h;
        const double inv_sc = 1.0 / noise_scaler(lp);
        s_int += inv_sc;
        su_int += (lp - lam_s) * inv_sc;
      }
      s_int *= h;
      su_int *= h;
      c.inv_dl1 = float(1.0 / dl1);
      c.c_d1 = float(alpha_t * (dt + s_int * ns_t));
      if (c.stage >= 3) {
        const double lam_prev2 = er_lambda(step - 2);
        const double dl2 = (lam_s - lam_prev2) * 0.5;
        if (std::abs(dl2) <= 1e-12) {
          c.stage = 2;
        } else {
          c.inv_dl2 = float(1.0 / dl2);
          c.c_d2 = float(alpha_t * (0.5 * dt * dt + su_int * ns_t));
        }
      }
    }
  }

  if (s_noise > 0.f) {
    const double var = lam_t * lam_t - lam_s * lam_s * r * r;
    c.c_noise = (var > 0.0) ? float(alpha_t * double(s_noise) * std::sqrt(var)) : 0.f;
  }
  return c;
}

void er_sde(const float* denoised, const float* step_noise, float* x, float* old_denoised, float* old_denoised_d,
            std::size_t floats, const ErSdeCoeffs& coeffs, cudaStream_t stream) {
  if (coeffs.stage == 0) return copy_floats(denoised, x, floats, stream);
  if (floats == 0) return;
  step_er_sde_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(
      denoised, step_noise, x, old_denoised, old_denoised_d, floats, coeffs);
  CUDA_CHECK(cudaGetLastError());
}

void er_sde_cpu(const float* denoised, const float* step_noise, float* x, float* old_denoised, float* old_denoised_d,
                std::size_t floats, const ErSdeCoeffs& c) {
  if (floats == 0) return;
  if (c.stage == 0) {
    if (denoised != x) std::memcpy(x, denoised, floats * sizeof(float));
    return;
  }
  for (std::size_t i = 0; i < floats; ++i) {
    const float d = denoised[i];
    float x_new = c.c_x * x[i] + c.c_d * d;
    if (c.stage >= 2) {
      const float d1 = (d - old_denoised[i]) * c.inv_dl1;
      x_new += c.c_d1 * d1;
      if (c.stage >= 3) {
        const float d2 = (d1 - old_denoised_d[i]) * c.inv_dl2;
        x_new += c.c_d2 * d2;
      }
      old_denoised_d[i] = d1;
    }
    if (c.c_noise > 0.f && step_noise != nullptr) {
      x_new += c.c_noise * step_noise[i];
    }
    x[i] = x_new;
    old_denoised[i] = d;
  }
}

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream) {
  if (floats == 0 || cfg_scale <= 1.f) return;
  cfg_combine_kernel<<<blocks_for(floats, k_threads), k_threads, 0, stream>>>(cond_in_out, uncond, cfg_scale, floats);
  CUDA_CHECK(cudaGetLastError());
}

}

}
