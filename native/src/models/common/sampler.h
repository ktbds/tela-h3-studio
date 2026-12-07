#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace h3::model {

inline float shift_sigma(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

namespace steps {

struct ErSdeCoeffs {
  int stage = 1;       // 0 if final step (sigma_next <= 0), else 1..3
  float c_x = 0.f;     // r_alpha * r
  float c_d = 0.f;     // alpha_t * (1 - r)
  float inv_dl1 = 0.f; // 1 / (er_lambda_s - er_lambda_{i-1})
  float c_d1 = 0.f;    // alpha_t * (dt + s * noise_scaler(er_lambda_t))
  float inv_dl2 = 0.f; // 1 / ((er_lambda_s - er_lambda_{i-2}) / 2)
  float c_d2 = 0.f;    // alpha_t * (dt^2 / 2 + s_u * noise_scaler(er_lambda_t))
  float c_noise = 0.f; // alpha_t * s_noise * sqrt(max(0, er_lambda_t^2 - er_lambda_s^2 * r^2))
};

ErSdeCoeffs er_sde_coeffs(const float* sigmas, int step, int stage_idx, float shift_video, float s_noise = 1.f);

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold = -1.f);
void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold = -1.f, std::size_t video_floats = 0);
void lcm(const float* denoised, const float* step_noise, float* x, std::size_t floats, float sigma_next,
         cudaStream_t stream);
void euler(const float* denoised, float* x, std::size_t floats, float sigma, float sigma_next, cudaStream_t stream);
void er_sde(const float* denoised, const float* step_noise, float* x, float* old_denoised, float* old_denoised_d,
            std::size_t floats, const ErSdeCoeffs& coeffs, cudaStream_t stream);
void er_sde_cpu(const float* denoised, const float* step_noise, float* x, float* old_denoised, float* old_denoised_d,
                std::size_t floats, const ErSdeCoeffs& coeffs);
void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

}

}
