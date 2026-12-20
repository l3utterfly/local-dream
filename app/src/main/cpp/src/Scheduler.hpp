// Base class for diffusion schedulers
#ifndef SCHEDULER_HPP
#define SCHEDULER_HPP

#include <cmath>
#include <vector>
#include <optional>
#include <string>
#include <xtensor/xarray.hpp>

// Nightmare Mobile backend 060. Match the effective delta of numpy.arange
// and its ties-to-even rounding. Keep the product separate to avoid a fused
// multiply-add changing a tie on arm64. Four SDXL steps start at 999.
inline double round_half_even(double v) {
  const double f = std::floor(v);
  const double d = v - f;
  if (d > 0.5) return f + 1.0;
  if (d < 0.5) return f;
  return std::fmod(f, 2.0) == 0.0 ? f : f + 1.0;
}

inline std::vector<float> trailing_timesteps(int num_train_timesteps, int n) {
  if (n <= 0) return {};
  std::vector<float> out(n);
  const double start = double(num_train_timesteps);
  const double delta = (start - start / double(n)) - start;
  for (int i = 0; i < n; ++i) {
    volatile double step = double(i) * delta;
    out[i] = float(round_half_even(start + step) - 1.0);
  }
  return out;
}

class Scheduler {
 public:
  struct SchedulerOutput {
    xt::xarray<float> prev_sample;
    xt::xarray<float> pred_original_sample;
  };

  virtual ~Scheduler() = default;

  // Set the number of inference steps
  virtual void set_timesteps(int num_inference_steps) = 0;

  // Scale the model input (required for some schedulers like Euler)
  virtual xt::xarray<float> scale_model_input(const xt::xarray<float> &sample,
                                              int timestep) = 0;

  // Perform one step of the diffusion process
  virtual SchedulerOutput step(const xt::xarray<float> &model_output,
                               int timestep,
                               const xt::xarray<float> &sample) = 0;

  // Add noise to original samples
  virtual xt::xarray<float> add_noise(
      const xt::xarray<float> &original_samples, const xt::xarray<float> &noise,
      const xt::xarray<int> &timesteps) const = 0;

  // Set the begin index for img2img operations
  virtual void set_begin_index(int begin_index) = 0;

  // Set prediction type (epsilon, v_prediction, sample)
  virtual void set_prediction_type(const std::string &prediction_type) = 0;

  // Get the timesteps array
  virtual const xt::xarray<float> &get_timesteps() const = 0;

  // Get current step index
  virtual size_t get_step_index() const = 0;

  // Get current sigma value
  virtual float get_current_sigma() const = 0;

  // Get initial noise sigma (for scaling initial latents)
  virtual float get_init_noise_sigma() const = 0;
};
#endif  // SCHEDULER_HPP