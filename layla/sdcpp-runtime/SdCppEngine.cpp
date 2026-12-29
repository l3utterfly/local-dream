#include "SdCppEngine.h"
#include "stable-diffusion.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "cli/image_metadata.h"
#include "GenerationProgress.h"
#include <json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>

// stable-diffusion.cpp's sampling notification (src/core/util.h). The runtime
// links sd.cpp statically, so the internal hook is reachable; it tells sampling
// progress apart from VAE tiles and weight loading on the shared callback.
void sd_set_sampling_callback(void (*callback)(bool, void*), void* data);
// True while the progress callback counts loaded tensors.
bool sd_progress_counts_tensors();

namespace localdream::sdcpp {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// sd.cpp installs process-global callbacks. Reject overlapping work instead of
// keeping a native queue or making unload wait behind a generation.
static std::mutex execution_mutex;

static void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("ERR_SDCPP: " + message);
}

static std::string text(const Json& j, const char* key, const std::string& fallback = {}) {
  if (!j.contains(key)) return fallback;
  require(j.at(key).is_string(), std::string(key) + " must be a string");
  return j.at(key).get<std::string>();
}

static int integer(const Json& j, const char* key, int fallback, int minimum = 0,
                   int maximum = std::numeric_limits<int>::max()) {
  if (!j.contains(key)) return fallback;
  require(j.at(key).is_number(), std::string(key) + " must be an integer");
  double value = j.at(key).get<double>();
  require(std::isfinite(value) && std::floor(value) == value && value >= minimum && value <= maximum,
          std::string(key) + " is out of range");
  return static_cast<int>(value);
}

static float number(const Json& j, const char* key, float fallback,
                    float minimum = -std::numeric_limits<float>::max(),
                    float maximum = std::numeric_limits<float>::max()) {
  if (!j.contains(key)) return fallback;
  require(j.at(key).is_number(), std::string(key) + " must be a number");
  double value = j.at(key).get<double>();
  require(std::isfinite(value) && value >= minimum && value <= maximum,
          std::string(key) + " is out of range");
  return static_cast<float>(value);
}

static bool flag(const Json& j, const char* key, bool fallback) {
  if (!j.contains(key)) return fallback;
  require(j.at(key).is_boolean(), std::string(key) + " must be a boolean");
  return j.at(key).get<bool>();
}

static Json object(const Json& j, const char* key) {
  if (!j.contains(key)) return Json::object();
  require(j.at(key).is_object(), std::string(key) + " must be an object");
  return j.at(key);
}

static fs::path absolute_path(const std::string& value) {
  require(!value.empty() && value.find('\0') == std::string::npos,
          "Filesystem paths must be non-empty and contain no NUL characters");
  auto path = fs::u8path(value);
  require(path.is_absolute(), "Use absolute filesystem paths (without file://): " + value);
  return path;
}

static std::string input_path(const Json& j, const char* key, bool required = false) {
  auto value = text(j, key);
  if (value.empty() && !required) return {};
  require(fs::is_regular_file(absolute_path(value)), std::string(key) + " is not a file: " + value);
  return value;
}

static int64_t seed_value(const Json& j) {
  int64_t seed = -1;
  if (j.contains("seed")) {
    if (j.at("seed").is_string()) {
      auto value = j.at("seed").get<std::string>();
      require(!value.empty() && value.find_first_not_of("-0123456789") == std::string::npos,
              "seed must be a decimal int64 string");
      size_t end = 0;
      seed = std::stoll(value, &end);
      require(end == value.size(), "Invalid seed");
    } else {
      require(j.at("seed").is_number(), "seed must be an integer or decimal string");
      double value = j.at("seed").get<double>();
      require(std::isfinite(value) && std::floor(value) == value && std::abs(value) <= 9007199254740991.0,
              "Use a decimal string for seeds outside the JS safe integer range");
      seed = static_cast<int64_t>(value);
    }
  }
  if (seed < 0) {
    std::random_device random;
    seed = static_cast<int64_t>((static_cast<uint64_t>(random()) << 32 | random()) & 0x7fffffffffffffffULL);
  }
  return seed;
}

static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Strings {
  std::deque<std::string> values;
  const char* keep(std::string value) {
    if (value.empty()) return nullptr;
    values.emplace_back(std::move(value));
    return values.back().c_str();
  }
  const char* get(const Json& j, const char* key) { return keep(text(j, key)); }
  const char* path(const Json& j, const char* key) { return keep(input_path(j, key)); }
};

struct Model {
  Strings strings;
  std::vector<sd_embedding_t> embeddings;
  sd_ctx_params_t params{};
  SDCtxPtr context;
  std::atomic<sd_cancel_mode_t> cancel_mode{SD_CANCEL_RESET};
  bool cancelled() const { return cancel_mode.load() != SD_CANCEL_RESET; }

  explicit Model(const Json& j) {
    sd_ctx_params_init(&params);
#define MODEL_PATH(field, key) params.field = strings.path(j, key)
    MODEL_PATH(model_path, "modelPath");
    MODEL_PATH(diffusion_model_path, "diffusionModelPath");
    MODEL_PATH(high_noise_diffusion_model_path, "highNoiseDiffusionModelPath");
    MODEL_PATH(uncond_diffusion_model_path, "uncondDiffusionModelPath");
    MODEL_PATH(clip_l_path, "clipLPath"); MODEL_PATH(clip_g_path, "clipGPath");
    MODEL_PATH(clip_vision_path, "clipVisionPath"); MODEL_PATH(t5xxl_path, "t5xxlPath");
    MODEL_PATH(llm_path, "llmPath"); MODEL_PATH(llm_vision_path, "llmVisionPath");
    MODEL_PATH(embeddings_connectors_path, "embeddingsConnectorsPath");
    MODEL_PATH(vae_path, "vaePath"); MODEL_PATH(audio_vae_path, "audioVaePath");
    MODEL_PATH(audio_encoder_path, "audioEncoderPath");
    MODEL_PATH(taesd_path, "taePath");
    MODEL_PATH(control_net_path, "controlNetPath"); MODEL_PATH(ip_adapter_path, "ipAdapterPath");
    MODEL_PATH(motion_module_path, "motionModulePath"); MODEL_PATH(photo_maker_path, "photoMakerPath");
    MODEL_PATH(pulid_weights_path, "pulidWeightsPath");
#undef MODEL_PATH
    require(params.model_path || params.diffusion_model_path, "modelPath or diffusionModelPath is required");
#define MODEL_STRING(field, key) params.field = strings.get(j, key)
    MODEL_STRING(tokenizer, "tokenizer");
    MODEL_STRING(tensor_type_rules, "tensorTypeRules");
    MODEL_STRING(backend, "runtimeBackend"); MODEL_STRING(params_backend, "paramsBackend");
    MODEL_STRING(split_mode, "splitMode"); MODEL_STRING(max_vram, "maxVram");
    MODEL_STRING(model_args, "modelArgs"); MODEL_STRING(rpc_servers, "rpcServers");
#undef MODEL_STRING
    params.n_threads = integer(j, "threads", params.n_threads, 1);
    params.conditioning_cache_size = integer(j, "conditioningCacheSize", params.conditioning_cache_size);
#define MODEL_BOOL(field, key) params.field = flag(j, key, params.field)
    MODEL_BOOL(auto_fit, "autoFit"); MODEL_BOOL(enable_mmap, "mmap");
    MODEL_BOOL(eager_load, "eagerLoad"); MODEL_BOOL(disable_prefetch, "disablePrefetch");
    MODEL_BOOL(disable_segmented_compute, "disableSegmentedCompute");
    MODEL_BOOL(flash_attn, "flashAttention"); MODEL_BOOL(diffusion_flash_attn, "diffusionFlashAttention");
    MODEL_BOOL(sage_attn, "sageAttention");
    MODEL_BOOL(tae_preview_only, "taePreviewOnly");
    MODEL_BOOL(diffusion_conv_direct, "diffusionConvDirect"); MODEL_BOOL(vae_conv_direct, "vaeConvDirect");
    MODEL_BOOL(force_sdxl_vae_conv_scale, "forceSdxlVaeConvScale");
#undef MODEL_BOOL
    params.linear_scale = number(j, "linearScale", params.linear_scale);
    params.attn_scale = number(j, "attentionScale", params.attn_scale);
    if (j.contains("weightType")) {
      params.wtype = str_to_sd_type(text(j, "weightType").c_str());
      require(params.wtype != SD_TYPE_COUNT, "Unknown weightType");
    }
    if (j.contains("rng")) {
      params.rng_type = str_to_rng_type(text(j, "rng").c_str());
      require(params.rng_type != RNG_TYPE_COUNT, "Unknown rng");
    }
    if (j.contains("samplerRng")) {
      params.sampler_rng_type = str_to_rng_type(text(j, "samplerRng").c_str());
      require(params.sampler_rng_type != RNG_TYPE_COUNT, "Unknown samplerRng");
    }
    if (j.contains("prediction")) {
      params.prediction = str_to_prediction(text(j, "prediction").c_str());
      require(params.prediction != PREDICTION_COUNT, "Unknown prediction");
    }
    if (j.contains("loraApplyMode")) {
      params.lora_apply_mode = str_to_lora_apply_mode(text(j, "loraApplyMode").c_str());
      require(params.lora_apply_mode != LORA_APPLY_MODE_COUNT, "Unknown loraApplyMode");
    }
    if (j.contains("vaeFormat")) {
      const std::map<std::string, sd_vae_format_t> formats = {{"auto", SD_VAE_FORMAT_AUTO},
        {"flux", SD_VAE_FORMAT_FLUX}, {"sd3", SD_VAE_FORMAT_SD3},
        {"flux2", SD_VAE_FORMAT_FLUX2}, {"wan", SD_VAE_FORMAT_WAN}};
      auto format = formats.find(text(j, "vaeFormat"));
      require(format != formats.end(), "Unknown vaeFormat");
      params.vae_format = format->second;
    }
    if (j.contains("embeddings")) {
      require(j.at("embeddings").is_array(), "embeddings must be an array");
      for (const auto& entry : j.at("embeddings")) {
        auto name = text(entry, "name");
        require(!name.empty(), "Embedding name is required");
        embeddings.push_back({strings.keep(name), strings.keep(input_path(entry, "path", true))});
      }
      params.embeddings = embeddings.data();
      params.embedding_count = static_cast<uint32_t>(embeddings.size());
    }
  }
};

struct Sampling {
  Strings strings;
  std::vector<float> sigmas;
  std::vector<int> layers;
  sd_sample_params_t params{};

  Sampling(const Json& j, sd_ctx_t* context) {
    sd_sample_params_init(&params);
    params.sample_method = j.contains("sampler") ? str_to_sample_method(text(j, "sampler").c_str())
                                                 : sd_get_default_sample_method(context);
    require(params.sample_method != SAMPLE_METHOD_COUNT, "Unknown sampler");
    params.scheduler = j.contains("scheduler") ? str_to_scheduler(text(j, "scheduler").c_str())
                                              : sd_get_default_scheduler(context, params.sample_method);
    require(params.scheduler != SCHEDULER_COUNT, "Unknown scheduler");
    params.sample_steps = integer(j, "steps", params.sample_steps, 1);
    params.guidance.txt_cfg = number(j, "cfg", params.guidance.txt_cfg, 0);
    params.guidance.img_cfg = number(j, "imageCfg", params.guidance.img_cfg, 0);
    params.guidance.distilled_guidance = number(j, "guidance", params.guidance.distilled_guidance, 0);
    params.eta = number(j, "eta", params.eta, 0);
    params.flow_shift = number(j, "flowShift", params.flow_shift);
    params.shifted_timestep = integer(j, "timestepShift", params.shifted_timestep);
    params.extra_sample_args = strings.get(j, "extraArgs");
    if (j.contains("sigmas")) {
      require(j.at("sigmas").is_array() && j.at("sigmas").size() >= 2, "sigmas needs at least two values");
      for (const auto& sigma : j.at("sigmas")) {
        sigmas.push_back(number(Json{{"sigma", sigma}}, "sigma", 0, 0));
      }
      params.custom_sigmas = sigmas.data();
      params.custom_sigmas_count = static_cast<int>(sigmas.size());
    }
    if (j.contains("skipLayerGuidance")) {
      auto slg = object(j, "skipLayerGuidance");
      require(slg.contains("layers") && slg.at("layers").is_array(), "skipLayerGuidance.layers is required");
      for (const auto& layer : slg.at("layers")) layers.push_back(integer(Json{{"layer", layer}}, "layer", 0));
      params.guidance.slg.layers = layers.data();
      params.guidance.slg.layer_count = layers.size();
      params.guidance.slg.scale = number(slg, "scale", 0, 0);
      params.guidance.slg.layer_start = number(slg, "start", params.guidance.slg.layer_start, 0, 1);
      params.guidance.slg.layer_end = number(slg, "end", params.guidance.slg.layer_end, 0, 1);
      require(params.guidance.slg.layer_start <= params.guidance.slg.layer_end, "SLG start must not exceed end");
    }
  }
};

static SDImageOwner load_image(const std::string& path, int channels = 0) {
  SDImageOwner image;
  if (!path.empty()) {
    require(fs::is_regular_file(absolute_path(path)), "Image file does not exist: " + path);
    require(load_sd_image_from_file(image.put(), path.c_str(), 0, 0, channels), "Cannot decode image: " + path);
  }
  return image;
}

static std::vector<SDImageOwner> load_images(const Json& j, const char* key, int channels = 0) {
  std::vector<SDImageOwner> images;
  if (j.contains(key)) {
    require(j.at(key).is_array(), std::string(key) + " must be an array");
    for (const auto& path : j.at(key)) {
      require(path.is_string() && !path.get<std::string>().empty(), "Image paths must be non-empty strings");
      images.emplace_back(load_image(path.get<std::string>(), channels));
    }
  }
  return images;
}

static std::vector<sd_image_t> image_views(const std::vector<SDImageOwner>& images) {
  std::vector<sd_image_t> views;
  for (const auto& image : images) views.push_back(image.get());
  return views;
}

struct ImageRequest {
  Strings strings;
  Sampling sampling;
  SDImageOwner image, mask, control, adapter;
  std::vector<SDImageOwner> references, identities;
  std::vector<sd_image_t> reference_views, identity_views;
  std::vector<sd_lora_t> loras;
  std::vector<float> hires_sigmas;
  sd_img_gen_params_t params{};

  ImageRequest(const Json& j, sd_ctx_t* context) : sampling(object(j, "sampling"), context) {
    sd_img_gen_params_init(&params);
    require(j.contains("prompt"), "prompt is required");
    // Empty prompts are legal; these two API fields must remain non-null.
    strings.values.push_back(text(j, "prompt")); params.prompt = strings.values.back().c_str();
    strings.values.push_back(text(j, "negativePrompt")); params.negative_prompt = strings.values.back().c_str();
    params.width = integer(j, "width", params.width, 1);
    params.height = integer(j, "height", params.height, 1);
    params.clip_skip = integer(j, "clipSkip", params.clip_skip, -1);
    params.batch_count = integer(j, "batchCount", params.batch_count, 1);
    params.seed = seed_value(j);
    require(params.seed <= std::numeric_limits<int64_t>::max() - (params.batch_count - 1),
            "Seed is too large for the requested batch");
    params.strength = number(j, "denoiseStrength", params.strength, 0, 1);
    params.control_strength = number(j, "controlStrength", params.control_strength, 0);
    params.ip_adapter_strength = number(j, "ipAdapterStrength", params.ip_adapter_strength, 0);
    params.qwen_image_layers = integer(j, "qwenImageLayers", params.qwen_image_layers);
    params.circular_x = flag(j, "circularX", false); params.circular_y = flag(j, "circularY", false);
    params.sample_params = sampling.params;
    image = load_image(text(j, "imagePath")); mask = load_image(text(j, "maskPath"), 1);
    control = load_image(text(j, "controlImagePath"), 3); adapter = load_image(text(j, "ipAdapterImagePath"), 3);
    params.init_image = image.get(); params.mask_image = mask.get();
    require(!params.mask_image.data || params.init_image.data, "maskPath requires imagePath");
    params.control_image = control.get(); params.ip_adapter_image = adapter.get();
    references = load_images(j, "referenceImagePaths"); reference_views = image_views(references);
    params.ref_images = reference_views.data(); params.ref_images_count = static_cast<int>(reference_views.size());
    params.ref_image_args = strings.get(j, "referenceImageArgs");
    params.image_preprocess.rules = strings.get(j, "imagePreprocess");
    if (j.contains("loras")) {
      require(j.at("loras").is_array(), "loras must be an array");
      for (const auto& lora : j.at("loras")) {
        require(lora.contains("strength"), "LoRA strength is required");
        loras.push_back({flag(lora, "highNoise", false), number(lora, "strength", 1),
                         strings.keep(input_path(lora, "path", true))});
      }
      params.loras = loras.data(); params.lora_count = static_cast<uint32_t>(loras.size());
    }
    auto pm = object(j, "photoMaker");
    identities = load_images(pm, "imagePaths", 3); identity_views = image_views(identities);
    params.pm_params.id_images = identity_views.data();
    params.pm_params.id_images_count = static_cast<int>(identity_views.size());
    params.pm_params.id_embed_path = strings.path(pm, "embeddingPath");
    params.pm_params.style_strength = number(pm, "styleStrength", params.pm_params.style_strength, 0);
    auto pulid = object(j, "pulid");
    params.pulid_params.id_embedding_path = strings.path(pulid, "embeddingPath");
    params.pulid_params.id_weight = number(pulid, "weight", params.pulid_params.id_weight, 0);
    auto tiling = object(j, "vaeTiling");
    auto& t = params.vae_tiling_params;
    t.enabled = flag(tiling, "enabled", t.enabled); t.temporal_tiling = flag(tiling, "temporal", t.temporal_tiling);
    t.tile_size_w = integer(tiling, "width", t.tile_size_w); t.tile_size_h = integer(tiling, "height", t.tile_size_h);
    t.target_overlap = number(tiling, "overlap", t.target_overlap, 0, 1);
    t.rel_size_w = number(tiling, "relativeWidth", t.rel_size_w, 0); t.rel_size_h = number(tiling, "relativeHeight", t.rel_size_h, 0);
    t.extra_tiling_args = strings.get(tiling, "extraArgs");
    fill_cache(object(j, "cache"));
    fill_hires(object(j, "hires"));
  }

  void fill_cache(const Json& j) {
    auto& c = params.cache;
    const std::map<std::string, sd_cache_mode_t> modes = {{"disabled", SD_CACHE_DISABLED}, {"easycache", SD_CACHE_EASYCACHE},
      {"ucache", SD_CACHE_UCACHE}, {"dbcache", SD_CACHE_DBCACHE}, {"taylorseer", SD_CACHE_TAYLORSEER},
      {"cache_dit", SD_CACHE_CACHE_DIT}, {"spectrum", SD_CACHE_SPECTRUM}};
    auto mode = modes.find(text(j, "mode", "disabled")); require(mode != modes.end(), "Unknown cache mode"); c.mode = mode->second;
#define CACHE_FLOAT(field, key) c.field = number(j, key, c.field, 0)
    CACHE_FLOAT(reuse_threshold, "reuseThreshold"); CACHE_FLOAT(start_percent, "startPercent"); CACHE_FLOAT(end_percent, "endPercent");
    CACHE_FLOAT(error_decay_rate, "errorDecayRate"); CACHE_FLOAT(residual_diff_threshold, "residualDiffThreshold");
    CACHE_FLOAT(spectrum_w, "spectrumW"); CACHE_FLOAT(spectrum_lam, "spectrumLambda");
    CACHE_FLOAT(spectrum_flex_window, "spectrumFlexWindow"); CACHE_FLOAT(spectrum_stop_percent, "spectrumStopPercent");
#undef CACHE_FLOAT
#define CACHE_INT(field, key, minimum) c.field = integer(j, key, c.field, minimum)
    CACHE_INT(Fn_compute_blocks, "frontComputeBlocks", 0); CACHE_INT(Bn_compute_blocks, "backComputeBlocks", 0);
    CACHE_INT(max_warmup_steps, "maxWarmupSteps", 0); CACHE_INT(max_cached_steps, "maxCachedSteps", -1);
    CACHE_INT(max_continuous_cached_steps, "maxContinuousCachedSteps", -1);
    CACHE_INT(taylorseer_n_derivatives, "taylorseerDerivatives", 0); CACHE_INT(taylorseer_skip_interval, "taylorseerSkipInterval", 1);
    CACHE_INT(spectrum_m, "spectrumM", 1); CACHE_INT(spectrum_window_size, "spectrumWindowSize", 1);
    CACHE_INT(spectrum_warmup_steps, "spectrumWarmupSteps", 0);
#undef CACHE_INT
    c.use_relative_threshold = flag(j, "useRelativeThreshold", c.use_relative_threshold);
    c.reset_error_on_compute = flag(j, "resetErrorOnCompute", c.reset_error_on_compute);
    c.scm_policy_dynamic = flag(j, "scmPolicyDynamic", c.scm_policy_dynamic); c.scm_mask = strings.get(j, "scmMask");
    require(c.start_percent >= 0 && c.start_percent < c.end_percent && c.end_percent <= 1, "Cache requires 0 <= startPercent < endPercent <= 1");
    require(c.spectrum_stop_percent <= 1, "spectrumStopPercent must be <= 1");
  }

  void fill_hires(const Json& j) {
    auto& h = params.hires;
    h.enabled = flag(j, "enabled", false);
    auto name = text(j, "upscaler", "Latent");
    h.model_path = strings.path(j, "modelPath");
    h.upscaler = name == "model" ? SD_HIRES_UPSCALER_MODEL : str_to_sd_hires_upscaler(name.c_str());
    require(h.upscaler != SD_HIRES_UPSCALER_COUNT, "Unknown hires upscaler");
    require(h.upscaler != SD_HIRES_UPSCALER_MODEL || h.model_path, "hires model upscaler requires modelPath");
    h.scale = number(j, "scale", h.scale, 1);
    h.target_width = integer(j, "width", h.target_width); h.target_height = integer(j, "height", h.target_height);
    h.steps = integer(j, "steps", h.steps); h.denoising_strength = number(j, "denoiseStrength", h.denoising_strength, 0, 1);
    h.upscale_tile_size = integer(j, "tileSize", h.upscale_tile_size, 1);
    if (j.contains("sigmas")) {
      require(j.at("sigmas").is_array() && j.at("sigmas").size() >= 2, "hires sigmas needs at least two values");
      for (const auto& sigma : j.at("sigmas")) hires_sigmas.push_back(number(Json{{"sigma", sigma}}, "sigma", 0, 0));
      h.custom_sigmas = hires_sigmas.data(); h.custom_sigmas_count = static_cast<int>(hires_sigmas.size());
    }
  }
};

struct Output {
  fs::path directory;
  std::string prefix, extension;
  int quality;
  bool metadata, overwrite;

  explicit Output(const Json& j) {
    directory = absolute_path(text(j, "directory"));
    prefix = text(j, "prefix", "output");
    require(!prefix.empty() && prefix != "." && prefix != ".." && prefix.find('\0') == std::string::npos && prefix.find_first_of("/\\:*?\"<>|") == std::string::npos,
            "output.prefix must be a filename without separators or reserved characters");
    extension = text(j, "format", "png");
    require(extension == "png" || extension == "jpeg" || extension == "webp", "Unknown output format");
#ifndef SD_USE_WEBP
    require(extension != "webp", "This sdCpp core was built without WebP support");
#endif
    quality = integer(j, "quality", 90, 1, 100);
    metadata = flag(j, "embedMetadata", true); overwrite = flag(j, "overwrite", false);
    fs::create_directories(directory);
  }

  fs::path path(int index, const std::string& suffix = {}) const {
    return directory / fs::u8path(prefix + suffix + "_" + std::to_string(index) + "." + extension);
  }

  Json write(sd_image_t* images, int count, const std::string& parameters,
             const std::string& suffix = {}, bool preview = false) const {
    require(count >= 0 && (count == 0 || images != nullptr), "Invalid image result from sd.cpp");
    Json result = Json::array();
    for (int i = 0; i < count; ++i) {
      auto target = path(i, suffix);
      require(images[i].data != nullptr, "Generation returned an empty image");
      require(preview || overwrite || !fs::exists(target), "Output already exists: " + target.u8string());
    }
    for (int i = 0; i < count; ++i) {
      const auto& image = images[i];
      auto target = path(i, suffix).u8string();
      require(write_image_to_file(target, image.data, image.width, image.height, image.channel,
                                  metadata ? parameters : "", quality), "Cannot write image: " + target);
      result.push_back({{"path", target}, {"width", image.width}, {"height", image.height}, {"channels", image.channel}});
    }
    return result;
  }
};

// The slot layout of one image generation (see GenerationProgress.h). Every
// count is an estimate; a pass's real step count replaces it when it starts.
static GenerationPlan generation_plan(const sd_img_gen_params_t& p) {
  GenerationPlan plan;
  plan.pre_sample_slots = (p.init_image.data ? 1 : 0) + std::max(0, p.ref_images_count);
  const auto& sampling = p.sample_params;
  const int steps = std::max(1, sampling.custom_sigmas_count > 1 ? sampling.custom_sigmas_count - 1
                                                                  : sampling.sample_steps);
  // img2img trims the schedule to strength * steps (+1), like sd.cpp's t_enc.
  const int base = p.init_image.data && p.strength < 1.0f
      ? std::clamp(static_cast<int>(steps * p.strength) + 1, 1, steps) : steps;
  const int batch = std::max(1, p.batch_count);
  plan.pass_steps.assign(batch, base);
  if (p.hires.enabled) {
    // sd-webui behaviour: hires.steps are the effective steps of the pass.
    const int hires = p.hires.custom_sigmas_count > 1 ? p.hires.custom_sigmas_count - 1
                    : p.hires.steps > 0 ? p.hires.steps : steps;
    plan.refine_from_pass = batch;
    plan.pass_steps.insert(plan.pass_steps.end(), batch, std::max(1, hires));
  }
  return plan;
}

struct CallbackScope {
  EventSink sink;
  std::string request_id, operation;
  Json preview;
  std::unique_ptr<Output> output;
  int log_level = SD_LOG_INFO;
  std::mutex mutex;
  std::string last_error, callback_error;
  std::atomic_int preview_count{0};
  std::shared_ptr<Model> active_model;
  // Generations fold sd.cpp's counters into one bar (GenerationProgress.h).
  // Other operations have one counter and forward it with a fixed phase.
  std::unique_ptr<GenerationProgressTracker> tracker;
  const char* phase = nullptr;
  bool sampling = false, pass_pending = false;
  int pass_total = 0;

  CallbackScope(const Json& j, std::string op, EventSink events) : sink(std::move(events)), operation(std::move(op)) {
    request_id = text(j, "requestId"); require(request_id.find_first_not_of(" \r\n\t") != std::string::npos, "requestId is required");
    const std::map<std::string, int> levels = {{"debug", SD_LOG_DEBUG}, {"verbose", SD_LOG_VERBOSE},
      {"info", SD_LOG_INFO}, {"warn", SD_LOG_WARN}, {"error", SD_LOG_ERROR}};
    auto level = levels.find(text(j, "logLevel", "info")); require(level != levels.end(), "Unknown logLevel"); log_level = level->second;
    preview = object(j, "preview");
    preview_t mode = str_to_preview(text(preview, "mode", "none").c_str()); require(mode != PREVIEW_COUNT, "Unknown preview mode");
    if (mode != PREVIEW_NONE) {
      auto directory = text(preview, "directory");
      require(!directory.empty(), "preview.directory is required when previews are enabled");
      output = std::make_unique<Output>(Json{{"directory", directory},
        {"prefix", "preview_" + std::to_string(seed_value(Json::object()))}, {"embedMetadata", false}});
    }
    auto interval = integer(preview, "interval", 1, -std::numeric_limits<int>::max());
    auto denoised = flag(preview, "denoised", true), noisy = flag(preview, "noisy", false);
    if (operation == "load_model" || operation == "load_upscaler" || operation == "load_adetailer") phase = "loading";
    else if (operation == "upscale") phase = kPhaseUpscaling;
    else if (operation == "convert") phase = "converting";
    sd_set_log_callback(log, this); sd_set_progress_callback(progress, this);
    sd_set_sampling_callback(sampling_changed, this);
    sd_set_preview_callback(frame, mode, interval, denoised, noisy, this);
  }
  ~CallbackScope() {
    sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, false, false, nullptr);
    sd_set_sampling_callback(nullptr, nullptr);
    sd_set_progress_callback(nullptr, nullptr); sd_set_log_callback(nullptr, nullptr);
  }
  void track(GenerationPlan plan) {
    tracker = std::make_unique<GenerationProgressTracker>(std::move(plan));
    emit_progress(tracker->current(), 0);
  }
  void emit_progress(const GenerationProgress& p, float time) {
    emit({{"type", "progress"}, {"step", p.step}, {"totalSteps", p.total}, {"time", time},
          {"phase", p.phase}, {"phaseStep", p.phase_step}, {"phaseTotal", p.phase_total}});
  }
  void emit(Json event) {
    if (!sink) return;
    event["requestId"] = request_id; event["operation"] = operation;
    sink(event.dump());
  }
  template <class Work> static void protect(CallbackScope* scope, Work work) noexcept {
    try {
      // generate_image/video reset the library cancellation flag on entry.
      // Reapply requests received during input preparation at library callbacks.
      if (scope->active_model) {
        auto mode = scope->active_model->cancel_mode.load();
        if (mode != SD_CANCEL_RESET) sd_cancel_generation(scope->active_model->context.get(), mode);
      }
      work();
    }
    catch (const std::exception& error) { std::lock_guard<std::mutex> guard(scope->mutex); scope->callback_error = error.what(); }
    catch (...) { std::lock_guard<std::mutex> guard(scope->mutex); scope->callback_error = "Event callback failed"; }
  }
  static void log(sd_log_level_t level, const char* message, void* data) noexcept {
    auto* scope = static_cast<CallbackScope*>(data);
    protect(scope, [&] {
      if (level == SD_LOG_ERROR && message) {
        std::lock_guard<std::mutex> guard(scope->mutex);
        // Preserve an actionable HTP error across generic graph failure logs.
        if (scope->last_error.rfind("HTP ", 0) != 0 || std::string(message).rfind("HTP ", 0) == 0)
          scope->last_error = message;
      }
      if (level >= scope->log_level) {
        static const char* names[] = {"debug", "verbose", "info", "warn", "error"};
        scope->emit({{"type", "log"}, {"level", names[static_cast<int>(level)]}, {"message", message ? message : ""}});
      }
    });
  }
  static void progress(int step, int steps, float time, void* data) noexcept {
    auto* scope = static_cast<CallbackScope*>(data);
    protect(scope, [&] {
      auto* tracker = scope->tracker.get();
      if (!tracker) {
        Json event = {{"type", "progress"}, {"step", step}, {"totalSteps", steps}, {"time", time}};
        if (scope->phase) event["phase"] = scope->phase;
        scope->emit(std::move(event));
        return;
      }
      if (!scope->sampling) return scope->emit_progress(tracker->auxiliary(step, steps), time);
      // The sampler opens each pass with (0, steps). Weights streamed lazily
      // during sampling report tensor counts through the same callback; a
      // load of exactly `steps` tensors would pass for a finished pass.
      if (sd_progress_counts_tensors()) return;
      if (scope->pass_pending && step == 0 && steps > 0) {
        scope->pass_pending = false; scope->pass_total = steps;
        return scope->emit_progress(tracker->begin_pass(steps), time);
      }
      if (scope->pass_pending || steps != scope->pass_total) return;
      scope->emit_progress(tracker->sampled(step), time);
    });
  }
  static void sampling_changed(bool active, void* data) noexcept {
    auto* scope = static_cast<CallbackScope*>(data);
    protect(scope, [&] {
      scope->sampling = active; scope->pass_pending = active;
      if (!active && scope->tracker) scope->emit_progress(scope->tracker->end_pass(), 0);
    });
  }
  static void frame(int step, int count, sd_image_t* images, bool noisy, void* data) noexcept {
    auto* scope = static_cast<CallbackScope*>(data);
    protect(scope, [&] {
      if (!scope->output || !images || count <= 0) return;
      auto suffix = "_" + std::to_string(scope->preview_count.fetch_add(1));
      auto frames = scope->output->write(images, count, "", suffix, true);
      scope->emit({{"type", "preview"}, {"step", step}, {"noisy", noisy}, {"frames", frames}});
    });
  }
  void check(bool ok, const std::string& message) {
    std::lock_guard<std::mutex> guard(mutex);
    require(callback_error.empty(), callback_error);
    require(ok, message + (last_error.empty() ? "" : ": " + last_error));
  }
};

// data/count only view images owned by result or by a ResultVideo.
struct ResultImages {
  sd_image_t* data = nullptr;
  int count = 0;
  sd_image_generation_result_t* result = nullptr;
  std::vector<sd_image_t> views;
  ~ResultImages() { free_sd_image_generation_result(result); }
  void bind() {
    views.clear();
    for (int i = 0; result && i < result->count; ++i) views.push_back(result->items[i].image);
    data = views.empty() ? nullptr : views.data(); count = static_cast<int>(views.size());
  }
};

struct ResultVideo {
  sd_video_generation_result_t* data = nullptr;
  ~ResultVideo() { free_sd_video_generation_result(data); }
};

struct Engine::Impl {
  std::mutex resources_mutex;
  uint64_t next_handle = 1;
  std::map<std::string, std::shared_ptr<Model>> models;
  std::map<std::string, UpscalerCtxPtr> upscalers;
  std::map<std::string, ADetailerCtxPtr> detailers;

  ~Impl() {
    std::lock_guard<std::mutex> execution(execution_mutex);
    models.clear(); upscalers.clear(); detailers.clear();
  }
  std::shared_ptr<Model> model(const std::string& handle) {
    std::lock_guard<std::mutex> guard(resources_mutex);
    auto found = models.find(handle); require(found != models.end(), "Invalid or unloaded model handle"); return found->second;
  }
  std::string handle(const char* kind) { return std::string(kind) + ":" + std::to_string(next_handle++); }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

void Engine::cancel(const std::string& handle, const std::string& mode) {
  sd_cancel_mode_t value;
  if (mode == "all") value = SD_CANCEL_ALL;
  else if (mode == "new_latents") value = SD_CANCEL_NEW_LATENTS;
  else if (mode == "reset") value = SD_CANCEL_RESET;
  else throw std::runtime_error("ERR_SDCPP: Unknown cancellation mode");
  // Keep registry removal behind cancellation so resource destruction cannot
  // escape the serialized execution scope through a lingering shared owner.
  std::lock_guard<std::mutex> guard(impl_->resources_mutex);
  auto found = impl_->models.find(handle);
  require(found != impl_->models.end(), "Invalid or unloaded model handle");
  found->second->cancel_mode.store(value);
  sd_cancel_generation(found->second->context.get(), value);
}

std::string Engine::invoke(const std::string& operation, const std::string& handle,
    const std::string& options, const EventSink& events, const std::string& other_handle) {
  std::unique_lock<std::mutex> execution(execution_mutex, std::try_to_lock);
  if (!execution.owns_lock()) throw std::runtime_error("ERR_SDCPP_BUSY: Another sdCpp operation is in flight");
  auto start = Clock::now();
  if (operation == "get_system_info") {
    Json samplers = Json::array(), schedulers = Json::array(), formats = {"png", "jpeg"};
    for (int i = 0; i < SAMPLE_METHOD_COUNT; ++i) samplers.push_back(sd_sample_method_name(static_cast<sample_method_t>(i)));
    for (int i = 0; i < SCHEDULER_COUNT; ++i) schedulers.push_back(sd_scheduler_name(static_cast<scheduler_t>(i)));
#ifdef SD_USE_WEBP
    formats.push_back("webp");
#endif
    return Json{{"available", true}, {"version", sd_version()}, {"commit", sd_commit()},
      {"systemInfo", sd_get_system_info()}, {"physicalCores", sd_get_num_physical_cores()},
      {"samplers", samplers}, {"schedulers", schedulers}, {"outputFormats", formats}}.dump();
  }
  if (operation == "list_devices") {
    std::vector<char> buffer(sd_list_devices(nullptr, 0) + 1);
    sd_list_devices(buffer.data(), buffer.size());
    std::istringstream stream(buffer.data()); std::string line; Json devices = Json::array();
    while (std::getline(stream, line)) {
      auto tab = line.find('\t');
      devices.push_back({{"name", line.substr(0, tab)}, {"description", tab == std::string::npos ? "" : line.substr(tab + 1)}});
    }
    return devices.dump();
  }
  if (operation == "read_metadata") {
    absolute_path(handle); Json j = Json::parse(options); require(j.is_object(), "Metadata options must be an object");
    MetadataReadOptions settings; settings.output_format = MetadataOutputFormat::JSON;
    settings.include_raw = flag(j, "includeRaw", false); settings.brief = flag(j, "brief", false);
    settings.include_structural = flag(j, "includeStructural", false);
    std::ostringstream result; std::string error;
    bool ok = print_image_metadata(handle, settings, result, error);
    require(ok, error); return result.str();
  }
  if (operation == "unload_model") {
    std::shared_ptr<Model> resource;
    { std::lock_guard<std::mutex> guard(impl_->resources_mutex);
      auto found = impl_->models.find(handle); require(found != impl_->models.end(), "Invalid or unloaded model handle");
      resource = std::move(found->second); impl_->models.erase(found); }
    return "{}";
  }
  if (operation == "unload_upscaler") { require(impl_->upscalers.erase(handle) == 1, "Invalid or unloaded upscaler handle"); return "{}"; }
  if (operation == "unload_adetailer") { require(impl_->detailers.erase(handle) == 1, "Invalid or unloaded detailer handle"); return "{}"; }
  if (operation == "load_control_net" || operation == "unload_control_net") {
    auto model = impl_->model(handle);
    if (operation == "load_control_net") {
      require(fs::is_regular_file(absolute_path(options)), "ControlNet file does not exist");
      require(sd_ctx_load_control_net(model->context.get(), options.c_str()), "Cannot load ControlNet");
    } else require(sd_ctx_unload_control_net(model->context.get()), "Cannot unload ControlNet");
    return "{}";
  }
  Json j = Json::parse(options); require(j.is_object(), "Options must be an object");
  CallbackScope callbacks(j, operation, events);
  if (operation == "load_model") {
    auto model = std::make_shared<Model>(j);
    model->context.reset(new_sd_ctx(&model->params)); callbacks.check(model->context != nullptr, "Cannot load model");
    auto sampler = sd_get_default_sample_method(model->context.get());
    Json result = {{"modelName", sd_get_model_version_name(model->context.get())},
      {"supportsImageGeneration", sd_ctx_supports_image_generation(model->context.get())},
      {"supportsVideoGeneration", sd_ctx_supports_video_generation(model->context.get())},
      {"defaultSampler", sd_sample_method_name(sampler)},
      {"defaultScheduler", sd_scheduler_name(sd_get_default_scheduler(model->context.get(), sampler))}};
    std::lock_guard<std::mutex> guard(impl_->resources_mutex);
    auto id = impl_->handle("model"); impl_->models.emplace(id, std::move(model)); result["handle"] = id; return result.dump();
  }
  if (operation == "load_upscaler") {
    auto path = input_path(j, "modelPath", true);
    auto backend = text(j, "runtimeBackend"), params = text(j, "paramsBackend");
    UpscalerCtxPtr resource(new_upscaler_ctx(path.c_str(), flag(j, "direct", false),
      integer(j, "threads", sd_get_num_physical_cores(), 1), integer(j, "tileSize", 128, 1),
      backend.empty() ? nullptr : backend.c_str(), params.empty() ? nullptr : params.c_str()));
    callbacks.check(resource != nullptr, "Cannot load upscaler");
    auto scale = get_upscale_factor(resource.get()); auto id = impl_->handle("upscaler");
    impl_->upscalers.emplace(id, std::move(resource)); return Json{{"handle", id}, {"scale", scale}}.dump();
  }
  if (operation == "load_adetailer") {
    auto path = input_path(j, "detectorPath", true);
    auto backend = text(j, "runtimeBackend"), params = text(j, "paramsBackend");
    ADetailerCtxPtr resource(new_adetailer_ctx(path.c_str(), integer(j, "threads", sd_get_num_physical_cores(), 1),
      backend.empty() ? nullptr : backend.c_str(), params.empty() ? nullptr : params.c_str()));
    callbacks.check(resource != nullptr, "Cannot load detailer");
    auto id = impl_->handle("detailer"); impl_->detailers.emplace(id, std::move(resource)); return Json{{"handle", id}}.dump();
  }
  if (operation == "convert") {
    Strings strings;
    auto path = absolute_path(text(j, "outputPath"));
    require(flag(j, "overwrite", false) || !fs::exists(path), "Conversion output already exists");
    auto model = input_path(j, "modelPath"), diffusion = input_path(j, "diffusionModelPath");
    require(!model.empty() || !diffusion.empty(), "modelPath or diffusionModelPath is required");
    auto type = str_to_sd_type(text(j, "weightType").c_str()); require(type != SD_TYPE_COUNT, "Unknown weightType");
    auto clip_l = input_path(j, "clipLPath"), clip_g = input_path(j, "clipGPath"), t5 = input_path(j, "t5xxlPath"), vae = input_path(j, "vaePath");
    auto rules = text(j, "tensorTypeRules"); fs::create_directories(path.parent_path());
    callbacks.check(convert_with_components(model.c_str(), clip_l.c_str(), clip_g.c_str(), t5.c_str(), diffusion.c_str(),
      vae.c_str(), path.u8string().c_str(), type, rules.c_str(), flag(j, "convertNames", false),
      integer(j, "threads", sd_get_num_physical_cores(), 1), nullptr, 0), "Conversion failed");
    return Json{{"path", path.u8string()}, {"durationMs", elapsed(start)}}.dump();
  }
  Output output(object(j, "output")); ResultImages images;
  if (operation == "preprocess_canny") {
    auto image = load_image(input_path(j, "imagePath", true), 3);
    callbacks.check(::preprocess_canny(image.get(), number(j, "highThreshold", 0.08f, 0),
      number(j, "lowThreshold", 0.08f, 0), number(j, "weak", 0.8f, 0),
      number(j, "strong", 1.0f, 0), flag(j, "inverse", false)), "Canny preprocessing failed");
    return Json{{"requestId", callbacks.request_id}, {"images", output.write(&image.get(), 1, j.dump())},
      {"durationMs", elapsed(start)}}.dump();
  }
  if (operation == "upscale") {
    auto found = impl_->upscalers.find(handle); require(found != impl_->upscalers.end(), "Invalid or unloaded upscaler handle");
    auto image = load_image(input_path(j, "imagePath", true), 3);
    callbacks.check(::upscale(found->second.get(), image.get(), integer(j, "factor", get_upscale_factor(found->second.get()), 1),
                              &images.result), "Upscaling failed");
    images.bind();
    auto paths = output.write(images.data, images.count, j.dump());
    return Json{{"requestId", callbacks.request_id}, {"images", paths}, {"durationMs", elapsed(start)}}.dump();
  }
  require(operation == "generate_image" || operation == "generate_video" || operation == "adetail_image", "Unknown operation");
  auto model = impl_->model(handle);
  require(operation == "generate_video" ? sd_ctx_supports_video_generation(model->context.get())
                                         : sd_ctx_supports_image_generation(model->context.get()), "Model does not support this generation mode");
  model->cancel_mode.store(SD_CANCEL_RESET); sd_cancel_generation(model->context.get(), SD_CANCEL_RESET);
  callbacks.active_model = model;
  ImageRequest request(j, model->context.get());
  j["seed"] = std::to_string(request.params.seed);
  if (operation == "generate_image") callbacks.track(generation_plan(request.params));
  else {
    // adetail runs one pass per detected region and video models may split
    // sampling across experts; the tracker appends passes as they start.
    GenerationPlan plan; plan.pass_steps = {std::max(1, request.params.sample_params.sample_steps)};
    callbacks.track(std::move(plan));
  }
  bool success = false;
  if (operation == "generate_image") {
    if (!model->cancelled()) success = ::generate_image(model->context.get(), &request.params, &images.result);
    images.bind();
  } else if (operation == "adetail_image") {
    auto found = impl_->detailers.find(other_handle); require(found != impl_->detailers.end(), "Invalid or unloaded detailer handle");
    require(request.image.get().data != nullptr, "adetail_image requires imagePath");
    auto prompt = text(j, "detailPrompt", text(j, "prompt")); auto negative = text(j, "detailNegativePrompt", text(j, "negativePrompt"));
    auto args = text(j, "extraDetailArgs"); sd_adetailer_params_t detail{prompt.c_str(), negative.c_str(), args.c_str()};
    if (!model->cancelled()) success = ::adetail_image(found->second.get(), model->context.get(), request.image.get(), &detail,
                             &request.params, &images.result);
    images.bind();
  } else {
    // Video-only resources are held until generate_video returns.
    Sampling high_noise(object(j, "highNoiseSampling"), model->context.get());
    sd_vid_gen_params_t video; sd_vid_gen_params_init(&video);
    auto end = load_image(text(j, "endImagePath"), 3);
    auto controls = load_images(j, "controlFramePaths", 3); auto control_views = image_views(controls);
    video.prompt = request.params.prompt; video.negative_prompt = request.params.negative_prompt;
    video.clip_skip = request.params.clip_skip; video.width = request.params.width; video.height = request.params.height;
    video.seed = request.params.seed; video.strength = request.params.strength;
    video.init_image = request.params.init_image; video.end_image = end.get();
    video.loras = request.params.loras; video.lora_count = request.params.lora_count;
    video.ref_images = request.params.ref_images; video.ref_images_count = request.params.ref_images_count;
    video.control_frames = control_views.data(); video.control_frames_size = static_cast<int>(control_views.size());
    video.sample_params = request.params.sample_params; video.high_noise_sample_params = high_noise.params;
    if (!object(j, "highNoiseSampling").contains("steps")) video.high_noise_sample_params.sample_steps = -1;
    video.video_frames = integer(j, "videoFrames", video.video_frames, 1); video.fps = integer(j, "fps", video.fps, 1);
    video.moe_boundary = number(j, "moeBoundary", video.moe_boundary, 0, 1);
    video.vace_strength = number(j, "vaceStrength", video.vace_strength, 0);
    video.vae_tiling_params = request.params.vae_tiling_params; video.cache = request.params.cache; video.hires = request.params.hires;
    video.circular_x = request.params.circular_x; video.circular_y = request.params.circular_y;
    video.image_preprocess = request.params.image_preprocess;
    video.ref_image_args = request.params.ref_image_args;
    // MiniMax-H3 clip continuation: the engine leaves this clip's last latents in one file and starts from another's.
    const auto keep_latents = text(j, "keepLatentsPath"), continue_latents = text(j, "continueLatentsPath");
    if (!keep_latents.empty()) {
      require(keep_latents != continue_latents, "keepLatentsPath needs a file of its own");
      // The engine does not fail a finished clip over this file, so an older one must not stand in for it.
      std::error_code ignored; fs::remove(absolute_path(keep_latents), ignored);
      video.keep_latents_path = keep_latents.c_str();
    }
    if (!continue_latents.empty()) {
      require(fs::is_regular_file(absolute_path(continue_latents)), "continueLatentsPath is not a file: " + continue_latents);
      video.continue_frames = integer(j, "continueFrames", 5);
      require(video.continue_frames == 5 || video.continue_frames == 22, "continueFrames must be 5 or 22");
      require(video.continue_frames < video.video_frames, "A clip must be longer than the frames it continues from");
      require(!video.init_image.data && !video.end_image.data, "A clip that continues from latents takes no start or end image");
      video.continue_latents_path = continue_latents.c_str();
    }
    std::deque<SDAudioOwner> audio_owners;
    auto load_audio = [&](const std::string& path) -> sd_audio_t {
      require(fs::is_regular_file(absolute_path(path)), "Audio file does not exist");
      std::vector<float> samples; uint32_t rate = 0, channels = 0;
      require(load_wav_from_file(path, samples, rate, channels), "Cannot decode WAV: " + path);
      audio_owners.emplace_back(); audio_owners.back().reset(std::move(samples), rate, channels);
      return audio_owners.back().get();
    };
    std::vector<sd_audio_t> audio_views;
    if (j.contains("referenceAudioPaths")) {
      require(j.at("referenceAudioPaths").is_array(), "referenceAudioPaths must be an array");
      for (const auto& path : j.at("referenceAudioPaths")) { require(path.is_string(), "Audio paths must be strings"); audio_views.push_back(load_audio(path.get<std::string>())); }
    }
    video.ref_audios = audio_views.data(); video.ref_audios_count = static_cast<int>(audio_views.size());
    std::vector<std::vector<SDImageOwner>> ref_frames;
    std::vector<std::vector<sd_image_t>> ref_views;
    std::vector<sd_ref_video_t> ref_videos;
    if (j.contains("referenceVideos")) {
      require(j.at("referenceVideos").is_array(), "referenceVideos must be an array");
      for (const auto& ref : j.at("referenceVideos")) {
        ref_frames.push_back(load_images(ref, "framePaths", 3)); require(!ref_frames.back().empty(), "Reference video needs framePaths");
        ref_views.push_back(image_views(ref_frames.back()));
        sd_ref_video_t value{}; value.frames = ref_views.back().data(); value.frame_count = static_cast<int>(ref_views.back().size());
        value.fps = integer(ref, "fps", 16, 1);
        auto audio = text(ref, "audioPath"); if (!audio.empty()) value.audio = load_audio(audio);
        ref_videos.push_back(value);
      }
    }
    video.ref_videos = ref_videos.data(); video.ref_videos_count = static_cast<int>(ref_videos.size());
    const sd_audio_t* audio = nullptr; int fps = video.fps;
    ResultVideo generated;
    if (!model->cancelled()) success = ::generate_video(model->context.get(), &video, &generated.data);
    if (generated.data) {
      images.data = generated.data->frames; images.count = generated.data->frame_count;
      audio = generated.data->audio; fps = generated.data->fps;
    }
    callbacks.check(success || model->cancelled(), "Video generation failed");
    Json result = {{"requestId", callbacks.request_id}, {"frames", output.write(images.data, images.count, j.dump())},
      {"seed", std::to_string(video.seed)}, {"fps", fps}, {"cancelled", model->cancelled()}};
    if (audio && audio->data) {
      auto path = output.directory / fs::u8path(output.prefix + ".wav");
      require(output.overwrite || !fs::exists(path), "Audio output already exists");
      require(write_wav_to_file(path.u8string(), audio->data, audio->sample_count, audio->channels, audio->sample_rate), "Cannot write output WAV");
      result["audioPath"] = path.u8string();
    }
    if (!keep_latents.empty() && fs::is_regular_file(absolute_path(keep_latents))) result["latentsPath"] = keep_latents;
    result["durationMs"] = elapsed(start); return result.dump();
  }
  callbacks.check(success || model->cancelled(), "Image generation failed");
  auto paths = output.write(images.data, images.count, j.dump());
  return Json{{"requestId", callbacks.request_id}, {"images", paths}, {"seed", std::to_string(request.params.seed)},
    {"durationMs", elapsed(start)}, {"cancelled", model->cancelled()}}.dump();
}

} // namespace localdream::sdcpp
