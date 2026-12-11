#pragma once

#include <functional>
#include <memory>
#include <string>

namespace localdream::sdcpp {

using EventSink = std::function<void(const std::string&)>;

// Owns explicit opaque resources, never chooses or caches an active model.
class Engine {
 public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  std::string invoke(const std::string& operation, const std::string& handle,
                     const std::string& options, const EventSink& events = {},
                     const std::string& otherHandle = {});
  void cancel(const std::string& handle, const std::string& mode);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace localdream::sdcpp
