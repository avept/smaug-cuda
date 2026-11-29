#pragma once

#include <string_view>

namespace smaug {

enum class Backend { CpuDense, CpuSparse, CudaDense, CudaSparse };

inline std::string_view backend_name(Backend backend) {
  switch (backend) {
    case Backend::CpuDense:
      return "cpu-dense";
    case Backend::CpuSparse:
      return "cpu-sparse";
    case Backend::CudaDense:
      return "cuda-dense";
    case Backend::CudaSparse:
      return "cuda-sparse";
  }
  return "unknown";
}

inline bool parse_backend(std::string_view text, Backend& out) {
  if (text == "cpu-dense") {
    out = Backend::CpuDense;
    return true;
  }
  if (text == "cpu-sparse") {
    out = Backend::CpuSparse;
    return true;
  }
  if (text == "cuda-dense") {
    out = Backend::CudaDense;
    return true;
  }
  if (text == "cuda-sparse") {
    out = Backend::CudaSparse;
    return true;
  }
  return false;
}

bool backend_available(Backend backend);

}  // namespace smaug
