#include "smaug/workspace.hpp"

#include "smaug/error.hpp"

#include <utility>

#if defined(SMAUG_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace smaug {
namespace {

thread_local ComputeWorkspace* t_workspace = nullptr;

#if defined(SMAUG_ENABLE_CUDA)
constexpr int kSlots = 6;
constexpr int kEvents = 4;

struct Buffer {
  void* ptr = nullptr;
  std::size_t capacity = 0;

  ~Buffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }

  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : ptr(other.ptr), capacity(other.capacity) {
    other.ptr = nullptr;
    other.capacity = 0;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      if (ptr != nullptr) {
        cudaFree(ptr);
      }
      ptr = other.ptr;
      capacity = other.capacity;
      other.ptr = nullptr;
      other.capacity = 0;
    }
    return *this;
  }
};
#endif

}  // namespace

struct ComputeWorkspace::State {
#if defined(SMAUG_ENABLE_CUDA)
  bool ready = false;
  cudaStream_t stream{};
  cudaEvent_t events[kEvents]{};
  Buffer buffers[kSlots];

  void init() {
    if (ready) {
      return;
    }
    if (cudaStreamCreate(&stream) != cudaSuccess) {
      throw CryptoFailure("cudaStreamCreate failed");
    }
    for (int i = 0; i < kEvents; ++i) {
      if (cudaEventCreate(&events[i]) != cudaSuccess) {
        throw CryptoFailure("cudaEventCreate failed");
      }
    }
    ready = true;
  }

  ~State() {
    if (!ready) {
      return;
    }
    for (int i = 0; i < kEvents; ++i) {
      cudaEventDestroy(events[i]);
    }
    cudaStreamDestroy(stream);
  }
#endif
};

ComputeWorkspace::ComputeWorkspace() : state_(std::make_unique<State>()) {}

ComputeWorkspace::~ComputeWorkspace() = default;

ComputeWorkspace::ComputeWorkspace(ComputeWorkspace&& other) noexcept
    : state_(std::move(other.state_)), timing_(other.timing_) {
  other.timing_.reset();
}

ComputeWorkspace& ComputeWorkspace::operator=(ComputeWorkspace&& other) noexcept {
  if (this != &other) {
    state_ = std::move(other.state_);
    timing_ = other.timing_;
    other.timing_.reset();
  }
  return *this;
}

void ComputeWorkspace::reset_timing() { timing_.reset(); }

DeviceTiming ComputeWorkspace::timing() const { return timing_; }

void ComputeWorkspace::note_h2d_ns(double nanoseconds) { timing_.h2d_ns += nanoseconds; }

void ComputeWorkspace::note_kernel_ns(double nanoseconds) { timing_.kernel_ns += nanoseconds; }

void ComputeWorkspace::note_d2h_ns(double nanoseconds) { timing_.d2h_ns += nanoseconds; }

void* ComputeWorkspace::ensure_buffer(int slot, std::size_t bytes) {
#if defined(SMAUG_ENABLE_CUDA)
  if (slot < 0 || slot >= kSlots) {
    throw CryptoFailure("device buffer slot is out of range");
  }
  state_->init();
  Buffer& buffer = state_->buffers[slot];
  if (bytes <= buffer.capacity) {
    return buffer.ptr;
  }
  void* fresh = nullptr;
  if (bytes > 0 && cudaMalloc(&fresh, bytes) != cudaSuccess) {
    throw CryptoFailure("cudaMalloc failed");
  }
  if (buffer.ptr != nullptr) {
    cudaFree(buffer.ptr);
  }
  buffer.ptr = fresh;
  buffer.capacity = bytes;
  return buffer.ptr;
#else
  (void)slot;
  (void)bytes;
  return nullptr;
#endif
}

void* ComputeWorkspace::cuda_stream_handle() {
#if defined(SMAUG_ENABLE_CUDA)
  state_->init();
  return state_->stream;
#else
  return nullptr;
#endif
}

void* ComputeWorkspace::cuda_event_handle(int index) {
#if defined(SMAUG_ENABLE_CUDA)
  state_->init();
  if (index < 0 || index >= kEvents) {
    throw CryptoFailure("CUDA event index is out of range");
  }
  return state_->events[index];
#else
  (void)index;
  return nullptr;
#endif
}

WorkspaceBinding::WorkspaceBinding(ComputeWorkspace& workspace) : previous_(t_workspace) {
  t_workspace = &workspace;
}

WorkspaceBinding::~WorkspaceBinding() { t_workspace = previous_; }

ComputeWorkspace* current_workspace() { return t_workspace; }

}  // namespace smaug
