#pragma once

#include <cstddef>
#include <memory>

namespace smaug {

// Accumulated device intervals for one measured operation.
// Kernel time and transfer time are sequential sums. They are not wall-clock time
// and must not be added together and reported as elapsed duration.
struct DeviceTiming {
  double kernel_ns = 0;
  double h2d_ns = 0;
  double d2h_ns = 0;

  void reset() {
    kernel_ns = 0;
    h2d_ns = 0;
    d2h_ns = 0;
  }
};

// Reusable device buffers, one stream, and four events.
// Not thread-safe. The owning thread is the only thread that may use it.
// A CPU build stores no device resources.
class ComputeWorkspace {
 public:
  ComputeWorkspace();
  ~ComputeWorkspace();
  ComputeWorkspace(const ComputeWorkspace&) = delete;
  ComputeWorkspace& operator=(const ComputeWorkspace&) = delete;
  ComputeWorkspace(ComputeWorkspace&& other) noexcept;
  ComputeWorkspace& operator=(ComputeWorkspace&& other) noexcept;

  void reset_timing();
  DeviceTiming timing() const;

  void note_h2d_ns(double nanoseconds);
  void note_kernel_ns(double nanoseconds);
  void note_d2h_ns(double nanoseconds);

  // Slot storage grows and is reused. A failed allocation leaves the previous buffer intact.
  void* ensure_buffer(int slot, std::size_t bytes);
  void* cuda_stream_handle();
  void* cuda_event_handle(int index);

  struct State;

 private:
  std::unique_ptr<State> state_;
  DeviceTiming timing_{};
};

// Binds a workspace for the current thread until destroyed.
// CUDA calls reuse that workspace instead of allocating a temporary one.
class WorkspaceBinding {
 public:
  explicit WorkspaceBinding(ComputeWorkspace& workspace);
  ~WorkspaceBinding();
  WorkspaceBinding(const WorkspaceBinding&) = delete;
  WorkspaceBinding& operator=(const WorkspaceBinding&) = delete;

 private:
  ComputeWorkspace* previous_ = nullptr;
};

ComputeWorkspace* current_workspace();

}  // namespace smaug
