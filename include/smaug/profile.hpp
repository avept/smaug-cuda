#pragma once

namespace smaug {

// Times from the most recent CUDA matrix-vector launch. All zeros on a CPU build.
void last_device_times(double& h2d_ns, double& kernel_ns, double& d2h_ns);

}  // namespace smaug
