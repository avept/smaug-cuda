#include "build_info.hpp"

#include "protocol/arith.hpp"
#include "protocol/pke.hpp"
#include "protocol/sampling.hpp"

#include "smaug/crypto/hash.hpp"
#include "smaug/kem.hpp"
#include "smaug/math/packing.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/rounding.hpp"
#include "smaug/math/sparse.hpp"
#include "smaug/profile.hpp"
#include "smaug/version.hpp"
#include "smaug/workspace.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

volatile std::uint64_t g_sink = 0;

void consume_bytes(const std::uint8_t* data, std::size_t size) {
  std::uint64_t mixed = 0;
  for (std::size_t i = 0; i < size; ++i) {
    mixed = (mixed << 1) ^ data[i];
  }
  g_sink ^= mixed;
}

std::string capture(const std::string& command) {
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return "";
  }
  std::string output;
  char buffer[256];
  while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
  pclose(pipe);
  while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) {
    output.pop_back();
  }
  return output;
}

std::string cpu_model() {
  std::ifstream input("/proc/cpuinfo");
  std::string line;
  while (std::getline(input, line)) {
    const auto pos = line.find("model name");
    if (pos != std::string::npos) {
      const auto colon = line.find(':');
      if (colon != std::string::npos) {
        std::string model = line.substr(colon + 1);
        while (!model.empty() && model.front() == ' ') {
          model.erase(model.begin());
        }
        return model;
      }
    }
  }
  return "unavailable";
}

std::string json_escape(std::string text) {
  std::string out;
  for (char ch : text) {
    if (ch == '\\' || ch == '"') {
      out.push_back('\\');
    }
    if (ch == '\n') {
      continue;
    }
    out.push_back(ch);
  }
  return out;
}

const char* json_number_or_null(std::optional<double> value, std::string& storage) {
  if (!value) {
    return "null";
  }
  storage = std::to_string(static_cast<std::uint64_t>(*value));
  return storage.c_str();
}

struct SampleSet {
  std::vector<double> wall_ns;
  std::vector<double> kernel_ns;
  std::vector<double> h2d_ns;
  std::vector<double> d2h_ns;
  std::size_t failed = 0;
};

struct Measured {
  SampleSet cold;
  SampleSet warm;
};

double mean_of(const std::vector<double>& values) {
  if (values.empty()) {
    return 0;
  }
  return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

std::optional<double> percentile(std::vector<double> values, double fraction, std::size_t minimum) {
  if (values.size() < minimum) {
    return std::nullopt;
  }
  std::sort(values.begin(), values.end());
  const double index = fraction * static_cast<double>(values.size() - 1);
  const auto lower = static_cast<std::size_t>(index);
  const auto upper = std::min(values.size() - 1, lower + 1);
  const double weight = index - static_cast<double>(lower);
  return values[lower] * (1.0 - weight) + values[upper] * weight;
}

struct Job {
  std::string group;
  std::string operation;
  smaug::Level level = smaug::Level::Smaug128;
  smaug::Backend backend = smaug::Backend::CpuDense;
  std::size_t batch = 1;
  bool randomness_included = false;
  std::string randomness_policy = "fixed-input";
  int samples = 5;
  int max_samples = 30;
  std::chrono::milliseconds budget{1000};
  bool setup_ok = true;
  std::string setup_error;
  std::function<bool(smaug::ComputeWorkspace&)> run;
};

class SplitMix final : public smaug::RandomBytes {
 public:
  explicit SplitMix(std::uint64_t seed) : state_(seed) {}
  void fill(std::span<std::uint8_t> out) override {
    for (auto& byte : out) {
      state_ += 0x9E3779B97F4A7C15ULL;
      std::uint64_t mixed = state_;
      mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
      mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
      byte = static_cast<std::uint8_t>(mixed ^ (mixed >> 31));
    }
  }

 private:
  std::uint64_t state_;
};

bool selected(const Job& job, const std::string& group, const std::string& operation, const std::string& backend,
              int level, const std::string& batch) {
  if (group == "summary") {
    const bool small_batch = job.group != "batch" || job.batch == 1 || job.batch == 32;
    const bool small_level = job.group == "arith" || job.group == "primitive" || job.group == "sampling" ||
                             smaug::parameters_for(job.level).security_level == 1;
    if (!small_batch || !small_level) {
      return false;
    }
  } else if (group != "all" && job.group != group) {
    return false;
  }
  if (operation != "all" && job.operation != operation) {
    return false;
  }
  if (backend != "all" && std::string(smaug::backend_name(job.backend)) != backend) {
    return false;
  }
  if (level != 0 && smaug::parameters_for(job.level).security_level != level) {
    return false;
  }
  if (batch != "all" && std::to_string(job.batch) != batch) {
    return false;
  }
  return true;
}

void write_summary(std::ostream& json, std::ostream& csv, bool& first, const std::string& run_id,
                   const std::string& stamp, const Job& job, const std::string& scope, const SampleSet& samples,
                   const std::string& meta, int repetition, int repetition_count) {
  const auto values = scope == "kernel_only" ? samples.kernel_ns : scope == "h2d_transfer" ? samples.h2d_ns
                                                                    : scope == "d2h_transfer" ? samples.d2h_ns
                                                                                              : samples.wall_ns;
  const double mean = mean_of(values);
  const auto median = percentile(values, 0.5, 1);
  const auto p95 = percentile(values, 0.95, 20);
  const auto p99 = percentile(values, 0.99, 100);
  const double minimum = values.empty() ? 0 : *std::min_element(values.begin(), values.end());
  double square = 0;
  for (double value : values) {
    square += (value - mean) * (value - mean);
  }
  const double stddev = values.empty() ? 0 : std::sqrt(square / static_cast<double>(values.size()));
  const bool ok = samples.failed == 0 && !values.empty();
  const bool end_to_end = scope.rfind("end_to_end", 0) == 0;
  const std::size_t executions = end_to_end ? values.size() : 0;
  const std::size_t completed = end_to_end ? values.size() * job.batch : 0;
  const double throughput = ok && end_to_end && mean > 0 ? static_cast<double>(job.batch) * 1.0e9 / mean : 0;
  std::string median_text;
  std::string p95_text;
  std::string p99_text;
  if (!first) {
    json << ",\n";
  }
  first = false;
  json << "  {\"run_id\":\"" << run_id << "\",\"timestamp\":\"" << stamp << "\",\"status\":\""
       << (ok ? "ok" : "failed") << "\",\"operation\":\"" << job.operation << "\",\"group\":\"" << job.group
       << "\",\"security_level\":" << smaug::parameters_for(job.level).security_level << ",\"backend\":\""
       << smaug::backend_name(job.backend) << "\",\"batch_size\":" << job.batch << ",\"timing_scope\":\"" << scope
       << "\",\"randomness_included\":" << (job.randomness_included ? "true" : "false")
       << ",\"randomness_policy\":\"" << job.randomness_policy << "\",\"sample_count\":" << values.size()
       << ",\"sample_index_count\":" << values.size() << ",\"repetition_index\":" << repetition
       << ",\"repetitions\":" << repetition_count
       << ",\"successful_batch_executions\":" << executions
       << ",\"completed_operations\":" << completed
       << ",\"failed_workloads\":" << samples.failed
       << ",\"setup_error\":\"" << json_escape(job.setup_error) << "\""
       << ",\"mean_latency_ns\":" << static_cast<std::uint64_t>(mean)
       << ",\"median_latency_ns\":" << json_number_or_null(median, median_text)
       << ",\"min_latency_ns\":" << static_cast<std::uint64_t>(minimum)
       << ",\"stddev_latency_ns\":" << static_cast<std::uint64_t>(stddev)
       << ",\"p95_latency_ns\":" << json_number_or_null(p95, p95_text)
       << ",\"p99_latency_ns\":" << json_number_or_null(p99, p99_text)
       << ",\"throughput_ops_per_sec\":" << throughput << "," << meta << "}";
  csv << run_id << ',' << stamp << ',' << (ok ? "ok" : "failed") << ',' << job.operation << ','
      << smaug::parameters_for(job.level).security_level << ',' << smaug::backend_name(job.backend) << ',' << job.batch
      << ',' << scope << ',' << (job.randomness_included ? "true" : "false") << ',' << job.randomness_policy << ','
      << values.size() << ',' << samples.failed << ',' << static_cast<std::uint64_t>(mean) << ',' << throughput
      << '\n';
}

void record_sample(SampleSet& out, smaug::ComputeWorkspace& workspace, bool ok, std::chrono::nanoseconds elapsed) {
  if (!ok) {
    ++out.failed;
    return;
  }
  out.wall_ns.push_back(static_cast<double>(elapsed.count()));
  const auto timing = workspace.timing();
  out.kernel_ns.push_back(timing.kernel_ns);
  out.h2d_ns.push_back(timing.h2d_ns);
  out.d2h_ns.push_back(timing.d2h_ns);
}

Measured measure(const Job& job) {
  Measured out;
  {
    smaug::ComputeWorkspace cold;
    cold.reset_timing();
    const auto start = std::chrono::steady_clock::now();
    const bool ok = job.run(cold);
    const auto stop = std::chrono::steady_clock::now();
    record_sample(out.cold, cold, ok, stop - start);
  }
  smaug::ComputeWorkspace warm;
  warm.reset_timing();
  const bool warmed = job.run(warm);
  warm.reset_timing();
  if (!warmed) {
    ++out.warm.failed;
    return out;
  }
  const auto deadline = std::chrono::steady_clock::now() + job.budget;
  while (out.warm.wall_ns.size() < static_cast<std::size_t>(job.samples) ||
         (out.warm.wall_ns.size() < static_cast<std::size_t>(job.max_samples) &&
          std::chrono::steady_clock::now() < deadline)) {
    warm.reset_timing();
    const auto start = std::chrono::steady_clock::now();
    const bool ok = job.run(warm);
    const auto stop = std::chrono::steady_clock::now();
    record_sample(out.warm, warm, ok, stop - start);
    if (!ok && out.warm.failed > 3) {
      break;
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bool research = false;
  std::filesystem::path output = "results/raw/manual";
  std::string group = "summary";
  std::string operation = "all";
  std::string backend = "all";
  std::string batch = "all";
  int level = 0;
  int samples = 5;
  int repetitions = 1;
  int budget_ms = 1000;
  int max_samples = 30;
  bool budget_set = false;
  bool list_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](std::string& dest) {
      if (i + 1 >= argc) {
        return false;
      }
      dest = argv[++i];
      return true;
    };
    if (arg == "--research") {
      research = true;
    } else if (arg == "--list") {
      list_only = true;
    } else if (arg == "--output") {
      std::string path;
      if (!need(path)) {
        return 2;
      }
      output = path;
    } else if (arg == "--group") {
      if (!need(group)) {
        return 2;
      }
    } else if (arg == "--operation") {
      if (!need(operation)) {
        return 2;
      }
    } else if (arg == "--backend") {
      if (!need(backend)) {
        return 2;
      }
    } else if (arg == "--level") {
      if (i + 1 >= argc) {
        return 2;
      }
      level = std::stoi(argv[++i]);
    } else if (arg == "--batch") {
      if (!need(batch)) {
        return 2;
      }
    } else if (arg == "--samples") {
      if (i + 1 >= argc) {
        return 2;
      }
      samples = std::stoi(argv[++i]);
    } else if (arg == "--repetitions") {
      if (i + 1 >= argc) {
        return 2;
      }
      repetitions = std::stoi(argv[++i]);
    } else if (arg == "--budget-ms") {
      if (i + 1 >= argc) {
        return 2;
      }
      budget_ms = std::stoi(argv[++i]);
      budget_set = true;
    } else if (arg == "--max-samples") {
      if (i + 1 >= argc) {
        return 2;
      }
      max_samples = std::stoi(argv[++i]);
    }
  }
  if (!research) {
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
  }

  const std::string stamp = capture("date -u +%Y-%m-%dT%H:%M:%SZ");
  const std::string run_id = stamp + "-" + capture("head -c 4 /dev/urandom | od -An -tx1 | tr -d ' \\n'");
  if (std::filesystem::exists(output / "results.json")) {
    output /= run_id;
  }
  std::filesystem::create_directories(output);
  const std::string commit = capture("git rev-parse HEAD");
  const bool dirty = !capture("git status --porcelain").empty();
  const std::string cpu = cpu_model();
  const std::string threads = capture("nproc");
  const std::string gpu = capture("nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader");
  std::ostringstream meta;
  meta << "\"algorithm_version\":\"" << smaug::kAlgorithmVersion << "\",\"archive_sha256\":\"" << smaug::kArchiveSha256
       << "\",\"git_commit\":\"" << json_escape(commit.empty() ? "unavailable" : commit)
       << "\",\"git_dirty\":" << (dirty ? "true" : "false") << ",\"cpu_model\":\"" << json_escape(cpu)
       << "\",\"cpu_threads\":\"" << json_escape(threads.empty() ? "unavailable" : threads) << "\",\"gpu\":\""
       << json_escape(gpu.empty() ? "unavailable" : gpu) << "\",\"compiler\":\"" << SMAUG_CXX_COMPILER_ID << " "
       << SMAUG_CXX_COMPILER_VERSION << "\",\"compiler_flags\":\"" << json_escape(SMAUG_CXX_FLAGS)
       << "\",\"cuda_compiler_version\":\"" << json_escape(SMAUG_CUDA_COMPILER_VERSION) << "\",\"openssl_version\":\""
       << json_escape(SMAUG_OPENSSL_VERSION) << "\",\"build_type\":\"" << SMAUG_BUILD_TYPE << "\"";

  std::vector<Job> jobs;
  auto add = [&](Job job) { jobs.push_back(std::move(job)); };
  smaug::PolyQ left;
  smaug::PolyQ right;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    left.coeffs[i] = static_cast<std::uint16_t>((i * 17 + 3) % smaug::kModulusQ);
    right.coeffs[i] = static_cast<std::uint16_t>((i * 13 + 9) % smaug::kModulusQ);
  }
  smaug::SparsePoly sparse;
  std::array<std::int8_t, smaug::kDegree> signs{};
  for (int i = 0; i < 32; ++i) {
    signs[static_cast<std::size_t>(i * 7 % 256)] = i % 2 == 0 ? 1 : -1;
  }
  int weight = 0;
  for (auto sign : signs) {
    weight += sign != 0;
  }
  smaug::sparse_from_signed(signs, static_cast<std::size_t>(weight), sparse);
  const smaug::Backend arith_backends[] = {smaug::Backend::CpuDense, smaug::Backend::CpuSparse,
                                          smaug::Backend::CudaDense, smaug::Backend::CudaSparse};
  const auto backend_wanted = [&](smaug::Backend which) {
    return backend == "all" || std::string(smaug::backend_name(which)) == backend;
  };
  const auto operation_wanted = [&](const std::string& name) { return operation == "all" || operation == name; };
  double context_ns = 0;
  bool context_attempted = false;
  bool context_ok = false;
  std::string context_error;
  if (smaug::backend_available(smaug::Backend::CudaDense) || smaug::backend_available(smaug::Backend::CudaSparse)) {
    context_attempted = true;
    try {
      const auto start = std::chrono::steady_clock::now();
      smaug::ComputeWorkspace context;
      context_ok = context.cuda_stream_handle() != nullptr;
      context_ns = static_cast<double>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
      if (!context_ok) {
        context_error = "CUDA stream was not created";
      }
    } catch (const std::exception& ex) {
      context_ok = false;
      context_error = ex.what();
    }
  }
  std::vector<smaug::PolyQ> matrix(4, left);
  matrix[1] = right;
  std::vector<smaug::SparsePoly> secret_vec(2, sparse);
  const smaug::PolyQ ternary_reference = smaug::poly_mul_sparse(left, sparse);
  const smaug::PolyQ dense_reference = smaug::poly_mul_schoolbook(left, right);
  for (smaug::Backend which : arith_backends) {
    if (!backend_wanted(which)) {
      continue;
    }
    Job mul;
    mul.group = "arith";
    mul.operation = "poly_mul_ternary";
    mul.backend = which;
    mul.randomness_policy = "fixed-polynomial";
    mul.randomness_included = false;
    mul.run = [=](smaug::ComputeWorkspace& ws) {
      smaug::WorkspaceBinding bind(ws);
      smaug::PolyQ product;
      const auto status = smaug::multiply_dense_by_ternary(which, left, sparse, product);
      if (!status.ok()) {
        return false;
      }
      consume_bytes(reinterpret_cast<const std::uint8_t*>(product.coeffs.data()), product.coeffs.size() * sizeof(std::uint16_t));
      return true;
    };
    if (operation_wanted("poly_mul_ternary")) {
      smaug::PolyQ checked;
      const auto checked_status = smaug::multiply_dense_by_ternary(which, left, sparse, checked);
      if (!smaug::backend_available(which)) {
        mul.setup_ok = false;
        mul.setup_error = "backend unavailable";
      } else if (!checked_status.ok() || checked.coeffs != ternary_reference.coeffs) {
        mul.setup_ok = false;
        mul.setup_error = checked_status.ok() ? "ternary product mismatch" : checked_status.detail;
      }
      add(mul);
    }
    if ((which == smaug::Backend::CpuDense || which == smaug::Backend::CudaDense) && operation_wanted("poly_mul_dense")) {
      Job dense_mul = mul;
      dense_mul.operation = "poly_mul_dense";
      smaug::PolyQ dense_checked;
      const auto dense_status = smaug::multiply_dense_by_dense(which, left, right, dense_checked);
      dense_mul.setup_ok = dense_status.ok() && dense_checked.coeffs == dense_reference.coeffs;
      dense_mul.setup_error = dense_mul.setup_ok ? "" : (dense_status.ok() ? "dense product mismatch" : dense_status.detail);
      dense_mul.run = [=](smaug::ComputeWorkspace& ws) {
        smaug::WorkspaceBinding bind(ws);
        smaug::PolyQ product;
        const auto status = smaug::multiply_dense_by_dense(which, left, right, product);
        if (!status.ok()) {
          return false;
        }
        consume_bytes(reinterpret_cast<const std::uint8_t*>(product.coeffs.data()),
                       product.coeffs.size() * sizeof(std::uint16_t));
        return true;
      };
      add(dense_mul);
    }
    for (bool transpose : {false, true}) {
      Job matvec = mul;
      matvec.operation = transpose ? "matrix_vector_transpose" : "matrix_vector";
      if (smaug::backend_available(which)) {
        matvec.setup_ok = true;
        matvec.setup_error.clear();
      }
      matvec.run = [=](smaug::ComputeWorkspace& ws) {
        smaug::WorkspaceBinding bind(ws);
        std::vector<smaug::PolyQ> out;
        const auto status = smaug::matvec_q_batch(which, matrix, secret_vec, 1, 2, out, transpose);
        if (!status.ok() || out.size() != 2) {
          return false;
        }
        consume_bytes(reinterpret_cast<const std::uint8_t*>(out[0].coeffs.data()), out[0].coeffs.size() * 2);
        consume_bytes(reinterpret_cast<const std::uint8_t*>(out[1].coeffs.data()), out[1].coeffs.size() * 2);
        return true;
      };
      add(matvec);
    }
    Job inner = mul;
    inner.operation = "inner_product";
    if (smaug::backend_available(which)) {
      inner.setup_ok = true;
      inner.setup_error.clear();
    }
    inner.run = [=](smaug::ComputeWorkspace& ws) {
      smaug::WorkspaceBinding bind(ws);
      std::vector<smaug::PolyQ> polys{left, right};
      std::vector<smaug::PolyQ> out;
      const auto status = smaug::inner_q_batch(which, polys, secret_vec, 1, 2, out);
      if (!status.ok() || out.empty()) {
        return false;
      }
      consume_bytes(reinterpret_cast<const std::uint8_t*>(out[0].coeffs.data()), out[0].coeffs.size() * 2);
      return true;
    };
    add(inner);
  }
  Job round;
  round.group = "arith";
  round.operation = "rounding_q_to_p";
  round.backend = smaug::Backend::CpuDense;
  round.run = [=](smaug::ComputeWorkspace&) {
    const auto rounded = smaug::round_q_to_p(left);
    consume_bytes(reinterpret_cast<const std::uint8_t*>(rounded.coeffs.data()), rounded.coeffs.size() * 2);
    return true;
  };
  add(round);
  Job sample;
  sample.group = "sampling";
  sample.operation = "hwt";
  sample.backend = smaug::Backend::CpuDense;
  sample.randomness_policy = "fixed-seed";
  sample.run = [](smaug::ComputeWorkspace&) {
    const std::uint8_t seed[32] = {1, 2, 3, 4};
    const auto poly = smaug::sample_hwt(seed, 70);
    consume_bytes(poly.indices.data(), poly.weight);
    return poly.weight == 70;
  };
  add(sample);
  Job gauss;
  gauss.group = "sampling";
  gauss.operation = "gaussian_d1";
  gauss.backend = smaug::Backend::CpuDense;
  gauss.run = [](smaug::ComputeWorkspace&) {
    std::array<std::uint8_t, 64> master{};
    master[0] = 9;
    const auto noise = smaug::sample_noise_vector(master, 2);
    consume_bytes(reinterpret_cast<const std::uint8_t*>(noise[0].coeffs.data()), noise[0].coeffs.size() * 2);
    return noise.size() == 2;
  };
  add(gauss);
  Job expand;
  expand.group = "sampling";
  expand.operation = "matrix_expand";
  expand.run = [](smaug::ComputeWorkspace&) {
    std::array<std::uint8_t, 32> rho{};
    rho[1] = 4;
    const auto matrix = smaug::expand_a(rho, 2);
    consume_bytes(reinterpret_cast<const std::uint8_t*>(matrix[0].coeffs.data()), 64);
    return matrix.size() == 4;
  };
  add(expand);
  Job hash;
  hash.group = "primitive";
  hash.operation = "sha3_256";
  hash.run = [](smaug::ComputeWorkspace&) {
    const auto dig = smaug::crypto::sha3_256(std::span<const std::uint8_t>{});
    consume_bytes(dig.data(), dig.size());
    return true;
  };
  add(hash);
  Job shake;
  shake.group = "primitive";
  shake.operation = "shake256_32";
  shake.run = [](smaug::ComputeWorkspace&) {
    std::array<std::uint8_t, 32> out{};
    smaug::crypto::shake256(std::span<const std::uint8_t>{}, out);
    consume_bytes(out.data(), out.size());
    return true;
  };
  add(shake);
  Job pack;
  pack.group = "primitive";
  pack.operation = "pack_rq";
  pack.run = [=](smaug::ComputeWorkspace&) {
    std::vector<std::uint8_t> bytes(smaug::kRqBytes);
    smaug::pack_rq(left, bytes);
    const auto back = smaug::unpack_rq(bytes);
    consume_bytes(bytes.data(), bytes.size());
    return back.coeffs[0] == left.coeffs[0];
  };
  add(pack);

  const bool protocol_group = group == "all" || group == "summary" || group == "pke" || group == "kem" || group == "batch";
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  const std::size_t batches[] = {1, 8, 32, 128, 512, 1024, 4096, 16384};
  if (protocol_group) {
  for (smaug::Backend which : arith_backends) {
    if (!backend_wanted(which)) {
      continue;
    }
    for (smaug::Level lvl : levels) {
      if ((group == "summary" || level != 0) && smaug::parameters_for(lvl).security_level != (level == 0 ? 1 : level)) {
        continue;
      }
      Job keygen;
      keygen.group = "kem";
      keygen.operation = "kem_keygen";
      keygen.backend = which;
      keygen.level = lvl;
      keygen.randomness_included = true;
      keygen.randomness_policy = "splitmix64";
      keygen.run = [=](smaug::ComputeWorkspace& ws) {
        smaug::WorkspaceBinding bind(ws);
        SplitMix rng(0xC0FFEEULL + static_cast<unsigned>(lvl));
        auto made = smaug::keygen(lvl, which, rng);
        if (!made.ok()) {
          return false;
        }
        consume_bytes(made.value().public_key.bytes.data(), made.value().public_key.bytes.size());
        consume_bytes(made.value().secret_key.bytes.data(), made.value().secret_key.bytes.size());
        return true;
      };
      add(keygen);
      {
        std::array<std::uint8_t, 32> seed{};
        seed[0] = static_cast<std::uint8_t>(smaug::parameters_for(lvl).security_level);
        seed[1] = static_cast<std::uint8_t>(which);
        std::vector<std::uint8_t> pk_bytes;
        std::vector<std::uint8_t> sk_bytes;
        const auto setup = smaug::pke_keygen(lvl, which, seed, pk_bytes, sk_bytes);
        Job pke_key;
        pke_key.group = "pke";
        pke_key.operation = "pke_keygen";
        pke_key.backend = which;
        pke_key.level = lvl;
        pke_key.randomness_included = false;
        pke_key.randomness_policy = "fixed-seed";
        pke_key.setup_ok = setup.ok();
        pke_key.setup_error = setup.detail;
        pke_key.run = [=](smaug::ComputeWorkspace& ws) {
          smaug::WorkspaceBinding bind(ws);
          std::vector<std::uint8_t> pk;
          std::vector<std::uint8_t> sk;
          const auto status = smaug::pke_keygen(lvl, which, seed, pk, sk);
          if (!status.ok()) {
            return false;
          }
          consume_bytes(pk.data(), pk.size());
          consume_bytes(sk.data(), sk.size());
          return true;
        };
        add(pke_key);
        if (setup.ok()) {
          smaug::PublicKey pk;
          pk.level = lvl;
          pk.bytes = pk_bytes;
          smaug::SecretKey sk;
          sk.level = lvl;
          sk.bytes = sk_bytes;
          smaug::Message message;
          message.bytes.fill(0x3C);
          smaug::Ciphertext ciphertext;
          const auto enc_setup = smaug::pke_encrypt(pk, message, which, seed, ciphertext);
          smaug::Message recovered;
          const auto dec_setup = enc_setup.ok() ? smaug::pke_decrypt(sk, ciphertext, which, recovered) : enc_setup;
          const bool matches = dec_setup.ok() && recovered.bytes == message.bytes;
          Job enc;
          enc.group = "pke";
          enc.operation = "pke_encrypt";
          enc.backend = which;
          enc.level = lvl;
          enc.randomness_included = false;
          enc.randomness_policy = "fixed-seed";
          enc.setup_ok = matches;
          enc.setup_error = matches ? "" : "PKE round trip failed before timing";
          enc.run = [=](smaug::ComputeWorkspace& ws) {
            smaug::WorkspaceBinding bind(ws);
            smaug::Ciphertext ct;
            const auto status = smaug::pke_encrypt(pk, message, which, seed, ct);
            if (!status.ok()) {
              return false;
            }
            consume_bytes(ct.bytes.data(), ct.bytes.size());
            return true;
          };
          add(enc);
          Job dec = enc;
          dec.operation = "pke_decrypt";
          dec.run = [=](smaug::ComputeWorkspace& ws) {
            smaug::WorkspaceBinding bind(ws);
            smaug::Message out;
            const auto status = smaug::pke_decrypt(sk, ciphertext, which, out);
            if (!status.ok()) {
              return false;
            }
            consume_bytes(out.bytes.data(), out.bytes.size());
            return out.bytes == message.bytes;
          };
          add(dec);
        } else {
          Job enc = pke_key;
          enc.operation = "pke_encrypt";
          enc.setup_ok = false;
          enc.setup_error = setup.detail.empty() ? "PKE key generation setup failed" : setup.detail;
          add(enc);
          enc.operation = "pke_decrypt";
          add(enc);
        }
      }
      auto fail_protocol = [&](const std::string& error) {
        Job missing = keygen;
        missing.operation = "kem_encap";
        missing.setup_ok = false;
        missing.setup_error = error;
        add(missing);
        missing.operation = "kem_decap";
        missing.randomness_included = false;
        missing.randomness_policy = "none";
        add(missing);
        for (std::size_t size : batches) {
          Job batch = missing;
          batch.group = "batch";
          batch.batch = size;
          batch.operation = "kem_encap_batch";
          batch.randomness_included = true;
          batch.randomness_policy = "splitmix64";
          add(batch);
          batch.operation = "kem_decap_batch";
          batch.randomness_included = false;
          batch.randomness_policy = "none";
          add(batch);
        }
      };
      if (!smaug::backend_available(which)) {
        fail_protocol("backend unavailable");
      } else {
        SplitMix setup(0x1234ULL + static_cast<unsigned>(lvl));
        auto keys = smaug::keygen(lvl, which, setup);
        if (!keys.ok()) {
          fail_protocol(keys.status().detail.empty() ? "key generation setup failed" : keys.status().detail);
        } else {
          const smaug::PublicKey pk = keys.value().public_key;
          const smaug::SecretKey sk = keys.value().secret_key;
          Job encap = keygen;
          encap.operation = "kem_encap";
          encap.run = [=](smaug::ComputeWorkspace& ws) {
            smaug::WorkspaceBinding bind(ws);
            SplitMix rng(0xE5ULL);
            auto made = smaug::encapsulate(pk, which, rng);
            if (!made.ok()) {
              return false;
            }
            consume_bytes(made.value().ciphertext.bytes.data(), made.value().ciphertext.bytes.size());
            consume_bytes(made.value().shared_secret.bytes.data(), made.value().shared_secret.bytes.size());
            return true;
          };
          add(encap);
          SplitMix enc(0xE5ULL);
          auto ciphertext = smaug::encapsulate(pk, which, enc);
          if (!ciphertext.ok()) {
            Job missing = keygen;
            missing.operation = "kem_decap";
            missing.setup_ok = false;
            missing.setup_error = ciphertext.status().detail.empty() ? "encapsulation setup failed" : ciphertext.status().detail;
            missing.randomness_included = false;
            missing.randomness_policy = "none";
            add(missing);
            for (std::size_t size : batches) {
              Job batch = missing;
              batch.group = "batch";
              batch.batch = size;
              batch.operation = "kem_encap_batch";
              batch.randomness_included = true;
              batch.randomness_policy = "splitmix64";
              add(batch);
              batch.operation = "kem_decap_batch";
              batch.randomness_included = false;
              batch.randomness_policy = "none";
              add(batch);
            }
          } else {
            const smaug::Ciphertext ct = ciphertext.value().ciphertext;
            const smaug::SharedSecret expected = ciphertext.value().shared_secret;
            auto opened = smaug::decapsulate(sk, pk, ct, which);
            const bool secret_ok = opened.ok() && opened.value().bytes == expected.bytes;
            smaug::ComputeWorkspace batch_check;
            auto opened_batch = smaug::decapsulate_batch(std::vector<smaug::SecretKey>{sk},
                                                        std::vector<smaug::PublicKey>{pk},
                                                        std::vector<smaug::Ciphertext>{ct}, which, batch_check);
            const bool batch_secret_ok = opened_batch.ok() && opened_batch.value().size() == 1 &&
                                         opened_batch.value().front().bytes == expected.bytes;
            Job decap = keygen;
            decap.operation = "kem_decap";
            decap.randomness_included = false;
            decap.randomness_policy = "none";
            decap.setup_ok = secret_ok;
            decap.setup_error = secret_ok ? "" : "shared secret mismatch before timing";
            decap.run = [=](smaug::ComputeWorkspace& ws) {
              smaug::WorkspaceBinding bind(ws);
              auto made = smaug::decapsulate(sk, pk, ct, which);
              if (!made.ok()) {
                return false;
              }
              consume_bytes(made.value().bytes.data(), made.value().bytes.size());
              return true;
            };
            add(decap);
            for (std::size_t size : batches) {
              Job batch_enc = encap;
              batch_enc.group = "batch";
              batch_enc.operation = "kem_encap_batch";
              batch_enc.batch = size;
              batch_enc.run = [=](smaug::ComputeWorkspace& ws) {
                SplitMix rng(0xE5ULL + size + static_cast<unsigned>(lvl));
                std::vector<smaug::PublicKey> keys_in(size, pk);
                auto made = smaug::encapsulate_batch(keys_in, which, rng, ws);
                if (!made.ok() || made.value().size() != size) {
                  return false;
                }
                if (size > 0) {
                  consume_bytes(made.value().front().ciphertext.bytes.data(),
                                 made.value().front().ciphertext.bytes.size());
                  consume_bytes(made.value().back().shared_secret.bytes.data(),
                                 made.value().back().shared_secret.bytes.size());
                }
                return true;
              };
              add(std::move(batch_enc));
              Job batch_dec = decap;
              batch_dec.group = "batch";
              batch_dec.operation = "kem_decap_batch";
              batch_dec.batch = size;
              batch_dec.randomness_included = false;
              batch_dec.randomness_policy = "none";
              batch_dec.setup_ok = batch_secret_ok;
              batch_dec.setup_error = batch_secret_ok ? "" : "batch shared secret mismatch before timing";
              batch_dec.run = [=](smaug::ComputeWorkspace& ws) {
                std::vector<smaug::PublicKey> keys_in(size, pk);
                std::vector<smaug::SecretKey> secrets_in(size, sk);
                std::vector<smaug::Ciphertext> cts(size, ct);
                auto made = smaug::decapsulate_batch(secrets_in, keys_in, cts, which, ws);
                if (!made.ok() || made.value().size() != size) {
                  return false;
                }
                consume_bytes(made.value().front().bytes.data(), made.value().front().bytes.size());
                consume_bytes(made.value().back().bytes.data(), made.value().back().bytes.size());
                return true;
              };
              add(std::move(batch_dec));
            }
          }
        }
      }
      for (std::size_t size : batches) {
        Job batched = keygen;
        batched.group = "batch";
        batched.operation = "kem_keygen_batch";
        batched.batch = size;
        batched.run = [=](smaug::ComputeWorkspace& ws) {
          SplitMix rng(0xBEEFULL + size);
          auto made = smaug::keygen_batch(lvl, which, size, rng, ws);
          if (!made.ok() || made.value().size() != size) {
            return false;
          }
          if (!made.value().empty()) {
            consume_bytes(made.value().front().public_key.bytes.data(), made.value().front().public_key.bytes.size());
            consume_bytes(made.value().back().public_key.bytes.data(), made.value().back().public_key.bytes.size());
          }
          return true;
        };
        add(std::move(batched));
      }
    }
  }
  }

  if (list_only) {
    std::size_t listed = 0;
    for (const Job& job : jobs) {
      if (!selected(job, group, operation, backend, level, batch)) {
        continue;
      }
      std::cout << job.operation << " " << smaug::parameters_for(job.level).security_level << " "
                << smaug::backend_name(job.backend) << " " << job.batch << " "
                << (job.setup_ok && smaug::backend_available(job.backend) ? "ready" : "setup_failed") << "\n";
      ++listed;
    }
    std::cout << "workloads " << listed << "\n";
    return listed == 0 ? 1 : 0;
  }

  std::ofstream summary(output / "results.json");
  std::ofstream csv(output / "results.csv");
  std::ofstream raw(output / "samples.jsonl");
  summary << "[\n";
  csv << "run_id,timestamp,status,operation,security_level,backend,batch_size,timing_scope,randomness_included,"
         "randomness_policy,sample_count,failed_operations,mean_latency_ns,throughput_ops_per_sec\n";
  bool first = true;
  std::size_t ran = 0;
  std::size_t expected = 0;
  const int repetition_count = std::max(1, repetitions);
  const std::string meta_text = meta.str();
  auto emit_raw = [&](const Job& job, int repetition, const std::string& scope, std::size_t index, double wall,
                      double kernel, double h2d, double d2h, bool ok, std::size_t executions, std::size_t completed) {
    raw << "{\"run_id\":\"" << run_id << "\",\"security_level\":" << smaug::parameters_for(job.level).security_level
        << ",\"operation\":\"" << job.operation << "\",\"backend\":\"" << smaug::backend_name(job.backend)
        << "\",\"batch_size\":" << job.batch << ",\"sample_index\":" << index << ",\"repetition_index\":" << repetition
        << ",\"timing_scope\":\"" << scope << "\",\"wall_ns\":" << static_cast<std::uint64_t>(wall)
        << ",\"kernel_ns\":" << static_cast<std::uint64_t>(kernel) << ",\"h2d_ns\":" << static_cast<std::uint64_t>(h2d)
        << ",\"d2h_ns\":" << static_cast<std::uint64_t>(d2h)
        << ",\"batch_executions\":" << executions
        << ",\"completed_operations\":" << completed << ",\"status\":\"" << (ok ? "ok" : "failed")
        << "\"}\n";
  };
  if (context_attempted) {
    Job context_job;
    context_job.group = "runtime";
    context_job.operation = "cuda_context_init";
    context_job.backend = smaug::Backend::CudaDense;
    context_job.randomness_included = false;
    context_job.randomness_policy = "none";
    context_job.setup_error = context_error;
    SampleSet context_samples;
    if (context_ok) {
      context_samples.wall_ns.push_back(context_ns);
    } else {
      context_samples.failed = 1;
    }
    write_summary(summary, csv, first, run_id, stamp, context_job, "cuda_context_init", context_samples, meta_text, 0, 1);
    emit_raw(context_job, 0, "cuda_context_init", 0, context_ok ? context_ns : 0, 0, 0, 0, context_ok,
             context_ok ? 1 : 0, 0);
  }
  for (Job job : jobs) {
    if (!selected(job, group, operation, backend, level, batch)) {
      continue;
    }
    ++expected;
    job.samples = std::max(1, samples);
    job.max_samples = std::max(job.samples, max_samples);
    job.budget = std::chrono::milliseconds(budget_set || job.batch < 512 ? budget_ms : 0);
    const bool device_backend =
        job.backend == smaug::Backend::CudaDense || job.backend == smaug::Backend::CudaSparse;
    if (!smaug::backend_available(job.backend) || !job.setup_ok) {
      job.setup_error = job.setup_error.empty()
                            ? (smaug::backend_available(job.backend) ? "setup failed" : "backend unavailable")
                            : job.setup_error;
      std::cout << job.setup_error << " " << job.operation << " " << smaug::backend_name(job.backend) << " level "
                << smaug::parameters_for(job.level).security_level << " batch " << job.batch << "\n";
      SampleSet empty;
      empty.failed = 1;
      write_summary(summary, csv, first, run_id, stamp, job, "end_to_end_warm", empty, meta_text, 0, repetition_count);
      emit_raw(job, 0, "end_to_end_warm", 0, 0, 0, 0, 0, false, 0, 0);
      ++ran;
      continue;
    }
    for (int repetition = 0; repetition < repetition_count; ++repetition) {
      const Measured measured = measure(job);
      write_summary(summary, csv, first, run_id, stamp, job, "end_to_end_cold", measured.cold, meta_text, repetition,
                    repetition_count);
      write_summary(summary, csv, first, run_id, stamp, job, "end_to_end_warm", measured.warm, meta_text, repetition,
                    repetition_count);
      if (device_backend && !measured.warm.kernel_ns.empty()) {
        write_summary(summary, csv, first, run_id, stamp, job, "kernel_only", measured.warm, meta_text, repetition,
                      repetition_count);
        write_summary(summary, csv, first, run_id, stamp, job, "h2d_transfer", measured.warm, meta_text, repetition,
                      repetition_count);
        write_summary(summary, csv, first, run_id, stamp, job, "d2h_transfer", measured.warm, meta_text, repetition,
                      repetition_count);
      }
      auto dump = [&](const SampleSet& set, const std::string& scope) {
        for (std::size_t i = 0; i < set.wall_ns.size(); ++i) {
          emit_raw(job, repetition, scope, i, set.wall_ns[i], i < set.kernel_ns.size() ? set.kernel_ns[i] : 0,
                   i < set.h2d_ns.size() ? set.h2d_ns[i] : 0, i < set.d2h_ns.size() ? set.d2h_ns[i] : 0, true, 1,
                   job.batch);
        }
        for (std::size_t i = 0; i < set.failed; ++i) {
          emit_raw(job, repetition, scope, set.wall_ns.size() + i, 0, 0, 0, 0, false, 0, 0);
        }
      };
      dump(measured.cold, "end_to_end_cold");
      dump(measured.warm, "end_to_end_warm");
      if (device_backend) {
        for (std::size_t i = 0; i < measured.warm.kernel_ns.size(); ++i) {
          emit_raw(job, repetition, "kernel_only", i, measured.warm.kernel_ns[i], measured.warm.kernel_ns[i],
                   measured.warm.h2d_ns[i], measured.warm.d2h_ns[i], true, 0, 0);
          emit_raw(job, repetition, "h2d_transfer", i, measured.warm.h2d_ns[i], measured.warm.kernel_ns[i],
                   measured.warm.h2d_ns[i], measured.warm.d2h_ns[i], true, 0, 0);
          emit_raw(job, repetition, "d2h_transfer", i, measured.warm.d2h_ns[i], measured.warm.kernel_ns[i],
                   measured.warm.h2d_ns[i], measured.warm.d2h_ns[i], true, 0, 0);
        }
      }
      if (measured.cold.failed + measured.warm.failed != 0) {
        std::cout << "failed samples " << (measured.cold.failed + measured.warm.failed) << " for " << job.operation
                  << " " << smaug::backend_name(job.backend) << " batch " << job.batch << " repetition " << repetition
                  << "\n";
      }
    }
    ++ran;
  }
  if (ran != expected) {
    std::cout << "workload count mismatch: recorded " << ran << " expected " << expected << "\n";
    return 1;
  }
  summary << "\n]\n";
  std::cout << "wrote " << output << " (" << ran << " workloads)\n";
  return 0;
}
