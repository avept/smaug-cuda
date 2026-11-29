#include "build_info.hpp"

#include "protocol/arith.hpp"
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
  std::chrono::milliseconds budget{1000};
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
                   const std::string& meta) {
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
  const double throughput = ok && mean > 0 ? static_cast<double>(job.batch) * 1.0e9 / mean : 0;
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
       << ",\"successful_operations\":" << values.size() << ",\"failed_operations\":" << samples.failed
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

SampleSet measure(const Job& job, smaug::ComputeWorkspace& warm) {
  SampleSet out;
  {
    smaug::ComputeWorkspace cold;
    if (!job.run(cold)) {
      ++out.failed;
    }
  }
  const auto deadline = std::chrono::steady_clock::now() + job.budget;
  while (out.wall_ns.size() < static_cast<std::size_t>(job.samples) ||
         (out.wall_ns.size() < 30 && std::chrono::steady_clock::now() < deadline)) {
    warm.reset_timing();
    const auto start = std::chrono::steady_clock::now();
    const bool ok = job.run(warm);
    const auto stop = std::chrono::steady_clock::now();
    if (!ok) {
      ++out.failed;
      if (out.failed > 3) {
        break;
      }
      continue;
    }
    out.wall_ns.push_back(
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count()));
    const auto timing = warm.timing();
    if (timing.kernel_ns > 0 || timing.h2d_ns > 0 || timing.d2h_ns > 0) {
      out.kernel_ns.push_back(timing.kernel_ns);
      out.h2d_ns.push_back(timing.h2d_ns);
      out.d2h_ns.push_back(timing.d2h_ns);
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
  std::vector<smaug::PolyQ> matrix(4, left);
  matrix[1] = right;
  std::vector<smaug::SparsePoly> secret_vec(2, sparse);
  for (smaug::Backend which : arith_backends) {
    const bool dense = which == smaug::Backend::CpuDense || which == smaug::Backend::CudaDense;
    Job mul;
    mul.group = "arith";
    mul.operation = dense ? "poly_mul_dense" : "poly_mul_sparse";
    mul.backend = which;
    mul.randomness_policy = "fixed-polynomial";
    mul.run = [=](smaug::ComputeWorkspace& ws) {
      smaug::WorkspaceBinding bind(ws);
      if (which == smaug::Backend::CpuDense || which == smaug::Backend::CpuSparse) {
        const smaug::PolyQ product = dense ? smaug::poly_mul_schoolbook(left, right) : smaug::poly_mul_sparse(left, sparse);
        consume_bytes(reinterpret_cast<const std::uint8_t*>(product.coeffs.data()), product.coeffs.size() * 2);
        return product.coeffs[3] == product.coeffs[3];
      }
      std::vector<smaug::PolyQ> out;
      const auto status = smaug::matvec_q_batch(which, matrix, secret_vec, 1, 2, out, false);
      if (!status.ok() || out.empty()) {
        return false;
      }
      consume_bytes(reinterpret_cast<const std::uint8_t*>(out[0].coeffs.data()), out[0].coeffs.size() * 2);
      return true;
    };
    add(mul);
    for (bool transpose : {false, true}) {
      Job matvec = mul;
      matvec.operation = transpose ? "matrix_vector_transpose" : "matrix_vector";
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

  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  const std::size_t batches[] = {1, 8, 32, 128, 512, 1024, 4096, 16384};
  for (smaug::Backend which : arith_backends) {
    for (smaug::Level lvl : levels) {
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
      if (smaug::backend_available(which)) {
        SplitMix setup(0x1234ULL + static_cast<unsigned>(lvl));
        auto keys = smaug::keygen(lvl, which, setup);
        if (keys.ok()) {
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
          if (ciphertext.ok()) {
            const smaug::Ciphertext ct = ciphertext.value().ciphertext;
            Job decap = keygen;
            decap.operation = "kem_decap";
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
            for (std::size_t size : {std::size_t{1}, std::size_t{8}, std::size_t{32}}) {
              Job batch_enc = encap;
              batch_enc.group = "batch";
              batch_enc.operation = "kem_encap_batch";
              batch_enc.batch = size;
              batch_enc.samples = 3;
              batch_enc.run = [=](smaug::ComputeWorkspace& ws) {
                SplitMix rng(0xE5ULL + size);
                std::vector<smaug::PublicKey> keys_in(size, pk);
                auto made = smaug::encapsulate_batch(keys_in, which, rng, ws);
                if (!made.ok() || made.value().size() != size) {
                  return false;
                }
                if (size > 0) {
                  consume_bytes(made.value().front().ciphertext.bytes.data(),
                                 made.value().front().ciphertext.bytes.size());
                }
                return true;
              };
              add(std::move(batch_enc));
            }
          }
        }
      }
      for (std::size_t size : batches) {
        Job batched = keygen;
        batched.group = "batch";
        batched.operation = "kem_keygen_batch";
        batched.batch = size;
        batched.samples = size >= 512 ? 2 : 5;
        batched.budget = size >= 512 ? std::chrono::milliseconds(0) : std::chrono::milliseconds(1000);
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

  std::ofstream summary(output / "results.json");
  std::ofstream csv(output / "results.csv");
  std::ofstream raw(output / "samples.jsonl");
  summary << "[\n";
  csv << "run_id,timestamp,status,operation,security_level,backend,batch_size,timing_scope,randomness_included,"
         "randomness_policy,sample_count,failed_operations,mean_latency_ns,throughput_ops_per_sec\n";
  bool first = true;
  smaug::ComputeWorkspace warm;
  std::size_t ran = 0;
  for (const Job& job : jobs) {
    if (!selected(job, group, operation, backend, level, batch)) {
      continue;
    }
    if (!smaug::backend_available(job.backend)) {
      std::cout << "unsupported " << job.operation << " " << smaug::backend_name(job.backend) << "\n";
      continue;
    }
    const SampleSet samples = measure(job, warm);
    const std::string meta_text = meta.str();
    write_summary(summary, csv, first, run_id, stamp, job, "end_to_end_warm", samples, meta_text);
    if (!samples.kernel_ns.empty()) {
      write_summary(summary, csv, first, run_id, stamp, job, "kernel_only", samples, meta_text);
      write_summary(summary, csv, first, run_id, stamp, job, "h2d_transfer", samples, meta_text);
      write_summary(summary, csv, first, run_id, stamp, job, "d2h_transfer", samples, meta_text);
    }
    for (std::size_t i = 0; i < samples.wall_ns.size(); ++i) {
      raw << "{\"run_id\":\"" << run_id << "\",\"operation\":\"" << job.operation << "\",\"backend\":\""
          << smaug::backend_name(job.backend) << "\",\"batch_size\":" << job.batch
          << ",\"wall_ns\":" << static_cast<std::uint64_t>(samples.wall_ns[i]);
      if (i < samples.kernel_ns.size()) {
        raw << ",\"kernel_ns\":" << static_cast<std::uint64_t>(samples.kernel_ns[i])
            << ",\"h2d_ns\":" << static_cast<std::uint64_t>(samples.h2d_ns[i])
            << ",\"d2h_ns\":" << static_cast<std::uint64_t>(samples.d2h_ns[i]);
      }
      raw << "}\n";
    }
    ++ran;
    if (samples.failed != 0) {
      std::cout << "failed samples " << samples.failed << " for " << job.operation << " "
                << smaug::backend_name(job.backend) << " batch " << job.batch << "\n";
    }
  }
  summary << "\n]\n";
  std::cout << "wrote " << output << " (" << ran << " workloads)\n";
  return 0;
}
