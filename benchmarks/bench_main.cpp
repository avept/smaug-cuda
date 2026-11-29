#include "smaug/kem.hpp"
#include "smaug/math/poly.hpp"
#include "smaug/math/sparse.hpp"
#include "smaug/profile.hpp"
#include "smaug/version.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

volatile std::uint64_t g_sink = 0;

void consume(std::uint64_t value) { g_sink ^= value; }

std::uint64_t percentile(std::vector<double> samples, double fraction) {
  if (samples.empty()) {
    return 0;
  }
  std::sort(samples.begin(), samples.end());
  const double index = fraction * static_cast<double>(samples.size() - 1);
  const auto lower = static_cast<std::size_t>(index);
  const auto upper = std::min(samples.size() - 1, lower + 1);
  const double weight = index - static_cast<double>(lower);
  return static_cast<std::uint64_t>(samples[lower] * (1.0 - weight) + samples[upper] * weight);
}

struct Stats {
  std::size_t count = 0;
  double mean = 0;
  double median = 0;
  double min = 0;
  double stddev = 0;
  double p95 = 0;
  double p99 = 0;
};

Stats summarize(const std::vector<double>& samples) {
  Stats stats;
  stats.count = samples.size();
  if (samples.empty()) {
    return stats;
  }
  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  stats.mean = sum / static_cast<double>(samples.size());
  stats.min = *std::min_element(samples.begin(), samples.end());
  double square = 0;
  for (double sample : samples) {
    const double delta = sample - stats.mean;
    square += delta * delta;
  }
  stats.stddev = std::sqrt(square / static_cast<double>(samples.size()));
  stats.median = static_cast<double>(percentile(samples, 0.50));
  stats.p95 = static_cast<double>(percentile(samples, 0.95));
  stats.p99 = static_cast<double>(percentile(samples, 0.99));
  return stats;
}

std::string git_commit() {
  FILE* pipe = popen("git rev-parse HEAD 2>/dev/null", "r");
  if (pipe == nullptr) {
    return "unknown";
  }
  char buffer[128];
  std::string commit;
  while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    commit += buffer;
  }
  pclose(pipe);
  while (!commit.empty() && (commit.back() == '\n' || commit.back() == '\r')) {
    commit.pop_back();
  }
  return commit.empty() ? "unknown" : commit;
}

void write_row(std::ostream& json, std::ostream& csv, bool& json_first, const std::string& operation,
               smaug::Level level, smaug::Backend backend, std::size_t batch, const std::string& scope,
               const Stats& stats, double throughput) {
  const auto params = smaug::parameters_for(level);
  if (!json_first) {
    json << ",\n";
  }
  json_first = false;
  json << "  {\"algorithm_version\":\"" << smaug::kAlgorithmVersion << "\",\"archive_sha256\":\""
       << smaug::kArchiveSha256 << "\",\"git_commit\":\"" << git_commit() << "\",\"security_level\":"
       << params.security_level << ",\"backend\":\"" << smaug::backend_name(backend) << "\",\"operation\":\""
       << operation << "\",\"batch_size\":" << batch << ",\"timing_scope\":\"" << scope
       << "\",\"randomness_mode\":\"deterministic\",\"sample_count\":" << stats.count
       << ",\"mean_latency_ns\":" << static_cast<std::uint64_t>(stats.mean)
       << ",\"median_latency_ns\":" << static_cast<std::uint64_t>(stats.median)
       << ",\"min_latency_ns\":" << static_cast<std::uint64_t>(stats.min)
       << ",\"stddev_latency_ns\":" << static_cast<std::uint64_t>(stats.stddev)
       << ",\"p95_latency_ns\":" << static_cast<std::uint64_t>(stats.p95)
       << ",\"p99_latency_ns\":" << static_cast<std::uint64_t>(stats.p99)
       << ",\"throughput_ops_per_sec\":" << throughput << ",\"build_type\":\"Release\"}";
  csv << smaug::kAlgorithmVersion << ',' << smaug::kArchiveSha256 << ',' << git_commit() << ','
      << params.security_level << ',' << smaug::backend_name(backend) << ',' << operation << ',' << batch << ','
      << scope << ",deterministic," << stats.count << ',' << static_cast<std::uint64_t>(stats.mean) << ','
      << static_cast<std::uint64_t>(stats.median) << ',' << static_cast<std::uint64_t>(stats.min) << ','
      << static_cast<std::uint64_t>(stats.stddev) << ',' << static_cast<std::uint64_t>(stats.p95) << ','
      << static_cast<std::uint64_t>(stats.p99) << ',' << throughput << '\n';
}

template <typename Fn>
Stats measure(Fn&& fn, int minimum_samples = 5, std::chrono::milliseconds budget = std::chrono::seconds(1)) {
  fn();
  std::vector<double> samples;
  const auto deadline = std::chrono::steady_clock::now() + budget;
  do {
    const auto start = std::chrono::steady_clock::now();
    fn();
    const auto stop = std::chrono::steady_clock::now();
    samples.push_back(static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count()));
  } while (samples.size() < static_cast<std::size_t>(minimum_samples) ||
           (samples.size() < 200 && std::chrono::steady_clock::now() < deadline));
  return summarize(samples);
}

void research_export(const std::filesystem::path& directory) {
  std::filesystem::create_directories(directory);
  std::ofstream json(directory / "results.json");
  std::ofstream csv(directory / "results.csv");
  json << "[\n";
  csv << "algorithm_version,archive_sha256,git_commit,security_level,backend,operation,batch_size,timing_scope,"
         "randomness_mode,sample_count,mean_latency_ns,median_latency_ns,min_latency_ns,stddev_latency_ns,"
         "p95_latency_ns,p99_latency_ns,throughput_ops_per_sec\n";
  bool json_first = true;
  smaug::PolyQ left;
  smaug::PolyQ right;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    left.coeffs[i] = static_cast<std::uint16_t>((i * 17) % smaug::kModulusQ);
    right.coeffs[i] = static_cast<std::uint16_t>((i * 29) % smaug::kModulusQ);
  }
  smaug::SparsePoly sparse;
  std::array<std::int8_t, smaug::kDegree> signs{};
  for (int i = 0; i < 32; ++i) {
    signs[static_cast<std::size_t>(i * 3)] = (i % 2 == 0) ? 1 : -1;
  }
  smaug::sparse_from_signed(signs, 32, sparse);
  const auto dense_stats = measure([&] {
    const auto product = smaug::poly_mul_schoolbook(left, right);
    consume(product.coeffs[0]);
  });
  const auto sparse_stats = measure([&] {
    const auto product = smaug::poly_mul_sparse(left, sparse);
    consume(product.coeffs[0]);
  });
  write_row(json, csv, json_first, "poly_mul_dense", smaug::Level::Smaug128, smaug::Backend::CpuDense, 1,
            "end_to_end", dense_stats, 1.0e9 / dense_stats.mean);
  write_row(json, csv, json_first, "poly_mul_sparse", smaug::Level::Smaug128, smaug::Backend::CpuSparse, 1,
            "end_to_end", sparse_stats, 1.0e9 / sparse_stats.mean);

  const smaug::Backend backends[] = {smaug::Backend::CpuDense, smaug::Backend::CpuSparse, smaug::Backend::CudaDense,
                                    smaug::Backend::CudaSparse};
  const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
  const std::size_t batches[] = {1, 8, 32, 128, 512, 1024, 4096, 16384};
  for (smaug::Backend backend : backends) {
    if (!smaug::backend_available(backend)) {
      continue;
    }
    for (smaug::Level level : levels) {
      smaug::KemCoins coins;
      coins.seed.fill(7);
      coins.rejection.fill(9);
      auto keys = smaug::keygen_deterministic(level, backend, coins);
      if (!keys.ok()) {
        continue;
      }
      smaug::EncapCoins encap;
      encap.message.bytes.fill(3);
      const auto keygen_stats = measure([&] {
        auto made = smaug::keygen_deterministic(level, backend, coins);
        consume(made.value().public_key.bytes[0]);
      });
      write_row(json, csv, json_first, "kem_keygen", level, backend, 1, "end_to_end_warm", keygen_stats,
                1.0e9 / keygen_stats.mean);
      const auto encap_stats = measure([&] {
        auto made = smaug::encapsulate_deterministic(keys.value().public_key, backend, encap);
        consume(made.value().ciphertext.bytes[0]);
      });
      write_row(json, csv, json_first, "kem_encap", level, backend, 1, "end_to_end_warm", encap_stats,
                1.0e9 / encap_stats.mean);
      auto encapsulated = smaug::encapsulate_deterministic(keys.value().public_key, backend, encap);
      const auto decap_stats = measure([&] {
        auto made = smaug::decapsulate(keys.value().secret_key, keys.value().public_key,
                                       encapsulated.value().ciphertext, backend);
        consume(made.value().bytes[0]);
      });
      write_row(json, csv, json_first, "kem_decap", level, backend, 1, "end_to_end_warm", decap_stats,
                1.0e9 / decap_stats.mean);
      double h2d = 0;
      double kernel = 0;
      double d2h = 0;
      smaug::last_device_times(h2d, kernel, d2h);
      if (kernel > 0 || h2d > 0 || d2h > 0) {
        Stats one;
        one.count = 1;
        one.mean = one.median = one.min = one.p95 = one.p99 = kernel;
        write_row(json, csv, json_first, "kem_decap", level, backend, 1, "kernel_only", one, 0);
        one.mean = one.median = one.min = one.p95 = one.p99 = h2d;
        write_row(json, csv, json_first, "kem_decap", level, backend, 1, "h2d_transfer", one, 0);
        one.mean = one.median = one.min = one.p95 = one.p99 = d2h;
        write_row(json, csv, json_first, "kem_decap", level, backend, 1, "d2h_transfer", one, 0);
      }
      for (std::size_t batch : batches) {
        class Seq final : public smaug::RandomBytes {
         public:
          void fill(std::span<std::uint8_t> out) override {
            for (auto& byte : out) {
              byte = static_cast<std::uint8_t>(counter_++);
            }
          }
          unsigned counter_ = 1;
        } randomness;
        const auto budget = batch >= 512 ? std::chrono::milliseconds(0) : std::chrono::seconds(1);
        const int samples = batch >= 512 ? 2 : 3;
        const auto batch_stats = measure(
            [&] {
              randomness.counter_ = 1;
              auto made = smaug::keygen_batch(level, backend, batch, randomness);
              if (made.ok() && !made.value().empty()) {
                consume(made.value().front().public_key.bytes[0]);
              }
            },
            samples, budget);
        const double throughput =
            batch_stats.mean > 0 ? (static_cast<double>(batch) * 1.0e9 / batch_stats.mean) : 0;
        write_row(json, csv, json_first, "kem_keygen_batch", level, backend, batch, "end_to_end_warm", batch_stats,
                  throughput);
      }
    }
  }
  json << "\n]\n";
}

void BM_DenseMul(benchmark::State& state) {
  smaug::PolyQ left;
  smaug::PolyQ right;
  for (std::size_t i = 0; i < smaug::kDegree; ++i) {
    left.coeffs[i] = static_cast<std::uint16_t>(i % smaug::kModulusQ);
    right.coeffs[i] = static_cast<std::uint16_t>((i * 3) % smaug::kModulusQ);
  }
  for (auto _ : state) {
    auto product = smaug::poly_mul_schoolbook(left, right);
    benchmark::DoNotOptimize(product.coeffs[3]);
  }
}
BENCHMARK(BM_DenseMul);

}  // namespace

int main(int argc, char** argv) {
  bool research = false;
  std::filesystem::path output = "results/raw/manual";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--research") {
      research = true;
    } else if (arg == "--output" && i + 1 < argc) {
      output = argv[++i];
    }
  }
  if (research) {
    research_export(output);
    std::cout << "wrote " << output << "\n";
    return 0;
  }
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
