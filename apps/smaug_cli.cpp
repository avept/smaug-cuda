#include "smaug/smaug.hpp"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_usage() {
  std::cerr
      << "usage: smaug_cli <info|self-test|demo|keygen|encapsulate|decapsulate|batch-demo>\n"
      << "         [--level 1|3|5] [--backend cpu-dense|cpu-sparse|cuda-dense|cuda-sparse]\n"
      << "         [--pk file] [--sk file] [--ct file] [--ss file] [--batch N]\n";
}

bool write_file(const std::string& path, const std::uint8_t* data, std::size_t size) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
  return static_cast<bool>(out);
}

bool read_file(const std::string& path, std::vector<std::uint8_t>& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }
  out.assign(std::istreambuf_iterator<char>(in), {});
  return true;
}

struct Options {
  std::string command;
  int level = 1;
  std::string backend = "cpu-sparse";
  std::string pk;
  std::string sk;
  std::string ct;
  std::string ss;
  std::size_t batch = 8;
};

bool parse_args(int argc, char** argv, Options& options) {
  if (argc < 2) {
    return false;
  }
  options.command = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto need = [&](std::string& dest) {
      if (i + 1 >= argc) {
        return false;
      }
      dest = argv[++i];
      return true;
    };
    if (arg == "--level") {
      std::string value;
      if (!need(value)) {
        return false;
      }
      options.level = std::stoi(value);
    } else if (arg == "--backend") {
      if (!need(options.backend)) {
        return false;
      }
    } else if (arg == "--pk") {
      if (!need(options.pk)) {
        return false;
      }
    } else if (arg == "--sk") {
      if (!need(options.sk)) {
        return false;
      }
    } else if (arg == "--ct") {
      if (!need(options.ct)) {
        return false;
      }
    } else if (arg == "--ss") {
      if (!need(options.ss)) {
        return false;
      }
    } else if (arg == "--batch") {
      std::string value;
      if (!need(value)) {
        return false;
      }
      options.batch = static_cast<std::size_t>(std::stoull(value));
    } else {
      return false;
    }
  }
  return true;
}

int resolve(const Options& options, smaug::Level& level, smaug::Backend& backend) {
  if (!smaug::parse_level(options.level, level)) {
    std::cerr << "unsupported security level\n";
    return 2;
  }
  if (!smaug::parse_backend(options.backend, backend)) {
    std::cerr << "unsupported backend\n";
    return 2;
  }
  if (!smaug::backend_available(backend)) {
    std::cerr << "backend is not available in this build: " << options.backend << "\n";
    return 3;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_args(argc, argv, options)) {
    print_usage();
    return 2;
  }
  if (options.command == "info") {
    std::cout << smaug::kAlgorithmName << " " << smaug::kAlgorithmVersion << "\n"
              << smaug::kSubmission << "\n"
              << smaug::kCompatibilityScope << "\n"
              << "archive " << smaug::kArchiveSha256 << "\n"
              << "q=1024 p=256 t=2 n=256\n"
              << "backends:";
    for (smaug::Backend backend :
         {smaug::Backend::CpuDense, smaug::Backend::CpuSparse, smaug::Backend::CudaDense, smaug::Backend::CudaSparse}) {
      std::cout << " " << smaug::backend_name(backend)
                << (smaug::backend_available(backend) ? "" : "(unavailable)");
    }
    std::cout << "\n";
    return 0;
  }

  smaug::Level level;
  smaug::Backend backend;
  if (options.command != "decapsulate" && options.command != "encapsulate") {
    const int code = resolve(options, level, backend);
    if (code != 0) {
      return code;
    }
  } else if (!smaug::parse_backend(options.backend, backend) || !smaug::backend_available(backend)) {
    std::cerr << "backend is not available\n";
    return 3;
  }

  if (options.command == "self-test" || options.command == "demo") {
    const auto result = smaug::self_test(level, backend);
    if (!result.ok()) {
      std::cerr << result.status().detail << "\n";
      return 1;
    }
    const auto params = smaug::parameters_for(level);
    std::cout << "version " << smaug::kAlgorithmVersion << "\n"
              << "level " << smaug::level_name(level) << "\n"
              << "backend " << smaug::backend_name(backend) << "\n"
              << "keygen ok\nencap ok\ndecap ok\n"
              << "shared_secret_match " << (result.value() ? "yes" : "no") << "\n"
              << "pk_bytes " << params.public_key_bytes << "\n"
              << "sk_bytes " << params.kem_secret_bytes << "\n"
              << "ct_bytes " << params.ciphertext_bytes << "\n"
              << "ss_bytes " << smaug::kSharedSecretBytes << "\n";
    return result.value() ? 0 : 1;
  }

  if (options.command == "keygen") {
    if (options.pk.empty() || options.sk.empty()) {
      std::cerr << "keygen requires --pk and --sk\n";
      return 2;
    }
    smaug::SecureRandom randomness;
    auto keys = smaug::keygen(level, backend, randomness);
    if (!keys.ok()) {
      std::cerr << keys.status().detail << "\n";
      return 1;
    }
    if (!write_file(options.pk, keys.value().public_key.bytes.data(), keys.value().public_key.bytes.size()) ||
        !write_file(options.sk, keys.value().secret_key.bytes.data(), keys.value().secret_key.bytes.size())) {
      std::cerr << "failed to write key files\n";
      return 1;
    }
    std::cout << "keygen ok\npk_bytes " << keys.value().public_key.bytes.size() << "\nsk_bytes "
              << keys.value().secret_key.bytes.size() << "\n";
    return 0;
  }

  if (options.command == "encapsulate") {
    if (options.pk.empty() || options.ct.empty() || options.ss.empty()) {
      std::cerr << "encapsulate requires --pk, --ct, and --ss\n";
      return 2;
    }
    std::vector<std::uint8_t> pk_bytes;
    if (!read_file(options.pk, pk_bytes)) {
      std::cerr << "cannot read public key\n";
      return 1;
    }
    smaug::PublicKey pk;
    if (pk_bytes.size() == smaug::parameters_for(smaug::Level::Smaug128).public_key_bytes) {
      pk.level = smaug::Level::Smaug128;
    } else if (pk_bytes.size() == smaug::parameters_for(smaug::Level::Smaug192).public_key_bytes) {
      pk.level = smaug::Level::Smaug192;
    } else if (pk_bytes.size() == smaug::parameters_for(smaug::Level::Smaug256).public_key_bytes) {
      pk.level = smaug::Level::Smaug256;
    } else {
      std::cerr << "public key length is not a SMAUG v0.9 key\n";
      return 1;
    }
    pk.bytes = std::move(pk_bytes);
    smaug::SecureRandom randomness;
    auto enc = smaug::encapsulate(pk, backend, randomness);
    if (!enc.ok()) {
      std::cerr << enc.status().detail << "\n";
      return 1;
    }
    if (!write_file(options.ct, enc.value().ciphertext.bytes.data(), enc.value().ciphertext.bytes.size()) ||
        !write_file(options.ss, enc.value().shared_secret.bytes.data(), enc.value().shared_secret.bytes.size())) {
      std::cerr << "failed to write encapsulation files\n";
      return 1;
    }
    std::cout << "encap ok\nct_bytes " << enc.value().ciphertext.bytes.size() << "\nss_bytes "
              << smaug::kSharedSecretBytes << "\n";
    return 0;
  }

  if (options.command == "decapsulate") {
    if (options.pk.empty() || options.sk.empty() || options.ct.empty() || options.ss.empty()) {
      std::cerr << "decapsulate requires --pk, --sk, --ct, and --ss\n";
      return 2;
    }
    std::vector<std::uint8_t> pk_bytes;
    std::vector<std::uint8_t> sk_bytes;
    std::vector<std::uint8_t> ct_bytes;
    if (!read_file(options.pk, pk_bytes) || !read_file(options.sk, sk_bytes) || !read_file(options.ct, ct_bytes)) {
      std::cerr << "cannot read inputs\n";
      return 1;
    }
    smaug::PublicKey pk;
    smaug::SecretKey sk;
    smaug::Ciphertext ct;
    const smaug::Level levels[] = {smaug::Level::Smaug128, smaug::Level::Smaug192, smaug::Level::Smaug256};
    bool matched = false;
    for (smaug::Level candidate : levels) {
      const auto params = smaug::parameters_for(candidate);
      if (pk_bytes.size() == params.public_key_bytes && sk_bytes.size() == params.kem_secret_bytes &&
          ct_bytes.size() == params.ciphertext_bytes) {
        pk.level = sk.level = ct.level = candidate;
        matched = true;
        break;
      }
    }
    if (!matched) {
      std::cerr << "input lengths do not match one parameter set\n";
      return 1;
    }
    pk.bytes = std::move(pk_bytes);
    sk.bytes = std::move(sk_bytes);
    ct.bytes = std::move(ct_bytes);
    auto secret = smaug::decapsulate(sk, pk, ct, backend);
    if (!secret.ok()) {
      std::cerr << secret.status().detail << "\n";
      return 1;
    }
    if (!write_file(options.ss, secret.value().bytes.data(), secret.value().bytes.size())) {
      std::cerr << "failed to write shared secret\n";
      return 1;
    }
    std::cout << "decap ok\nss_bytes " << smaug::kSharedSecretBytes << "\n";
    return 0;
  }

  if (options.command == "batch-demo") {
    smaug::SecureRandom randomness;
    auto keys = smaug::keygen_batch(level, backend, options.batch, randomness);
    if (!keys.ok()) {
      std::cerr << keys.status().detail << "\n";
      return 1;
    }
    std::vector<smaug::PublicKey> public_keys;
    std::vector<smaug::SecretKey> secret_keys;
    for (auto& key : keys.value()) {
      public_keys.push_back(key.public_key);
      secret_keys.push_back(std::move(key.secret_key));
    }
    auto enc = smaug::encapsulate_batch(public_keys, backend, randomness);
    if (!enc.ok()) {
      std::cerr << enc.status().detail << "\n";
      return 1;
    }
    std::vector<smaug::Ciphertext> cts;
    for (const auto& item : enc.value()) {
      cts.push_back(item.ciphertext);
    }
    auto dec = smaug::decapsulate_batch(secret_keys, public_keys, cts, backend);
    if (!dec.ok()) {
      std::cerr << dec.status().detail << "\n";
      return 1;
    }
    std::size_t matches = 0;
    for (std::size_t i = 0; i < options.batch; ++i) {
      if (dec.value()[i] == enc.value()[i].shared_secret) {
        ++matches;
      }
    }
    std::cout << "batch " << options.batch << "\nmatches " << matches << "\n";
    return matches == options.batch ? 0 : 1;
  }

  print_usage();
  return 2;
}
