#pragma once

#include "smaug/codec.hpp"
#include "smaug/error.hpp"

#include "smaug/level.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace smaug::test {

struct KatVector {
  int count = -1;
  std::vector<std::uint8_t> seed;
  std::vector<std::uint8_t> pk;
  std::vector<std::uint8_t> sk;
  std::vector<std::uint8_t> ct;
  std::vector<std::uint8_t> ss;
};

inline Status load_kat_file(const std::string& path, std::vector<KatVector>& out) {
  std::ifstream input(path);
  if (!input) {
    return Status::failure(Errc::MalformedInput, "cannot open KAT file " + path);
  }
  out.clear();
  KatVector current;
  bool any = false;
  bool saw_seed = false;
  bool saw_pk = false;
  bool saw_sk = false;
  bool saw_ct = false;
  bool saw_ss = false;
  int expected_level = 0;
  std::string line;
  auto reset_flags = [&]() {
    saw_seed = saw_pk = saw_sk = saw_ct = saw_ss = false;
  };
  auto finish = [&]() {
    if (!any) {
      return Status::success();
    }
    if (current.count < 0 || current.seed.empty() || current.pk.empty() || current.sk.empty() ||
        current.ct.empty() || current.ss.empty()) {
      return Status::failure(Errc::MalformedInput, "KAT case is missing a field");
    }
    if (current.seed.size() != kKatSeedBytes || current.ss.size() != kSharedSecretBytes) {
      return Status::failure(Errc::MalformedInput, "KAT seed or shared secret has the wrong length");
    }
    if (expected_level != 0) {
      Level level = Level::Smaug128;
      if (!parse_level(expected_level, level)) {
        return Status::failure(Errc::MalformedInput, "KAT header names an unknown parameter set");
      }
      const Parameters params = parameters_for(level);
      if (current.pk.size() != params.public_key_bytes || current.sk.size() != params.kem_secret_bytes ||
          current.ct.size() != params.ciphertext_bytes) {
        return Status::failure(Errc::MalformedInput, "KAT field length does not match the parameter set");
      }
    }
    for (const KatVector& existing : out) {
      if (existing.count == current.count) {
        return Status::failure(Errc::MalformedInput, "KAT file repeats a case identifier");
      }
    }
    out.push_back(std::move(current));
    current = KatVector{};
    reset_flags();
    any = false;
    return Status::success();
  };
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    if (line[0] == '#') {
      if (line.find("SMAUG1") != std::string::npos) {
        expected_level = 1;
      } else if (line.find("SMAUG3") != std::string::npos) {
        expected_level = 3;
      } else if (line.find("SMAUG5") != std::string::npos) {
        expected_level = 5;
      }
      continue;
    }
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      return Status::failure(Errc::MalformedInput, "KAT line has no separator");
    }
    std::string key = line.substr(0, eq);
    std::string value = line.substr(eq + 1);
    auto trim = [](std::string& text) {
      while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.erase(text.begin());
      }
      while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
      }
    };
    trim(key);
    trim(value);
    if (key == "count") {
      if (any) {
        const Status status = finish();
        if (!status.ok()) {
          return status;
        }
      }
      try {
        std::size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size() || parsed < 0) {
          return Status::failure(Errc::MalformedInput, "KAT count is not a valid identifier");
        }
        current.count = parsed;
      } catch (const std::invalid_argument&) {
        return Status::failure(Errc::MalformedInput, "KAT count is not a valid identifier");
      } catch (const std::out_of_range&) {
        return Status::failure(Errc::MalformedInput, "KAT count is not a valid identifier");
      }
      any = true;
      continue;
    }
    std::vector<std::uint8_t> bytes;
    const Status decoded = from_hex(value, bytes);
    if (!decoded.ok()) {
      return decoded;
    }
    auto take = [&](bool& seen, std::vector<std::uint8_t>& dest) -> Status {
      if (seen) {
        return Status::failure(Errc::MalformedInput, "KAT case repeats a field");
      }
      seen = true;
      dest = std::move(bytes);
      return Status::success();
    };
    Status stored = Status::success();
    if (key == "seed") {
      stored = take(saw_seed, current.seed);
    } else if (key == "pk") {
      stored = take(saw_pk, current.pk);
    } else if (key == "sk") {
      stored = take(saw_sk, current.sk);
    } else if (key == "ct") {
      stored = take(saw_ct, current.ct);
    } else if (key == "ss") {
      stored = take(saw_ss, current.ss);
    } else {
      return Status::failure(Errc::MalformedInput, "unexpected KAT field " + key);
    }
    if (!stored.ok()) {
      return stored;
    }
    any = true;
  }
  if (any) {
    return finish();
  }
  return Status::success();
}

inline std::string first_mismatch(const std::vector<std::uint8_t>& expected,
                                  const std::vector<std::uint8_t>& actual) {
  std::ostringstream text;
  text << "expected " << expected.size() << " bytes, actual " << actual.size();
  const std::size_t n = expected.size() < actual.size() ? expected.size() : actual.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (expected[i] != actual[i]) {
      text << ", first mismatch at byte " << i;
      return text.str();
    }
  }
  if (expected.size() != actual.size()) {
    text << ", length differs";
  }
  return text.str();
}

}  // namespace smaug::test
