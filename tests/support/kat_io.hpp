#pragma once

#include "smaug/codec.hpp"
#include "smaug/error.hpp"

#include <fstream>
#include <sstream>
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
  std::string line;
  auto finish = [&]() {
    if (!any) {
      return Status::success();
    }
    if (current.count < 0 || current.seed.empty() || current.pk.empty() || current.sk.empty() ||
        current.ct.empty() || current.ss.empty()) {
      return Status::failure(Errc::MalformedInput, "KAT case is missing a field");
    }
    out.push_back(std::move(current));
    current = KatVector{};
    any = false;
    return Status::success();
  };
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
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
      current.count = std::stoi(value);
      any = true;
      continue;
    }
    std::vector<std::uint8_t> bytes;
    const Status decoded = from_hex(value, bytes);
    if (!decoded.ok()) {
      return decoded;
    }
    if (key == "seed") {
      current.seed = std::move(bytes);
    } else if (key == "pk") {
      current.pk = std::move(bytes);
    } else if (key == "sk") {
      current.sk = std::move(bytes);
    } else if (key == "ct") {
      current.ct = std::move(bytes);
    } else if (key == "ss") {
      current.ss = std::move(bytes);
    } else {
      return Status::failure(Errc::MalformedInput, "unexpected KAT field " + key);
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
