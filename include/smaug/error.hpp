#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace smaug {

enum class Errc {
  Ok = 0,
  InvalidArgument,
  MalformedInput,
  BackendUnavailable,
  CryptoFailure,
  Unsupported,
  AllocationFailure,
};

inline const char* to_string(Errc code) {
  switch (code) {
    case Errc::Ok:
      return "ok";
    case Errc::InvalidArgument:
      return "invalid argument";
    case Errc::MalformedInput:
      return "malformed input";
    case Errc::BackendUnavailable:
      return "backend unavailable";
    case Errc::CryptoFailure:
      return "cryptographic primitive failure";
    case Errc::Unsupported:
      return "unsupported operation";
    case Errc::AllocationFailure:
      return "allocation failure";
  }
  return "unknown error";
}

struct Status {
  Errc code = Errc::Ok;
  std::string detail;

  bool ok() const { return code == Errc::Ok; }

  static Status success() { return {}; }

  static Status failure(Errc code, std::string detail = {}) {
    Status status;
    status.code = code;
    status.detail = std::move(detail);
    return status;
  }
};

// Operational failures use Result. OpenSSL wrapper failures throw CryptoFailure
// and are translated to Errc::CryptoFailure at the public API boundary.
class CryptoFailure : public std::runtime_error {
 public:
  explicit CryptoFailure(const std::string& what) : std::runtime_error(what) {}
};

template <typename T>
class Result {
 public:
  static Result success(T value) {
    Result result;
    result.value_ = std::move(value);
    result.status_ = Status::success();
    result.engaged_ = true;
    return result;
  }

  static Result failure(Errc code, std::string detail = {}) {
    Result result;
    result.status_ = Status::failure(code, std::move(detail));
    return result;
  }

  static Result failure(Status status) {
    Result result;
    result.status_ = std::move(status);
    if (result.status_.ok()) {
      result.status_ = Status::failure(Errc::CryptoFailure, "success status used as failure");
    }
    return result;
  }

  bool ok() const { return status_.ok() && engaged_; }

  const Status& status() const { return status_; }

  const T& value() const {
    if (!ok()) {
      throw std::logic_error("Result::value() called on failure");
    }
    return value_;
  }

  T& value() {
    if (!ok()) {
      throw std::logic_error("Result::value() called on failure");
    }
    return value_;
  }

 private:
  T value_{};
  Status status_ = Status::failure(Errc::CryptoFailure, "uninitialized result");
  bool engaged_ = false;
};

}  // namespace smaug
