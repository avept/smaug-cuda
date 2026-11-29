#pragma once

namespace smaug {

inline constexpr int kVersionMajor = 0;
inline constexpr int kVersionMinor = 9;
inline constexpr const char* kAlgorithmName = "SMAUG";
inline constexpr const char* kAlgorithmVersion = "0.9";
inline constexpr const char* kSubmission = "KpqC Round 1 (2022-11-22)";
inline constexpr const char* kArchiveSha256 =
    "e91b28e2a24c9327fc3a466f7c30ffba30bb78f5f825238dacd087516a2e8658";

// This implementation reproduces the historical submission. It is not a
// production cryptosystem and does not claim modern security or constant-time behavior.
inline constexpr const char* kCompatibilityScope =
    "Historical SMAUG v0.9 KAT compatibility for research and education";

}  // namespace smaug
