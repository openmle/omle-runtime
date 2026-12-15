// UTF-8 text helpers for the text operators: full Unicode case mapping and
// Python's \w, from the tables in unicode_tables.h. Bytes that are not valid
// UTF-8 pass through unchanged and count as non-word characters.
#ifndef OMLE_UNICODE_TEXT_H_
#define OMLE_UNICODE_TEXT_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "unicode_tables.h"

namespace omle::rt::impl::unicode {

inline constexpr uint32_t kInvalid = 0xFFFFFFFFu;

// Decode the code point at s[i], advancing i past it. An invalid or truncated
// sequence yields kInvalid and advances one byte.
inline uint32_t decode(const std::string& s, size_t& i) {
  const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = b(i);
  if (c < 0x80) {
    ++i;
    return c;
  }
  const int n = (c >> 5) == 0x6    ? 1
                : (c >> 4) == 0xE  ? 2
                : (c >> 3) == 0x1E ? 3
                                   : -1;
  if (n < 0) {
    ++i;
    return kInvalid;
  }
  uint32_t cp = c & (0x3F >> n);
  for (int k = 1; k <= n; ++k) {
    if (i + k >= s.size() || (b(i + k) & 0xC0) != 0x80) {
      ++i;
      return kInvalid;
    }
    cp = (cp << 6) | (b(i + k) & 0x3F);
  }
  static constexpr uint32_t kMin[] = {0, 0x80, 0x800, 0x10000};
  if (cp < kMin[n] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
    ++i;
    return kInvalid;
  }
  i += n + 1;
  return cp;
}

inline bool is_word(uint32_t cp) {
  if (cp == kInvalid) return false;
  if (cp < 0x80)
    return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
           (cp >= '0' && cp <= '9') || cp == '_';
  const auto* lo = std::begin(kWordRanges);
  const auto* hi = std::end(kWordRanges);
  const auto* it = std::upper_bound(
      lo, hi, cp, [](uint32_t v, const uint32_t(&r)[2]) { return v < r[0]; });
  return it != lo && cp <= (it - 1)[0][1];
}

template <size_t N>
inline bool in_ranges(const uint32_t (&rs)[N][2], uint32_t cp) {
  const auto* it = std::upper_bound(
      std::begin(rs), std::end(rs), cp,
      [](uint32_t v, const uint32_t(&r)[2]) { return v < r[0]; });
  return it != std::begin(rs) && cp <= (it - 1)[0][1];
}

// Unicode's Final_Sigma condition for the capital sigma at cps[i]: preceded by
// a cased letter and not followed by one, case-ignorable characters skipped on
// both sides -- what str.lower() and Java's toLowerCase() test.
inline bool final_sigma(const std::vector<uint32_t>& cps, size_t i) {
  auto ignorable = [](uint32_t c) {
    return c != kInvalid && in_ranges(kCaseIgnorableRanges, c);
  };
  auto cased = [](uint32_t c) {
    return c != kInvalid && in_ranges(kCasedRanges, c);
  };
  size_t j = i;
  while (j > 0 && ignorable(cps[j - 1])) --j;
  if (j == 0 || !cased(cps[j - 1])) return false;
  j = i + 1;
  while (j < cps.size() && ignorable(cps[j])) ++j;
  return j == cps.size() || !cased(cps[j]);
}

template <size_t N, size_t M>
inline void map_case(const std::string& s, std::string& out,
                     const uint32_t (&cps)[N], const uint16_t (&off)[M],
                     const char* utf8, bool lower) {
  out.clear();
  out.reserve(s.size());
  // The code points, decoded once only when a capital sigma needs its
  // neighbours (U+03A3 is CE A3 in UTF-8).
  std::vector<uint32_t> all;
  if (lower && s.find("\xCE\xA3") != std::string::npos)
    for (size_t k = 0; k < s.size();) all.push_back(decode(s, k));
  size_t i = 0, n = 0;
  while (i < s.size()) {
    const size_t start = i;
    const uint32_t cp = decode(s, i);
    const size_t idx = n++;
    if (cp == 0x03A3 && lower && final_sigma(all, idx)) {
      out.append("\xCF\x82");  // U+03C2
      continue;
    }
    if (cp < 0x80) {  // ASCII fast path
      char ch = s[start];
      if (lower && ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
      if (!lower && ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 32);
      out.push_back(ch);
      continue;
    }
    const auto* it = std::lower_bound(std::begin(cps), std::end(cps), cp);
    if (cp != kInvalid && it != std::end(cps) && *it == cp) {
      const size_t k = static_cast<size_t>(it - std::begin(cps));
      out.append(utf8 + off[k], off[k + 1] - off[k]);
    } else {
      out.append(s, start, i - start);
    }
  }
}

// Python str.lower() / str.upper(), Greek final sigma included.
inline std::string to_lower(const std::string& s) {
  std::string out;
  map_case(s, out, kLowerCp, kLowerOff, kLowerUtf8, true);
  return out;
}
inline std::string to_upper(const std::string& s) {
  std::string out;
  map_case(s, out, kUpperCp, kUpperOff, kUpperUtf8, false);
  return out;
}

}  // namespace omle::rt::impl::unicode

#endif  // OMLE_UNICODE_TEXT_H_
