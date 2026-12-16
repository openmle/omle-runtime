#ifndef OMLE_RUNTIME_SHORTEST_DOUBLE_H_
#define OMLE_RUNTIME_SHORTEST_DOUBLE_H_

// The shortest decimal text that reads back as the same double, in the three
// forms std::to_chars writes: plain (to_chars(x)), fixed and scientific.
//
// std::to_chars for floating point is what the runtime uses, except where the
// standard library lacks it: Apple's libc++ ships it only from macOS 13.3, and
// the macOS wheel targets macOS 11. There a portable search takes its place:
// for each digit count, the correctly rounded digits (printf's %.*e) and their
// neighbours one unit up and down, the first that strtod reads back as x. That
// finds the fewest digits, and among them the closest to x, as to_chars does.
// tests/test_shortest_double.cpp holds the two to agreement on every platform
// that has both.

#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

#if defined(__APPLE__) &&                                     \
    defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && \
    __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 130300
#define OMLE_HAVE_FP_TO_CHARS 0
#else
#define OMLE_HAVE_FP_TO_CHARS 1
#endif

namespace omle::rt::impl {

// The sign and zeroness of x, from its representation. Never compare x with
// 0.0 where the sign of a zero matters: the Release build's -ffast-math
// implies -fno-signed-zeros, under which GCC, given x == 0.0, may treat x as
// +0.0 everywhere the inlined code uses it, even in a sign read made earlier,
// so -0.0 would print as 0.
inline bool sign_bit(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return (bits >> 63) != 0;
}

inline bool is_zero_bits(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return (bits << 1) == 0;
}

// |x| = 0.d1 d2 ... dk x 10^point: the digits (no leading or trailing zeros)
// and where the decimal point goes, for a finite, nonzero x.
struct DecimalDigits {
  std::string digits;
  int point = 0;
};

namespace shortest_detail {

// digits x 10^(point - digits.size()) as text strtod reads in this locale.
inline double read_back(const std::string& digits, int point) {
  const char* dp = std::localeconv()->decimal_point;
  std::string s = "0";
  s += (dp && *dp) ? dp : ".";
  s += digits;
  s += "e" + std::to_string(point);
  return std::strtod(s.c_str(), nullptr);
}

// One unit added to (+1) or taken from (-1) the last digit, the point moving
// when a carry adds a digit or a borrow removes the leading one.
inline bool step(std::string& digits, int& point, int dir) {
  int i = static_cast<int>(digits.size()) - 1;
  if (dir > 0) {
    while (i >= 0 && digits[i] == '9') digits[i--] = '0';
    if (i < 0) {
      digits.insert(digits.begin(), '1');
      digits.pop_back();
      ++point;
    } else {
      ++digits[i];
    }
  } else {
    while (i >= 0 && digits[i] == '0') digits[i--] = '9';
    if (i < 0) return false;
    --digits[i];
    if (digits[0] == '0') {
      if (digits.size() == 1) return false;
      digits.erase(digits.begin());
      digits.push_back('9');
      --point;
    }
  }
  return true;
}

inline void trim(DecimalDigits& d) {
  while (d.digits.size() > 1 && d.digits.back() == '0') d.digits.pop_back();
}

}  // namespace shortest_detail

// The fewest digits that read back as |x|, the closest to it among them.
inline DecimalDigits shortest_digits_search(double x) {
  const double ax = std::fabs(x);
  char buf[64];
  for (int p = 0; p <= 16; ++p) {
    std::snprintf(buf, sizeof(buf), "%.*e", p, ax);
    DecimalDigits d;
    const char* c = buf;
    for (; *c && *c != 'e'; ++c)
      if (*c >= '0' && *c <= '9') d.digits += *c;
    d.point = std::atoi(c + 1) + 1;
    if (shortest_detail::read_back(d.digits, d.point) == ax) {
      shortest_detail::trim(d);
      return d;
    }
    for (int dir : {1, -1}) {
      DecimalDigits n = d;
      if (shortest_detail::step(n.digits, n.point, dir) &&
          shortest_detail::read_back(n.digits, n.point) == ax) {
        shortest_detail::trim(n);
        return n;
      }
    }
  }
  std::snprintf(buf, sizeof(buf), "%.16e", ax);  // 17 digits always round-trip
  DecimalDigits d;
  const char* c = buf;
  for (; *c && *c != 'e'; ++c)
    if (*c >= '0' && *c <= '9') d.digits += *c;
  d.point = std::atoi(c + 1) + 1;
  shortest_detail::trim(d);
  return d;
}

// Text in to_chars' formats from the digits. Fixed: no exponent, the digits
// at their place (an integer past them written whole). Scientific: d.ddde+XX,
// two exponent digits at least.
inline std::string format_fixed(bool negative, const DecimalDigits& d,
                                double x) {
  std::string s = negative ? "-" : "";
  const int k = static_cast<int>(d.digits.size());
  if (d.point <= 0) {
    s += "0." + std::string(-d.point, '0') + d.digits;
  } else if (d.point > k) {
    // Zero-filling the shortest digits is never shorter than the value's own
    // integer digits (and one longer when they rounded up, 1e23 being
    // 99999999999999991611392): to_chars writes those, as %.0f does.
    char buf[400];
    std::snprintf(buf, sizeof(buf), "%.0f", std::fabs(x));
    s += buf;
  } else if (d.point == k) {
    s += d.digits;
  } else {
    s += d.digits.substr(0, d.point) + "." + d.digits.substr(d.point);
  }
  return s;
}

inline std::string format_scientific(bool negative, const DecimalDigits& d) {
  std::string s = negative ? "-" : "";
  s += d.digits.substr(0, 1);
  if (d.digits.size() > 1) s += "." + d.digits.substr(1);
  const int e = d.point - 1;
  const int ae = e < 0 ? -e : e;
  s += e < 0 ? "e-" : "e+";
  if (ae < 10) s += "0";
  s += std::to_string(ae);
  return s;
}

// The search's text for x: plain (the shorter of fixed and
// scientific, fixed on a tie), fixed or scientific.
enum class ShortestFormat { Plain, Fixed, Scientific };

inline std::string shortest_by_search(double x, ShortestFormat f) {
  const bool neg = sign_bit(x);
  if (std::isnan(x)) return neg ? "-nan" : "nan";  // as to_chars
  if (std::isinf(x)) return neg ? "-inf" : "inf";
  if (is_zero_bits(x)) {
    const std::string z = neg ? "-0" : "0";
    return f == ShortestFormat::Scientific ? z + "e+00" : z;
  }
  const DecimalDigits d = shortest_digits_search(x);
  if (f == ShortestFormat::Fixed) return format_fixed(neg, d, x);
  if (f == ShortestFormat::Scientific) return format_scientific(neg, d);
  std::string fx = format_fixed(neg, d, x), sc = format_scientific(neg, d);
  return sc.size() < fx.size() ? sc : fx;
}

// std::to_chars' shortest text for x, or the search's where the
// standard library has no floating-point to_chars.
inline std::string shortest_double(double x,
                                   ShortestFormat f = ShortestFormat::Plain) {
#if OMLE_HAVE_FP_TO_CHARS
  char buf[64];
  std::to_chars_result r;
  if (f == ShortestFormat::Fixed)
    r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::fixed);
  else if (f == ShortestFormat::Scientific)
    r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);
  else
    r = std::to_chars(buf, buf + sizeof(buf), x);
  return std::string(buf, r.ptr);
#else
  return shortest_by_search(x, f);
#endif
}

}  // namespace omle::rt::impl

#endif  // OMLE_RUNTIME_SHORTEST_DOUBLE_H_
