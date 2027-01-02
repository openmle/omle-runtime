// number_to_string (omle.functions 0.3): a number as Java writes it.
//
// "java_double" is Double.toString as JDK 19 and later define it: the
// shortest digits that read back as x, written plain for 1e-3 <= |x| < 1e7,
// with at least one digit after the point, and otherwise as d.dddE<exponent>.
// "java_float" is Float.toString: x rounded to float32, then the shortest
// digits that read back as that float, laid out the same. omle.js's
// src/engine/number_format.ts writes the same.
#ifndef OMLE_RUNTIME_NUMBER_FORMAT_H_
#define OMLE_RUNTIME_NUMBER_FORMAT_H_

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "shortest_double.h"

namespace omle::rt::impl {

namespace java_number_detail {

// |x| = 0.digits x 10^point, from printf's %.*e of it with p digits after the
// point.
inline DecimalDigits from_e(const char* e) {
  DecimalDigits d;
  const char* s = e;
  for (; *s && *s != 'e' && *s != 'E'; ++s)
    if (*s >= '0' && *s <= '9') d.digits += *s;
  const int exp = *s ? std::atoi(s + 1) : 0;
  size_t lead = 0;
  while (lead + 1 < d.digits.size() && d.digits[lead] == '0') ++lead;
  d.digits.erase(0, lead);
  while (d.digits.size() > 1 && d.digits.back() == '0') d.digits.pop_back();
  d.point = exp + 1;
  return d;
}

// The fewest digits that read back as the float f, the closest among them.
// For each digit count: printf's correctly rounded digits (the closest, a tie
// to even, as Java's choice), or when they do not read back, a neighbour one
// unit up or down that does.
inline DecimalDigits shortest_float_digits(float f) {
  const double ax = std::fabs(static_cast<double>(f));
  const float af = std::fabs(f);
  char buf[64];
  for (int p = 0; p <= 9; ++p) {
    std::snprintf(buf, sizeof(buf), "%.*e", p, ax);
    if (static_cast<float>(std::strtod(buf, nullptr)) == af) return from_e(buf);
    const DecimalDigits base = from_e(buf);
    const int scale = base.point - static_cast<int>(base.digits.size());
    for (int delta : {-1, 1}) {
      const double m = std::strtod(base.digits.c_str(), nullptr) + delta;
      if (m <= 0) continue;
      char cand[64];
      std::snprintf(cand, sizeof(cand), "%.0fe%d", m, scale);
      const double v = std::strtod(cand, nullptr);
      if (static_cast<float>(v) != af) continue;
      std::snprintf(buf, sizeof(buf), "%.*e", p, v);
      return from_e(buf);
    }
  }
  std::snprintf(buf, sizeof(buf), "%.8e", ax);
  return from_e(buf);
}

// Java's choice when the shortest digits are one: of the decimals of one or
// two digits that read back as x, the closest to it (Double.MIN_VALUE is
// 4.9E-324, not 5.0E-324: 4.9 is nearer its 4.94...e-324). The correctly
// rounded two-digit decimal (printf's %.1e, of the exact binary value, ties
// to even as Java's) is never farther than a one-digit one, d being d.0; so
// when it reads back as x it is the choice (d.0 stripped back to d).
inline DecimalDigits two_digit_if_closer(const DecimalDigits& d, double ax, bool as_float) {
  if (d.digits.size() != 1) return d;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.1e", ax);
  const double two = std::strtod(buf, nullptr);
  const bool reads_back = as_float ? static_cast<float>(two) == static_cast<float>(ax)
                                   : two == ax;
  return reads_back ? from_e(buf) : d;
}

}  // namespace java_number_detail

// x as Java's Double.toString (as_float false) or Float.toString writes it;
// "" for NaN, which the caller makes null.
inline std::string java_number_string(double x, bool as_float) {
  if (std::isnan(x)) return std::string();
  const bool neg = sign_bit(x);
  if (std::isinf(x)) return neg ? "-Infinity" : "Infinity";
  float f = static_cast<float>(x);
  if (as_float && std::isinf(f)) return neg ? "-Infinity" : "Infinity";
  if (as_float ? f == 0.0f : is_zero_bits(x)) return neg ? "-0.0" : "0.0";
  DecimalDigits d;
  if (as_float) {
    d = java_number_detail::shortest_float_digits(f);
  } else {
    const std::string e = shortest_double(std::fabs(x), ShortestFormat::Scientific);
    d = java_number_detail::from_e(e.c_str());
  }
  d = java_number_detail::two_digit_if_closer(d, std::fabs(as_float ? static_cast<double>(f) : x),
                                              as_float);
  const int exp = d.point - 1;  // of the leading digit
  const int n = static_cast<int>(d.digits.size());
  std::string out = neg ? "-" : "";
  if (exp >= -3 && exp < 7) {   // 1e-3 <= |x| < 1e7: plain
    if (d.point <= 0) {
      out += "0." + std::string(-d.point, '0') + d.digits;
    } else if (d.point >= n) {
      out += d.digits + std::string(d.point - n, '0') + ".0";
    } else {
      out += d.digits.substr(0, d.point) + "." + d.digits.substr(d.point);
    }
  } else {
    out += d.digits.substr(0, 1) + "." + (n > 1 ? d.digits.substr(1) : "0") +
           "E" + std::to_string(exp);
  }
  return out;
}

}  // namespace omle::rt::impl

#endif  // OMLE_RUNTIME_NUMBER_FORMAT_H_
