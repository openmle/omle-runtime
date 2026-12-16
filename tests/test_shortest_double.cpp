// The portable shortest-digits search (shortest_double.h) against
// std::to_chars, which it stands in for where the standard library lacks
// floating-point to_chars (the macOS wheel, built for macOS 11). Wherever both
// exist, the two must write the same text in every format.

#include <gtest/gtest.h>

#include <cfloat>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "shortest_double.h"

using namespace omle::rt::impl;

namespace {

constexpr ShortestFormat kFormats[] = {
    ShortestFormat::Plain, ShortestFormat::Fixed, ShortestFormat::Scientific};

double from_bits(uint64_t b) {
  double d;
  std::memcpy(&d, &b, sizeof d);
  return d;
}

// -0.0 the compiler cannot see: the build's -ffast-math implies
// -fno-signed-zeros, under which GCC rewrites a -0.0 it knows at compile time
// (a literal, -x of a zero, a constant built from its bits, even one then
// stored to a volatile double) as +0.0. Only the bits pass through the
// volatile, so no floating-point zero exists until run time, as with data.
double negative_zero() {
  volatile uint64_t bits = 0x8000000000000000ULL;
  return from_bits(bits);
}

// Values where shortest-digit printing is hardest: powers of two (whose
// rounding interval is lopsided), the extremes, subnormals, and the points
// where plain switches between fixed and scientific.
std::vector<double> edge_values() {
  std::vector<double> v = {0.0,
                           negative_zero(),
                           1.0,
                           -1.0,
                           0.1,
                           0.2,
                           0.3,
                           1.0 / 3.0,
                           2.5,
                           100000.0,
                           1e-7,
                           1.5e21,
                           1e21,
                           1e22,
                           1e23,
                           123456789012345680.0,
                           9007199254740993.0,
                           0.001,
                           0.0001,
                           1e7,
                           9999999.999999998,
                           5e-324,
                           DBL_MIN,
                           DBL_MAX,
                           -DBL_MAX,
                           DBL_EPSILON,
                           std::nextafter(0.0, 1.0),
                           std::nextafter(1.0, 2.0),
                           std::nextafter(1.0, 0.0)};
  for (int e = -1074; e <= 1023; ++e) v.push_back(std::ldexp(1.0, e));
  for (int e = -320; e <= 308; ++e) {
    const double p = std::pow(10.0, e);
    v.push_back(p);
    v.push_back(std::nextafter(p, 0.0));
    v.push_back(std::nextafter(p, INFINITY));
  }
  return v;
}

#if OMLE_HAVE_FP_TO_CHARS
std::string via_to_chars(double x, ShortestFormat f) {
  char buf[512];
  std::to_chars_result r;
  if (f == ShortestFormat::Fixed)
    r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::fixed);
  else if (f == ShortestFormat::Scientific)
    r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);
  else
    r = std::to_chars(buf, buf + sizeof(buf), x);
  return std::string(buf, r.ptr);
}

// Whether to_chars, in this process, prints subnormals as zero. The tests are
// linked with -ffast-math, whose startup code flushes subnormals to zero (x86
// DAZ/FTZ, ARM FZ), and libstdc++'s to_chars then prints the smallest one as
// "0" while the search reads its bits. The runtime runs inside a host process
// (Python, the JVM) that sets no such mode, where the two agree.
bool to_chars_flushes_subnormals() {
  return via_to_chars(from_bits(1), ShortestFormat::Plain) == "0";
}

// From the bits: in the same mode std::fpclassify calls a subnormal FP_ZERO.
bool is_subnormal(double x) {
  uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return (b & 0x7FF0000000000000ULL) == 0 && (b & 0x000FFFFFFFFFFFFFULL) != 0;
}

void expect_agree(double x) {
  if (is_subnormal(x) && to_chars_flushes_subnormals()) return;
  for (ShortestFormat f : kFormats)
    ASSERT_EQ(shortest_by_search(x, f), via_to_chars(x, f))
        << "x = " << std::hexfloat << x << ", format " << static_cast<int>(f);
}
#endif

}  // namespace

#if OMLE_HAVE_FP_TO_CHARS

TEST(ShortestDouble, SearchAgreesWithToCharsOnEdgeValues) {
  for (double x : edge_values()) {
    expect_agree(x);
    // -x of a zero may be folded to +0.0 under -ffast-math; negative_zero()
    // is in the list already.
    if (x != 0.0) expect_agree(-x);
  }
}

TEST(ShortestDouble, SearchAgreesWithToCharsOnRandomBitPatterns) {
  std::mt19937_64 rng(20261215);
  for (int i = 0; i < 50000; ++i) {
    const double x = from_bits(rng());
    if (std::isfinite(x)) expect_agree(x);
  }
}

TEST(ShortestDouble, SearchAgreesWithToCharsOnShortDecimals) {
  // Short decimals typed by people (0.15, 2.675, 1e-5 ...), where a printf
  // round-off one digit early is most likely.
  std::mt19937_64 rng(7);
  std::uniform_int_distribution<int> mant(1, 999999), ex(-30, 30);
  for (int i = 0; i < 100000; ++i)
    expect_agree(mant(rng) * std::pow(10.0, ex(rng)));
}

TEST(ShortestDouble, SpecialValuesMatchToChars) {
  expect_agree(std::numeric_limits<double>::infinity());
  expect_agree(-std::numeric_limits<double>::infinity());
  EXPECT_EQ(shortest_by_search(std::nan(""), ShortestFormat::Plain),
            via_to_chars(std::nan(""), ShortestFormat::Plain));
}

TEST(ShortestDouble, SearchIgnoresTheDecimalComma) {
  // printf and strtod follow LC_NUMERIC; the search must read its own output
  // back whatever separator the locale uses.
  const char* names[] = {"de_DE.UTF-8", "de_DE.utf8", "de_DE",
                         "German_Germany"};
  const char* set = nullptr;
  for (const char* n : names)
    if ((set = std::setlocale(LC_NUMERIC, n))) break;
  if (!set) GTEST_SKIP() << "no locale with a decimal comma installed";
  for (double x : {0.1, 2.5, 1.0 / 3.0, 1e-7, 1.5e21, 123.456}) expect_agree(x);
  std::setlocale(LC_NUMERIC, "C");
}

#else

TEST(ShortestDouble, SearchRoundTrips) {
  // No to_chars to compare with here: every value must at least read back.
  for (double x : edge_values())
    for (ShortestFormat f : kFormats)
      EXPECT_EQ(std::strtod(shortest_by_search(x, f).c_str(), nullptr), x);
}

#endif

TEST(ShortestDouble, KnownTexts) {
  // Negative zero keeps its sign in both paths, -ffast-math notwithstanding.
  const double nz = negative_zero();
  EXPECT_TRUE(sign_bit(nz));
  EXPECT_FALSE(sign_bit(0.0));
  EXPECT_EQ(shortest_double(nz), "-0");
  EXPECT_EQ(shortest_by_search(nz, ShortestFormat::Plain), "-0");
  EXPECT_EQ(shortest_by_search(nz, ShortestFormat::Scientific), "-0e+00");
  EXPECT_EQ(shortest_double(1.0), "1");
  EXPECT_EQ(shortest_double(2.5), "2.5");
  EXPECT_EQ(shortest_double(0.1), "0.1");
  EXPECT_EQ(shortest_double(1e21), "1e+21");
  EXPECT_EQ(shortest_double(1e-7, ShortestFormat::Scientific), "1e-07");
  EXPECT_EQ(shortest_double(1.5e21, ShortestFormat::Fixed),
            "1500000000000000000000");
  EXPECT_EQ(shortest_double(-0.001, ShortestFormat::Fixed), "-0.001");
}
