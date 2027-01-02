#include "expression_eval.h"

#include <algorithm>
#include <cctype>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "datetime_fns.h"
#include "math_utils.h"
#include "number_format.h"
#include "regex_dialect.h"
#include "shortest_double.h"
#include "status_macros.h"
#include "unicode_text.h"

namespace omle::rt::impl {

namespace {

using EvalFn = std::vector<double> (*)(const std::vector<std::vector<double>>&,
                                       int);

#define UNARY(name, expr)           \
  {name, [](const auto& a, int n) { \
     std::vector<double> r(n);      \
     for (int i = 0; i < n; ++i) {  \
       double x = a[0][i];          \
       r[i] = (expr);               \
     }                              \
     return r;                      \
   }}

#define BINARY(name, expr)              \
  {name, [](const auto& a, int n) {     \
     std::vector<double> r(n);          \
     for (int i = 0; i < n; ++i) {      \
       double x = a[0][i], y = a[1][i]; \
       r[i] = (expr);                   \
     }                                  \
     return r;                          \
   }}

#define TERNARY(name, expr)                          \
  {name, [](const auto& a, int n) {                  \
     std::vector<double> r(n);                       \
     for (int i = 0; i < n; ++i) {                   \
       double x = a[0][i], y = a[1][i], z = a[2][i]; \
       r[i] = (expr);                                \
     }                                               \
     return r;                                       \
   }}

// Null is NaN. Most functions are strict -- a null argument gives a null
// result -- which IEEE arithmetic does by itself; comparisons, min, max and
// pow need it said. and / or are three-valued.
constexpr double kNull = std::numeric_limits<double>::quiet_NaN();
inline bool null2(double x, double y) {
  return is_nan_safe(x) || is_nan_safe(y);
}
inline double cmp(bool c, double x, double y) {
  return null2(x, y) ? kNull : (c ? 1.0 : 0.0);
}
inline double and3(double x, double y) {
  if ((!is_nan_safe(x) && x == 0.0) || (!is_nan_safe(y) && y == 0.0))
    return 0.0;
  return null2(x, y) ? kNull : 1.0;
}
inline double or3(double x, double y) {
  if ((!is_nan_safe(x) && x != 0.0) || (!is_nan_safe(y) && y != 0.0))
    return 1.0;
  return null2(x, y) ? kNull : 0.0;
}
inline double not1(double x) {
  return is_nan_safe(x) ? kNull : (x == 0.0 ? 1.0 : 0.0);
}
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

// Days from 1970-01-01 to year-01-01 in the proleptic Gregorian calendar
// (Howard Hinnant's days_from_civil, for January 1).
inline double days_to_year(double year) {
  if (is_nan_safe(year)) return kNull;
  const long long y = static_cast<long long>(year) - 1;  // Jan, Feb: year - 1
  const long long era = (y >= 0 ? y : y - 399) / 400;
  const long long yoe = y - era * 400;
  const long long doy = 306;  // Jan 1 is day 306 of the March-based year
  const long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return static_cast<double>(era * 146097 + doe - 719468);
}

static const std::unordered_map<std::string, EvalFn> fn_table = {
    BINARY("add", x + y),
    BINARY("subtract", x - y),
    BINARY("multiply", x* y),
    BINARY("divide", y != 0.0 ? x / y : kNull),
    BINARY("floordiv", null2(x, y) || y == 0.0 ? kNull : std::floor(x / y)),
    UNARY("negate", -x),
    UNARY("abs", std::abs(x)),
    // The remainder with the sign of x: C's fmod, Java's and Spark SQL's %.
    BINARY("mod", null2(x, y) || y == 0.0 ? kNull : std::fmod(x, y)),
    UNARY("exp", std::exp(x)),
    UNARY("exp2", std::exp2(x)),
    UNARY("log", x > 0.0 ? std::log(x) : kNull),
    UNARY("log2", x > 0.0 ? std::log2(x) : kNull),
    UNARY("log10", x > 0.0 ? std::log10(x) : kNull),
    UNARY("log1p", std::log1p(x)),
    UNARY("ln1p", std::log1p(x)),  // the spec's name for log1p
    UNARY("sqrt", x >= 0.0 ? std::sqrt(x) : kNull),
    UNARY("cbrt", std::cbrt(x)),
    UNARY("asinh", std::asinh(x)),
    UNARY("acosh", x < 1.0 ? kNull : std::acosh(x)),
    UNARY("atanh", std::fabs(x) > 1.0 ? kNull : std::atanh(x)),
    BINARY("pow", null2(x, y) ? kNull : std::pow(x, y)),
    UNARY("square", x* x),
    UNARY("sign",
          is_nan_safe(x) ? kNull : (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0))),
    UNARY("sin", std::sin(x)),
    UNARY("sinh", std::sinh(x)),
    UNARY("cosh", std::cosh(x)),
    UNARY("expm1", std::expm1(x)),
    // rint rounds half to even (Spark's RINT and BROUND); round half away from
    // zero (Spark's ROUND).
    UNARY("rint", std::nearbyint(x)),
    // Infinite when either argument is, even with the other NaN, as IEEE 754
    // and C define hypot: stated here rather than left to each platform's
    // std::hypot.
    BINARY("hypot", std::isinf(x) || std::isinf(y)
                        ? std::numeric_limits<double>::infinity()
                        : std::hypot(x, y)),
    UNARY("cos", std::cos(x)),
    UNARY("tan", std::tan(x)),
    UNARY("asin", std::asin(x)),
    UNARY("acos", std::acos(x)),
    UNARY("atan", std::atan(x)),
    BINARY("atan2", std::atan2(x, y)),
    UNARY("floor", std::floor(x)),
    UNARY("ceil", std::ceil(x)),
    UNARY("round", std::round(x)),
    UNARY("trunc", std::trunc(x)),
    BINARY("min", null2(x, y) ? kNull : std::min(x, y)),
    BINARY("max", null2(x, y) ? kNull : std::max(x, y)),
    TERNARY("clip", is_nan_safe(x) || null2(y, z)
                        ? kNull
                        : std::max(y, std::min(x, z))),
    TERNARY("clamp", is_nan_safe(x) || null2(y, z)
                         ? kNull
                         : std::max(y, std::min(x, z))),
    BINARY("equal", cmp(x == y, x, y)),
    BINARY("not_equal", cmp(x != y, x, y)),
    BINARY("less", cmp(x < y, x, y)),
    BINARY("less_than", cmp(x < y, x, y)),
    BINARY("less_or_equal", cmp(x <= y, x, y)),
    BINARY("greater", cmp(x > y, x, y)),
    BINARY("greater_than", cmp(x > y, x, y)),
    BINARY("greater_or_equal", cmp(x >= y, x, y)),
    BINARY("threshold", cmp(x > y, x, y)),
    BINARY("and", and3(x, y)),
    BINARY("or", or3(x, y)),
    BINARY("logical_and", and3(x, y)),
    BINARY("logical_or", or3(x, y)),
    BINARY("xor", null2(x, y) ? kNull : ((x != 0.0) != (y != 0.0) ? 1.0 : 0.0)),
    UNARY("not", not1(x)),
    UNARY("logical_not", not1(x)),
    UNARY("sigmoid", 1.0 / (1.0 + std::exp(-x))),
    UNARY("tanh", std::tanh(x)),
    UNARY("relu", is_nan_safe(x) ? kNull : (x > 0.0 ? x : 0.0)),
    UNARY("softplus", std::log1p(std::exp(x))),
    UNARY("is_missing", is_nan_safe(x) ? 1.0 : 0.0),
    UNARY("isnull", is_nan_safe(x) ? 1.0 : 0.0),
    UNARY("is_not_missing", is_nan_safe(x) ? 0.0 : 1.0),
    UNARY("erf", std::erf(x)),
    UNARY("stdNormalPDF", kInvSqrt2Pi* std::exp(-0.5 * x * x)),
    UNARY("stdNormalCDF", 0.5 * std::erfc(-x / kSqrt2)),
    UNARY("stdNormalIDF", x >= 0.0 && x <= 1.0 ? ppnd16(x) : kNull),
    TERNARY("normalPDF",
            z > 0.0 ? kInvSqrt2Pi / z *
                          std::exp(-0.5 * ((x - y) / z) * ((x - y) / z))
                    : kNull),
    TERNARY("normalCDF",
            z > 0.0 ? 0.5 * std::erfc(-(x - y) / (z * kSqrt2)) : kNull),
    TERNARY("normalIDF",
            z > 0.0 && x >= 0.0 && x <= 1.0 ? y + z * ppnd16(x) : kNull),
    BINARY("dateDaysSinceYear", x - days_to_year(y)),
    BINARY("dateSecondsSinceYear", (x - days_to_year(y) * 86400000.0) / 1000.0),
    UNARY("dateSecondsSinceMidnight", x),
    // Spark SQLTransformer aliases
    BINARY("sub", x - y),
    BINARY("mul", x* y),
    BINARY("div", y != 0.0 ? x / y : kNull),
    UNARY("neg", -x),
};

// -----------------------------------------------------------------------
// String expressions
//
// The evaluator below works on columns of doubles, and used to return NaN for
// every string function and every string column it met — so SQL's LOWER,
// CONCAT, SUBSTRING and the rest never worked. String-valued expressions now
// evaluate here instead, row by row; Derive emits a string tensor for them.
// Characters are UTF-8 code points (LENGTH, SUBSTRING); case mapping is ASCII.
// -----------------------------------------------------------------------

namespace {

std::string fn_base_of(const std::string& fn) {
  static const std::string ns_prefix = "omle.functions.";
  return fn.compare(0, ns_prefix.size(), ns_prefix) == 0
             ? fn.substr(ns_prefix.size())
             : fn;
}

const std::unordered_set<std::string>& string_producing_fns() {
  static const std::unordered_set<std::string> fns = {
      "concat",        "lower",         "upper",
      "trim",          "ltrim",         "rtrim",
      "substring",     "substr",        "replace",
      "regex_replace", "regex_extract", "regex_split_part",
      "lpad",          "rpad",          "translate",
      "initcap",       "format_date",   "number_to_string",
      "reverse",       "chr",           "substring_index",
  };
  return fns;
}

// Byte offsets of each UTF-8 code point in s, plus s.size() at the end.
std::vector<size_t> code_point_offsets(const std::string& s) {
  std::vector<size_t> offs;
  for (size_t i = 0; i < s.size(); ++i)
    if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) offs.push_back(i);
  offs.push_back(s.size());
  return offs;
}

// The string literal an argument is, or null when it is something else.
const std::string* literal_string(const Expr& e) {
  if (const auto* lit = std::get_if<ExprLiteral>(&e.node))
    if (lit->value.kind == ScalarVal::Kind::String) return &lit->value.s;
  return nullptr;
}

// cast's parse of a string: a decimal number, [+-](d+[.d*] | .d+)[e[+-]d+],
// correctly rounded (to +-inf past the largest double, to a subnormal or +-0
// below the smallest), or inf / infinity in any case, with a sign; anything
// else (nan included) is null. omle.js's parseNumber reads the same.
double parse_decimal(const std::string& t) {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  size_t i = 0;
  const bool neg = !t.empty() && t[0] == '-';
  if (!t.empty() && (t[0] == '+' || t[0] == '-')) i = 1;
  std::string rest = t.substr(i);
  for (auto& ch : rest)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (rest == "inf" || rest == "infinity")
    return neg ? -std::numeric_limits<double>::infinity()
               : std::numeric_limits<double>::infinity();
  const auto digits = [&](size_t& k) {
    const size_t b = k;
    while (k < t.size() && t[k] >= '0' && t[k] <= '9') ++k;
    return k - b;
  };
  size_t k = i;
  const size_t whole = digits(k);
  size_t frac = 0;
  if (k < t.size() && t[k] == '.') {
    ++k;
    frac = digits(k);
  }
  if (whole + frac == 0) return kNaN;
  if (k < t.size() && (t[k] == 'e' || t[k] == 'E')) {
    ++k;
    if (k < t.size() && (t[k] == '+' || t[k] == '-')) ++k;
    if (digits(k) == 0) return kNaN;
  }
  if (k != t.size()) return kNaN;
  // strtod reads the locale's decimal point: put it in for the '.'.
  std::string c = t;
  const char* point = std::localeconv()->decimal_point;
  const auto dot = c.find('.');
  if (dot != std::string::npos && point && std::string(point) != ".")
    c.replace(dot, 1, point);
  return std::strtod(c.c_str(), nullptr);  // ERANGE gives +-HUGE_VAL or 0
}

// cast's target type, upper-cased, or empty when the second argument is not a
// string literal.
std::string cast_target(const ExprApply& a) {
  if (a.args.size() != 2) return {};
  const std::string* t = literal_string(*a.args[1]);
  if (!t) return {};
  std::string u = *t;
  for (auto& ch : u)
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return u;
}

// A number as ECMAScript's Number.prototype.toString writes it: the shortest
// round-trip digits, plain for 1e-7 <= |x| < 1e21, else d.ddde+n / d.ddde-n.
// NaN is null, the empty string.
std::string ecma_number(double x) {
  if (std::isnan(x)) return "";
  if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
  if (x == 0.0) return "0";
  // d[.ddd]e[+-]XX
  const std::string sci =
      shortest_double(std::fabs(x), ShortestFormat::Scientific);
  const size_t e = sci.find('e');
  std::string digits = sci.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int k = static_cast<int>(digits.size());
  const int n = std::stoi(sci.substr(e + 1)) + 1;  // decimal point position
  std::string out = x < 0 ? "-" : "";
  if (k <= n && n <= 21) {
    out += digits + std::string(n - k, '0');
  } else if (0 < n && n <= 21) {
    out += digits.substr(0, n) + "." + digits.substr(n);
  } else if (-6 < n && n <= 0) {
    out += "0." + std::string(-n, '0') + digits;
  } else {
    out += digits.substr(0, 1);
    if (k > 1) out += "." + digits.substr(1);
    out += (n - 1 >= 0 ? "e+" : "e-") + std::to_string(std::abs(n - 1));
  }
  return out;
}

// The spec's substring: 0-based start and a length, in code points; a start
// past the end gives the empty string, and a negative start or length null
// (the empty string). Without a length, the rest of the string.
std::string spec_substring(const std::string& s, double start, double len) {
  if (std::isnan(start) || std::isnan(len) || start < 0 || len < 0) return "";
  const auto offs = code_point_offsets(s);
  const double n = static_cast<double>(offs.size()) - 1;
  if (start >= n) return "";
  const size_t b = static_cast<size_t>(start);
  const size_t e =
      static_cast<size_t>(std::min(n, std::floor(start) + std::floor(len)));
  return e <= b ? std::string() : s.substr(offs[b], offs[e] - offs[b]);
}

std::string trim_spaces(const std::string& s, bool left, bool right) {
  size_t b = 0, e = s.size();
  if (left)
    while (b < e && s[b] == ' ') ++b;
  if (right)
    while (e > b && s[e - 1] == ' ') --e;
  return s.substr(b, e - b);
}

// A regular expression from a literal pattern argument (rule 12.8), compiled
// once per evaluation.
omle::rt::StatusOr<regex::Regex> literal_regex(const ExprApply& a, size_t k,
                                               const std::string& fn) {
  const std::string* pat =
      k < a.args.size() ? literal_string(*a.args[k]) : nullptr;
  if (!pat)
    return omle::rt::Status(
        omle::rt::ErrorCode::InvalidArgument,
        "omle: " + fn + ": the pattern must be a string literal");
  return regex::Regex::compile(*pat);
}

// regex_replace's replacement: $n a group's text (empty if it took no part),
// $$ a $, anything else itself.
std::string expand_replacement(const std::vector<uint32_t>& rep,
                               const std::vector<uint32_t>& text,
                               const regex::Match& m) {
  std::string out;
  for (size_t k = 0; k < rep.size(); ++k) {
    if (rep[k] == '$' && k + 1 < rep.size()) {
      const uint32_t c = rep[k + 1];
      if (c == '$') {
        out.push_back('$');
        ++k;
        continue;
      }
      if (c >= '0' && c <= '9') {
        const size_t g = c - '0';
        if (g < m.groups.size() && m.groups[g].first >= 0)
          out += unicode::to_utf8(text, m.groups[g].first, m.groups[g].second);
        ++k;
        continue;
      }
    }
    unicode::encode(rep[k], out);
  }
  return out;
}

// Each match of re in text, scanned left to right: after an empty match the
// search goes on one code point later, after a non-empty one where it ended
// (so an empty match right after a non-empty one counts), as Java's
// Matcher.find does.
template <typename F>
void each_match(const regex::Regex& re, const std::vector<uint32_t>& text,
                F&& f) {
  size_t pos = 0;
  regex::Match m;
  while (pos <= text.size() && re.search(text, pos, m)) {
    f(m);
    pos = m.end() == m.start() ? static_cast<size_t>(m.end()) + 1
                               : static_cast<size_t>(m.end());
  }
}

// substring_index (omle.functions 0.3), as SQL's: the next occurrence is
// searched for one code point after (from the left) or before (from the
// right) the previous one's start, so occurrences may overlap.
std::string substring_index(const std::string& x, const std::string& delim,
                            long long count) {
  const auto s = unicode::code_points(x);
  const auto d = unicode::code_points(delim);
  if (count == 0 || d.empty()) return "";
  auto at = [&](size_t i) {
    return i + d.size() <= s.size() &&
           std::equal(d.begin(), d.end(), s.begin() + i);
  };
  long long found = 0;
  if (count > 0) {
    for (size_t i = 0; i + d.size() <= s.size(); ++i)
      if (at(i) && ++found == count) return unicode::to_utf8(s, 0, i);
    return x;
  }
  for (size_t i = s.size() >= d.size() ? s.size() - d.size() + 1 : 0; i-- > 0;)
    if (at(i) && ++found == -count) return unicode::to_utf8(s, i + d.size());
  return x;
}

// The edit distance over code points (omle.functions 0.3's levenshtein).
size_t levenshtein(const std::vector<uint32_t>& a,
                   const std::vector<uint32_t>& b) {
  std::vector<size_t> row(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diag = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t up = row[j];
      row[j] = std::min(
          {row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
      diag = up;
    }
  }
  return row[b.size()];
}

// SQL LIKE over code points: % any run, _ any one, \ the next literally; a
// lone trailing \ matches nothing.
bool like_match(const std::vector<uint32_t>& s,
                const std::vector<uint32_t>& p) {
  enum { kLit, kOne, kAny };
  std::vector<std::pair<int, uint32_t>> tok;
  for (size_t k = 0; k < p.size(); ++k) {
    if (p[k] == '\\') {
      if (k + 1 >= p.size()) return false;
      tok.emplace_back(kLit, p[++k]);
    } else if (p[k] == '%') {
      tok.emplace_back(kAny, 0);
    } else if (p[k] == '_') {
      tok.emplace_back(kOne, 0);
    } else {
      tok.emplace_back(kLit, p[k]);
    }
  }
  // Greedy wildcard matching with one backtrack point, the last %.
  size_t i = 0, j = 0, star = static_cast<size_t>(-1), mark = 0;
  while (i < s.size()) {
    if (j < tok.size() && (tok[j].first == kOne ||
                           (tok[j].first == kLit && tok[j].second == s[i]))) {
      ++i;
      ++j;
    } else if (j < tok.size() && tok[j].first == kAny) {
      star = j++;
      mark = i;
    } else if (star != static_cast<size_t>(-1)) {
      j = star + 1;
      i = ++mark;
    } else {
      return false;
    }
  }
  while (j < tok.size() && tok[j].first == kAny) ++j;
  return j == tok.size();
}

// lpad / rpad: x to len code points, cut, or padded with pad repeated (the
// last repetition cut) on the left or the right.
std::string pad_to(const std::string& x, double len, const std::string& pad,
                   bool left) {
  if (!(len > 0)) return "";
  const auto cps = unicode::code_points(x);
  const size_t n = static_cast<size_t>(std::floor(len));
  if (cps.size() >= n) return unicode::to_utf8(cps, 0, n);
  const auto pc = unicode::code_points(pad);
  if (pc.empty()) return x;
  std::vector<uint32_t> fill;
  for (size_t k = 0; fill.size() < n - cps.size(); ++k)
    fill.push_back(pc[k % pc.size()]);
  return left ? unicode::to_utf8(fill) + x : x + unicode::to_utf8(fill);
}

}  // namespace

bool is_string_expr_impl(const Expr& expr, const ValueStore& vs) {
  return std::visit(
      [&](const auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ExprLiteral>) {
          return node.value.kind == ScalarVal::Kind::String;
        } else if constexpr (std::is_same_v<T, ExprColumn>) {
          return vs.has(node.name) && vs.get(node.name).is_string();
        } else {
          const std::string fn = fn_base_of(node.function);
          if (string_producing_fns().count(fn)) return true;
          if (fn == "cast") return cast_target(node) == "STRING";
          if (fn == "error_if" && node.args.size() == 3)
            return is_string_expr_impl(*node.args[2], vs);
          if (fn == "map_values") {
            // Values are the arguments 2, 4, ... and a trailing default.
            const size_t na = node.args.size();
            for (size_t k = 2; k < na; k += 2)
              if (is_string_expr_impl(*node.args[k], vs)) return true;
            if (na >= 2 && (na - 1) % 2 == 1 &&
                is_string_expr_impl(*node.args[na - 1], vs))
              return true;
            return false;
          }
          if (fn == "if" && node.args.size() == 3)
            return is_string_expr_impl(*node.args[1], vs) ||
                   is_string_expr_impl(*node.args[2], vs);
          if (fn == "coalesce")
            for (const auto& a : node.args)
              if (is_string_expr_impl(*a, vs)) return true;
          return false;
        }
      },
      expr.node);
}

// Strings, each possibly null (StrCol). A null input gives a null result,
// except where a function says otherwise (coalesce skips nulls; map_values'
// default does not apply to a null x).
omle::rt::StatusOr<StrCol> eval_string_expr_impl(const Expr& expr,
                                                 const ValueStore& vs,
                                                 int n_rows) {
  using R = omle::rt::StatusOr<StrCol>;
  return std::visit(
      [&](const auto& node) -> R {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ExprLiteral>) {
          if (node.value.kind != ScalarVal::Kind::String)
            return R(omle::rt::Status(
                omle::rt::ErrorCode::InvalidArgument,
                "omle: a numeric literal where a string is expected"));
          return StrCol(n_rows, node.value.s);
        } else if constexpr (std::is_same_v<T, ExprColumn>) {
          const auto& t = vs.get(node.name);
          if (!t.is_string())
            return R(omle::rt::Status(
                omle::rt::ErrorCode::InvalidArgument,
                "omle: column '" + node.name +
                    "' is numeric where a string is expected"));
          StrCol out(n_rows);
          for (int i = 0; i < n_rows; ++i) {
            out[i] = t.str_at(i, 0);
            if (t.str_is_null(i, 0)) out.set_null(i);
          }
          return out;
        } else {
          const std::string fn = fn_base_of(node.function);
          const auto& a = node.args;
          auto str_arg = [&](size_t i) {
            return eval_string_expr_impl(*a[i], vs, n_rows);
          };
          auto num_arg = [&](size_t i) { return eval_expr(*a[i], vs, n_rows); };
          // error_if's value is x; its row errors are expr_row_errors'.
          if (fn == "error_if" && a.size() == 3) return str_arg(2);
          if (fn == "if" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto cond, num_arg(0));
            ASSIGN_OR_RETURN(auto t, str_arg(1));
            ASSIGN_OR_RETURN(auto f, str_arg(2));
            // A null condition gives null.
            for (int i = 0; i < n_rows; ++i)
              if (is_nan_safe(cond[i])) {
                t.set_null(i);
              } else if (cond[i] == 0.0) {
                t[i] = f[i];
                t.null[i] = f.null[i];
              }
            return t;
          }
          if (fn == "coalesce" && !a.empty()) {
            // The first argument that is not null; null when all are.
            ASSIGN_OR_RETURN(auto out, str_arg(0));
            for (size_t k = 1; k < a.size(); ++k) {
              ASSIGN_OR_RETURN(auto next, str_arg(k));
              for (int i = 0; i < n_rows; ++i)
                if (out.is_null(i) && !next.is_null(i)) {
                  out[i] = next[i];
                  out.null[i] = 0;
                }
            }
            return out;
          }
          // omle.functions 0.3's string functions.
          if (fn == "reverse" && a.size() == 1) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            for (int i = 0; i < n_rows; ++i)
              if (!s.is_null(i)) {
                auto cps = unicode::code_points(s[i]);
                std::reverse(cps.begin(), cps.end());
                s[i] = unicode::to_utf8(cps);
              }
            return s;
          }
          if (fn == "chr" && a.size() == 1) {
            ASSIGN_OR_RETURN(auto n, num_arg(0));
            StrCol out(n_rows);
            for (int i = 0; i < n_rows; ++i) {
              const double v = n[i];
              if (is_nan_safe(v) || v < 0 || v > 0x10FFFF ||
                  v != std::floor(v) || (v >= 0xD800 && v <= 0xDFFF)) {
                out.set_null(i);
                continue;
              }
              out[i] = unicode::to_utf8(
                  std::vector<uint32_t>{static_cast<uint32_t>(v)});
            }
            return out;
          }
          if (fn == "substring_index" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto d, str_arg(1));
            ASSIGN_OR_RETURN(auto c, num_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || d.is_null(i) || is_nan_safe(c[i])) {
                s.set_null(i);
                continue;
              }
              s[i] = substring_index(s[i], d[i], static_cast<long long>(c[i]));
            }
            return s;
          }
          if (fn == "concat") {
            StrCol out(n_rows);
            for (size_t k = 0; k < a.size(); ++k) {
              ASSIGN_OR_RETURN(auto part, str_arg(k));
              for (int i = 0; i < n_rows; ++i) {
                if (part.is_null(i)) out.set_null(i);  // any null part
                if (!out.is_null(i)) out[i] += part[i];
              }
            }
            return out;
          }
          if ((fn == "lower" || fn == "upper") && a.size() == 1) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            // Full Unicode case mapping, as Spark's LOWER/UPPER (Java) do it,
            // from tables; std::tolower/toupper would follow the C locale.
            const bool lower = fn == "lower";
            for (auto& v : s)
              v = lower ? unicode::to_lower(v) : unicode::to_upper(v);
            return s;
          }
          if ((fn == "trim" || fn == "ltrim" || fn == "rtrim") &&
              a.size() == 1) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            for (auto& v : s) v = trim_spaces(v, fn != "rtrim", fn != "ltrim");
            return s;
          }
          if ((fn == "substring" || fn == "substr") &&
              (a.size() == 2 || a.size() == 3)) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto start, num_arg(1));
            std::vector<double> len(n_rows,
                                    std::numeric_limits<double>::infinity());
            if (a.size() == 3) {
              ASSIGN_OR_RETURN(len, num_arg(2));
            }
            for (int i = 0; i < n_rows; ++i)
              if (!s.is_null(i)) s[i] = spec_substring(s[i], start[i], len[i]);
            return s;
          }
          if (fn == "cast" && cast_target(node) == "STRING") {
            if (is_string_expr_impl(*a[0], vs)) return str_arg(0);
            ASSIGN_OR_RETURN(auto x, num_arg(0));
            StrCol out(n_rows);
            for (int i = 0; i < n_rows; ++i) {
              if (is_nan_safe(x[i]))
                out.set_null(i);  // a missing number: a null string
              else
                out[i] = ecma_number(x[i]);
            }
            return out;
          }
          if (fn == "map_values" && a.size() >= 3) {
            // x, then from/to pairs, then optionally a default; string
            // values. x and the keys compare as strings or as numbers. A
            // null x gives null.
            const size_t np = (a.size() - 1) / 2;
            const bool has_def = (a.size() - 1) % 2 == 1;
            const bool str_x = is_string_expr_impl(*a[0], vs);
            StrCol xs;
            std::vector<double> xn;
            if (str_x) {
              ASSIGN_OR_RETURN(xs, str_arg(0));
            } else {
              ASSIGN_OR_RETURN(xn, num_arg(0));
            }
            StrCol out(n_rows);
            std::vector<bool> done(n_rows, false);
            for (int i = 0; i < n_rows; ++i)
              if (str_x ? xs.is_null(i) : is_nan_safe(xn[i])) {
                out.set_null(i);
                done[i] = true;
              }
            for (size_t p = 0; p < np; ++p) {
              std::vector<bool> hit(n_rows, false);
              if (str_x) {
                ASSIGN_OR_RETURN(auto k, str_arg(1 + 2 * p));
                for (int i = 0; i < n_rows; ++i)
                  hit[i] = !k.is_null(i) && xs[i] == k[i];
              } else {
                ASSIGN_OR_RETURN(auto k, num_arg(1 + 2 * p));
                for (int i = 0; i < n_rows; ++i) hit[i] = xn[i] == k[i];
              }
              ASSIGN_OR_RETURN(auto v, str_arg(2 + 2 * p));
              for (int i = 0; i < n_rows; ++i)
                if (!done[i] && hit[i]) {
                  out[i] = v[i];
                  out.null[i] = v.null[i];
                  done[i] = true;
                }
            }
            if (has_def) {
              ASSIGN_OR_RETURN(auto d, str_arg(a.size() - 1));
              for (int i = 0; i < n_rows; ++i)
                if (!done[i]) {
                  out[i] = d[i];
                  out.null[i] = d.null[i];
                }
            }
            return out;
          }
          if (fn == "replace" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto from, str_arg(1));
            ASSIGN_OR_RETURN(auto to, str_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || from.is_null(i) || to.is_null(i)) {
                s.set_null(i);
                continue;
              }
              if (from[i].empty()) continue;
              std::string r;
              size_t p = 0, q;
              while ((q = s[i].find(from[i], p)) != std::string::npos) {
                r.append(s[i], p, q - p).append(to[i]);
                p = q + from[i].size();
              }
              r.append(s[i], p, std::string::npos);
              s[i] = std::move(r);
            }
            return s;
          }
          if (fn == "regex_replace" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto re, literal_regex(node, 1, fn));
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto to, str_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || to.is_null(i)) {
                s.set_null(i);
                continue;
              }
              const auto text = unicode::code_points(s[i]);
              const auto rep = unicode::code_points(to[i]);
              std::string out;
              size_t last = 0;
              each_match(re, text, [&](const regex::Match& m) {
                out += unicode::to_utf8(text, last, m.start());
                out += expand_replacement(rep, text, m);
                last = m.end();
              });
              out += unicode::to_utf8(text, last);
              s[i] = std::move(out);
            }
            return s;
          }
          if (fn == "regex_extract" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto re, literal_regex(node, 1, fn));
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto grp, num_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || is_nan_safe(grp[i])) {
                s.set_null(i);
                continue;
              }
              const auto text = unicode::code_points(s[i]);
              const auto g = static_cast<long>(grp[i]);
              regex::Match m;
              s[i] = re.search(text, 0, m) && g >= 0 &&
                             static_cast<size_t>(g) < m.groups.size() &&
                             m.groups[g].first >= 0
                         ? unicode::to_utf8(text, m.groups[g].first,
                                            m.groups[g].second)
                         : std::string();
            }
            return s;
          }
          if (fn == "regex_split_part" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto re, literal_regex(node, 1, fn));
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto idx, num_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || is_nan_safe(idx[i])) {
                s.set_null(i);
                continue;
              }
              // Java 8's Pattern.split with limit -1: every part, empty ones
              // too, except one an empty match at the very start would make.
              const auto text = unicode::code_points(s[i]);
              std::vector<std::string> parts;
              size_t last = 0;
              each_match(re, text, [&](const regex::Match& m) {
                if (m.start() == 0 && m.end() == 0) return;
                parts.push_back(unicode::to_utf8(text, last, m.start()));
                last = m.end();
              });
              parts.push_back(unicode::to_utf8(text, last));
              long k = static_cast<long>(idx[i]);
              if (k < 0) k += static_cast<long>(parts.size());
              s[i] = k >= 0 && static_cast<size_t>(k) < parts.size()
                         ? parts[k]
                         : std::string();
            }
            return s;
          }
          if ((fn == "lpad" || fn == "rpad") && a.size() == 3) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto len, num_arg(1));
            ASSIGN_OR_RETURN(auto pad, str_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || pad.is_null(i) || is_nan_safe(len[i])) {
                s.set_null(i);
                continue;
              }
              s[i] = pad_to(s[i], len[i], pad[i], fn == "lpad");
            }
            return s;
          }
          if (fn == "translate" && a.size() == 3) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            ASSIGN_OR_RETURN(auto from, str_arg(1));
            ASSIGN_OR_RETURN(auto to, str_arg(2));
            for (int i = 0; i < n_rows; ++i) {
              if (s.is_null(i) || from.is_null(i) || to.is_null(i)) {
                s.set_null(i);
                continue;
              }
              const auto f = unicode::code_points(from[i]);
              const auto t = unicode::code_points(to[i]);
              std::string out;
              for (uint32_t c : unicode::code_points(s[i])) {
                const auto at =
                    std::find(f.begin(), f.end(), c);  // its first occurrence
                if (at == f.end()) {
                  unicode::encode(c, out);
                } else if (static_cast<size_t>(at - f.begin()) < t.size()) {
                  unicode::encode(t[at - f.begin()], out);
                }
              }
              s[i] = std::move(out);
            }
            return s;
          }
          if (fn == "format_date" && a.size() >= 2) {
            // x written by a pattern in a zone (omle.functions 0.3).
            const char kind = temporal_kind(*a[0], vs);
            const std::string* pat = literal_string(*a[1]);
            const std::string* zone =
                a.size() > 2 ? literal_string(*a[2]) : nullptr;
            const auto bad = [&](const std::string& why) {
              return R(omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                                        "omle: format_date: " + why));
            };
            if (!kind) return bad("x must be a DATE or TIMESTAMP value");
            if (!pat || pat->empty())
              return bad("the pattern must be a non-empty literal");
            ASSIGN_OR_RETURN(auto p, dt::DatePattern::compile(*pat));
            int off = 0;
            if (a.size() > 2) {
              const auto o =
                  zone ? dt::zone_offset_minutes(*zone) : std::nullopt;
              if (!o)
                return bad("zone is not UTC or +HH:MM / -HH:MM (rule 12.10)");
              off = *o;
            }
            ASSIGN_OR_RETURN(auto x, num_arg(0));
            StrCol out(n_rows);
            for (int i = 0; i < n_rows; ++i) {
              if (is_nan_safe(x[i]))
                out.set_null(i);
              else
                out[i] = p.format(kind, x[i], off);
            }
            return out;
          }
          if (fn == "number_to_string" && a.size() == 2) {
            const std::string* style = literal_string(*a[1]);
            if (!style || (*style != "java_double" && *style != "java_float"))
              return R(omle::rt::Status(
                  omle::rt::ErrorCode::InvalidArgument,
                  "omle: number_to_string: style must be \"java_double\" or "
                  "\"java_float\" (rule 12.10)"));
            ASSIGN_OR_RETURN(auto x, num_arg(0));
            StrCol out(n_rows);
            for (int i = 0; i < n_rows; ++i) {
              if (is_nan_safe(x[i]))
                out.set_null(i);
              else
                out[i] = java_number_string(x[i], *style == "java_float");
            }
            return out;
          }
          if (fn == "initcap" && a.size() == 1) {
            ASSIGN_OR_RETURN(auto s, str_arg(0));
            for (auto& v : s) {
              auto cps = unicode::code_points(unicode::to_lower(v));
              for (size_t k = 0; k < cps.size(); ++k)
                if (cps[k] != ' ' && (k == 0 || cps[k - 1] == ' '))
                  cps[k] = unicode::title(cps[k]);
              v = unicode::to_utf8(cps);
            }
            return s;
          }
          return R(
              omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                               "omle: '" + fn + "' does not produce a string"));
        }
      },
      expr.node);
}

// Whether an expression gives dates ('D', days) or timestamps ('T',
// milliseconds): a reference by its tensor's dtype, a call by the type its
// function returns; 0 when it gives neither, or it cannot be told.
char temporal_kind_impl(const Expr& expr, const ValueStore& vs) {
  return std::visit(
      [&](const auto& node) -> char {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ExprColumn>) {
          if (!vs.has(node.name)) return 0;
          if (const char k = vs.temporal_kind(node.name)) return k;
          const auto dt = vs.get(node.name).dtype;
          return dt == omle::rt::DataType::Date        ? 'D'
                 : dt == omle::rt::DataType::Timestamp ? 'T'
                                                       : 0;
        } else if constexpr (std::is_same_v<T, ExprApply>) {
          static const std::unordered_set<std::string> kDates = {
              "date_add",  "add_months", "last_day",
              "make_date", "parse_date", "to_date"};
          static const std::unordered_set<std::string> kTimestamps = {
              "parse_timestamp", "to_timestamp", "from_unix_seconds"};
          const std::string fn = fn_base_of(node.function);
          if (kDates.count(fn)) return 'D';
          if (kTimestamps.count(fn)) return 'T';
          if (fn == "error_if" && node.args.size() == 3)
            return temporal_kind_impl(*node.args[2], vs);
          if ((fn == "date_trunc" || fn == "coalesce") && !node.args.empty())
            return temporal_kind_impl(*node.args[0], vs);
          if (fn == "if" && node.args.size() == 3) {
            const char a = temporal_kind_impl(*node.args[1], vs);
            return a ? a : temporal_kind_impl(*node.args[2], vs);
          }
          return 0;
        } else {
          return 0;
        }
      },
      expr.node);
}

// The date functions, all of which give numbers (omle.functions 0.3).
const std::unordered_set<std::string>& date_fns() {
  static const std::unordered_set<std::string> k = {"year",
                                                    "quarter",
                                                    "month",
                                                    "day",
                                                    "day_of_week",
                                                    "day_of_year",
                                                    "week_of_year",
                                                    "hour",
                                                    "minute",
                                                    "second",
                                                    "date_add",
                                                    "add_months",
                                                    "date_diff",
                                                    "months_between",
                                                    "last_day",
                                                    "date_trunc",
                                                    "make_date",
                                                    "parse_date",
                                                    "parse_timestamp",
                                                    "to_date",
                                                    "to_timestamp",
                                                    "unix_seconds",
                                                    "from_unix_seconds"};
  return k;
}

omle::rt::StatusOr<std::vector<double>> eval_date_fn(const std::string& fn,
                                                     const ExprApply& apply,
                                                     const ValueStore& vs,
                                                     int n_rows) {
  const auto bad = [&](const std::string& why) {
    return omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                            "omle: " + fn + ": " + why);
  };
  const size_t na = apply.args.size();
  // A literal string argument k ("" when it is left out).
  const auto literal = [&](size_t k, std::string& out) -> omle::rt::Status {
    out.clear();
    if (k >= na) return omle::rt::Status{};
    const std::string* s = literal_string(*apply.args[k]);
    if (!s)
      return bad("argument " + std::to_string(k) + " must be a string literal");
    out = *s;
    return omle::rt::Status{};
  };
  const auto zone_at = [&](size_t k) -> omle::rt::StatusOr<int> {
    std::string z;
    RETURN_IF_ERROR(literal(k, z));
    if (z.empty() && k >= na) return 0;
    const auto off = dt::zone_offset_minutes(z);
    if (!off)
      return bad("zone '" + z + "' is not UTC or +HH:MM / -HH:MM (rule 12.10)");
    return *off;
  };
  const auto kind_of = [&](size_t k) -> omle::rt::StatusOr<char> {
    const char c = temporal_kind_impl(*apply.args[k], vs);
    if (!c)
      return bad("argument " + std::to_string(k) +
                 " must be a DATE or TIMESTAMP value");
    return c;
  };
  const auto num = [&](size_t k) {
    return eval_expr(*apply.args[k], vs, n_rows);
  };
  if (na == 0) return bad("no arguments");
  std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());

  static const std::unordered_set<std::string> kParts = {
      "year",        "quarter",      "month", "day",    "day_of_week",
      "day_of_year", "week_of_year", "hour",  "minute", "second"};
  if (kParts.count(fn)) {
    ASSIGN_OR_RETURN(const char kind, kind_of(0));
    if (kind == 'D' && (fn == "hour" || fn == "minute" || fn == "second"))
      return bad("x must be a TIMESTAMP");
    ASSIGN_OR_RETURN(const int off, zone_at(1));
    ASSIGN_OR_RETURN(auto x, num(0));
    for (int i = 0; i < n_rows; ++i) r[i] = dt::part(fn, kind, x[i], off);
    return r;
  }
  if (fn == "parse_date" || fn == "parse_timestamp") {
    std::string pat;
    RETURN_IF_ERROR(literal(1, pat));
    ASSIGN_OR_RETURN(auto p, dt::DatePattern::compile(pat));
    int off = 0;
    if (fn == "parse_timestamp") {
      ASSIGN_OR_RETURN(off, zone_at(2));
    }
    ASSIGN_OR_RETURN(auto x, eval_string_expr_impl(*apply.args[0], vs, n_rows));
    for (int i = 0; i < n_rows; ++i) {
      int64_t day, ms;
      std::optional<int> text_off;
      if (x.is_null(i) || !p.parse(x[i], fn == "parse_date", day, ms, text_off))
        continue;
      r[i] = fn == "parse_date" ? static_cast<double>(day)
                                : static_cast<double>(day) * 86400000.0 +
                                      static_cast<double>(ms) -
                                      text_off.value_or(off) * 60000.0;
    }
    return r;
  }
  if (fn == "months_between") {
    if (na < 2) return bad("takes end and start");
    ASSIGN_OR_RETURN(const char ek, kind_of(0));
    ASSIGN_OR_RETURN(const char sk, kind_of(1));
    ASSIGN_OR_RETURN(const int off, zone_at(2));
    ASSIGN_OR_RETURN(auto e, num(0));
    ASSIGN_OR_RETURN(auto s, num(1));
    for (int i = 0; i < n_rows; ++i)
      r[i] = dt::months_between(ek, e[i], sk, s[i], off);
    return r;
  }
  if (fn == "date_trunc") {
    ASSIGN_OR_RETURN(const char kind, kind_of(0));
    std::string unit;
    RETURN_IF_ERROR(literal(1, unit));
    static const std::unordered_set<std::string> kUnits = {
        "year", "quarter", "month", "week", "day", "hour", "minute", "second"};
    if (!kUnits.count(unit)) return bad("unit '" + unit + "' (rule 12.10)");
    ASSIGN_OR_RETURN(const int off, zone_at(2));
    ASSIGN_OR_RETURN(auto x, num(0));
    for (int i = 0; i < n_rows; ++i)
      r[i] = dt::date_trunc(kind, x[i], unit, off);
    return r;
  }
  if (fn == "to_date" || fn == "to_timestamp") {
    ASSIGN_OR_RETURN(const int off, zone_at(1));
    ASSIGN_OR_RETURN(auto x, num(0));
    for (int i = 0; i < n_rows; ++i)
      r[i] = fn == "to_date" ? dt::to_date(x[i], off)
                             : dt::to_timestamp(x[i], off);
    return r;
  }
  ASSIGN_OR_RETURN(auto x, num(0));
  if (fn == "last_day" || fn == "unix_seconds" || fn == "from_unix_seconds") {
    for (int i = 0; i < n_rows; ++i)
      r[i] = fn == "last_day"       ? dt::last_day(x[i])
             : fn == "unix_seconds" ? x[i] / 1000.0
                                    : dt::from_unix_seconds(x[i]);
    return r;
  }
  if (na < 2) return bad("too few arguments");
  ASSIGN_OR_RETURN(auto y, num(1));
  if (fn == "make_date") {
    if (na < 3) return bad("takes year, month and day");
    ASSIGN_OR_RETURN(auto z, num(2));
    for (int i = 0; i < n_rows; ++i) r[i] = dt::make_date(x[i], y[i], z[i]);
    return r;
  }
  for (int i = 0; i < n_rows; ++i) {
    if (is_nan_safe(x[i]) || is_nan_safe(y[i])) continue;
    r[i] = fn == "date_add"    ? x[i] + std::trunc(y[i])
           : fn == "date_diff" ? x[i] - y[i]
                               : dt::add_months(x[i], y[i]);
  }
  return r;
}

omle::rt::StatusOr<std::vector<double>> eval_apply(const ExprApply& apply,
                                                   const ValueStore& vs,
                                                   int n_rows) {
  // Numbers computed from strings: their length, and string (in)equality.
  {
    if (fn_base_of(apply.function) == "error_if" && apply.args.size() == 3)
      return eval_expr(*apply.args[2], vs, n_rows);
    if (date_fns().count(fn_base_of(apply.function)))
      return eval_date_fn(fn_base_of(apply.function), apply, vs, n_rows);
    const std::string fn = fn_base_of(apply.function);
    if ((fn == "length" || fn == "char_length") && apply.args.size() == 1 &&
        is_string_expr_impl(*apply.args[0], vs)) {
      ASSIGN_OR_RETURN(auto s,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      std::vector<double> r(n_rows);
      for (int i = 0; i < n_rows; ++i)
        r[i] = s.is_null(i)
                   ? std::numeric_limits<double>::quiet_NaN()
                   : static_cast<double>(code_point_offsets(s[i]).size() - 1);
      return r;
    }
    // regex_matches, like, find, starts_with, ends_with, contains: strings in,
    // a boolean (1 / 0) or a position out; null (NaN) where an input is null.
    // omle.functions 0.3: numbers of strings.
    if ((fn == "ascii" || fn == "octet_length") && apply.args.size() == 1) {
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());
      for (int i = 0; i < n_rows; ++i) {
        if (x.is_null(i)) continue;
        if (fn == "octet_length") {
          r[i] = static_cast<double>(x[i].size());
        } else {
          const auto cps = unicode::code_points(x[i]);
          r[i] = cps.empty() ? 0.0 : static_cast<double>(cps[0]);
        }
      }
      return r;
    }
    if (fn == "levenshtein" && apply.args.size() == 2) {
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      ASSIGN_OR_RETURN(auto y,
                       eval_string_expr_impl(*apply.args[1], vs, n_rows));
      std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());
      for (int i = 0; i < n_rows; ++i)
        if (!x.is_null(i) && !y.is_null(i))
          r[i] = static_cast<double>(levenshtein(unicode::code_points(x[i]),
                                                 unicode::code_points(y[i])));
      return r;
    }
    if ((fn == "regex_count" || fn == "regex_find") && apply.args.size() == 2) {
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      ASSIGN_OR_RETURN(auto re, literal_regex(apply, 1, fn));
      std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());
      for (int i = 0; i < n_rows; ++i) {
        if (x.is_null(i)) continue;
        const auto text = unicode::code_points(x[i]);
        if (fn == "regex_find") {
          regex::Match m;
          r[i] = re.search(text, 0, m) ? static_cast<double>(m.start()) : -1.0;
        } else {
          double count = 0;
          each_match(re, text, [&](const regex::Match&) { count += 1; });
          r[i] = count;
        }
      }
      return r;
    }
    static const std::unordered_set<std::string> kStringTests = {
        "regex_matches", "like",      "find",
        "starts_with",   "ends_with", "contains"};
    if (kStringTests.count(fn) && apply.args.size() >= 2) {
      const double kNaN = std::numeric_limits<double>::quiet_NaN();
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      std::vector<double> r(n_rows, kNaN);
      if (fn == "regex_matches") {
        ASSIGN_OR_RETURN(auto re, literal_regex(apply, 1, fn));
        regex::Match m;
        for (int i = 0; i < n_rows; ++i)
          if (!x.is_null(i))
            r[i] = re.search(unicode::code_points(x[i]), 0, m) ? 1.0 : 0.0;
        return r;
      }
      ASSIGN_OR_RETURN(auto y,
                       eval_string_expr_impl(*apply.args[1], vs, n_rows));
      std::vector<double> start(n_rows, 0.0);
      if (fn == "find") {
        if (apply.args.size() != 3)
          return omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                                  "omle: find takes x, search and start");
        ASSIGN_OR_RETURN(start, eval_expr(*apply.args[2], vs, n_rows));
      }
      for (int i = 0; i < n_rows; ++i) {
        if (x.is_null(i) || y.is_null(i) || is_nan_safe(start[i])) continue;
        const std::string& a = x[i];
        const std::string& b = y[i];
        if (fn == "like") {
          r[i] = like_match(unicode::code_points(a), unicode::code_points(b))
                     ? 1.0
                     : 0.0;
        } else if (fn == "starts_with") {
          r[i] = a.compare(0, b.size(), b) == 0 ? 1.0 : 0.0;
        } else if (fn == "ends_with") {
          r[i] = a.size() >= b.size() &&
                         a.compare(a.size() - b.size(), b.size(), b) == 0
                     ? 1.0
                     : 0.0;
        } else if (fn == "contains") {
          r[i] = a.find(b) != std::string::npos ? 1.0 : 0.0;
        } else {  // find: code-point positions
          const auto xs = unicode::code_points(a);
          const auto ys = unicode::code_points(b);
          const size_t from = start[i] < 0 ? 0 : static_cast<size_t>(start[i]);
          if (ys.empty()) {
            r[i] = static_cast<double>(std::min(from, xs.size()));
            continue;
          }
          r[i] = -1.0;
          if (from < xs.size()) {
            const auto it = std::search(xs.begin() + static_cast<long>(from),
                                        xs.end(), ys.begin(), ys.end());
            if (it != xs.end()) r[i] = static_cast<double>(it - xs.begin());
          }
        }
      }
      return r;
    }
    if ((fn == "equal" || fn == "not_equal") && apply.args.size() == 2 &&
        (is_string_expr_impl(*apply.args[0], vs) ||
         is_string_expr_impl(*apply.args[1], vs))) {
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      ASSIGN_OR_RETURN(auto y,
                       eval_string_expr_impl(*apply.args[1], vs, n_rows));
      std::vector<double> r(n_rows);
      for (int i = 0; i < n_rows; ++i)
        r[i] = x.is_null(i) || y.is_null(i)
                   ? std::numeric_limits<double>::quiet_NaN()  // null: missing
               : ((x[i] == y[i]) == (fn == "equal")) ? 1.0
                                                     : 0.0;
      return r;
    }
    // Ordering of strings: by code point, which UTF-8 byte order is.
    static const std::unordered_map<std::string, int> kOrder = {
        {"less_than", 0},    {"less", 0},    {"less_or_equal", 1},
        {"greater_than", 2}, {"greater", 2}, {"greater_or_equal", 3}};
    if (auto o = kOrder.find(fn); o != kOrder.end() && apply.args.size() == 2 &&
                                  is_string_expr_impl(*apply.args[0], vs) &&
                                  is_string_expr_impl(*apply.args[1], vs)) {
      ASSIGN_OR_RETURN(auto x,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      ASSIGN_OR_RETURN(auto y,
                       eval_string_expr_impl(*apply.args[1], vs, n_rows));
      std::vector<double> r(n_rows);
      for (int i = 0; i < n_rows; ++i) {
        if (x.is_null(i) || y.is_null(i)) {
          r[i] = std::numeric_limits<double>::quiet_NaN();
          continue;
        }
        const int c = x[i].compare(y[i]);
        const bool v = o->second == 0   ? c < 0
                       : o->second == 1 ? c <= 0
                       : o->second == 2 ? c > 0
                                        : c >= 0;
        r[i] = v ? 1.0 : 0.0;
      }
      return r;
    }
    // x in (s1, s2, ...): strings compared as strings, numbers as numbers.
    if ((fn == "in" || fn == "not_in") && apply.args.size() >= 2) {
      const bool want = fn == "in";
      std::vector<double> r(n_rows, want ? 0.0 : 1.0);
      if (is_string_expr_impl(*apply.args[0], vs)) {
        ASSIGN_OR_RETURN(auto x,
                         eval_string_expr_impl(*apply.args[0], vs, n_rows));
        for (size_t k = 1; k < apply.args.size(); ++k) {
          ASSIGN_OR_RETURN(auto m,
                           eval_string_expr_impl(*apply.args[k], vs, n_rows));
          for (int i = 0; i < n_rows; ++i)
            if (!m.is_null(i) && x[i] == m[i]) r[i] = want ? 1.0 : 0.0;
        }
        for (int i = 0; i < n_rows; ++i)
          if (x.is_null(i)) r[i] = std::numeric_limits<double>::quiet_NaN();
        return r;
      }
      ASSIGN_OR_RETURN(auto x, eval_expr(*apply.args[0], vs, n_rows));
      for (size_t k = 1; k < apply.args.size(); ++k) {
        ASSIGN_OR_RETURN(auto m, eval_expr(*apply.args[k], vs, n_rows));
        for (int i = 0; i < n_rows; ++i)
          if (x[i] == m[i]) r[i] = want ? 1.0 : 0.0;
      }
      for (int i = 0; i < n_rows; ++i)
        if (is_nan_safe(x[i])) r[i] = std::numeric_limits<double>::quiet_NaN();
      return r;
    }
    // cast to a numeric type: integer types truncate toward zero, FLOAT32
    // rounds, BOOL is non-zero; a string parses as a decimal number or is null.
    if (fn == "cast" && apply.args.size() == 2) {
      const std::string to = cast_target(apply);
      if (to.empty())
        return omle::rt::Status{omle::rt::ErrorCode::InvalidArgument,
                                "omle: cast needs a target type literal"};
      if (to == "STRING")
        return std::vector<double>(n_rows,
                                   std::numeric_limits<double>::quiet_NaN());
      std::vector<double> x(n_rows);
      if (is_string_expr_impl(*apply.args[0], vs)) {
        ASSIGN_OR_RETURN(auto sv,
                         eval_string_expr_impl(*apply.args[0], vs, n_rows));
        for (int i = 0; i < n_rows; ++i) {
          if (sv.is_null(i)) {
            x[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
          }
          x[i] = parse_decimal(trim_spaces(sv[i], true, true));
        }
      } else {
        ASSIGN_OR_RETURN(x, eval_expr(*apply.args[0], vs, n_rows));
      }
      for (auto& v : x) {
        if (is_nan_safe(v)) continue;
        if (to.rfind("INT", 0) == 0 || to.rfind("UINT", 0) == 0)
          v = std::trunc(v);
        else if (to == "FLOAT32")
          v = static_cast<double>(static_cast<float>(v));
        else if (to == "BOOL")
          v = v != 0.0 ? 1.0 : 0.0;
        else if (to != "FLOAT64" && to != "FLOAT16")
          return omle::rt::Status{omle::rt::ErrorCode::InvalidArgument,
                                  "omle: cast to " + to + " is not supported"};
      }
      return x;
    }
    // map_values(x, from1, to1, ..., [default]) with numeric values; x and
    // the keys compare as strings or as numbers. A null x gives null.
    if (fn == "map_values" && apply.args.size() >= 3) {
      const auto& a = apply.args;
      const size_t np = (a.size() - 1) / 2;
      const bool has_def = (a.size() - 1) % 2 == 1;
      const bool str_x = is_string_expr_impl(*a[0], vs);
      StrCol xs;
      std::vector<double> xn;
      if (str_x) {
        ASSIGN_OR_RETURN(xs, eval_string_expr_impl(*a[0], vs, n_rows));
      } else {
        ASSIGN_OR_RETURN(xn, eval_expr(*a[0], vs, n_rows));
      }
      const double kN = std::numeric_limits<double>::quiet_NaN();
      std::vector<double> out(n_rows, kN);
      std::vector<bool> done(n_rows, false);
      for (int i = 0; i < n_rows; ++i)
        if (str_x ? xs.is_null(i) : is_nan_safe(xn[i])) done[i] = true;
      for (size_t p = 0; p < np; ++p) {
        std::vector<bool> hit(n_rows, false);
        if (str_x) {
          ASSIGN_OR_RETURN(auto k,
                           eval_string_expr_impl(*a[1 + 2 * p], vs, n_rows));
          for (int i = 0; i < n_rows; ++i)
            hit[i] = !k.is_null(i) && xs[i] == k[i];
        } else {
          ASSIGN_OR_RETURN(auto k, eval_expr(*a[1 + 2 * p], vs, n_rows));
          for (int i = 0; i < n_rows; ++i) hit[i] = xn[i] == k[i];
        }
        ASSIGN_OR_RETURN(auto v, eval_expr(*a[2 + 2 * p], vs, n_rows));
        for (int i = 0; i < n_rows; ++i)
          if (!done[i] && hit[i]) {
            out[i] = v[i];
            done[i] = true;
          }
      }
      if (has_def) {
        ASSIGN_OR_RETURN(auto d, eval_expr(*a[a.size() - 1], vs, n_rows));
        for (int i = 0; i < n_rows; ++i)
          if (!done[i]) out[i] = d[i];
      }
      return out;
    }
    // is_missing and its kin of a string: whether it is null.
    if ((fn == "is_missing" || fn == "isnull" || fn == "is_not_missing") &&
        apply.args.size() == 1 && is_string_expr_impl(*apply.args[0], vs)) {
      ASSIGN_OR_RETURN(auto s,
                       eval_string_expr_impl(*apply.args[0], vs, n_rows));
      const bool want_missing = fn != "is_not_missing";
      std::vector<double> r(n_rows);
      for (int i = 0; i < n_rows; ++i)
        r[i] = (s.is_null(i) == want_missing) ? 1.0 : 0.0;
      return r;
    }
  }
  std::vector<std::vector<double>> args;
  args.reserve(apply.args.size());
  for (const auto& a : apply.args) {
    ASSIGN_OR_RETURN(auto col, eval_expr(*a, vs, n_rows));
    args.push_back(std::move(col));
  }

  // Strip namespace prefix (e.g. "omle.functions.log" → "log") first so
  // all special-case checks below work with either qualified or bare names.
  static const std::string ns_prefix = "omle.functions.";
  const auto& fn = apply.function;
  const std::string fn_base = (fn.size() > ns_prefix.size() &&
                               fn.substr(0, ns_prefix.size()) == ns_prefix)
                                  ? fn.substr(ns_prefix.size())
                                  : fn;

  if (fn_base == "if" && args.size() == 3) {
    // A null condition gives null.
    std::vector<double> r(n_rows);
    for (int i = 0; i < n_rows; ++i)
      r[i] = is_nan_safe(args[0][i]) ? args[0][i]
             : (args[0][i] != 0.0)   ? args[1][i]
                                     : args[2][i];
    return r;
  }
  if ((fn_base == "sum" || fn_base == "avg" || fn_base == "product") &&
      !args.empty()) {
    std::vector<double> r(n_rows, fn_base == "product" ? 1.0 : 0.0);
    for (const auto& col : args)
      for (int i = 0; i < n_rows; ++i)
        r[i] = fn_base == "product" ? r[i] * col[i] : r[i] + col[i];
    if (fn_base == "avg")
      for (auto& v : r) v /= static_cast<double>(args.size());
    return r;
  }
  // greatest / least (omle.functions 0.3): the largest / smallest argument
  // that is not null; null only when every one is.
  if ((fn_base == "greatest" || fn_base == "least") && !args.empty()) {
    const bool most = fn_base == "greatest";
    std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());
    for (const auto& col : args)
      for (int i = 0; i < n_rows; ++i) {
        const double v = col[i];
        if (is_nan_safe(v)) continue;
        if (is_nan_safe(r[i]) || (most ? v > r[i] : v < r[i])) r[i] = v;
      }
    return r;
  }
  if (fn_base == "coalesce") {
    std::vector<double> r(n_rows, std::numeric_limits<double>::quiet_NaN());
    for (int k = 0; k < (int)args.size(); ++k)
      for (int i = 0; i < n_rows; ++i)
        if (is_nan_safe(r[i]) && !is_nan_safe(args[k][i])) r[i] = args[k][i];
    return r;
  }
  if ((fn_base == "fill_missing" || fn_base == "replace_missing") &&
      args.size() == 2) {
    std::vector<double> r(n_rows);
    for (int i = 0; i < n_rows; ++i)
      r[i] = is_nan_safe(args[0][i]) ? args[1][i] : args[0][i];
    return r;
  }
  if (fn_base == "leaky_relu" && args.size() >= 1) {
    double alpha = args.size() >= 2 ? args[1][0] : 0.01;
    std::vector<double> r(n_rows);
    for (int i = 0; i < n_rows; ++i)
      r[i] = args[0][i] > 0.0f ? args[0][i] : alpha * args[0][i];
    return r;
  }
  // String functions: return NaN (string ops not supported in numeric expr
  // pipeline).
  static const std::unordered_set<std::string> string_fns = {
      "concat",         "lower",       "upper",
      "trim",           "ltrim",       "rtrim",
      "substring",      "substr",      "left",
      "right",          "length",      "char_length",
      "regexp_replace", "replace",     "split",
      "lpad",           "rpad",        "repeat",
      "initcap",        "format_date", "number_to_string",
      "translate",      "base64",      "unbase64",
      "decode",         "encode",      "format_string",
      "printf",         "nvl",         "nvl2",
  };
  if (string_fns.count(fn_base))
    return std::vector<double>(n_rows,
                               std::numeric_limits<double>::quiet_NaN());

  auto it = fn_table.find(fn_base);
  if (it != fn_table.end()) return it->second(args, n_rows);

  const UserFunctionMap* user_fns = UserFunctionContext::current();
  if (user_fns) {
    auto uit = user_fns->find(fn);
    if (uit != user_fns->end()) {
      const UserFunction& uf = uit->second;
      if (args.size() != uf.params.size())
        return omle::rt::Status{omle::rt::ErrorCode::InvalidArgument,
                                "function '" + fn + "' expects " +
                                    std::to_string(uf.params.size()) +
                                    " argument(s), got " +
                                    std::to_string(args.size())};
      ValueStore fn_vs = vs.child_scope(&vs);
      for (std::size_t p = 0; p < uf.params.size(); ++p) {
        Tensor col(n_rows, 1);
        col.set_doubles(std::move(args[p]));
        fn_vs.put(uf.params[p], std::move(col));
      }
      return eval_expr(*uf.body, fn_vs, n_rows);
    }
  }

  return omle::rt::Status{omle::rt::ErrorCode::UnknownOperator,
                          "unknown expression function '" + fn + "'"};
}

}  // anonymous namespace

// -----------------------------------------------------------------------
// Thread-local user function context
// -----------------------------------------------------------------------

namespace {
thread_local const UserFunctionMap* t_user_fns = nullptr;
}

UserFunctionContext::UserFunctionContext(const UserFunctionMap& map) noexcept
    : prev_(t_user_fns) {
  t_user_fns = &map;
}

UserFunctionContext::~UserFunctionContext() noexcept { t_user_fns = prev_; }

const UserFunctionMap* UserFunctionContext::current() noexcept {
  return t_user_fns;
}

// -----------------------------------------------------------------------
// Public implementation
// -----------------------------------------------------------------------

bool is_string_expr(const Expr& expr, const ValueStore& vs) {
  return is_string_expr_impl(expr, vs);
}

omle::rt::StatusOr<StrCol> eval_string_expr(const Expr& expr,
                                            const ValueStore& vs, int n_rows) {
  return eval_string_expr_impl(expr, vs, n_rows);
}

omle::rt::StatusOr<std::vector<double>> eval_expr(const Expr& expr,
                                                  const ValueStore& vs,
                                                  int n_rows) {
  return std::visit(
      [&](const auto& node) -> omle::rt::StatusOr<std::vector<double>> {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, ExprLiteral>) {
          return std::vector<double>(n_rows, node.value.as_double());
        } else if constexpr (std::is_same_v<T, ExprColumn>) {
          const auto& t = vs.get(node.name);
          if (t.is_string())
            return std::vector<double>(
                n_rows, std::numeric_limits<double>::quiet_NaN());
          std::vector<double> out(n_rows);
          for (int i = 0; i < n_rows; ++i) out[i] = t.get(i, 0);
          return out;
        } else {
          return eval_apply(node, vs, n_rows);
        }
      },
      expr.node);
}

omle::rt::StatusOr<std::vector<uint8_t>> eval_pred(const Pred& pred,
                                                   const ValueStore& vs,
                                                   int n_rows) {
  return std::visit(
      [&](const auto& node) -> omle::rt::StatusOr<std::vector<uint8_t>> {
        using T = std::decay_t<decltype(node)>;

        if constexpr (std::is_same_v<T, PredTrue>)
          return std::vector<uint8_t>(n_rows, 1);
        if constexpr (std::is_same_v<T, PredFalse>)
          return std::vector<uint8_t>(n_rows, 0);

        if constexpr (std::is_same_v<T, PredSimple>) {
          const auto& col = vs.get(node.column);
          const double thr = node.value.as_double();
          std::vector<uint8_t> r(n_rows);
          for (int i = 0; i < n_rows; ++i) {
            const double v = col.get(i, 0);
            if (node.op == SimpleOp::IsMissing) {
              r[i] = is_nan_safe(v) ? 1 : 0;
              continue;
            }
            if (node.op == SimpleOp::IsNotMissing) {
              r[i] = is_nan_safe(v) ? 0 : 1;
              continue;
            }
            if (is_nan_safe(v)) {
              r[i] = 0;
              continue;
            }
            switch (node.op) {
              case SimpleOp::LT:
                r[i] = v < thr ? 1 : 0;
                break;
              case SimpleOp::LE:
                r[i] = v <= thr ? 1 : 0;
                break;
              case SimpleOp::GT:
                r[i] = v > thr ? 1 : 0;
                break;
              case SimpleOp::GE:
                r[i] = v >= thr ? 1 : 0;
                break;
              case SimpleOp::EQ:
                r[i] = v == thr ? 1 : 0;
                break;
              case SimpleOp::NE:
                r[i] = v != thr ? 1 : 0;
                break;
              default:
                r[i] = 0;
            }
          }
          return r;
        }

        if constexpr (std::is_same_v<T, PredSet>) {
          const auto& col = vs.get(node.column);
          std::unordered_set<double> vset;
          for (const auto& sv : node.values) vset.insert(sv.as_double());
          std::vector<uint8_t> r(n_rows);
          for (int i = 0; i < n_rows; ++i) {
            bool found = vset.count(col.get(i, 0)) > 0;
            r[i] = ((node.op == SetOp::In) ? found : !found) ? 1 : 0;
          }
          return r;
        }

        if constexpr (std::is_same_v<T, PredCompound>) {
          if (node.children.empty()) return std::vector<uint8_t>(n_rows, 0);

          ASSIGN_OR_RETURN(std::vector<uint8_t> r,
                           eval_pred(*node.children[0], vs, n_rows));

          for (std::size_t k = 1; k < node.children.size(); ++k) {
            ASSIGN_OR_RETURN(std::vector<uint8_t> rk,
                             eval_pred(*node.children[k], vs, n_rows));
            switch (node.op) {
              case BoolOp::And:
                for (int i = 0; i < n_rows; ++i) r[i] = r[i] & rk[i];
                break;
              case BoolOp::Or:
                for (int i = 0; i < n_rows; ++i) r[i] = r[i] | rk[i];
                break;
              case BoolOp::Xor:
                for (int i = 0; i < n_rows; ++i) r[i] = r[i] ^ rk[i];
                break;
              case BoolOp::Surrogate:
                for (int i = 0; i < n_rows; ++i)
                  if (!r[i]) r[i] = rk[i];
                break;
            }
          }
          return r;
        }

        return std::vector<uint8_t>(n_rows, 0);
      },
      pred.node);
}

namespace {

// The calls whose operands are numbers: arithmetic, math, comparisons and
// the distribution functions. A literal in any other call (cast's target,
// map_values' keys and values, if's branches) sets no precision.
bool numeric_call(const std::string& fn) {
  static const std::unordered_set<std::string> fns = {
      "add",           "sub",          "mul",
      "div",           "floordiv",     "mod",
      "neg",           "abs",          "sum",
      "avg",           "product",      "pow",
      "sqrt",          "exp",          "log",
      "log2",          "log10",        "ln1p",
      "sin",           "cos",          "tan",
      "asin",          "acos",         "atan",
      "atan2",         "asinh",        "acosh",
      "atanh",         "cbrt",         "sinh",
      "cosh",          "tanh",         "expm1",
      "hypot",         "round",        "rint",
      "floor",         "ceil",         "sign",
      "threshold",     "min",          "max",
      "greatest",      "least",        "clip",
      "equal",         "not_equal",    "less_than",
      "less_or_equal", "greater_than", "greater_or_equal",
      "erf",           "stdNormalPDF", "stdNormalCDF",
      "stdNormalIDF",  "normalPDF",    "normalCDF",
      "normalIDF"};
  return fns.count(fn) > 0;
}

bool boolean_call(const std::string& fn) {
  static const std::unordered_set<std::string> fns = {
      "equal",         "not_equal",    "less_than",
      "less_or_equal", "greater_than", "greater_or_equal",
      "threshold",     "and",          "or",
      "xor",           "not",          "in",
      "not_in",        "is_missing",   "isnull",
      "is_not_missing"};
  return fns.count(fn) > 0;
}

}  // namespace

int literal_width(const std::string& function,
                  const std::vector<ExprPtr>& args) {
  if (!numeric_call(fn_base_of(function))) return 0;
  int w = 0;
  for (const auto& a : args) {
    const auto* lit = std::get_if<ExprLiteral>(&a->node);
    if (!lit) continue;
    if (lit->value.kind == ScalarVal::Kind::Double)
      w = 64;
    else if (lit->value.kind == ScalarVal::Kind::Float && w == 0)
      w = 32;
  }
  return w;
}

int expr_width(const Expr& expr, const ValueStore& vs) {
  return std::visit(
      [&](const auto& node) -> int {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ExprLiteral>) {
          if (node.value.kind == ScalarVal::Kind::Double) return 64;
          if (node.value.kind == ScalarVal::Kind::Float) return 32;
          return 0;
        } else if constexpr (std::is_same_v<T, ExprColumn>) {
          if (!vs.has(node.name)) return 0;
          const auto& t = vs.get(node.name);
          if (t.is_string()) return 0;
          return t.dtype == omle::rt::DataType::Float32 ? 32 : 64;
        } else {
          const std::string fn = fn_base_of(node.function);
          if (boolean_call(fn)) return 0;
          if (fn == "cast") {
            const std::string to = cast_target(node);
            if (to == "FLOAT32") return 32;
            return to == "STRING" ? 0 : 64;
          }
          const int lw = literal_width(node.function, node.args);
          if (lw) return lw;
          // map_values: the keys (arguments 1, 3, ...) are not results.
          int w = 0;
          for (std::size_t k = 0; k < node.args.size(); ++k) {
            if (fn == "map_values" && k % 2 == 1 && k + 1 < node.args.size())
              continue;
            if (fn == "if" && k == 0) continue;
            const int aw = expr_width(*node.args[k], vs);
            w = std::max(w, aw);
          }
          return w;
        }
      },
      expr.node);
}

char temporal_kind(const Expr& expr, const ValueStore& vs) {
  return temporal_kind_impl(expr, vs);
}

// ── Row errors (the spec's README, Row Errors) ──────────────────────────────

bool expr_may_raise(const Expr& expr, const ValueStore& vs) {
  return std::visit(
      [&](const auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ExprColumn>) {
          return vs.row_errors(node.name) != nullptr;
        } else if constexpr (std::is_same_v<T, ExprApply>) {
          if (fn_base_of(node.function) == "error_if") return true;
          for (const auto& a : node.args)
            if (expr_may_raise(*a, vs)) return true;
          return false;
        } else {
          return false;
        }
      },
      expr.node);
}

namespace {

// Whether each row of an argument is null: NaN, or a null string.
omle::rt::StatusOr<std::vector<bool>> null_rows(const Expr& e,
                                                const ValueStore& vs,
                                                int n_rows) {
  std::vector<bool> out(n_rows);
  if (is_string_expr_impl(e, vs)) {
    ASSIGN_OR_RETURN(auto s, eval_string_expr_impl(e, vs, n_rows));
    for (int i = 0; i < n_rows; ++i) out[i] = s.is_null(i);
  } else {
    ASSIGN_OR_RETURN(auto v, eval_expr(e, vs, n_rows));
    for (int i = 0; i < n_rows; ++i) out[i] = is_nan_safe(v[i]);
  }
  return out;
}

}  // namespace

omle::rt::StatusOr<ValueStore::RowErrors> expr_row_errors(const Expr& expr,
                                                          const ValueStore& vs,
                                                          int n_rows) {
  using RowErrors = ValueStore::RowErrors;
  if (!expr_may_raise(expr, vs)) return RowErrors{};
  if (const auto* col = std::get_if<ExprColumn>(&expr.node)) {
    const auto* e = vs.row_errors(col->name);
    return e ? *e : RowErrors{};
  }
  const auto* app = std::get_if<ExprApply>(&expr.node);
  if (!app) return RowErrors{};
  const std::string fn = fn_base_of(app->function);
  const auto& a = app->args;
  const auto truth = [&](size_t k) { return eval_expr(*a[k], vs, n_rows); };

  if (fn == "error_if" && a.size() == 3) {
    // The condition's own errors first; then its true rows, with the message;
    // then x's.
    ASSIGN_OR_RETURN(RowErrors out, expr_row_errors(*a[0], vs, n_rows));
    const std::string* msg = literal_string(*a[1]);
    ASSIGN_OR_RETURN(auto c, truth(0));
    for (int i = 0; i < n_rows; ++i)
      if (!out.count(i) && !is_nan_safe(c[i]) && c[i] != 0.0)
        out.emplace(i, ValueStore::RowErrorInfo{
                           "", msg ? *msg : std::string("error_if")});
    ASSIGN_OR_RETURN(auto ex, expr_row_errors(*a[2], vs, n_rows));
    for (auto& [r, info] : ex) out.emplace(r, std::move(info));
    return out;
  }
  if (fn == "if" && a.size() == 3) {
    // The condition, then only the branch the row takes (a null condition
    // takes neither).
    ASSIGN_OR_RETURN(RowErrors out, expr_row_errors(*a[0], vs, n_rows));
    ASSIGN_OR_RETURN(auto et, expr_row_errors(*a[1], vs, n_rows));
    ASSIGN_OR_RETURN(auto ef, expr_row_errors(*a[2], vs, n_rows));
    if (et.empty() && ef.empty()) return out;
    ASSIGN_OR_RETURN(auto c, truth(0));
    for (auto& [r, info] : et)
      if (!is_nan_safe(c[r]) && c[r] != 0.0) out.emplace(r, info);
    for (auto& [r, info] : ef)
      if (!is_nan_safe(c[r]) && c[r] == 0.0) out.emplace(r, info);
    return out;
  }
  if (fn == "coalesce") {
    // The arguments in order, up to the first that is not null.
    std::vector<RowErrors> errs(a.size());
    std::vector<std::vector<bool>> nulls(a.size());
    for (size_t k = 0; k < a.size(); ++k) {
      ASSIGN_OR_RETURN(errs[k], expr_row_errors(*a[k], vs, n_rows));
      ASSIGN_OR_RETURN(nulls[k], null_rows(*a[k], vs, n_rows));
    }
    RowErrors out;
    for (int i = 0; i < n_rows; ++i)
      for (size_t k = 0; k < a.size(); ++k) {
        auto it = errs[k].find(i);
        if (it != errs[k].end()) {
          out.emplace(i, it->second);
          break;
        }
        if (!nulls[k][i]) break;
      }
    return out;
  }
  // Every other function looks at all its arguments: the first in error.
  RowErrors out;
  for (const auto& arg : a) {
    ASSIGN_OR_RETURN(auto e, expr_row_errors(*arg, vs, n_rows));
    for (auto& [r, info] : e) out.emplace(r, std::move(info));
  }
  return out;
}

}  // namespace omle::rt::impl
