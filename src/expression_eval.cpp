#include "expression_eval.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "math_utils.h"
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
      "concat", "lower",     "upper",  "trim",    "ltrim",
      "rtrim",  "substring", "substr", "replace",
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
          return R(
              omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                               "omle: '" + fn + "' does not produce a string"));
        }
      },
      expr.node);
}

omle::rt::StatusOr<std::vector<double>> eval_apply(const ExprApply& apply,
                                                   const ValueStore& vs,
                                                   int n_rows) {
  // Numbers computed from strings: their length, and string (in)equality.
  {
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
          const std::string t = trim_spaces(sv[i], true, true);
          // A decimal number, the whole string, in the C locale.
          std::istringstream in(t);
          in.imbue(std::locale::classic());
          double v = 0.0;
          in >> v;
          x[i] = (t.empty() || in.fail() || !in.eof())
                     ? std::numeric_limits<double>::quiet_NaN()
                     : v;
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
      "concat",    "lower",         "upper",          "trim",     "ltrim",
      "rtrim",     "substring",     "substr",         "left",     "right",
      "length",    "char_length",   "regexp_replace", "replace",  "split",
      "lpad",      "rpad",          "repeat",         "reverse",  "initcap",
      "translate", "ascii",         "base64",         "unbase64", "decode",
      "encode",    "format_string", "printf",         "nvl",      "nvl2",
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
      "add",       "sub",           "mul",          "div",
      "floordiv",  "mod",           "neg",          "abs",
      "sum",       "avg",           "product",      "pow",
      "sqrt",      "exp",           "log",          "log2",
      "log10",     "ln1p",          "sin",          "cos",
      "tan",       "asin",          "acos",         "atan",
      "sinh",      "cosh",          "tanh",         "expm1",
      "hypot",     "round",         "rint",         "floor",
      "ceil",      "sign",          "threshold",    "min",
      "max",       "clip",          "equal",        "not_equal",
      "less_than", "less_or_equal", "greater_than", "greater_or_equal",
      "erf",       "stdNormalPDF",  "stdNormalCDF", "stdNormalIDF",
      "normalPDF", "normalCDF",     "normalIDF"};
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

}  // namespace omle::rt::impl
