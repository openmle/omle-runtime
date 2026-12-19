#include "model_schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "math_utils.h"

namespace omle::rt::impl {

namespace {

static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Returns true iff v falls within at least one declared interval.
static bool in_any_interval(const CompiledDomain& dom, double v) noexcept {
  for (const auto& iv : dom.intervals)
    if (iv.contains(v)) return true;
  return false;
}

// Nearest boundary value across all intervals.
static double clamp_to_extreme(const CompiledDomain& dom, double v) noexcept {
  double best = kNaN;
  double best_dist = std::numeric_limits<double>::infinity();
  for (const auto& iv : dom.intervals) {
    double c = iv.clamp_to(v);
    double d = std::abs(c - v);
    if (d < best_dist) {
      best_dist = d;
      best = c;
    }
  }
  return best;
}

// The missing and invalid policies, numeric and string alike. A missing or
// invalid result is `missing` (NaN, or a null string).
// INVALID_AS_MISSING and OUTLIER_AS_MISSING continue with the missing policy,
// so its replacement applies; a value MISSING_AS_INVALID sent here that would
// go back is missing.
template <typename V>
struct Policies {
  const SchemaFeature& f;
  V missing, missing_replacement, invalid_replacement;

  V on_missing(const V& raw, bool from_invalid) const {
    switch (f.missing_policy) {
      case MissingPolicy::Propagate:
        return missing;
      case MissingPolicy::AsValue:
        return missing_replacement;
      case MissingPolicy::AsInvalid:
        return from_invalid ? missing : on_invalid(raw, true);
    }
    return missing;
  }

  V on_invalid(const V& raw, bool from_missing) const {
    switch (f.invalid_policy) {
      case InvalidPolicy::AsIs:
        return raw;
      case InvalidPolicy::AsValue:
        return invalid_replacement;
      case InvalidPolicy::ReturnInvalid:
        return missing;
      case InvalidPolicy::AsMissing:
        return from_missing ? missing : on_missing(raw, true);
    }
    return missing;
  }
};

static double apply_schema(const SchemaFeature& f, double raw) {
  const auto& dom = f.domain;
  const Policies<double> p{f, kNaN, f.missing_replacement,
                           f.invalid_replacement};

  // ── 1. Missing ────────────────────────────────────────────────────────
  if (std::isnan(raw) || (dom.kind == CompiledDomain::Kind::Discrete &&
                          dom.missing_set.count(raw) > 0))
    return p.on_missing(raw, false);

  // ── 2. Invalid: listed as such, or outside a closed VALID list ────────
  if (dom.kind == CompiledDomain::Kind::Discrete) {
    const bool in_invalid = dom.invalid_set.count(raw) > 0;
    const bool in_valid = dom.valid_set.empty() || dom.valid_set.count(raw) > 0;
    if (in_invalid || !in_valid) return p.on_invalid(raw, false);
  }

  // ── 3. Outlier: outside every declared interval ───────────────────────
  if (dom.kind == CompiledDomain::Kind::Continuous && !dom.intervals.empty() &&
      !in_any_interval(dom, raw)) {
    switch (f.outlier_policy) {
      case OutlierPolicy::AsIs:
        return raw;
      case OutlierPolicy::AsMissing:
        return p.on_missing(raw, false);
      case OutlierPolicy::AsExtreme:
        return clamp_to_extreme(dom, raw);
    }
  }
  return raw;
}

// A STRING value: its text, or null (missing). An empty string is an
// ordinary value.
struct StrVal {
  std::string s;
  bool null = false;
};

// Missing: null, or a value the domain marks MISSING. A missing or invalid
// result (MISSING_PROPAGATE, INVALID_RETURN_INVALID) is null.
static StrVal apply_schema(const SchemaFeature& f, const StrVal& raw) {
  const auto& dom = f.domain;
  const Policies<StrVal> p{f, StrVal{std::string(), true},
                           StrVal{f.missing_replacement_str, false},
                           StrVal{f.invalid_replacement_str, false}};
  if (raw.null || dom.missing_str.count(raw.s) > 0)
    return p.on_missing(raw, false);
  const bool in_invalid = dom.invalid_str.count(raw.s) > 0;
  const bool in_valid = dom.valid_str.empty() || dom.valid_str.count(raw.s) > 0;
  if (in_invalid || !in_valid) return p.on_invalid(raw, false);
  return raw;
}

// A processed value keeps the input's type (and so its width).
static double processed(const SchemaFeature& f, const Tensor& src, int r) {
  return apply_schema(f, src.get(r, f.col));
}

}  // anonymous namespace

omle::rt::Status ModelSchemaNode::execute(ValueStore& vs, int n_rows) const {
  // Features grouped by source, in the order of their first appearance.
  std::vector<std::string> sources;
  for (const auto& f : features)
    if (std::find(sources.begin(), sources.end(), f.source) == sources.end())
      sources.push_back(f.source);

  for (const auto& source : sources) {
    const Tensor& src = vs.get(source);
    // A matrix source is replaced by its processed value; an [N] one is the
    // value of its one feature, which is named after it.
    const bool matrix = src.n_cols > 1;
    std::vector<std::pair<std::string, Tensor>> outs;
    Tensor whole;
    if (matrix) {
      whole = src.is_string() ? Tensor::strings(n_rows, src.n_cols)
                              : omle::rt::Tensor::dense(
                                    src.dtype == omle::rt::DataType::Float64
                                        ? omle::rt::DataType::Float64
                                        : omle::rt::DataType::Float32,
                                    n_rows, src.n_cols);
      for (int r = 0; r < n_rows; ++r)
        for (int c = 0; c < src.n_cols; ++c) {
          if (src.is_string()) {
            whole.str_at(r, c) = src.str_at(r, c);
            if (src.str_is_null(r, c)) whole.set_str_null(r, c);
          } else if (whole.dtype == omle::rt::DataType::Float64)
            whole.f64_at(r, c) = src.get(r, c);
          else
            whole.at(r, c) = static_cast<float>(src.get(r, c));
        }
    }
    for (const auto& f : features) {
      if (f.source != source) continue;
      // A feature past the input's columns would read outside the tensor.
      if (f.col < 0 || f.col >= std::max(src.n_cols, 1))
        return {omle::rt::ErrorCode::InvalidArgument,
                "input feature '" + f.name + "' is column " +
                    std::to_string(f.col) + " of '" + source + "', which has " +
                    std::to_string(src.n_cols) + " columns"};
      Tensor col;
      if (src.is_string()) {
        col = Tensor::strings(n_rows, 1);
        for (int r = 0; r < n_rows; ++r) {
          const StrVal v = apply_schema(
              f, StrVal{src.str_at(r, f.col), src.str_is_null(r, f.col)});
          col.str_at(r, 0) = v.s;
          if (v.null) col.set_str_null(r, 0);
          if (matrix) {
            whole.str_at(r, f.col) = v.s;
            whole.set_str_null(r, f.col, v.null);
          }
        }
      } else if (src.dtype == omle::rt::DataType::Float64) {
        col = omle::rt::Tensor::dense(omle::rt::DataType::Float64, n_rows, 1);
        for (int r = 0; r < n_rows; ++r)
          col.f64_at(r, 0) = processed(f, src, r);
      } else {
        col = Tensor(n_rows, 1);
        for (int r = 0; r < n_rows; ++r)
          col.at(r, 0) = static_cast<float>(processed(f, src, r));
      }
      if (matrix && !src.is_string())
        for (int r = 0; r < n_rows; ++r) {
          if (whole.dtype == omle::rt::DataType::Float64)
            whole.f64_at(r, f.col) = col.get(r, 0);
          else
            whole.at(r, f.col) = static_cast<float>(col.get(r, 0));
        }
      // In batch mode the consumers read the processed source instead.
      if (!(batch_mode && matrix)) outs.emplace_back(f.name, std::move(col));
    }
    for (auto& [name, t] : outs) vs.put(name, std::move(t));
    if (matrix) vs.put(source, std::move(whole));
  }
  return {};
}

}  // namespace omle::rt::impl
