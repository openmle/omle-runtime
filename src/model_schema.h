#ifndef OMLE_MODEL_SCHEMA_H_
#define OMLE_MODEL_SCHEMA_H_

#include <limits>
#include <unordered_set>
#include <vector>

#include "graph_node.h"
#include "runtime_tensor.h"

namespace omle::rt::impl {

// -----------------------------------------------------------------------
// Per-feature preprocessing policies (mirror proto Feature enums)
// -----------------------------------------------------------------------

enum class MissingPolicy : uint8_t {
  Propagate,  // NaN stays NaN downstream
  AsValue,    // replace with missing_replacement
  AsInvalid,  // re-route through invalid_policy
};

enum class InvalidPolicy : uint8_t {
  ReturnInvalid,  // output NaN
  AsIs,           // keep the raw value
  AsMissing,      // output NaN
  AsValue,        // replace with invalid_replacement
};

enum class OutlierPolicy : uint8_t {
  AsIs,       // keep the outlier value
  AsMissing,  // output NaN
  AsExtreme,  // clamp to nearest declared interval boundary
};

// -----------------------------------------------------------------------
// Compiled domain
// -----------------------------------------------------------------------

struct CompiledInterval {
  double left = -std::numeric_limits<double>::infinity();
  double right = std::numeric_limits<double>::infinity();
  bool left_open = true;
  bool right_open = true;

  bool contains(double v) const noexcept {
    if (left_open ? v <= left : v < left) return false;
    if (right_open ? v >= right : v > right) return false;
    return true;
  }

  // Nearest point strictly inside (or on the boundary of) this interval.
  double clamp_to(double v) const noexcept {
    double lo = left_open ? std::nextafter(
                                left, std::numeric_limits<double>::infinity())
                          : left;
    double hi =
        right_open
            ? std::nextafter(right, -std::numeric_limits<double>::infinity())
            : right;
    if (lo > hi) return (lo + hi) * 0.5f;
    return v < lo ? lo : (v > hi ? hi : v);
  }
};

struct CompiledDomain {
  enum class Kind : uint8_t { None, Continuous, Discrete } kind = Kind::None;

  // Continuous: declared allowed intervals (OR-ed; value must fall in at least
  // one).
  std::vector<CompiledInterval> intervals;

  // Discrete: sets keyed by their declared ValueProperty, compared in double
  // (a float key would merge distinct float64 values and large integers).
  std::unordered_set<double>
      valid_set;  // VALID entries (non-empty ⇒ closed-world)
  std::unordered_set<double> invalid_set;  // INVALID entries
  std::unordered_set<double> missing_set;  // MISSING entries (treated like NaN)
  // The same for a STRING feature.
  std::unordered_set<std::string> valid_str, invalid_str, missing_str;
};

// -----------------------------------------------------------------------
// One compiled logical feature
// -----------------------------------------------------------------------

struct SchemaFeature {
  std::string name;    // logical name published to ValueStore
  std::string source;  // source input name in ValueStore
  int col = 0;         // column index within source tensor

  MissingPolicy missing_policy = MissingPolicy::Propagate;
  double missing_replacement = 0.0;
  std::string missing_replacement_str;  // a STRING feature's
  InvalidPolicy invalid_policy = InvalidPolicy::ReturnInvalid;
  double invalid_replacement = 0.0;
  std::string invalid_replacement_str;
  OutlierPolicy outlier_policy = OutlierPolicy::AsIs;

  CompiledDomain domain;
};

// -----------------------------------------------------------------------
// Schema node: runs before all graph nodes; binds logical features
// -----------------------------------------------------------------------

class ModelSchemaNode final : public GraphNode {
 public:
  std::vector<SchemaFeature> features;

  // When true: emit one [n_rows, n_features] tensor under batch_key instead of
  // n_features individual [n_rows, 1] tensors. Enabled when all features share
  // the same source and are in sequential column order (col == feature index).
  bool batch_mode = false;
  std::string batch_key;

  // The features grouped by source input, with whether a group changes no
  // value and its column range. prepare() computes them once (the loader
  // calls it); execute() groups the features itself when it was not called.
  // Grouping on every call compared 784 source names several times over for
  // an MNIST input whose one ranged feature changes nothing: 4.7 us of a
  // one-row prediction that otherwise takes 2.
  struct SourceGroup {
    std::string source;
    std::vector<int> idx;
    bool all_noop = true;
    int min_col = 0, max_col = -1;
  };
  std::vector<SourceGroup> groups;
  void prepare();

  // Reads each feature from its source column and applies its policies and
  // type, writing it under its name; a matrix source is also replaced, under
  // its own name, by its processed value (columns without a feature
  // unchanged). In batch mode that processed source is the only output.
  omle::rt::Status execute(ValueStore& vs, int n_rows) const override;
};

}  // namespace omle::rt::impl

#endif  // OMLE_MODEL_SCHEMA_H_
