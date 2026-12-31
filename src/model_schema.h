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
  // The input's name for the feature of an [N] input, whose processed value
  // is published under it; for a matrix input, the column's name, which is a
  // field of the input and not a value of its own.
  std::string name;
  std::string source;   // source input name in ValueStore
  int col = 0;          // column index within source tensor
  bool matrix = false;  // its input is declared [N, D]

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

  // Applies each feature's policies to its source column. An [N] input is
  // replaced, under its name, by its processed value; a matrix input too, its
  // columns without a feature unchanged. Feature names are not values: a
  // matrix's columns are read through field references.
  omle::rt::Status execute(ValueStore& vs, int n_rows) const override;
};

}  // namespace omle::rt::impl

#endif  // OMLE_MODEL_SCHEMA_H_
