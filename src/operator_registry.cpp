#include "operator_registry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "expression_eval.h"
#include "math_utils.h"
#include "omle/status.h"
#include "shortest_double.h"
#include "status_macros.h"
#include "unicode_text.h"
#include "width_dispatch.h"

namespace omle::rt::impl {

OperatorRegistry& OperatorRegistry::instance() {
  static OperatorRegistry inst;
  return inst;
}

void OperatorRegistry::reg(const std::string& domain, const std::string& op,
                           OperatorFn fn) {
  table_[domain + "/" + op] = std::move(fn);
}

const OperatorFn* OperatorRegistry::find(const std::string& domain,
                                         const std::string& op) const {
  auto it = table_.find(domain + "/" + op);
  return (it != table_.end()) ? &it->second : nullptr;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static int attr_i(const AttributeMap& attrs, const std::string& key,
                  int def = 0) {
  auto it = attrs.find(key);
  if (it == attrs.end()) return def;
  if (it->second.kind == AttrVal::Kind::Int)
    return static_cast<int>(it->second.i);
  if (it->second.kind == AttrVal::Kind::Float)
    return static_cast<int>(it->second.f);
  if (it->second.kind == AttrVal::Kind::Ints && !it->second.ints.empty())
    return static_cast<int>(it->second.ints[0]);
  return def;
}

static std::string attr_s(const AttributeMap& attrs, const std::string& key,
                          const std::string& def = {}) {
  auto it = attrs.find(key);
  if (it == attrs.end()) return def;
  if (it->second.kind == AttrVal::Kind::String) return it->second.s;
  return def;
}

static bool attr_b(const AttributeMap& attrs, const std::string& key,
                   bool def = false) {
  auto it = attrs.find(key);
  if (it == attrs.end()) return def;
  if (it->second.kind == AttrVal::Kind::Bool) return it->second.b;
  if (it->second.kind == AttrVal::Kind::Int) return it->second.i != 0;
  return def;
}

static const Tensor* resolve_t_exact(const ValueStore& vs,
                                     const AttributeMap& attrs,
                                     const char* aname);

// Resolve a tensor_ref: the slot's input when one is bound, else the named
// constant at its declared width. A FLOAT64 constant is stored twice by the
// loader, narrowed to float32 under its own name and whole under a suffix;
// this returns the whole one. The spec forbids reading a FLOAT64 constant at
// lower precision, and every kernel reads constants through get() or
// view_w(), which take either width. (Kernels used to get the float32 copy,
// which put MinMaxScaler, PowerTransformer, QuantileTransformer and others
// about 1e-7 away from the framework.)
static const Tensor* resolve_t(const ValueStore& vs,
                               const std::vector<std::string>& in, size_t slot,
                               const AttributeMap& attrs, const char* aname) {
  if (slot < in.size() && vs.has(in[slot])) return &vs.get(in[slot]);
  if (const Tensor* x = resolve_t_exact(vs, attrs, aname)) return x;
  const auto& tn = attr_tensor(attrs, aname);
  return (!tn.empty() && vs.has(tn)) ? &vs.get(tn) : nullptr;
}

// The whole FLOAT64 copy of a named constant, or null when it has none.
static const Tensor* resolve_t_exact(const ValueStore& vs,
                                     const AttributeMap& attrs,
                                     const char* aname) {
  const auto& tn = attr_tensor(attrs, aname);
  if (tn.empty()) return nullptr;
  const std::string exact = tn + "\001f64";
  return vs.has(exact) ? &vs.get(exact) : nullptr;
}

// Resolve a tensor_ref, the named constant's whole FLOAT64 copy taking
// precedence even over a bound slot.
static const Tensor* resolve_t64(const ValueStore& vs,
                                 const std::vector<std::string>& in,
                                 size_t slot, const AttributeMap& attrs,
                                 const char* aname) {
  if (const Tensor* x = resolve_t_exact(vs, attrs, aname)) return x;
  return resolve_t(vs, in, slot, attrs, aname);
}

// Flat, dtype-generic element read for 1-D parameter vectors, whose stored
// shape is [1, n] or [n, 1] depending on the producer. Going through get()
// with the index decomposed against the real n_cols keeps both shapes -- and
// the sparse and scalar kinds -- reading correctly.
static inline double flat_get(const Tensor& t, int i) {
  const int nc = t.n_cols > 0 ? t.n_cols : 1;
  return t.get(i / nc, i % nc);
}

static inline double flat_get_or(const Tensor* t, int i, double def) {
  return t ? flat_get(*t, i) : def;
}

// The key a categorical value is matched by: the string itself, or a number's
// shortest round-trip decimal form (1 for 1.0, 2.5), so a numeric input meets
// labels stored as strings ("1") as well as numeric ones.
static std::string number_key(double v) { return shortest_double(v); }
static std::string cell_key(const Tensor& t, int i) {
  if (t.is_string()) return t.str_data()[i];
  return number_key(flat_get(t, i));
}
static bool cell_missing(const Tensor& t, int i) {
  if (t.is_string()) return t.str_is_null(i / t.n_cols, i % t.n_cols);
  return std::isnan(flat_get(t, i));
}

// Whether a string input cell is null (missing): input f's row r in the
// per-column layout, or column f of the single wide input.
// The logical columns of an operator's inputs, in order: one per [N] input,
// every column of an [N, D] input. Logical column f is column c[f] of t[f].
struct LogicalCols {
  std::vector<const Tensor*> t;
  std::vector<int> c;
  LogicalCols(const ValueStore& vs, const std::vector<std::string>& in) {
    for (const auto& name : in) {
      const Tensor& x = vs.get(name);
      for (int k = 0; k < std::max(x.n_cols, 1); ++k) {
        t.push_back(&x);
        c.push_back(k);
      }
    }
  }
  int size() const { return static_cast<int>(t.size()); }
  bool is_string(int f) const { return t[f]->is_string(); }
  const std::string& str(int r, int f) const { return t[f]->str_at(r, c[f]); }
  bool null(int r, int f) const { return t[f]->str_is_null(r, c[f]); }
  double num(int r, int f) const { return t[f]->get(r, c[f]); }
};

// STRING logical columns side by side, or the ones `pick` lists, nulls kept.
static omle::rt::StatusOr<Tensor> gather_strings(
    const ValueStore& vs, const std::vector<std::string>& in, int n_rows,
    const std::vector<int>* pick, const char* op) {
  for (const auto& name : in)
    if (!vs.get(name).is_string())
      return {omle::rt::ErrorCode::InvalidArgument,
              std::string("omle.core/") + op +
                  ": its inputs must all be strings or all numeric"};
  const LogicalCols lc(vs, in);
  std::vector<int> all;
  if (!pick) {
    for (int f = 0; f < lc.size(); ++f) all.push_back(f);
    pick = &all;
  }
  for (int f : *pick)
    if (f < 0 || f >= lc.size())
      return {omle::rt::ErrorCode::InvalidArgument,
              std::string("omle.core/") + op + ": slot " + std::to_string(f) +
                  " is out of range"};
  const int w = static_cast<int>(pick->size());
  Tensor res = Tensor::strings(n_rows, w);
  for (int r = 0; r < n_rows; ++r)
    for (int j = 0; j < w; ++j) {
      const int f = (*pick)[j];
      res.str_at(r, j) = lc.str(r, f);
      if (lc.null(r, f)) res.set_str_null(r, j);
    }
  return res;
}

// Whether entry k of a string category table matches a cell (its text, null
// or not). A null matches only a null category -- how a framework that learns
// missing as a category records it -- and is otherwise a value the encoder
// does not know; "" is an ordinary category.
static bool cat_matches(const Tensor& cats, int k, const std::string& x,
                        bool null) {
  if (cats.str_is_null(0, k)) return null;
  return !null && cats.str_at(0, k) == x;
}

// A tensor-like attribute's values as label keys (see cell_key): inline
// strings, ints or floats, or a tensor (or the input in the given slot).
static bool attr_keys(const ValueStore& vs, const std::vector<std::string>& in,
                      size_t slot, const AttributeMap& attrs, const char* name,
                      std::vector<std::string>& keys) {
  keys.clear();
  auto it = attrs.find(name);
  if (it != attrs.end()) {
    const AttrVal& a = it->second;
    if (a.kind == AttrVal::Kind::Strings) {
      keys = a.strings;
      return true;
    }
    if (a.kind == AttrVal::Kind::Ints) {
      for (auto x : a.ints) keys.push_back(number_key(static_cast<double>(x)));
      return true;
    }
    if (a.kind == AttrVal::Kind::Floats) {
      for (auto x : a.floats) keys.push_back(number_key(x));
      return true;
    }
  }
  const Tensor* t = resolve_t64(vs, in, slot, attrs, name);
  if (!t) return false;
  for (int i = 0, n = static_cast<int>(t->numel()); i < n; ++i)
    keys.push_back(cell_key(*t, i));
  return true;
}

// A tensor-like attribute's values: inline ints or floats, or a tensor.
static std::vector<double> attr_values(const ValueStore& vs,
                                       const AttributeMap& attrs,
                                       const char* name) {
  std::vector<double> v;
  auto it = attrs.find(name);
  if (it == attrs.end()) return v;
  const AttrVal& a = it->second;
  if (a.kind == AttrVal::Kind::Ints)
    for (auto x : a.ints) v.push_back(static_cast<double>(x));
  else if (a.kind == AttrVal::Kind::Floats)
    v = a.floats;
  else if (a.kind == AttrVal::Kind::Int)
    v.push_back(static_cast<double>(a.i));
  else if (a.kind == AttrVal::Kind::Float)
    v.push_back(a.f);
  else if (const Tensor* t = resolve_t64(vs, {}, 0, attrs, name))
    for (int i = 0, n = static_cast<int>(t->numel()); i < n; ++i)
      v.push_back(flat_get(*t, i));
  return v;
}

// Same question for a variadic operator: float64 out if any input carried it.
static inline bool any_f64(const ValueStore& vs,
                           const std::vector<std::string>& in) {
  for (const auto& nm : in)
    if (vs.has(nm) && vs.get(nm).dtype == omle::rt::DataType::Float64)
      return true;
  return false;
}

// An owned tensor of the given width, safe to write through.
//
// to_float32()/to_float64() return the original whenever it already has the
// requested dtype and dense kind -- and a non-owning view satisfies both.
// Reads on a view go through _raw_bytes(), which knows about view_ptr, but
// f32_ptr()/f64_ptr() write through data.data(), which for a view is null.
// A kernel that materialises and then mutates needs the copy forced.
static Tensor owned_of(const Tensor& t, omle::rt::DataType dt) {
  if (t.dtype == dt && !t.is_sparse() && !t.is_view()) return t;
  Tensor out = Tensor::dense(dt, t.n_rows, t.n_cols);
  const int nc = t.n_cols;
  for (int r = 0; r < t.n_rows; ++r)
    for (int c = 0; c < nc; ++c) {
      if (dt == omle::rt::DataType::Float64)
        out.f64_at(r, c) = t.get(r, c);
      else
        out.at(r, c) = static_cast<float>(t.get(r, c));
    }
  return out;
}

// Gather all variadic inputs into one wide dense float32 tensor.
// (inline gather_slots from runtime_tensor.h already covers this, this wrapper
// handles
//  the "no inputs" edge case cleanly.)
static Tensor concat_inputs(const ValueStore& vs,
                            const std::vector<std::string>& in, int n_rows) {
  if (in.empty()) return Tensor(n_rows, 0);
  int total = 0;
  // Widen to float64 when any input carries it. Operators below branch on
  // src.dtype to pick a double kernel, but narrowing here destroyed that
  // information before they ever saw it, so the double paths could not fire
  // and a float64 column silently lost precision on its way in.
  bool any_f64 = false;
  for (const auto& nm : in) {
    const Tensor& t = vs.get(nm);
    total += t.n_cols;
    if (t.dtype == omle::rt::DataType::Float64) any_f64 = true;
  }

  if (any_f64) {
    Tensor out =
        omle::rt::Tensor::dense(omle::rt::DataType::Float64, n_rows, total);
    int off = 0;
    for (const auto& nm : in) {
      const Tensor& src = vs.get(nm);
      const int w = src.n_cols;
      if (src.is_dense() && src.dtype == omle::rt::DataType::Float64) {
        for (int r = 0; r < n_rows; ++r)
          std::memcpy(out.f64_row(r) + off, src.f64_row(r), w * sizeof(double));
      } else {
        const Tensor d = src.to_float64();
        for (int r = 0; r < n_rows; ++r)
          std::memcpy(out.f64_row(r) + off, d.f64_row(r), w * sizeof(double));
      }
      off += w;
    }
    return out;
  }

  Tensor out(n_rows, total);
  int off = 0;
  for (const auto& nm : in) {
    const Tensor& src = vs.get(nm);
    const int w = src.n_cols;
    if (src.is_dense() && src.dtype == omle::rt::DataType::Float32) {
      for (int r = 0; r < n_rows; ++r)
        std::memcpy(out.row(r) + off, src.row(r), w * sizeof(float));
    } else {
      Tensor d = src.to_float32();
      for (int r = 0; r < n_rows; ++r)
        std::memcpy(out.row(r) + off, d.row(r), w * sizeof(float));
    }
    off += w;
  }
  return out;
}

// Simple dense matrix-vector product (row of A times columns of B).
// A: [n_rows, k]   B: [k, n_cols]   out: [n_rows, n_cols]
template <typename T>
static Tensor matmul(const Tensor& A, const Tensor& B, int n_rows) {
  const int k = A.n_cols, n_cols = B.n_cols;
  constexpr bool is64 = std::is_same<T, double>::value;
  Tensor out = Tensor::dense(
      is64 ? omle::rt::DataType::Float64 : omle::rt::DataType::Float32, n_rows,
      n_cols);
  T* op = is64 ? reinterpret_cast<T*>(out.f64_ptr())
               : reinterpret_cast<T*>(out.f32_ptr());
  const T* ap = is64 ? reinterpret_cast<const T*>(A.f64_ptr())
                     : reinterpret_cast<const T*>(A.f32_ptr());
  const T* bp = is64 ? reinterpret_cast<const T*>(B.f64_ptr())
                     : reinterpret_cast<const T*>(B.f32_ptr());
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < n_cols; ++c)
      for (int i = 0; i < k; ++i)
        op[r * n_cols + c] += ap[r * k + i] * bp[i * n_cols + c];
  return out;
}

template <typename T>
static T probit(T p) {
  return static_cast<T>(ppnd16(static_cast<double>(p)));
}

// numpy.interp(x, xp, fp) for one x, as numpy computes it: the left or right
// value outside [xp[0], xp[n-1]]; otherwise j, the last index with
// xp[j] <= x, and slope * (x - xp[j]) + fp[j], or fp[j] when x == xp[j].
static double np_interp(double x, const double* xp, const double* fp, int n) {
  if (x > xp[n - 1]) return fp[n - 1];
  if (x < xp[0]) return fp[0];
  const int j = static_cast<int>(std::upper_bound(xp, xp + n, x) - xp) - 1;
  if (j >= n - 1) return fp[n - 1];
  if (xp[j] == x) return fp[j];
  const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  double y = slope * (x - xp[j]) + fp[j];
  if (std::isnan(y)) {
    y = slope * (x - xp[j + 1]) + fp[j + 1];
    if (std::isnan(y) && fp[j] == fp[j + 1]) y = fp[j];
  }
  return y;
}

// ---------------------------------------------------------------------------
// omle.core operators
// ---------------------------------------------------------------------------

static omle::rt::Status op_identity(ValueStore& vs, int /*n_rows*/,
                                    const std::vector<std::string>& in,
                                    const std::vector<std::string>& out,
                                    const AttributeMap&) {
  for (size_t i = 0; i < in.size() && i < out.size(); ++i)
    vs.put(out[i], vs.get(in[i]));
  return {};
}

static omle::rt::Status op_concat(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  if (vs.get(in[0]).is_string()) {
    auto res = gather_strings(vs, in, n_rows, nullptr, "Concat");
    if (!res.ok()) return res.status();
    vs.put(out[0], std::move(res).value());
    return {};
  }
  vs.put(out[0], concat_inputs(vs, in, n_rows));
  return {};
}

static omle::rt::Status op_gather(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);

  std::vector<int> cols;
  auto it = attrs.find("indices");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Ints)
    for (auto v : it->second.ints) cols.push_back(static_cast<int>(v));

  if (cols.empty()) {
    vs.put(out[0], src);
    return {};
  }

  // Gather picks columns; it computes nothing. Reading through at() retyped
  // a float64 source to float32 in passing, so a column selection in the
  // middle of a pipeline silently narrowed everything downstream of it.
  OutBuf result(wants_f64(src), n_rows, static_cast<int>(cols.size()));
  for (int r = 0; r < n_rows; ++r)
    for (int j = 0; j < (int)cols.size(); ++j)
      result.set(r, j, src.get(r, cols[j]));
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_clip(ValueStore& vs, int n_rows,
                                const std::vector<std::string>& in,
                                const std::vector<std::string>& out,
                                const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  Tensor src = vs.get(in[0]);
  const double lo =
      attr_float(attrs, "min", -std::numeric_limits<double>::infinity());
  const double hi =
      attr_float(attrs, "max", std::numeric_limits<double>::infinity());
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    // The bounds are compared at the storage width, so a float32 tensor
    // clamps against the rounded bound exactly as it did before.
    const T tlo = static_cast<T>(lo), thi = static_cast<T>(hi);
    T* p = data_w<T>(src);
    for (int i = 0, n = static_cast<int>(src.numel()); i < n; ++i)
      p[i] = std::clamp(p[i], tlo, thi);
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_argmax(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  const int nf = src.n_cols;
  // The output is a column index -- exact in float32 -- but the comparison
  // that picks it is not. at() reinterpreted float64 scores as float, and
  // even converted correctly, two near-tied class scores can order
  // differently once narrowed, which changes the predicted class rather than
  // nudging a number. Strict > keeps sklearn's first-wins tie-break.
  Tensor result(n_rows, 1);
  for (int r = 0; r < n_rows; ++r) {
    double best = -std::numeric_limits<double>::infinity();
    int best_idx = 0;
    for (int c = 0; c < nf; ++c) {
      const double v = src.get(r, c);
      if (v > best) {
        best = v;
        best_idx = c;
      }
    }
    result.at(r, 0) = static_cast<float>(best_idx);
  }
  vs.put(out[0], std::move(result));
  return {};
}

// Select one class index per row: highest primary score, ties broken by the
// highest secondary score, and any remaining tie by the smallest class index.
// Shares ArgMax's output contract (int64 class index in a single column).
// Used to decode sklearn OneVsOneClassifier, where the primary scores are vote
// counts and the secondary scores are summed confidences.
static omle::rt::Status op_select_by_primary_secondary_score(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap&) {
  if (in.size() < 2 || out.empty())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/SelectByPrimarySecondaryScore: primary_scores and "
            "secondary_scores are required"};
  const Tensor& primary = vs.get(in[0]);
  const Tensor& secondary = vs.get(in[1]);
  if (primary.n_rows != secondary.n_rows || primary.n_cols != secondary.n_cols)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/SelectByPrimarySecondaryScore: primary_scores and "
            "secondary_scores must have the same shape"};
  const int nc = primary.n_cols;
  Tensor result(n_rows, 1);
  for (int r = 0; r < n_rows; ++r) {
    int best = 0;
    // Ascending scan replacing only on a strict improvement, so an exact tie on
    // both scores keeps the earlier (smaller) index, as the spec requires.
    for (int c = 1; c < nc; ++c) {
      const double p = primary.get(r, c);
      const double pb = primary.get(r, best);
      if (p > pb) {
        best = c;
      } else if (p == pb && secondary.get(r, c) > secondary.get(r, best)) {
        best = c;
      }
    }
    result.at(r, 0) = static_cast<float>(best);
  }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_cast(ValueStore& vs, int n_rows,
                                const std::vector<std::string>& in,
                                const std::vector<std::string>& out,
                                const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  // One output per input, in order (omle.core 0.4): out[k] is in[k] cast.
  if (in.size() != out.size())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/Cast: one output per input; the node has " +
                std::to_string(in.size()) + " inputs and " +
                std::to_string(out.size()) + " outputs"};
  // A DataType name; the capitals are the spec's, lowercase is still read.
  std::string dtype = attr_s(attrs, "output_dtype", "FLOAT32");
  for (auto& ch : dtype)
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (dtype != "FLOAT32" && dtype != "FLOAT64" && dtype != "INT32" &&
      dtype != "INT64")
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/Cast: output_dtype '" + dtype +
                "' is not FLOAT32, FLOAT64, INT32 or INT64"};

  for (size_t k = 0; k < in.size(); ++k) {
    const Tensor& src = vs.get(in[k]);
    if (src.is_string())
      return {omle::rt::ErrorCode::InvalidArgument,
              "omle.core/Cast: a STRING input is not cast"};

    // Cast used to funnel every request through to_float32(), so the one
    // thing the operator exists to do -- change width -- it could not do.
    // Asking for float64 gave float32, and asking for an integer type rounded
    // in float32: above 2^24 consecutive integers are not representable, so
    // the rounding landed on a neighbour of the intended value.
    if (dtype == "FLOAT64") {
      vs.put(out[k], src.to_float64());
    } else if (dtype == "INT32" || dtype == "INT64") {
      // Truncate toward zero (numpy astype, Spark CAST), keeping the width:
      // narrowing here would undo the exactness that made the integer cast
      // meaningful. NaN (missing) stays NaN. Up to 0.5.6 this rounded.
      Tensor result = with_width(wants_f64(src), [&](auto tag) {
        using T = decltype(tag);
        Tensor res = owned_of(src, Width<T>::kDtype);
        T* p = data_w<T>(res);
        for (int i = 0, n = static_cast<int>(res.numel()); i < n; ++i)
          p[i] = std::trunc(p[i]);
        return res;
      });
      vs.put(out[k], std::move(result));
    } else {
      vs.put(out[k], src.to_float32());
    }
  }
  return {};
}

static omle::rt::Status op_reshape(ValueStore& vs, int n_rows,
                                   const std::vector<std::string>& in,
                                   const std::vector<std::string>& out,
                                   const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  Tensor src = vs.get(in[0]);
  const int total = static_cast<int>(src.numel());

  auto it = attrs.find("new_shape");
  if (it == attrs.end() || it->second.kind != AttrVal::Kind::Ints) {
    vs.put(out[0], std::move(src));
    return {};
  }
  const auto& sh = it->second.ints;
  int new_rows = n_rows, new_cols = 1;
  if (sh.size() == 1) {
    new_cols = (sh[0] == -1) ? total / n_rows : static_cast<int>(sh[0]);
  } else if (sh.size() >= 2) {
    new_rows = (sh[0] == -1) ? total / static_cast<int>(sh[1])
                             : static_cast<int>(sh[0]);
    new_cols = (sh[1] == -1) ? total / new_rows : static_cast<int>(sh[1]);
  }
  // Reshape only relabels the element grid -- the bytes are unchanged, so the
  // dtype must survive. Copying out through f32_ptr() reinterpreted float64
  // storage as float outright, turning a shape change into a data change.
  // Sparse is materialised first (its CSR indptr is tied to the old shape),
  // at the source's own width.
  Tensor result = src.is_sparse() ? (src.dtype == omle::rt::DataType::Float64
                                         ? src.to_float64()
                                         : src.to_float32())
                                  : std::move(src);
  result.n_rows = new_rows;
  result.n_cols = new_cols;
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_split(ValueStore& vs, int n_rows,
                                 const std::vector<std::string>& in,
                                 const std::vector<std::string>& out,
                                 const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);

  std::vector<int> secs;
  auto it = attrs.find("sections");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Ints)
    for (auto v : it->second.ints) secs.push_back(static_cast<int>(v));

  if (secs.empty()) {
    vs.put(out[0], src);
    return {};
  }

  if (src.is_string()) {
    int off = 0;
    for (size_t s = 0; s < secs.size() && s < out.size(); ++s) {
      std::vector<int> pick;
      for (int c = 0; c < secs[s]; ++c) pick.push_back(off + c);
      auto seg = gather_strings(vs, {in[0]}, n_rows, &pick, "Split");
      if (!seg.ok()) return seg.status();
      vs.put(out[s], std::move(seg).value());
      off += secs[s];
    }
    return {};
  }

  // Splitting is slicing, not arithmetic: each segment keeps the source's
  // width. The byte-wise memcpy through row() read float64 storage as float.
  const bool f64 = wants_f64(src);
  int off = 0;
  for (size_t s = 0; s < secs.size() && s < out.size(); ++s) {
    const int w = secs[s];
    OutBuf seg(f64, n_rows, w);
    for (int r = 0; r < n_rows; ++r)
      for (int c = 0; c < w; ++c) seg.set(r, c, src.get(r, off + c));
    vs.put(out[s], seg.take());
    off += w;
  }
  return {};
}

static omle::rt::Status op_take_slots(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<int> cols;
  auto it = attrs.find("indices");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Ints)
    for (auto v : it->second.ints) cols.push_back(static_cast<int>(v));

  if (vs.get(in[0]).is_string()) {
    auto res = gather_strings(vs, in, n_rows, cols.empty() ? nullptr : &cols,
                              "TakeSlots");
    if (!res.ok()) return res.status();
    vs.put(out[0], std::move(res).value());
    return {};
  }
  Tensor wide = concat_inputs(vs, in, n_rows);

  if (cols.empty()) {
    vs.put(out[0], std::move(wide));
    return {};
  }

  // TakeSlots only selects columns, so it must hand the incoming precision
  // through. Allocating float32 unconditionally silently narrowed a float64
  // pipeline at the first selection.
  const int n_out = static_cast<int>(cols.size());
  Tensor result = with_width(wants_f64(wide), [&](auto tag) {
    using T = decltype(tag);
    Tensor wview;
    const T* wp = view_w<T>(wide, wview);
    const int wc = wide.n_cols;
    Tensor res = dense_w<T>(n_rows, n_out);
    T* dp = data_w<T>(res);
    for (int r = 0; r < n_rows; ++r)
      for (int j = 0; j < n_out; ++j) dp[r * n_out + j] = wp[r * wc + cols[j]];
    return res;
  });
  vs.put(out[0], std::move(result));
  return {};
}

// omle.runtime/Field: one column of a value, for a field reference (the
// loader makes these; models do not name the operator). The column keeps the
// value's dtype, strings and their nulls included.
static omle::rt::Status op_field(ValueStore& vs, int n_rows,
                                 const std::vector<std::string>& in,
                                 const std::vector<std::string>& out,
                                 const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const auto it = attrs.find("column");
  const int col = it == attrs.end() ? 0 : static_cast<int>(it->second.i);
  const Tensor& given = vs.get(in[0]);
  Tensor dense_copy;
  const Tensor& src =
      given.is_sparse() ? (dense_copy = given.to_dense()) : given;
  if (col < 0 || col >= src.n_cols)
    return {omle::rt::ErrorCode::InvalidArgument,
            "field of '" + in[0] + "': column " + std::to_string(col) +
                " of a value with " + std::to_string(src.n_cols) + " columns"};
  const int rows = src.n_rows;
  if (src.n_cols == 1) {
    vs.put(out[0], src);
    return {};
  }
  if (src.is_string()) {
    Tensor t = Tensor::strings(rows, 1);
    for (int r = 0; r < rows; ++r) {
      t.str_at(r, 0) = src.str_at(r, col);
      if (src.str_is_null(r, col)) t.set_str_null(r, 0);
    }
    vs.put(out[0], std::move(t));
    return {};
  }
  const std::size_t esz = static_cast<std::size_t>(dtype_size(src.dtype));
  const auto* base = static_cast<const uint8_t*>(src.raw_data());
  std::vector<uint8_t> bytes(static_cast<std::size_t>(rows) * esz);
  for (int r = 0; r < rows; ++r)
    std::memcpy(bytes.data() + static_cast<std::size_t>(r) * esz,
                base + (static_cast<std::size_t>(r) * src.n_cols + col) * esz,
                esz);
  vs.put(out[0],
         Tensor::from_ptr(src.dtype, rows, 1, bytes.data(), bytes.size()));
  (void)n_rows;
  return {};
}

static omle::rt::Status op_derive(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap& attrs) {
  auto it = attrs.find("expr");
  if (it == attrs.end() || !it->second.expr)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/Derive: missing 'expr' attribute"};

  // Multi-column fast path: evaluate expr once per input column via a
  // child scope that shadows the input name with a 1-column slice.
  // The result's precision (format 0.6.2): what the expression's literals
  // and operands set, or the inputs' when nothing in it sets one.
  const int width = expr_width(*it->second.expr, vs);
  // Row errors (error_if, or an input in error): the rows' values are null,
  // and the errors are the output's.
  const bool may_raise = expr_may_raise(*it->second.expr, vs);
  ValueStore::RowErrors raised;
  if (!in.empty() && vs.get(in[0]).n_cols > 1) {
    const int n_cols = vs.get(in[0]).n_cols;
    OutBuf result(width ? width == 64 : any_f64(vs, in), n_rows, n_cols);
    for (int c = 0; c < n_cols; ++c) {
      ValueStore child = vs.child_scope(&vs);
      const Tensor& src = vs.get(in[0]);
      // The slice is always float64: the evaluator reads it back through
      // get() either way, so widening here costs nothing and copying a
      // float64 column through a float32 slice would cost everything.
      std::vector<double> col(n_rows);
      for (int r = 0; r < n_rows; ++r) col[r] = src.get(r, c);
      child.put(in[0], Tensor::from_doubles(n_rows, 1, std::move(col)));
      ASSIGN_OR_RETURN(auto col_vals,
                       eval_expr(*it->second.expr, child, n_rows));
      if (may_raise) {
        ASSIGN_OR_RETURN(auto e,
                         expr_row_errors(*it->second.expr, child, n_rows));
        for (auto& [r, info] : e) {
          col_vals[r] = std::numeric_limits<double>::quiet_NaN();
          raised.emplace(r, std::move(info));
        }
      }
      for (int r = 0; r < n_rows; ++r) result.set(r, c, col_vals[r]);
    }
    if (!out.empty()) {
      vs.put(out[0], result.take());
      if (!raised.empty()) vs.row_errors_of(out[0]) = std::move(raised);
    }
    return {};
  }

  if (is_string_expr(*it->second.expr, vs)) {
    ASSIGN_OR_RETURN(auto strs, eval_string_expr(*it->second.expr, vs, n_rows));
    if (may_raise) {
      ASSIGN_OR_RETURN(raised, expr_row_errors(*it->second.expr, vs, n_rows));
    }
    if (!out.empty()) {
      Tensor t = Tensor::strings(n_rows, 1, std::move(strs.v));
      for (int r = 0; r < n_rows; ++r)
        if (strs.is_null(r) || raised.count(r)) t.set_str_null(r, 0);
      vs.put(out[0], std::move(t));
      if (!raised.empty()) vs.row_errors_of(out[0]) = std::move(raised);
    }
    return {};
  }
  ASSIGN_OR_RETURN(auto values, eval_expr(*it->second.expr, vs, n_rows));
  if (may_raise) {
    ASSIGN_OR_RETURN(raised, expr_row_errors(*it->second.expr, vs, n_rows));
    for (const auto& [r, _] : raised)
      values[r] = std::numeric_limits<double>::quiet_NaN();
  }
  Tensor t(n_rows, 1);
  // The result is float32 only when the numbers it is computed from are: a
  // float32 input and no float64 one. Strings carry no width, so a number
  // computed from strings alone (a lookup by category, say) stays double.
  bool any_f32 = false;
  for (const auto& nm : in)
    if (vs.has(nm) && vs.get(nm).dtype == omle::rt::DataType::Float32)
      any_f32 = true;
  // Dates and timestamps are whole days and milliseconds: always doubles.
  const char kind = temporal_kind(*it->second.expr, vs);
  if (kind || width == 64 || (width == 0 && (any_f64(vs, in) || !any_f32))) {
    t.set_doubles(std::move(values));
  } else {
    std::vector<float> narrowed(values.begin(), values.end());
    t.set_floats(std::move(narrowed));
  }
  if (!out.empty()) {
    vs.put(out[0], std::move(t));
    if (kind) vs.set_temporal_kind(out[0], kind);
    if (!raised.empty()) vs.row_errors_of(out[0]) = std::move(raised);
  }
  return {};
}

static omle::rt::Status op_select(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap&) {
  // in[0]: selector (int column), in[1..]: candidate tensors
  if (in.size() < 2 || out.empty()) return {};
  const Tensor& sel = vs.get(in[0]);
  const int n_cands = static_cast<int>(in.size()) - 1;
  const int n_cols = vs.get(in[1]).n_cols;
  if (vs.get(in[1]).is_string()) {
    Tensor res = Tensor::strings(n_rows, n_cols);
    for (int r = 0; r < n_rows; ++r) {
      const int idx =
          std::clamp(static_cast<int>(sel.get(r, 0)), 0, n_cands - 1);
      const Tensor& cand = vs.get(in[1 + idx]);
      if (!cand.is_string() || cand.n_cols != n_cols)
        return {omle::rt::ErrorCode::InvalidArgument,
                "omle.core/Select: the candidates must share dtype and width"};
      for (int c = 0; c < n_cols; ++c) {
        res.str_at(r, c) = cand.str_at(r, c);
        if (cand.str_is_null(r, c)) res.set_str_null(r, c);
      }
    }
    vs.put(out[0], std::move(res));
    return {};
  }
  // The row-wise memcpy assumed every candidate was float32 and so was the
  // result. Candidates can differ in width -- one branch of a pipeline may
  // have stayed in double while another did not -- and a raw byte copy out of
  // a float64 candidate produced garbage rather than a narrowed value.
  // Selecting is a copy, so the result keeps float64 if any candidate has it.
  OutBuf result(any_f64(vs, {in.begin() + 1, in.end()}), n_rows, n_cols);
  for (int r = 0; r < n_rows; ++r) {
    int idx = static_cast<int>(sel.get(r, 0));
    idx = std::clamp(idx, 0, n_cands - 1);
    const Tensor& cand = vs.get(in[1 + idx]);
    for (int c = 0; c < n_cols; ++c) result.set(r, c, cand.get(r, c));
  }
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_sparse_to_dense(ValueStore& vs, int /*n_rows*/,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  // Densified at the stored width: a float64 sparse tensor stays float64.
  const Tensor& src = vs.get(in[0]);
  vs.put(out[0], src.dtype == omle::rt::DataType::Float64 ? src.to_float64()
                                                          : src.to_float32());
  return {};
}

static omle::rt::Status op_dense_to_sparse(ValueStore& vs, int /*n_rows*/,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  vs.put(out[0], Tensor::to_sparse(vs.get(in[0])));
  return {};
}

// ---- Variadic reduction operators -----------------------------------------

// Collect one per-element list across all inputs for a given (row, col).
// All inputs must have the same shape [n_rows, n_cols].
// The element list is always double. Every input is read through the
// dtype-generic get(), which returns double whatever the storage is, so a
// float reducer would only round the values on the way in and again on the
// way out -- one reducer serves both widths. Each operator below used to pass
// two lambdas that were transcriptions of each other.
//
// The output width follows the inputs: float64 in, float64 out.
using Reducer = std::function<double(std::vector<double>&)>;

static Tensor variadic_reduce(ValueStore& vs,
                              const std::vector<std::string>& in, int n_rows,
                              bool f64_out, const Reducer& reducer) {
  if (in.empty()) return Tensor(n_rows, 0);
  const int n_cols = vs.get(in[0]).n_cols;
  OutBuf result(f64_out, n_rows, n_cols);
  std::vector<double> vals(in.size());
  for (int r = 0; r < n_rows; ++r) {
    for (int c = 0; c < n_cols; ++c) {
      for (size_t k = 0; k < in.size(); ++k) vals[k] = vs.get(in[k]).get(r, c);
      result.set(r, c, reducer(vals));
    }
  }
  return result.take();
}

// Widen if any input is float64, not just the first: a reduction that mixes
// widths should not be decided by argument order.
static Tensor variadic_reduce_dispatch(ValueStore& vs,
                                       const std::vector<std::string>& in,
                                       int n_rows, const Reducer& reducer) {
  return variadic_reduce(vs, in, n_rows, any_f64(vs, in), reducer);
}

static omle::rt::Status op_sum(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  vs.put(out[0],
         variadic_reduce_dispatch(vs, in, n_rows, [](std::vector<double>& v) {
           return std::accumulate(v.begin(), v.end(), 0.0);
         }));
  return {};
}

static omle::rt::Status op_average(ValueStore& vs, int n_rows,
                                   const std::vector<std::string>& in,
                                   const std::vector<std::string>& out,
                                   const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  const double n = static_cast<double>(in.size());
  vs.put(out[0],
         variadic_reduce_dispatch(vs, in, n_rows, [n](std::vector<double>& v) {
           return std::accumulate(v.begin(), v.end(), 0.0) / n;
         }));
  return {};
}

static omle::rt::Status op_min(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  vs.put(out[0],
         variadic_reduce_dispatch(vs, in, n_rows, [](std::vector<double>& v) {
           return *std::min_element(v.begin(), v.end());
         }));
  return {};
}

static omle::rt::Status op_max(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  vs.put(out[0],
         variadic_reduce_dispatch(vs, in, n_rows, [](std::vector<double>& v) {
           return *std::max_element(v.begin(), v.end());
         }));
  return {};
}

static omle::rt::Status op_median(ValueStore& vs, int n_rows,
                                  const std::vector<std::string>& in,
                                  const std::vector<std::string>& out,
                                  const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  vs.put(out[0],
         variadic_reduce_dispatch(vs, in, n_rows, [](std::vector<double>& v) {
           // The middle value; for an even count the mean of the two middle
           // ones.
           const size_t h = v.size() / 2;
           std::nth_element(v.begin(), v.begin() + h, v.end());
           const double hi = v[h];
           if (v.size() % 2 == 1) return hi;
           return (*std::max_element(v.begin(), v.begin() + h) + hi) / 2.0;
         }));
  return {};
}

static omle::rt::Status op_weighted_sum(ValueStore& vs, int n_rows,
                                        const std::vector<std::string>& in,
                                        const std::vector<std::string>& out,
                                        const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<double> weights;
  {
    auto it = attrs.find("weights");
    if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats) {
      for (double w : it->second.floats) weights.push_back(w);
    } else {
      // Weights may be stored as a tensor attr (e.g. from ElementwiseProduct).
      const Tensor* wt = resolve_t(vs, in, in.size(), attrs, "weights");
      if (wt)
        for (int i = 0, n = (int)wt->numel(); i < n; ++i)
          weights.push_back(wt->get(0, i));
    }
  }

  // ElementwiseProduct pattern: single multi-column input, per-column weights.
  if (in.size() == 1) {
    const Tensor& src = vs.get(in[0]);
    const int nf = src.n_cols;
    while ((int)weights.size() < nf) weights.push_back(1.0);
    Tensor result = with_width(wants_f64(src), [&](auto tag) {
      using T = decltype(tag);
      Tensor sview;
      const T* sp = view_w<T>(src, sview);
      Tensor res = dense_w<T>(n_rows, nf);
      T* dp = data_w<T>(res);
      for (int r = 0; r < n_rows; ++r)
        for (int c = 0; c < nf; ++c)
          dp[r * nf + c] =
              static_cast<T>(static_cast<double>(sp[r * nf + c]) * weights[c]);
      return res;
    });
    vs.put(out[0], std::move(result));
    return {};
  }

  while (weights.size() < in.size()) weights.push_back(1.0);
  vs.put(out[0], variadic_reduce_dispatch(
                     vs, in, n_rows, [&weights](std::vector<double>& v) {
                       double s = 0.0;
                       for (size_t k = 0; k < v.size(); ++k)
                         s += weights[k] * v[k];
                       return s;
                     }));
  return {};
}

static omle::rt::Status op_weighted_average(ValueStore& vs, int n_rows,
                                            const std::vector<std::string>& in,
                                            const std::vector<std::string>& out,
                                            const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<double> weights;
  auto it = attrs.find("weights");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats)
    for (double w : it->second.floats) weights.push_back(w);
  while (weights.size() < in.size()) weights.push_back(1.0);
  double wsum = std::accumulate(weights.begin(), weights.end(), 0.0);
  if (wsum == 0.0) wsum = 1.0;

  vs.put(out[0], variadic_reduce_dispatch(
                     vs, in, n_rows, [&weights, wsum](std::vector<double>& v) {
                       double s = 0.0;
                       for (size_t k = 0; k < v.size(); ++k)
                         s += weights[k] * v[k];
                       return s / wsum;
                     }));
  return {};
}

static omle::rt::Status op_weighted_median(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<double> weights;
  auto it = attrs.find("weights");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats)
    for (double w : it->second.floats) weights.push_back(w);
  while (weights.size() < in.size()) weights.push_back(1.0);

  // Sort by value, accumulate weights until past 50%.
  vs.put(out[0], variadic_reduce_dispatch(
                     vs, in, n_rows, [&weights](std::vector<double>& v) {
                       const double total =
                           std::accumulate(weights.begin(), weights.end(), 0.0);
                       std::vector<size_t> idx(v.size());
                       std::iota(idx.begin(), idx.end(), 0);
                       std::sort(
                           idx.begin(), idx.end(),
                           [&v](size_t a, size_t b) { return v[a] < v[b]; });
                       double cum = 0.0;
                       for (size_t i : idx) {
                         cum += weights[i];
                         if (cum >= total * 0.5) return v[i];
                       }
                       return v[idx.back()];
                     }));
  return {};
}

// MajorityVote: each input is a [n_rows, 1] integer label column.
static omle::rt::Status op_majority_vote(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap&) {
  if (in.empty() || out.empty()) return {};
  Tensor result(n_rows, 1);
  std::map<int, int> votes;  // ordered: a tie goes to the smallest label
  for (int r = 0; r < n_rows; ++r) {
    votes.clear();
    for (const auto& nm : in) votes[static_cast<int>(vs.get(nm).get(r, 0))]++;
    int best = 0, best_count = -1;
    for (const auto& kv : votes)
      if (kv.second > best_count) {
        best_count = kv.second;
        best = kv.first;
      }
    result.at(r, 0) = static_cast<float>(best);
  }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_weighted_majority_vote(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<double> weights;
  auto it = attrs.find("weights");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats)
    for (double w : it->second.floats) weights.push_back(w);
  while (weights.size() < in.size()) weights.push_back(1.0);

  Tensor result(n_rows, 1);
  std::map<int, double> wvotes;  // ordered: a tie goes to the smallest label
  for (int r = 0; r < n_rows; ++r) {
    wvotes.clear();
    for (size_t k = 0; k < in.size(); ++k)
      wvotes[static_cast<int>(vs.get(in[k]).get(r, 0))] += weights[k];
    int best = 0;
    double best_w = -1.0;
    for (const auto& kv : wvotes)
      if (kv.second > best_w) {
        best_w = kv.second;
        best = kv.first;
      }
    result.at(r, 0) = static_cast<float>(best);
  }
  vs.put(out[0], std::move(result));
  return {};
}

// SoftVote: weighted average (or column-stack) of probability inputs.
//
// Column-stacking mode (all inputs are [n,1]): each input becomes one column of
// the [n, n_inputs] output.  This lets OVR and similar patterns pass per-class
// (n,1) columns directly without an explicit Concat node.
//
// Averaging mode (inputs are [n, n_classes]): standard weighted average.
//
// normalize_rows=true divides each row by its sum after assembly.
static omle::rt::Status op_soft_vote(ValueStore& vs, int n_rows,
                                     const std::vector<std::string>& in,
                                     const std::vector<std::string>& out,
                                     const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::vector<double> weights;
  auto it = attrs.find("weights");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats)
    for (double w : it->second.floats) weights.push_back(w);
  while (weights.size() < in.size()) weights.push_back(1.0);
  double wsum = std::accumulate(weights.begin(), weights.end(), 0.0);
  if (wsum == 0.0) wsum = 1.0;
  const bool normalize_rows = attr_b(attrs, "normalize_rows", false);

  // Column-stacking mode: several single-column inputs assembled column-wise.
  // Otherwise averaging mode: every input is [n_rows, n_classes].
  const bool stacking = in.size() > 1 && vs.get(in[0]).n_cols == 1;
  const int n_cols =
      stacking ? static_cast<int>(in.size()) : vs.get(in[0]).n_cols;

  // One accumulator in double, whatever the storage width. This is a sum over
  // every estimator in the ensemble followed by a division by a total formed
  // the same way, so accumulating at float32 width would round at each of
  // those steps; here the result is rounded once, on write-back.
  std::vector<double> acc(static_cast<std::size_t>(n_rows) * n_cols, 0.0);
  for (size_t k = 0; k < in.size(); ++k) {
    const Tensor& t = vs.get(in[k]);
    const double wk = weights[k];
    if (stacking) {
      if (static_cast<int>(k) >= n_cols) break;
      for (int r = 0; r < n_rows; ++r)
        acc[static_cast<std::size_t>(r) * n_cols + k] = wk * t.get(r, 0);
    } else {
      for (int r = 0; r < n_rows; ++r)
        for (int c = 0; c < n_cols; ++c)
          acc[static_cast<std::size_t>(r) * n_cols + c] += wk * t.get(r, c);
    }
  }

  for (int r = 0; r < n_rows; ++r) {
    double* row = acc.data() + static_cast<std::size_t>(r) * n_cols;
    double denom = wsum;
    if (normalize_rows) {
      denom = 0.0;
      for (int c = 0; c < n_cols; ++c) denom += row[c];
      if (!(denom > 0.0)) continue;
    }
    for (int c = 0; c < n_cols; ++c) row[c] /= denom;
  }

  OutBuf result(any_f64(vs, in), n_rows, n_cols);
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < n_cols; ++c)
      result.set(r, c, acc[static_cast<std::size_t>(r) * n_cols + c]);
  vs.put(out[0], result.take());

  // Emit y_pred when a second output slot is requested. The label is exact in
  // float32, but the argmax that picks it reads the probabilities at their
  // own width -- strict > keeps the first maximum, matching np.argmax.
  if (out.size() > 1) {
    const Tensor& prob = vs.get(out[0]);
    const int n_prob_cols = prob.n_cols;
    Tensor pred(n_rows, 1);
    float* pp = pred.f32_ptr();
    for (int r = 0; r < n_rows; ++r) {
      if (n_prob_cols == 1) {
        pp[r] = prob.get(r, 0) >= 0.5 ? 1.f : 0.f;
        continue;
      }
      int best = 0;
      double best_v = prob.get(r, 0);
      for (int c = 1; c < n_prob_cols; ++c) {
        const double v = prob.get(r, c);
        if (v > best_v) {
          best_v = v;
          best = c;
        }
      }
      pp[r] = static_cast<float>(best);
    }
    vs.put(out[1], std::move(pred));
  }
  return {};
}

// SAMMEVote: AdaBoost SAMME decision function + softmax.
// Inputs: n_estimators hard-prediction tensors, each [n_rows, 1].
// Attributes: weights (n_estimators floats), n_classes (int).
// Outputs[0]: y_prob — [n_rows, 1] for binary (P(class=1)), [n_rows, K] for
// multiclass. Outputs[1]: y_pred — [n_rows, 1] argmax.
static omle::rt::Status op_samme_vote(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  // Outputs in the registry's order: prediction, then probability. Either may
  // be empty (the loader leaves a slot the node does not declare empty).
  const std::string& pred_name = out[0];
  const std::string prob_name = out.size() > 1 ? out[1] : std::string();

  std::vector<double> weights;
  auto it = attrs.find("weights");
  if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats)
    for (double w : it->second.floats) weights.push_back(w);
  while (weights.size() < in.size()) weights.push_back(1.0);
  double wsum = std::accumulate(weights.begin(), weights.end(), 0.0);
  if (wsum == 0.0) wsum = 1.0;

  // classes, as the registry defines SAMMEVote: the ordered class labels the
  // inputs predict, shape [K]. A vote for a label counts at its position, and
  // the prediction is the label itself. n_classes is the older form (labels
  // 0 .. K-1), read only when classes is absent.
  std::vector<double> classes;
  if (const Tensor* ct = resolve_t(vs, {}, 0, attrs, "classes")) {
    if (ct->is_string())
      return {omle::rt::ErrorCode::InvalidArgument,
              "omle.core/SAMMEVote: string classes are not supported"};
    classes.reserve(ct->numel());
    for (int r = 0; r < ct->n_rows; ++r)
      for (int c = 0; c < ct->n_cols; ++c) classes.push_back(ct->get(r, c));
  }
  const int K = classes.empty()
                    ? static_cast<int>(attr_i(attrs, "n_classes", 2))
                    : static_cast<int>(classes.size());
  if (K < 2)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.core/SAMMEVote: needs at least two classes"};
  const double Km1 = static_cast<double>(K - 1);
  // Labels 0 .. K-1 need no lookup.
  bool identity = true;
  for (int c = 0; c < static_cast<int>(classes.size()); ++c)
    identity = identity && classes[c] == static_cast<double>(c);
  std::unordered_map<double, int> position;
  if (!identity)
    for (int c = 0; c < K; ++c) position.emplace(classes[c], c);

  // Compute SAMME decision function: decision[r,c] = sum_t
  // w_t*(pred_t==c?1:-1/(K-1)) / wsum
  std::vector<double> decision(static_cast<size_t>(n_rows) * K, 0.0);
  for (size_t t = 0; t < in.size(); ++t) {
    const Tensor& pred_t = vs.get(in[t]);
    double wt = weights[t] / wsum;
    double neg = -wt / Km1;
    for (int r = 0; r < n_rows; ++r) {
      const double label = pred_t.get(r, 0);
      int cls = -1;  // a label outside classes votes against every class
      if (identity) {
        cls = static_cast<int>(label);
        if (cls != label || cls < 0 || cls >= K) cls = -1;
      } else if (auto p = position.find(label); p != position.end()) {
        cls = p->second;
      }
      double* dec = decision.data() + r * K;
      for (int c = 0; c < K; ++c) dec[c] += (c == cls) ? wt : neg;
    }
  }

  // Scale decision by 1/(K-1), then softmax to get probabilities.
  Tensor result = Tensor::dense(omle::rt::DataType::Float32, n_rows, K);
  float* rp = result.f32_ptr();

  Tensor pred_out(n_rows, 1);
  float* pp = pred_out.f32_ptr();

  for (int r = 0; r < n_rows; ++r) {
    double* dec = decision.data() + r * K;
    for (int c = 0; c < K; ++c) dec[c] /= Km1;

    // Softmax with numerical stability.
    double max_d = *std::max_element(dec, dec + K);
    double expsum = 0.0;
    for (int c = 0; c < K; ++c) expsum += std::exp(dec[c] - max_d);

    int best = 0;
    double best_p = -1.0;
    for (int c = 0; c < K; ++c) {
      double pc = std::exp(dec[c] - max_d) / expsum;
      rp[r * K + c] = static_cast<float>(pc);
      if (pc > best_p) {
        best_p = pc;
        best = c;
      }
    }
    pp[r] = static_cast<float>(identity ? best : classes[best]);
  }

  if (!pred_name.empty()) vs.put(pred_name, std::move(pred_out));
  if (!prob_name.empty()) vs.put(prob_name, std::move(result));
  return {};
}

// ---------------------------------------------------------------------------
// omle.feature operators
// ---------------------------------------------------------------------------

template <typename T>
// (x - mean) / scale, each step at width T (format 0.6.2: the constants set
// the precision of the scaling, and OperatorNode has already converted the
// data to their width). FLOAT64 constants make T double; FLOAT32 ones make
// both the subtraction and the division float32, rounding after each, as
// scikit-learn does on float32 data. Widening to double and rounding once
// at the end, as this used to, lands up to an ulp away from that.
static void standard_scaler_impl(T* row, const T* mean, const T* scale,
                                 int nf) {
  for (int f = 0; f < nf; ++f) {
    T v = row[f];
    if (mean) v -= mean[f];
    if (scale && scale[f] != T(0)) v /= scale[f];
    row[f] = v;
  }
}

static omle::rt::Status op_standard_scaler(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;

  // Prefer the undegraded parameters when the model declared them float64.
  const Tensor* mean_t =
      resolve_t64(vs, in, multi ? in.size() : 1, attrs, "mean");
  const Tensor* scale_t =
      resolve_t64(vs, in, multi ? in.size() : 2, attrs, "scale");

  const Tensor& one = vs.get(in[0]);
  if (!multi && one.is_dense() && !one.is_scalar() && !one.is_string() &&
      (one.dtype == omle::rt::DataType::Float32 ||
       one.dtype == omle::rt::DataType::Float64)) {
    // One pass from the input into a new tensor, without the per-element
    // branches: a missing mean is 0 and a missing or zero scale is 1, which
    // give exactly what skipping the step gives (x - 0 and x / 1 are exact).
    // The division stays a division, as scikit-learn's. This used to copy
    // the input whole and then scale the copy element by element.
    // The arithmetic is at the data's width, which OperatorNode has set to
    // the constants' (see standard_scaler_impl).
    const int nf = one.n_cols;
    Tensor dst = Tensor::dense(one.dtype, n_rows, nf);
    with_width(one.dtype == omle::rt::DataType::Float64, [&](auto tag) {
      using T = decltype(tag);
      Tensor ms, ss_;
      const T* mp = view_w<T>(mean_t, ms);
      const T* sp = view_w<T>(scale_t, ss_);
      std::vector<T> m(static_cast<std::size_t>(nf), T(0)),
          sc(static_cast<std::size_t>(nf), T(1));
      for (int f = 0; f < nf; ++f) {
        if (mp) m[f] = mp[f];
        if (sp && sp[f] != T(0)) sc[f] = sp[f];
      }
      const T* xin = data_w<T>(one);
      T* xout = data_w<T>(dst);
      const T* OMLE_RESTRICT mm = m.data();
      const T* OMLE_RESTRICT ss = sc.data();
      for (int r = 0; r < n_rows; ++r) {
        const T* OMLE_RESTRICT xr = xin + static_cast<std::size_t>(r) * nf;
        T* OMLE_RESTRICT yr = xout + static_cast<std::size_t>(r) * nf;
        for (int f = 0; f < nf; ++f) yr[f] = (xr[f] - mm[f]) / ss[f];
      }
    });
    vs.put(out[0], std::move(dst));
    return {};
  }

  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    Tensor ms, ss;
    const T* mp = view_w<T>(mean_t, ms);
    const T* sp = view_w<T>(scale_t, ss);
    for (int r = 0; r < n_rows; ++r)
      standard_scaler_impl<T>(row_w<T>(src, r), mp, sp, nf);
  });
  vs.put(out[0], std::move(src));
  return {};
}

template <typename T>
static void minmax_scaler_impl(T* row, const double* data_min,
                               const double* data_scale, double feat_min,
                               double feat_max, int nf) {
  for (int f = 0; f < nf; ++f) {
    double v = static_cast<double>(row[f]);
    if (data_min) v -= data_min[f];
    if (data_scale && data_scale[f] != 0.0) v /= data_scale[f];
    row[f] = static_cast<T>(v * (feat_max - feat_min) + feat_min);
  }
}

static omle::rt::Status op_minmax_scaler(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  auto rt = [&](size_t slot, const char* aname) {
    return resolve_t(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* data_min = rt(1, "data_min");
  const Tensor* data_scale =
      rt(2, "data_max");  // stored as data_scale = data_max - data_min

  const double feat_min = attr_float(attrs, "feature_range_min", 0.0);
  const double feat_max = attr_float(attrs, "feature_range_max", 1.0);
  Tensor dm64, ds64;
  const double* dmin = view_w<double>(data_min, dm64);
  const double* dscale = view_w<double>(data_scale, ds64);

  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int r = 0; r < n_rows; ++r)
      minmax_scaler_impl<T>(row_w<T>(src, r), dmin, dscale, feat_min, feat_max,
                            nf);
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_robust_scaler(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  auto rt = [&](size_t slot, const char* aname) {
    return resolve_t(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* center_t = rt(1, "center");
  const Tensor* scale_t = rt(2, "scale");

  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    Tensor cs, ss;
    const T* cp = view_w<T>(center_t, cs);
    const T* sp = view_w<T>(scale_t, ss);
    for (int r = 0; r < n_rows; ++r)
      standard_scaler_impl<T>(row_w<T>(src, r), cp, sp, nf);
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_max_abs_scaler(ValueStore& vs, int n_rows,
                                          const std::vector<std::string>& in,
                                          const std::vector<std::string>& out,
                                          const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  auto rt = [&](size_t slot, const char* aname) {
    return resolve_t(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* scale_t = rt(1, "scale");

  Tensor s64;
  const double* sp = view_w<double>(scale_t, s64);

  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int r = 0; r < n_rows; ++r) {
      T* row = row_w<T>(src, r);
      for (int f = 0; f < nf; ++f)
        if (sp && sp[f] != 0.0)
          row[f] = static_cast<T>(static_cast<double>(row[f]) / sp[f]);
    }
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_binarizer(ValueStore& vs, int n_rows,
                                     const std::vector<std::string>& in,
                                     const std::vector<std::string>& out,
                                     const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor* thr_t = resolve_t(vs, in, in.size(), attrs, "thresholds");

  // One output, every logical column side by side: column c against
  // thresholds[c], or one threshold (the tensor's only entry, or scalar
  // "threshold") for all. Up to 0.5.5 every column took thresholds[0].
  Tensor src = (in.size() > 1) ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nc = src.n_cols;
  std::vector<double> thr_col(
      nc, thr_t ? thr_t->get(0, 0) : attr_float(attrs, "threshold", 0.0));
  if (thr_t && static_cast<int>(thr_t->numel()) >= nc)
    for (int c = 0; c < nc; ++c) thr_col[c] = thr_t->get(0, c);
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int r = 0; r < n_rows; ++r) {
      T* row = row_w<T>(src, r);
      for (int c = 0; c < nc; ++c)
        row[c] = (row[c] > static_cast<T>(thr_col[c])) ? T(1) : T(0);
    }
  });
  vs.put(out[0], std::move(src));
  return {};
}

// Row norms: l1, l2, max, or a general p-norm (p_norm > 0; infinity = max).
// A row whose norm is 0 or below zero_threshold is left unchanged (the spec;
// scikit-learn's threshold is 10 * eps, Spark's 0). The runtime used to skip
// rows below 1e-12, which matched neither.
// The norm and the division are at the data's width T: the operator has no
// tensor constants, so it follows its operands (format 0.6.2), as
// scikit-learn's float32 normalize() does. The sums run left to right, which
// is numpy's order for rows of fewer than eight values; wider rows can differ
// from numpy's pairwise sum in the last bit.
template <typename T>
static void normalizer_impl(T* row, int nf, const std::string& norm,
                            double p_norm, double zero_threshold) {
  T n = T(0);
  const double p = p_norm > 0.0    ? p_norm
                   : norm == "l1"  ? 1.0
                   : norm == "max" ? std::numeric_limits<double>::infinity()
                                   : 2.0;
  if (p == 1.0) {
    for (int f = 0; f < nf; ++f) n += std::fabs(row[f]);
  } else if (p == 2.0) {
    for (int f = 0; f < nf; ++f) n += row[f] * row[f];
    n = std::sqrt(n);
  } else if (std::isinf(p)) {
    // A NaN makes the norm NaN, as in the other norms (std::max skipped it).
    for (int f = 0; f < nf; ++f) {
      const T v = std::fabs(row[f]);
      n = std::isnan(v) || std::isnan(n) ? v + n : std::max(n, v);
    }
  } else {
    const T pt = static_cast<T>(p);
    for (int f = 0; f < nf; ++f) n += std::pow(std::fabs(row[f]), pt);
    n = std::pow(n, T(1) / pt);
  }
  if (n == T(0) || n < static_cast<T>(zero_threshold)) return;
  for (int f = 0; f < nf; ++f) row[f] /= n;
}

static omle::rt::Status op_normalizer(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;
  const std::string norm = attr_s(attrs, "norm", "l2");
  const double p = attr_float(attrs, "p", 0.0);
  if (attrs.count("p") && !(p >= 1.0))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/Normalizer: p must be >= 1"};
  const double zero_threshold = attr_float(attrs, "zero_threshold", 0.0);
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int r = 0; r < n_rows; ++r)
      normalizer_impl<T>(row_w<T>(src, r), nf, norm, p, zero_threshold);
  });
  vs.put(out[0], std::move(src));
  return {};
}

template <typename T>
static void power_transformer_impl(T* row, const double* lambdas, int nf,
                                   const std::string& method) {
  for (int f = 0; f < nf; ++f) {
    double x = static_cast<double>(row[f]);
    const double lam = lambdas ? lambdas[f] : 0.0;
    double y;
    if (method == "box_cox") {
      x = std::max(x, 1e-10);
      y = (std::fabs(lam) < 1e-8) ? std::log(x)
                                  : (std::pow(x, lam) - 1.0) / lam;
    } else {  // yeo_johnson
      if (x >= 0.0) {
        y = (std::fabs(lam) < 1e-8) ? std::log1p(x)
                                    : (std::pow(x + 1.0, lam) - 1.0) / lam;
      } else {
        const double lam2 = 2.0 - lam;
        y = (std::fabs(lam2) < 1e-8) ? -std::log1p(-x)
                                     : -(std::pow(1.0 - x, lam2) - 1.0) / lam2;
      }
    }
    row[f] = static_cast<T>(y);
  }
}

static omle::rt::Status op_power_transformer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  std::string method = attr_s(attrs, "method", "yeo_johnson");
  bool standardize = attr_b(attrs, "standardize", true);

  auto rt = [&](size_t slot, const char* aname) {
    return resolve_t(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* lambdas_t = rt(1, "lambdas");
  const Tensor* mean_t = rt(2, "mean");
  const Tensor* scale_t = rt(3, "scale");

  Tensor l64;
  const double* lam = view_w<double>(lambdas_t, l64);
  const bool post_scale = standardize && mean_t && scale_t;

  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    Tensor ms, ss;
    const T* mp = view_w<T>(mean_t, ms);
    const T* sp = view_w<T>(scale_t, ss);
    for (int r = 0; r < n_rows; ++r)
      power_transformer_impl<T>(row_w<T>(src, r), lam, nf, method);
    if (post_scale)
      for (int r = 0; r < n_rows; ++r)
        standard_scaler_impl<T>(row_w<T>(src, r), mp, sp, nf);
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_quantile_transformer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  // quantiles: [n_quantile_levels] - the percentile levels (0..1)
  // references: [n_quantile_levels, n_features] - feature values at each level
  auto rt = [&](size_t slot, const char* aname) {
    return resolve_t(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* quant_t = rt(1, "quantiles");
  const Tensor* ref_t = rt(2, "references");
  std::string output_dist = attr_s(attrs, "output_distribution", "uniform");

  if (!quant_t || !ref_t) {
    vs.put(out[0], std::move(src));
    return {};
  }

  const int nq = static_cast<int>(quant_t->numel());

  // The quantile levels and reference values are model parameters, so they
  // are read at full width and the interpolation runs in double; only the
  // write-back follows the tensor.
  Tensor q64, r64;
  const double* qlevs = view_w<double>(quant_t, q64);
  const double* refs_all = view_w<double>(ref_t, r64);
  const bool to_normal = (output_dist == "normal");
  // scikit-learn's QuantileTransformer._transform_col, forward: the average of
  // np.interp(x, values, levels) and -np.interp(-x, -values[::-1],
  // -levels[::-1]) (the two differ where values repeat), then the bounds, then
  // for normal output norm.ppf, clipped. BOUNDS_THRESHOLD is scikit-learn's.
  // (This interpolated one way with 1e-12 added to every denominator, and
  // skipped the bounds and the clip.)
  constexpr double kBounds = 1e-7;
  const double eps = std::numeric_limits<double>::epsilon();
  const double clip_min = ppnd16(kBounds - eps);
  const double clip_max = ppnd16(1.0 - (kBounds - eps));
  std::vector<double> nv(nq), nl(nq);
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int f = 0; f < nf; ++f) {
      const double* vals = refs_all + f * nq;
      for (int k = 0; k < nq; ++k) {  // reversed and negated
        nv[k] = -vals[nq - 1 - k];
        nl[k] = -qlevs[nq - 1 - k];
      }
      for (int r = 0; r < n_rows; ++r) {
        T* row = row_w<T>(src, r);
        const double x = static_cast<double>(row[f]);
        if (std::isnan(x)) continue;
        double q = 0.5 * (np_interp(x, vals, qlevs, nq) -
                          np_interp(-x, nv.data(), nl.data(), nq));
        const bool upper =
            to_normal ? x + kBounds > vals[nq - 1] : x == vals[nq - 1];
        const bool lower = to_normal ? x - kBounds < vals[0] : x == vals[0];
        if (upper) q = 1.0;
        if (lower) q = 0.0;
        if (to_normal) q = std::clamp(ppnd16(q), clip_min, clip_max);
        row[f] = static_cast<T>(q);
      }
    }
  });
  vs.put(out[0], std::move(src));
  return {};
}

// scipy's BSpline evaluation for the k+1 basis functions non-zero at x:
// the interval as _bspl.find_interval finds it (t[l] <= x < t[l+1] within
// [t[k], t[n]], x = t[n] in the last; outside, the first or last interval when
// extrapolating, else none), then de Boor's recursion (_deBoor_D), with
// derivative order nu in {0, 1}. Returns l, or -1 outside without
// extrapolation; h[a] is basis function l - k + a.
static int bspline_nonzero(const double* t, int n_t, int k, double x,
                           bool extrapolate, int nu, double* h) {
  const int n = n_t - k - 1;
  if (!(x >= t[k] && x <= t[n]) && !extrapolate) return -1;
  int l = k;
  while (l < n - 1 && x >= t[l + 1]) ++l;
  std::vector<double> hh(k + 1);
  h[0] = 1.0;
  for (int j = 1; j <= k - nu; ++j) {
    std::copy(h, h + j, hh.begin());
    h[0] = 0.0;
    for (int m = 1; m <= j; ++m) {
      const double xb = t[l + m], xa = t[l + m - j];
      if (xb == xa) {
        h[m] = 0.0;
        continue;
      }
      const double w = hh[m - 1] / (xb - xa);
      h[m - 1] += w * (xb - x);
      h[m] = w * (x - xa);
    }
  }
  for (int j = k - nu + 1; j <= k; ++j) {
    std::copy(h, h + j, hh.begin());
    h[0] = 0.0;
    for (int m = 1; m <= j; ++m) {
      const double xb = t[l + m], xa = t[l + m - j];
      if (xb == xa) {
        h[m] = 0.0;
        continue;
      }
      const double w = j * hh[m - 1] / (xb - xa);
      h[m - 1] -= w;
      h[m] = w;
    }
  }
  return l;
}

// All n_basis basis values (or first derivatives) at x; NaN outside without
// extrapolation.
static void bspline_all(const double* t, int n_t, int k, double x,
                        bool extrapolate, int nu, double* out, int n_basis) {
  std::vector<double> h(k + 1);
  std::fill(out, out + n_basis, 0.0);
  const int l = bspline_nonzero(t, n_t, k, x, extrapolate, nu, h.data());
  if (l < 0) {
    std::fill(out, out + n_basis, std::numeric_limits<double>::quiet_NaN());
    return;
  }
  for (int a = 0; a <= k; ++a) {
    const int b = l - k + a;
    if (b >= 0 && b < n_basis) out[b] = h[a];
  }
}

// scikit-learn's SplineTransformer.transform, feature by feature on the
// fitted (augmented) knots t:
//   inside [t[degree], t[-degree-1]] every mode evaluates the splines;
//   outside, "constant" sets the first (last) degree columns to their values
//   at the boundary and the rest to 0, "linear" continues those along their
//   derivative there (degree + 1 of them for degree <= 1), "continue" extends
//   the end polynomials, "periodic" wraps x into the period (its first degree
//   splines absorbing the wrapped ones), and "error" gives null;
//   a missing x gives null, or zeros with handle_missing = "zeros";
//   include_bias = false drops each feature's last spline.
static omle::rt::Status op_spline_transformer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  const int nf = src.n_cols;

  const Tensor* knots_t =
      resolve_t(vs, in, multi ? in.size() : 1, attrs, "knots");
  const int degree = attr_i(attrs, "degree", 3);
  const bool include_bias = attr_b(attrs, "include_bias", true);
  const std::string mode = attr_s(attrs, "extrapolation", "constant");
  const bool zeros = attr_s(attrs, "handle_missing", "error") == "zeros";
  if (!knots_t)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/SplineTransformer: knots are required"};
  if (mode != "constant" && mode != "linear" && mode != "continue" &&
      mode != "periodic" && mode != "error")
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.feature/SplineTransformer: unknown extrapolation '" + mode + "'"};

  // knots: [n_t, n_features], the augmented knot vector of each feature.
  const int n_t = (knots_t->n_cols == nf)
                      ? knots_t->n_rows
                      : static_cast<int>(knots_t->numel() / nf);
  const int n = n_t - degree - 1;  // B-splines on the knots
  const bool periodic = (mode == "periodic");
  const int n_splines = periodic ? n - degree : n;
  const int n_out = include_bias ? n_splines : n_splines - 1;
  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  Tensor kn64;
  const double* kp = view_w<double>(knots_t, kn64);

  Tensor result = with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    Tensor sview;
    const T* sp = view_w<T>(src, sview);
    Tensor res = dense_w<T>(n_rows, nf * n_out);
    T* dp = data_w<T>(res);
    std::vector<double> kk(n_t), basis(n), spl(n_splines);
    std::vector<double> f_min(n), f_max(n), fp_min(n), fp_max(n);
    for (int f = 0; f < nf; ++f) {
      for (int q = 0; q < n_t; ++q) kk[q] = kp[q * nf + f];
      const double xmin = kk[degree], xmax = kk[n];
      bspline_all(kk.data(), n_t, degree, xmin, true, 0, f_min.data(), n);
      bspline_all(kk.data(), n_t, degree, xmax, true, 0, f_max.data(), n);
      if (degree >= 1) {
        bspline_all(kk.data(), n_t, degree, xmin, true, 1, fp_min.data(), n);
        bspline_all(kk.data(), n_t, degree, xmax, true, 1, fp_max.data(), n);
      } else {
        std::fill(fp_min.begin(), fp_min.end(), 0.0);
        std::fill(fp_max.begin(), fp_max.end(), 0.0);
      }
      for (int r = 0; r < n_rows; ++r) {
        double x = static_cast<double>(sp[r * nf + f]);
        std::fill(spl.begin(), spl.end(), 0.0);
        if (std::isnan(x)) {
          if (!zeros) std::fill(spl.begin(), spl.end(), kNaN);
        } else if (mode == "continue" || mode == "error" || periodic) {
          if (periodic)
            x = (xmax - xmin > 0)
                    ? xmin + std::fmod(std::fmod(x - xmin, xmax - xmin) +
                                           (xmax - xmin),
                                       xmax - xmin)
                    : 0.0;
          bspline_all(kk.data(), n_t, degree, x, mode != "error", 0,
                      basis.data(), n);
          for (int b = 0; b < n; ++b) {
            if (b < n_splines)
              spl[b] += basis[b];
            else
              spl[b - n_splines] += basis[b];  // periodic wrap
          }
        } else if (x >= xmin && x <= xmax) {
          bspline_all(kk.data(), n_t, degree, x, true, 0, basis.data(), n);
          std::copy(basis.begin(), basis.begin() + n_splines, spl.begin());
        } else if (mode == "constant") {
          for (int j = 0; j < degree && j < n_splines; ++j) {
            if (x < xmin)
              spl[j] = f_min[j];
            else
              spl[n_splines - degree + j] = f_max[n_splines - degree + j];
          }
        } else {  // linear
          const int dd = degree <= 1 ? degree + 1 : degree;
          for (int j = 0; j < dd && j < n_splines; ++j) {
            if (x < xmin) {
              spl[j] = f_min[j] + (x - xmin) * fp_min[j];
            } else {
              const int q = n_splines - 1 - j;
              spl[q] = f_max[q] + (x - xmax) * fp_max[q];
            }
          }
        }
        for (int b = 0; b < n_out; ++b)
          dp[r * nf * n_out + f * n_out + b] = static_cast<T>(spl[b]);
      }
    }
    return res;
  });
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_polynomial_features(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  const int nf = src.n_cols;
  const bool is64 = (src.dtype == omle::rt::DataType::Float64);

  // If the powers matrix is stored (sklearn's t.powers_), use it for exact
  // feature order.
  const Tensor* powers_t =
      resolve_t(vs, in, multi ? in.size() : 1, attrs, "powers");
  if (powers_t && powers_t->n_rows > 0) {
    const int n_out = powers_t->n_rows;
    // The exponents do not depend on the row, so lift them out of the loop
    // rather than calling get() once per element per row.
    std::vector<int> pw(static_cast<std::size_t>(n_out) * nf);
    for (int c = 0; c < n_out; ++c)
      for (int f = 0; f < nf; ++f)
        pw[static_cast<std::size_t>(c) * nf + f] =
            static_cast<int>(powers_t->get(c, f));

    Tensor result = with_width(is64, [&](auto tag) {
      using T = decltype(tag);
      Tensor sview;
      const T* sp = view_w<T>(src, sview);
      Tensor res = dense_w<T>(n_rows, n_out);
      T* dp = data_w<T>(res);
      for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < n_out; ++c) {
          double val = 1.0;
          for (int f = 0; f < nf; ++f) {
            const int e = pw[static_cast<std::size_t>(c) * nf + f];
            if (e > 0)
              val *= std::pow(static_cast<double>(sp[r * nf + f]),
                              static_cast<double>(e));
          }
          dp[r * n_out + c] = static_cast<T>(val);
        }
      }
      return res;
    });
    vs.put(out[0], std::move(result));
    return {};
  }

  // Without powers: scikit-learn's terms in scikit-learn's order. The
  // constant once, if include_bias; then for each degree d from
  // max(1, min_degree) to max_degree, every multiset of d input columns (every
  // set, if interaction_only) as a sorted index tuple, in lexicographic order.
  // As exponent vectors: [1, x0, x1, x0^2, x0 x1, x1^2] for two columns.
  const int min_degree = std::max(1, attr_i(attrs, "min_degree", 0));
  const int max_degree = attr_i(attrs, "max_degree", 2);
  const bool interaction_only = attr_b(attrs, "interaction_only", false);
  const bool include_bias = attr_b(attrs, "include_bias", true);

  std::vector<std::vector<int>> combos;
  if (include_bias) combos.push_back(std::vector<int>(nf, 0));
  std::vector<int> idx;
  std::function<void(int, int)> gen = [&](int first, int remain) {
    if (remain == 0) {
      std::vector<int> e(nf, 0);
      for (int f : idx) ++e[f];
      combos.push_back(std::move(e));
      return;
    }
    for (int f = first; f < nf; ++f) {
      idx.push_back(f);
      gen(interaction_only ? f + 1 : f, remain - 1);
      idx.pop_back();
    }
  };
  for (int d = min_degree; d <= max_degree; ++d) gen(0, d);

  const int n_out = static_cast<int>(combos.size());
  Tensor result = with_width(is64, [&](auto tag) {
    using T = decltype(tag);
    Tensor sview;
    const T* sp = view_w<T>(src, sview);
    Tensor res = dense_w<T>(n_rows, n_out);
    T* dp = data_w<T>(res);
    for (int r = 0; r < n_rows; ++r) {
      for (int c = 0; c < n_out; ++c) {
        double val = 1.0;
        for (int f = 0; f < nf; ++f)
          val *= std::pow(static_cast<double>(sp[r * nf + f]),
                          static_cast<double>(combos[c][f]));
        dp[r * n_out + c] = static_cast<T>(val);
      }
    }
    return res;
  });
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_bucketizer(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;

  // boundaries and boundary_offsets: tensor-name attr or inline floats attr.
  // Use slot=in.size() so we never accidentally pick up a data column as a
  // parameter.
  // A bucket boundary is compared for exact ordering against the data, so it
  // has to be the boundary the model declared -- not the float32 narrowing
  // the loader also stores. A value sitting on a boundary falls in the wrong
  // bucket when the boundary has drifted by an ulp.
  const Tensor* bnd_t = resolve_t64(vs, in, in.size(), attrs, "boundaries");
  const Tensor* off_t = resolve_t(vs, in, in.size(), attrs, "boundary_offsets");

  std::optional<Tensor> bnd_tmp;
  if (!bnd_t) {
    auto it = attrs.find("boundaries");
    if (it != attrs.end() && it->second.kind == AttrVal::Kind::Floats) {
      const auto& fv = it->second.floats;
      // The inline attribute already holds doubles; materialising it into a
      // float32 tensor threw that away before the first comparison.
      bnd_tmp.emplace(
          Tensor::from_doubles(1, static_cast<int>(fv.size()),
                               std::vector<double>(fv.begin(), fv.end())));
      bnd_t = &*bnd_tmp;
    }
  }
  if (!bnd_t) return {};

  auto bucket_for = [&](double x, int col_idx) -> double {
    int bstart = 0, bend = static_cast<int>(bnd_t->numel());
    if (off_t && off_t->numel() > static_cast<std::size_t>(col_idx + 1)) {
      bstart = static_cast<int>(off_t->get(0, col_idx));
      bend = static_cast<int>(off_t->get(0, col_idx + 1));
    }
    int bucket = 0;
    for (int k = bstart; k < bend; ++k) {
      if (bnd_t->get(0, k) <= x)
        ++bucket;
      else
        break;
    }
    return static_cast<double>(bucket);
  };

  // One output, the inputs' logical columns side by side, column c bucketed
  // by its own boundaries. Up to 0.5.5 several inputs wrote input 0 alone.
  const Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;
  Tensor result(n_rows, nf);
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < nf; ++c)
      result.at(r, c) = static_cast<float>(bucket_for(src.get(r, c), c));
  vs.put(out[0], std::move(result));
  return {};
}

// With several inputs, the string and numeric branches of the category
// encoders read every logical column the way in[0] is read.
// A numeric column beside a string one would have str_at() called on it, which
// dereferences string storage it does not have. OneHotEncoder handles mixed
// columns per feature; these two do not, so they refuse the mix outright.
static omle::rt::Status require_uniform_string_inputs(
    const ValueStore& vs, const std::vector<std::string>& in, const char* op) {
  const bool first = vs.get(in[0]).is_string();
  for (std::size_t f = 1; f < in.size(); ++f)
    if (vs.get(in[f]).is_string() != first)
      return {omle::rt::ErrorCode::InvalidArgument,
              std::string("omle.feature/") + op + ": input '" + in[f] +
                  "' is " + (first ? "numeric" : "a string") + " but input '" +
                  in[0] + "' is " + (first ? "a string" : "numeric") +
                  "; its inputs must all be strings or all numeric"};
  return {};
}

static omle::rt::Status op_simple_imputer(ValueStore& vs, int n_rows,
                                          const std::vector<std::string>& in,
                                          const std::vector<std::string>& out,
                                          const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  const Tensor* stats =
      resolve_t(vs, in, multi ? in.size() : 1, attrs, "fill_tensor");

  // STRING inputs: a null (missing) string takes its column's fill, "" being
  // an ordinary value. A null fill leaves it null.
  if (vs.get(in[0]).is_string()) {
    auto st = require_uniform_string_inputs(vs, in, "Imputer");
    if (!st.ok()) return st;
    const LogicalCols lc(vs, in);
    const int nf = lc.size();
    if (stats && !stats->is_string())
      return {omle::rt::ErrorCode::InvalidArgument,
              "omle.feature/Imputer: STRING inputs need a STRING fill_tensor"};
    const std::string fill_value = attr_s(attrs, "fill_value");
    const bool has_fill_value = attrs.count("fill_value") > 0;
    Tensor res = Tensor::strings(n_rows, nf);
    for (int r = 0; r < n_rows; ++r)
      for (int f = 0; f < nf; ++f) {
        if (!lc.null(r, f)) {
          res.str_at(r, f) = lc.str(r, f);
        } else if (stats && static_cast<int>(stats->numel()) > f) {
          res.str_at(r, f) = stats->str_at(0, f);
          if (stats->str_is_null(0, f)) res.set_str_null(r, f);
        } else if (has_fill_value) {
          res.str_at(r, f) = fill_value;
        } else {
          res.set_str_null(r, f);
        }
      }
    vs.put(out[0], std::move(res));
    return {};
  }

  Tensor src = multi ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  const double fill_value = attr_float(attrs, "fill_value", 0.0);
  Tensor s64;
  const double* sp = view_w<double>(stats, s64);
  with_width(wants_f64(src), [&](auto tag) {
    using T = decltype(tag);
    for (int r = 0; r < n_rows; ++r) {
      T* row = row_w<T>(src, r);
      for (int f = 0; f < nf; ++f)
        if (is_nan_safe(row[f]))
          row[f] = static_cast<T>(sp ? sp[f] : fill_value);
    }
  });
  vs.put(out[0], std::move(src));
  return {};
}

static omle::rt::Status op_missing_indicator(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  // The logical columns of every input, in order. A missing value is NaN, or
  // a null string ("" is an ordinary value).
  const LogicalCols lc(vs, in);
  const int nf = lc.size();
  auto missing = [&](int r, int f) {
    return lc.is_string(f) ? lc.null(r, f) : std::isnan(lc.num(r, f));
  };
  const std::string mode = attr_s(attrs, "features_mode", "missing_only");
  if (mode != "missing_only" && mode != "all")
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.feature/MissingIndicator: unknown features_mode '" + mode + "'"};
  std::vector<int> indices;
  if (mode == "missing_only")
    for (double v : attr_values(vs, attrs, "feature_indices"))
      indices.push_back(static_cast<int>(v));
  if (mode == "all" || attrs.find("feature_indices") == attrs.end())
    for (int f = 0; f < nf; ++f) indices.push_back(f);
  for (int f : indices)
    if (f < 0 || f >= nf)
      return {omle::rt::ErrorCode::InvalidArgument,
              "omle.feature/MissingIndicator: feature index " +
                  std::to_string(f) + " is out of range"};
  // error_on_new: a column with no missing values at fit time that has one
  // now is an error, as scikit-learn raises it.
  if (mode == "missing_only" && attr_b(attrs, "error_on_new", true)) {
    std::vector<bool> listed(nf, false);
    for (int f : indices) listed[f] = true;
    for (int f = 0; f < nf; ++f)
      if (!listed[f])
        for (int r = 0; r < n_rows; ++r)
          if (missing(r, f))
            return {omle::rt::ErrorCode::InvalidArgument,
                    "omle.feature/MissingIndicator: column " +
                        std::to_string(f) +
                        " has missing values it had none of when fitted "
                        "(error_on_new)"};
  }
  Tensor result(n_rows, static_cast<int>(indices.size()));
  for (int r = 0; r < n_rows; ++r)
    for (int j = 0; j < (int)indices.size(); ++j)
      result.at(r, j) = missing(r, indices[j]) ? 1.0f : 0.0f;
  vs.put(out[0], std::move(result));
  return {};
}

// ── on_unknown / on_missing "error" (omle.feature 0.5) ───────────────────────
//
// After an encoder runs, its row errors: a cell that matches no category of
// its column (on_unknown), or is missing (on_missing) where the categories do
// not include the missing value itself. The lookup is the encoders' own: a
// string is compared exactly, a null category matches a null; a number is
// compared exactly with the categories as numbers. Run only when a policy is
// "error", so a model that asks for none pays nothing.
static OperatorFn with_row_policies(OperatorFn op, const char* cats_attr,
                                    const char* offsets_attr,
                                    size_t cats_slot) {
  return [op = std::move(op), cats_attr, offsets_attr, cats_slot](
             ValueStore& vs, int n_rows, const std::vector<std::string>& in,
             const std::vector<std::string>& out,
             const AttributeMap& attrs) -> omle::rt::Status {
    auto st = op(vs, n_rows, in, out, attrs);
    const bool on_unknown = attr_s(attrs, "on_unknown") == "error";
    const bool on_missing = attr_s(attrs, "on_missing") == "error";
    if (!st.ok() || out.empty() || in.empty() || (!on_unknown && !on_missing))
      return st;
    // With several inputs every one is data, and the tables are attributes;
    // with one, the table may be the input in cats_slot.
    const bool multi = in.size() > 1;
    const std::vector<std::string> data =
        multi ? in : std::vector<std::string>{in[0]};
    const Tensor* cats =
        resolve_t64(vs, in, multi ? in.size() : cats_slot, attrs, cats_attr);
    const Tensor* offsets =
        offsets_attr ? resolve_t(vs, in, multi ? in.size() : cats_slot + 1,
                                 attrs, offsets_attr)
                     : nullptr;
    if (!cats) return st;
    const LogicalCols lc(vs, data);
    const int nf = lc.size();
    const int n_cats = static_cast<int>(cats->numel());
    const auto bound = [&](int f) {
      if (offsets && offsets->numel() > static_cast<std::size_t>(f))
        return std::min(static_cast<int>(offsets->get(0, f)), n_cats);
      return f == 0 ? 0 : n_cats;
    };
    const bool str_cats = cats->is_string();
    const bool str_in = vs.get(data[0]).is_string();
    std::vector<double> cat_num(n_cats,
                                std::numeric_limits<double>::quiet_NaN());
    if (!str_cats || !str_in)
      for (int k = 0; k < n_cats; ++k) {
        if (!str_cats) {
          cat_num[k] = cats->get(0, k);
        } else if (!cats->str_is_null(0, k)) {
          try {
            cat_num[k] = std::stod(cats->str_at(0, k));
          } catch (...) {
          }
        }
      }
    for (int f = 0; f < nf; ++f) {
      const int lo = bound(f), hi = offsets ? bound(f + 1) : n_cats;
      bool has_missing = false;
      std::unordered_set<std::string> str_set;
      std::unordered_set<double> num_set;
      for (int k = lo; k < hi; ++k) {
        if (str_cats && str_in) {
          if (cats->str_is_null(0, k))
            has_missing = true;
          else
            str_set.insert(cats->str_at(0, k));
        } else if (std::isnan(cat_num[k])) {
          has_missing = true;
        } else {
          num_set.insert(cat_num[k] == 0.0 ? 0.0 : cat_num[k]);
        }
      }
      for (int r = 0; r < n_rows; ++r) {
        bool missing, known = false;
        std::string shown;
        if (str_in) {
          missing = lc.null(r, f);
          if (!missing) {
            const std::string& x = lc.str(r, f);
            shown = "'" + x + "'";
            if (str_cats) {
              known = str_set.count(x) > 0;
            } else {
              try {
                const double v = std::stod(x);
                known = num_set.count(v == 0.0 ? 0.0 : v) > 0;
              } catch (...) {
              }
            }
          }
        } else {
          const double v = lc.num(r, f);
          missing = std::isnan(v);
          shown = std::to_string(v);
          known = !missing && num_set.count(v == 0.0 ? 0.0 : v) > 0;
        }
        const std::string col =
            nf > 1 ? " of input column " + std::to_string(f) : "";
        if (missing && on_missing && !has_missing)
          vs.add_row_error(out[0], r, "a missing value" + col);
        else if (!missing && !known && on_unknown)
          vs.add_row_error(
              out[0], r,
              "the value " + shown + " is not a known category" + col);
      }
    }
    return st;
  };
}

static omle::rt::Status op_label_encoder(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};

  // The inputs' logical columns are encoded into one output, in order. With
  // several inputs every slot is data, so labels/offsets come from attrs;
  // with one, in[1]/in[2] may hold them.
  const bool multi = in.size() > 1;
  const size_t labels_slot =
      multi ? in.size() : 1;  // out-of-range → attrs only
  const size_t offsets_slot = multi ? in.size() : 2;

  const LogicalCols lc(vs, in);
  const int nf = lc.size();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  // Encoded indices are small integers, exact either way, but the no-label
  // branch below degenerates to a pass-through -- and that has to carry the
  // input's width through untouched.
  OutBuf result(any_f64(vs, in), n_rows, nf);

  const Tensor* labels_t = resolve_t64(vs, in, labels_slot, attrs, "labels");
  const Tensor* offsets_t =
      resolve_t(vs, in, offsets_slot, attrs, "label_offsets");

  // Build per-feature label spans from the flat labels tensor + offsets.
  // offsets[f] and offsets[f+1] delimit labels for feature f.
  // Fall back to treating the whole labels tensor as a single-feature list.
  auto feat_begin = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f))
      return static_cast<int>(offsets_t->get(0, f));
    return 0;
  };
  auto feat_end = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f + 1))
      return static_cast<int>(offsets_t->get(0, f + 1));
    return labels_t ? static_cast<int>(labels_t->numel()) : 0;
  };

  const bool is_str = vs.get(in[0]).is_string();
  if (is_str) {
    if (!labels_t || !labels_t->is_string()) {
      for (int r = 0; r < n_rows; ++r)
        for (int f = 0; f < nf; ++f) result.set(r, f, kNaN);
    } else {
      for (int r = 0; r < n_rows; ++r) {
        for (int f = 0; f < nf; ++f) {
          const std::string& x = lc.str(r, f);
          double idx = kNaN;
          const bool null = lc.null(r, f);
          const int lo = feat_begin(f), hi = feat_end(f);
          for (int k = lo; k < hi; ++k) {
            if (cat_matches(*labels_t, k, x, null)) {
              idx = static_cast<double>(k - lo);
              break;
            }
          }
          result.set(r, f, idx);
        }
      }
    }
  } else {
    // Numeric input: parse labels to numbers and match by value.
    if (!labels_t) {
      for (int r = 0; r < n_rows; ++r)
        for (int f = 0; f < nf; ++f) result.set(r, f, lc.num(r, f));
    } else {
      // The match below is exact equality, so probe and table must agree bit
      // for bit. Both were float: a label id past 2^24 shared its float32
      // representation with its neighbour, and reading the probe through at()
      // reinterpreted float64 storage as float so nothing matched at all.
      const int n_total = static_cast<int>(labels_t->numel());
      std::vector<double> label_vals(n_total, kNaN);
      if (labels_t->is_string()) {
        for (int k = 0; k < n_total; ++k) {
          try {
            label_vals[k] = std::stod(labels_t->str_at(0, k));
          } catch (...) {
            label_vals[k] = kNaN;
          }
        }
      } else {
        for (int k = 0; k < n_total; ++k) label_vals[k] = labels_t->get(0, k);
      }
      for (int r = 0; r < n_rows; ++r) {
        for (int f = 0; f < nf; ++f) {
          const double x = lc.num(r, f);
          double idx = kNaN;
          const int lo = feat_begin(f), hi = feat_end(f);
          for (int k = lo; k < hi; ++k) {
            const double lv = label_vals[k];
            const double match =
                std::isnan(lv) ? static_cast<double>(k - lo) : lv;
            if (match == x) {
              idx = static_cast<double>(k - lo);
              break;
            }
          }
          result.set(r, f, idx);
        }
      }
    }
  }
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_one_hot_encoder(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};

  // The inputs' logical columns are encoded into one output, their blocks
  // side by side. With several inputs every slot is data, so
  // categories/offsets come from attrs; with one, in[1]/in[2] may hold them.
  const bool multi = in.size() > 1;
  const size_t cats_slot = multi ? in.size() : 1;  // out-of-range → attrs only
  const size_t off_slot = multi ? in.size() : 2;
  const Tensor* cats_t = resolve_t(vs, in, cats_slot, attrs, "categories");
  const Tensor* offsets_t =
      resolve_t(vs, in, off_slot, attrs, "category_offsets");

  const LogicalCols lc(vs, in);
  const int nf = lc.size();

  // Inputs need not agree on dtype -- a ColumnTransformer can one-hot a
  // string column beside an integer one -- so each logical column is read by
  // its own tensor's type.
  std::vector<char> feat_is_str(nf, 0);
  for (int f = 0; f < nf; ++f) feat_is_str[f] = lc.is_string(f) ? 1 : 0;

  // category_offsets comes from the model file and is not guaranteed to agree
  // with the length of the categories tensor, so every bound derived from it is
  // clamped: both branches below index the category block directly by k.
  const int n_cats = cats_t ? static_cast<int>(cats_t->numel()) : 0;
  auto feat_begin = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f))
      return std::min(static_cast<int>(offsets_t->get(0, f)), n_cats);
    return 0;
  };
  auto feat_end = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f + 1))
      return std::min(static_cast<int>(offsets_t->get(0, f + 1)), n_cats);
    return n_cats;
  };
  int total = 0;
  for (int f = 0; f < nf; ++f) total += feat_end(f) - feat_begin(f);

  Tensor result(n_rows, total, 0.0f);
  const bool cats_are_str = cats_t && cats_t->is_string();
  for (int r = 0; r < n_rows; ++r) {
    int out_off = 0;
    for (int f = 0; f < nf; ++f) {
      const int lo = feat_begin(f), hi = feat_end(f);
      if (feat_is_str[f]) {
        // String input: match each cell against its feature's categories.
        if (cats_are_str) {
          const bool null = lc.null(r, f);
          const std::string& x = lc.str(r, f);
          for (int k = lo; k < hi; ++k) {
            if (cat_matches(*cats_t, k, x, null)) {
              result.at(r, out_off + (k - lo)) = 1.0f;
              break;
            }
          }
        }
      } else {
        // get() is the dtype-generic reader; at() is float32-only and would
        // reinterpret a float64 column's storage.
        const double x = lc.num(r, f);
        if (cats_t && !cats_are_str) {
          // Numeric input against numeric categories: match by value. The
          // operator spec defines this as "fitted one-hot category lookup",
          // so a value of 3 selects the category 3, not the fourth column.
          for (int k = lo; k < hi; ++k) {
            if (cats_t->get(0, k) == x) {
              result.at(r, out_off + (k - lo)) = 1.0f;
              break;
            }
          }
        } else {
          // Numeric input against string categories cannot be matched. Keep
          // the historical ordinal-index reading rather than silently
          // changing what existing models of this shape already compute.
          const int idx = static_cast<int>(x);
          if (idx >= 0 && idx < (hi - lo)) result.at(r, out_off + idx) = 1.0f;
        }
      }
      out_off += hi - lo;
    }
  }
  vs.put(out[0], std::move(result));
  return {};
}

// Category blocks at least this long are looked up through a hash index built
// once per call; shorter ones are scanned, which is faster at that size.
static constexpr int kIndexedLookupMin = 32;

static omle::rt::Status op_ordinal_encoder(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};

  // The inputs' logical columns are encoded into one output, in order. With
  // several inputs every slot is data, so categories/offsets come from attrs;
  // with one, in[1]/in[2] may hold them.
  const bool multi = in.size() > 1;
  const size_t cats_slot = multi ? in.size() : 1;  // out-of-range → attrs only
  const size_t offsets_slot = multi ? in.size() : 2;

  const LogicalCols lc(vs, in);
  const int nf = lc.size();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  const Tensor* cats_t = resolve_t64(vs, in, cats_slot, attrs, "categories");
  const Tensor* offsets_t =
      resolve_t(vs, in, offsets_slot, attrs, "category_offsets");
  // Optional: float64 lookup values (one per category). When present, return
  // values[k-lo] instead of the ordinal index k-lo. Used by target/count
  // encoders.
  const Tensor* values_t =
      resolve_t64(vs, in, in.size(), attrs, "encoded_values");
  // Optional: per-feature fallback for unseen categories (one float per
  // feature).
  const Tensor* unknown_t =
      resolve_t64(vs, in, in.size(), attrs, "default_values");

  // Without encoded_values the output is an ordinal index and the operator is
  // a pass-through when there are no categories, so it follows the input's
  // width. With them it is a target or count encoder: the values are means,
  // genuinely continuous, and rounding them to float32 before a downstream
  // tree compares them against a float64 split threshold is how a row ends up
  // on the wrong side of the branch.
  const bool f64_out =
      any_f64(vs, in) ||
      (values_t && values_t->dtype == omle::rt::DataType::Float64);
  OutBuf result(f64_out, n_rows, nf);

  // category_offsets comes from the model file and is not guaranteed to agree
  // with the length of the categories tensor, so every bound derived from it is
  // clamped: both branches below index the category block directly by k.
  const int n_cats = cats_t ? static_cast<int>(cats_t->numel()) : 0;
  auto feat_begin = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f))
      return std::min(static_cast<int>(offsets_t->get(0, f)), n_cats);
    return 0;
  };
  auto feat_end = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f + 1))
      return std::min(static_cast<int>(offsets_t->get(0, f + 1)), n_cats);
    return n_cats;
  };
  // Return the encoded value for position pos within feature f's category
  // block.
  auto encode_val = [&](int f, int pos) -> double {
    if (values_t &&
        values_t->numel() > static_cast<std::size_t>(feat_begin(f) + pos))
      return values_t->get(0, feat_begin(f) + pos);
    return static_cast<double>(pos);
  };
  // Return the fallback (unseen category) value for feature f.
  auto unseen_val = [&](int f) -> double {
    if (unknown_t && unknown_t->numel() > static_cast<std::size_t>(f))
      return unknown_t->get(0, f);
    return kNaN;
  };

  if (multi) {
    auto st = require_uniform_string_inputs(vs, in, "OrdinalEncoder");
    if (!st.ok()) return st;
  }
  const bool is_str = vs.get(in[0]).is_string();
  if (is_str) {
    if (!cats_t || !cats_t->is_string()) {
      for (int r = 0; r < n_rows; ++r)
        for (int f = 0; f < nf; ++f) result.set(r, f, kNaN);
    } else {
      // A linear scan per cell is O(rows x categories); for a large table
      // (CatBoost combination CTRs reach tens of thousands of entries) index
      // each feature's block once per call instead. emplace keeps the first
      // occurrence, which is the category the scan would have stopped at.
      std::vector<std::unordered_map<std::string_view, int>> index(nf);
      for (int f = 0; f < nf; ++f) {
        const int lo = feat_begin(f), hi = feat_end(f);
        if (hi - lo < kIndexedLookupMin) continue;
        index[f].reserve(static_cast<std::size_t>(hi - lo));
        for (int k = lo; k < hi; ++k)
          if (!cats_t->str_is_null(0, k))  // a null category is scanned for
            index[f].emplace(cats_t->str_at(0, k), k - lo);
      }
      for (int r = 0; r < n_rows; ++r) {
        for (int f = 0; f < nf; ++f) {
          const std::string& x = lc.str(r, f);
          const int lo = feat_begin(f), hi = feat_end(f);
          double ord = unseen_val(f);
          const bool null = lc.null(r, f);
          if (!null && !index[f].empty()) {
            auto it = index[f].find(x);
            if (it != index[f].end()) ord = encode_val(f, it->second);
          } else {
            for (int k = lo; k < hi; ++k) {
              if (cat_matches(*cats_t, k, x, null)) {
                ord = encode_val(f, k - lo);
                break;
              }
            }
          }
          result.set(r, f, ord);
        }
      }
    }
  } else {
    if (!cats_t) {
      for (int r = 0; r < n_rows; ++r)
        for (int f = 0; f < nf; ++f) result.set(r, f, lc.num(r, f));
    } else {
      // Exact-equality lookup: probe and table have to agree bit for bit, so
      // neither may pass through float on the way here.
      const int n_total = n_cats;
      std::vector<double> cat_vals(n_total, kNaN);
      if (cats_t->is_string()) {
        for (int k = 0; k < n_total; ++k) {
          try {
            cat_vals[k] = std::stod(cats_t->str_at(0, k));
          } catch (...) {
            cat_vals[k] = kNaN;
          }
        }
      } else {
        for (int k = 0; k < n_total; ++k) cat_vals[k] = cats_t->get(0, k);
      }
      // Indexed as in the string branch. The key is the value the scan
      // compares against: an unparseable (NaN) category matches its own
      // position. +0.0 and -0.0 compare equal, so both are keyed as +0.0; a
      // NaN probe matches nothing, as in the scan.
      auto key_of = [](double v) { return v == 0.0 ? 0.0 : v; };
      std::vector<std::unordered_map<double, int>> index(nf);
      for (int f = 0; f < nf; ++f) {
        const int lo = feat_begin(f), hi = feat_end(f);
        if (hi - lo < kIndexedLookupMin) continue;
        index[f].reserve(static_cast<std::size_t>(hi - lo));
        for (int k = lo; k < hi; ++k) {
          const double cv = cat_vals[k];
          index[f].emplace(
              key_of(std::isnan(cv) ? static_cast<double>(k - lo) : cv),
              k - lo);
        }
      }
      for (int r = 0; r < n_rows; ++r) {
        for (int f = 0; f < nf; ++f) {
          const double x = lc.num(r, f);
          const int lo = feat_begin(f), hi = feat_end(f);
          double ord = unseen_val(f);
          if (!index[f].empty()) {
            if (!std::isnan(x)) {
              auto it = index[f].find(key_of(x));
              if (it != index[f].end()) ord = encode_val(f, it->second);
            }
          } else {
            for (int k = lo; k < hi; ++k) {
              const double cv = cat_vals[k];
              const double match =
                  std::isnan(cv) ? static_cast<double>(k - lo) : cv;
              if (match == x) {
                ord = encode_val(f, k - lo);
                break;
              }
            }
          }
          result.set(r, f, ord);
        }
      }
    }
  }
  // One output per input, ys[i] = column i, as the spec defines ys; a single
  // output holds every column, [n_rows, nf]. Up to 0.5.5 only out[0] was
  // written, so a node naming more outputs left the rest unset.
  vs.put(out[0], result.take());
  return {};
}

// LabelBinarizer: with K = 2 classes one column, pos_label where x is
// classes[1]; otherwise one column per class. Labels match by value: a string
// as itself, a number by its shortest decimal form, so a numeric column meets
// the string labels a converter records.
static omle::rt::Status op_label_binarizer(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  std::vector<std::string> classes;
  if (!attr_keys(vs, in, 1, attrs, "classes", classes) || classes.size() < 2)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/LabelBinarizer: classes needs at least two labels"};
  const float neg = static_cast<float>(attr_i(attrs, "neg_label", 0));
  const float pos = static_cast<float>(attr_i(attrs, "pos_label", 1));
  const int K = static_cast<int>(classes.size());
  std::unordered_map<std::string, int> index;
  for (int k = K - 1; k >= 0; --k) index[classes[k]] = k;
  const int width = K == 2 ? 1 : K;
  Tensor result(n_rows, width, neg);
  const int nc = std::max(src.n_cols, 1);
  for (int r = 0; r < n_rows; ++r) {
    if (cell_missing(src, r * nc)) continue;
    auto it = index.find(cell_key(src, r * nc));
    if (it == index.end()) continue;
    if (K == 2) {
      if (it->second == 1) result.at(r, 0) = pos;
    } else {
      result.at(r, it->second) = pos;
    }
  }
  vs.put(out[0], std::move(result));
  return {};
}

// MultiLabelBinarizer: 1 where a row's labels include classes[k]. Padding
// (the empty string, or NaN) and unknown labels are ignored.
static omle::rt::Status op_multi_label_binarizer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  std::vector<std::string> classes;
  if (!attr_keys(vs, in, 1, attrs, "classes", classes))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/MultiLabelBinarizer: classes is required"};
  const int K = static_cast<int>(classes.size());
  std::unordered_map<std::string, int> index;
  for (int k = K - 1; k >= 0; --k) index[classes[k]] = k;
  const int nc = std::max(src.n_cols, 1);
  Tensor result(n_rows, K, 0.0f);
  for (int r = 0; r < n_rows; ++r)
    for (int l = 0; l < nc; ++l) {
      const int i = r * nc + l;
      if (cell_missing(src, i)) continue;
      const std::string key = cell_key(src, i);
      if (key.empty()) continue;
      auto it = index.find(key);
      if (it != index.end()) result.at(r, it->second) = 1.0f;
    }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_target_encoder(ValueStore& vs, int n_rows,
                                          const std::vector<std::string>& in,
                                          const std::vector<std::string>& out,
                                          const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};

  // The inputs' logical columns, encoded into one output in order.
  const bool multi = in.size() > 1;
  const LogicalCols lc(vs, in);
  const int nf = lc.size();

  // Attribute tensors. With several inputs all data slots are taken, so
  // cats/enc/offsets/default come exclusively from attrs.
  const size_t data_slots = multi ? in.size() : 1;
  const Tensor* cats_t = resolve_t64(vs, in, data_slots, attrs, "categories");
  // The encodings are target means -- genuinely continuous, and the whole
  // point of the operator. Read the undegraded constants so a float32 result
  // rounds once here rather than twice.
  const Tensor* enc_t =
      resolve_t64(vs, in, data_slots + 1, attrs, "encoded_values");
  const Tensor* offsets_t =
      resolve_t(vs, in, data_slots + 2, attrs, "category_offsets");
  const Tensor* default_t =
      resolve_t64(vs, in, data_slots + 3, attrs, "default_values");

  if (!cats_t || !enc_t) {
    vs.put(out[0], vs.get(in[0]));
    return {};
  }

  if (multi) {
    auto st = require_uniform_string_inputs(vs, in, "TargetEncoder");
    if (!st.ok()) return st;
  }

  // Offset helpers: feat_begin/feat_end give the [lo, hi) index range in the
  // flat cats/enc arrays for feature f. Falls back to equal-split when no
  // category_offsets attribute is present (backward compat with old models).
  //
  // Both are clamped to the shorter of the two tables they index, as in
  // OrdinalEncoder: the offsets come from the model file, and the loader only
  // checks them when the tables are attributes.
  // A multiclass target encodes each category as K values (encoded_values
  // [C_total, K], default_values [F, K]) and gives K columns per feature.
  const int n_classes =
      attr_s(attrs, "target_kind", "regression") == "multiclass"
          ? std::max<int>(
                1, static_cast<int>(enc_t->numel() /
                                    std::max<size_t>(1, cats_t->numel())))
          : 1;
  const int n_cats = static_cast<int>(std::min(
      cats_t->numel(), enc_t->numel() / static_cast<size_t>(n_classes)));
  auto feat_begin = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f))
      return std::clamp(static_cast<int>(offsets_t->get(0, f)), 0, n_cats);
    return std::min(f * (n_cats / nf), n_cats);
  };
  auto feat_end = [&](int f) -> int {
    if (offsets_t && offsets_t->numel() > static_cast<std::size_t>(f + 1))
      return std::clamp(static_cast<int>(offsets_t->get(0, f + 1)), 0, n_cats);
    return std::min((f + 1) * (n_cats / nf), n_cats);
  };
  auto default_val = [&](int f, int j) -> double {
    const std::size_t at = static_cast<std::size_t>(f) * n_classes + j;
    if (default_t && default_t->numel() > at)
      return default_t->get(0, static_cast<int>(at));
    return 0.0;
  };
  auto encoded = [&](int k, int j) -> double {
    return enc_t->get(0, k * n_classes + j);
  };

  // Target encodings are means: continuous, and typically float64 in the
  // source model. Keep that width when the table has it, for the same reason
  // as OrdinalEncoder's encoded_values -- these feed tree splits.
  const bool f64_out =
      any_f64(vs, in) || (enc_t->dtype == omle::rt::DataType::Float64);
  OutBuf result(f64_out, n_rows, nf * n_classes);
  const bool is_str = vs.get(in[0]).is_string();

  if (is_str && cats_t->is_string()) {
    // String categorical input path (e.g. category_encoders).
    for (int r = 0; r < n_rows; ++r) {
      for (int f = 0; f < nf; ++f) {
        const std::string& x = lc.str(r, f);
        int hit = -1;
        const bool null = lc.null(r, f);
        const int lo = feat_begin(f), hi = feat_end(f);
        for (int k = lo; k < hi; ++k) {
          if (cat_matches(*cats_t, k, x, null)) {
            hit = k;
            break;
          }
        }
        for (int j = 0; j < n_classes; ++j)
          result.set(r, f * n_classes + j,
                     hit < 0 ? default_val(f, j) : encoded(hit, j));
      }
    }
  } else {
    // Numeric (ordinal-code) input path (e.g. sklearn TargetEncoder).
    //
    // The lookup below is an exact equality against the category value, so
    // the table and the probe have to agree bit for bit. Holding the table in
    // float means a category id above 2^24 collides with its neighbour -- and
    // reading the probe through at() reinterpreted a float64 column as float
    // outright, so nothing matched and every row fell back to the default.
    const int n_total = static_cast<int>(cats_t->numel());
    std::vector<double> cat_vals(n_total);
    if (cats_t->is_string()) {
      for (int k = 0; k < n_total; ++k) {
        try {
          cat_vals[k] = std::stod(cats_t->str_at(0, k));
        } catch (...) {
          cat_vals[k] = std::numeric_limits<double>::quiet_NaN();
        }
      }
    } else {
      for (int k = 0; k < n_total; ++k) cat_vals[k] = cats_t->get(0, k);
    }
    for (int r = 0; r < n_rows; ++r) {
      for (int f = 0; f < nf; ++f) {
        const double x = lc.num(r, f);
        int hit = -1;
        const int lo = feat_begin(f), hi = feat_end(f);
        for (int k = lo; k < hi; ++k) {
          if (cat_vals[k] == x) {
            hit = k;
            break;
          }
        }
        for (int j = 0; j < n_classes; ++j)
          result.set(r, f * n_classes + j,
                     hit < 0 ? default_val(f, j) : encoded(hit, j));
      }
    }
  }
  vs.put(out[0], result.take());
  return {};
}

// Discretizer: each logical input column has its own intervals, slice
// bin_offsets[j] : bin_offsets[j + 1] of the concatenated definitions (every
// interval applies to every column when bin_offsets is absent). The first
// interval holding the value gives bin_values; none gives default_value, and a
// missing value map_missing_to, each NaN when absent. One output per input,
// or one for all of them.
static omle::rt::Status op_discretize(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  auto bad = [](const std::string& why) -> omle::rt::Status {
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/Discretizer: " + why};
  };
  // Bin edges decide which side of a boundary a value lands on, so they are
  // read at their declared width.
  const std::vector<double> left = attr_values(vs, attrs, "bin_left");
  const std::vector<double> right = attr_values(vs, attrs, "bin_right");
  const std::vector<double> vals = attr_values(vs, attrs, "bin_values");
  const size_t K = left.size();
  if (right.size() != K || vals.size() != K)
    return bad("bin_left, bin_right and bin_values differ in length");
  std::vector<double> lc = attr_values(vs, attrs, "left_closed");
  std::vector<double> rc = attr_values(vs, attrs, "right_closed");
  lc.resize(K, 1.0);
  rc.resize(K, 1.0);
  auto scalar_attr = [&](const char* name, double& v) {
    auto it = attrs.find(name);
    if (it == attrs.end()) return;
    if (it->second.kind == AttrVal::Kind::Float) v = it->second.f;
    if (it->second.kind == AttrVal::Kind::Int)
      v = static_cast<double>(it->second.i);
  };
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  double def_val = kNaN, miss_val = kNaN;
  scalar_attr("default_value", def_val);
  scalar_attr("map_missing_to", miss_val);

  int F = 0;
  for (const auto& nm : in) F += std::max(vs.get(nm).n_cols, 1);
  const std::vector<double> off = attr_values(vs, attrs, "bin_offsets");
  const bool shared = off.empty();  // every interval for every column
  if (!shared && static_cast<int>(off.size()) != F + 1)
    return bad("bin_offsets needs one entry per input column, plus one");
  const bool f64 = attr_s(attrs, "output_dtype", "FLOAT32") == "FLOAT64";

  OutBuf all(f64, n_rows, F);
  int col = 0;
  for (const auto& nm : in) {
    const Tensor& src = vs.get(nm);
    const int w = std::max(src.n_cols, 1);
    for (int c = 0; c < w; ++c, ++col) {
      const size_t a = shared ? 0 : static_cast<size_t>(off[col]);
      const size_t b = shared ? K : static_cast<size_t>(off[col + 1]);
      if (a > b || b > K) return bad("bin_offsets are out of range");
      for (int r = 0; r < n_rows; ++r) {
        const double x = src.get(r, c);
        double v = def_val;
        if (std::isnan(x)) {
          v = miss_val;
        } else {
          for (size_t k = a; k < b; ++k) {
            const bool in_l = lc[k] != 0.0 ? x >= left[k] : x > left[k];
            const bool in_r = rc[k] != 0.0 ? x <= right[k] : x < right[k];
            if (in_l && in_r) {
              v = vals[k];
              break;
            }
          }
        }
        all.set(r, col, v);
      }
    }
  }
  vs.put(out[0], all.take());
  return {};
}

static omle::rt::Status op_norm_continuous(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  // Every input is data: their logical columns side by side, in one output.
  // Several inputs used to read in[1..3] as the parameters and drop the rest.
  const Tensor src =
      in.size() > 1 ? concat_inputs(vs, in, n_rows) : vs.get(in[0]);
  const int nf = src.n_cols;

  const Tensor* orig_t = resolve_t(vs, in, in.size(), attrs, "orig_points");
  const Tensor* norm_t = resolve_t(vs, in, in.size(), attrs, "norm_points");
  const Tensor* off_t = resolve_t(vs, in, in.size(), attrs, "point_offsets");

  if (!orig_t || !norm_t) return {};

  // Number of output features is determined by point_offsets (n+1 values → n
  // features). Falls back to input column count when point_offsets is absent.
  const int nf_out = (off_t && static_cast<int>(off_t->numel()) >= 2)
                         ? static_cast<int>(off_t->numel()) - 1
                         : nf;

  // The spec's default is as_is: extrapolate along the end segments.
  const std::string treatment = attr_s(attrs, "outlier_treatment", "as_is");
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  double miss_val = kNaN;  // map_missing_to, for a missing input or outlier
  if (auto it = attrs.find("map_missing_to"); it != attrs.end()) {
    if (it->second.kind == AttrVal::Kind::Float) miss_val = it->second.f;
    if (it->second.kind == AttrVal::Kind::Int)
      miss_val = static_cast<double>(it->second.i);
  }

  // The interpolation below already runs in double -- every operand comes
  // through get(). Only the write-back was float32, which threw that away
  // for a float64 input; OutBuf keeps the input's width instead.
  OutBuf result(wants_f64(src), n_rows, nf_out);
  for (int f = 0; f < nf_out; ++f) {
    int bstart = 0, bend = static_cast<int>(orig_t->numel());
    if (off_t && static_cast<int>(off_t->numel()) > f)
      bstart = static_cast<int>(off_t->get(0, f));
    if (off_t && static_cast<int>(off_t->numel()) > f + 1)
      bend = static_cast<int>(off_t->get(0, f + 1));
    const int n_pts = bend - bstart;

    // y on the segment [lo, lo + 1], extended past its ends for as_is.
    auto on_segment = [&](int lo, double x) {
      const double x_lo = orig_t->get(0, lo), x_hi = orig_t->get(0, lo + 1);
      const double y_lo = norm_t->get(0, lo), y_hi = norm_t->get(0, lo + 1);
      return y_lo + (x - x_lo) / (x_hi - x_lo) * (y_hi - y_lo);
    };

    for (int r = 0; r < n_rows; ++r) {
      const double x = src.get(r, f);
      double y;
      if (std::isnan(x)) {
        y = miss_val;
      } else if (n_pts == 0) {
        y = x;
      } else if (n_pts == 1) {
        y = norm_t->get(0, bstart);
      } else {
        const double x0 = orig_t->get(0, bstart);
        const double xN = orig_t->get(0, bend - 1);
        // The breakpoints themselves are inside the range: only a value
        // strictly beyond an end is an outlier.
        if (x < x0 || x > xN) {
          if (treatment == "as_extreme_values")
            y = norm_t->get(0, x < x0 ? bstart : bend - 1);
          else if (treatment == "as_missing_values")
            y = miss_val;
          else
            y = on_segment(x < x0 ? bstart : bend - 2, x);
        } else {
          // Binary search for the bracket [lo, lo + 1] holding x.
          int lo = bstart, hi = bend - 1;
          while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (orig_t->get(0, mid) <= x)
              lo = mid;
            else
              hi = mid;
          }
          y = on_segment(lo, x);
        }
      }
      result.set(r, f, y);
    }
  }
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::StatusOr<Tensor> vectorizer_output(
    const std::vector<double>& buf, int n_rows, int width,
    const AttributeMap& attrs, const char* op);

// A scalar attribute as a number (Float or Int), if it is one.
static bool attr_number(const AttributeMap& attrs, const char* key, double& v) {
  auto it = attrs.find(key);
  if (it == attrs.end()) return false;
  if (it->second.kind == AttrVal::Kind::Float) {
    v = it->second.f;
    return true;
  }
  if (it->second.kind == AttrVal::Kind::Int) {
    v = static_cast<double>(it->second.i);
    return true;
  }
  return false;
}

// One cell of x, a number or a string: missing is NaN, or a null string ("" is
// an ordinary value).
struct Cell {
  const Tensor& t;
  bool missing(int r, int c) const {
    return t.is_string() ? t.str_is_null(r, c) : is_nan_safe(t.get(r, c));
  }
  // Whether entry k of a key table equals the cell. Strings match strings and
  // numbers numbers; a null key matches nothing.
  bool equals(int r, int c, const Tensor& keys, int k) const {
    if (t.is_string())
      return keys.is_string() && !keys.str_is_null(0, k) &&
             keys.str_at(0, k) == t.str_at(r, c);
    return !keys.is_string() && t.get(r, c) == flat_get(keys, k);
  }
};

static omle::rt::Status op_norm_discrete(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  const Cell cell{src};

  // value is a number, or a string for a STRING x (it used to be read as a
  // number only, so every string row compared equal to 0 and gave 1).
  const bool str_value =
      attrs.count("value") && attrs.at("value").kind == AttrVal::Kind::String;
  const std::string target_str = str_value ? attrs.at("value").s : "";
  const double target_val = attr_float(attrs, "value", 0.0);
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  double miss_val = kNaN;
  const bool has_miss = attr_number(attrs, "map_missing_to", miss_val);

  // Indicator output, but the test is exact equality against the target
  // value. Reading the source through f32_ptr() reinterpreted float64
  // storage, and narrowing the target to float made the comparison agree
  // only by luck.
  const int nc = src.n_cols > 0 ? src.n_cols : 1;
  OutBuf result(!src.is_string() && wants_f64(src), n_rows, src.n_cols);
  for (int i = 0, n = static_cast<int>(src.numel()); i < n; ++i) {
    const int r = i / nc, c = i % nc;
    if (cell.missing(r, c)) {
      result.set(r, c, has_miss ? miss_val : kNaN);
    } else if (src.is_string()) {
      result.set(r, c, str_value && src.str_at(r, c) == target_str ? 1.0 : 0.0);
    } else {
      result.set(r, c, !str_value && src.get(r, c) == target_val ? 1.0 : 0.0);
    }
  }
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_map_values(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  const Cell cell{src};

  const Tensor* keys_t = resolve_t64(vs, in, 1, attrs, "keys");
  const Tensor* values_t = resolve_t64(vs, in, 2, attrs, "values");
  if (!keys_t || !values_t) return {};

  const int K = std::min(static_cast<int>(keys_t->numel()),
                         static_cast<int>(values_t->numel()));
  const int nc = src.n_cols > 0 ? src.n_cols : 1;
  // The key a cell matches, or -1. Keys are numbers or strings, as x is (a
  // STRING x used to be read as numbers, so every row took the first key).
  auto find = [&](int r, int c) {
    for (int k = 0; k < K; ++k)
      if (cell.equals(r, c, *keys_t, k)) return k;
    return -1;
  };

  // String values (Spark's IndexToString: a numeric key maps to a label). No
  // match takes default_value and a missing input map_missing_to; either one
  // absent gives null, a missing result. (Up to 0.5.6 both gave "".)
  if (values_t->is_string()) {
    auto str_attr = [&](const char* key, std::string& v) {
      auto it = attrs.find(key);
      if (it == attrs.end() || it->second.kind != AttrVal::Kind::String)
        return false;
      v = it->second.s;
      return true;
    };
    std::string def_str, miss_str;
    const bool has_def = str_attr("default_value", def_str);
    const bool has_miss = str_attr("map_missing_to", miss_str);
    Tensor res = Tensor::strings(n_rows, src.n_cols);
    for (int i = 0, n = static_cast<int>(src.numel()); i < n; ++i) {
      const int r = i / nc, c = i % nc;
      const int k = cell.missing(r, c) ? -2 : find(r, c);
      if (k >= 0) {
        res.str_at(r, c) = values_t->str_at(0, k);
        if (values_t->str_is_null(0, k)) res.set_str_null(r, c);
      } else if (k == -2 ? has_miss : has_def) {
        res.str_at(r, c) = k == -2 ? miss_str : def_str;
      } else {
        res.set_str_null(r, c);
      }
    }
    vs.put(out[0], std::move(res));
    return {};
  }

  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  double def_val = kNaN, miss_val = kNaN;
  const bool has_def = attr_number(attrs, "default_value", def_val);
  const bool has_miss = attr_number(attrs, "map_missing_to", miss_val);

  // The key match is exact equality. Both probe and key table used to be
  // float -- the probe read through f32_ptr(), which reinterprets float64
  // storage rather than converting it, so a float64 column matched nothing
  // and every row took the default.
  auto value_at = [&](int r, int c) {
    if (cell.missing(r, c)) return has_miss ? miss_val : kNaN;
    const int k = find(r, c);
    return k >= 0 ? flat_get(*values_t, k) : (has_def ? def_val : kNaN);
  };
  // An integer output_dtype gives an integer tensor (a classifier's integer
  // labels, mapped from their positions, come out as int64 as predict gives
  // them). An integer has no missing value, so a missing result is an error.
  std::string dt = attr_s(attrs, "output_dtype", "");
  for (auto& ch : dt)
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (dt == "INT64" || dt == "INT32") {
    std::vector<double> buf(static_cast<size_t>(src.numel()));
    for (int i = 0, n = static_cast<int>(src.numel()); i < n; ++i) {
      buf[i] = value_at(i / nc, i % nc);
      if (std::isnan(buf[i]))
        return {omle::rt::ErrorCode::InvalidArgument,
                "omle.feature/MapValues: a missing result has no " + dt +
                    " value; set default_value and map_missing_to"};
    }
    auto t = vectorizer_output(buf, n_rows, src.n_cols, attrs,
                               "omle.feature/MapValues");
    if (!t.ok()) return t.status();
    vs.put(out[0], std::move(t).value());
    return {};
  }
  // A float output_dtype is the result's type (the registry's type rule);
  // without one, the width the node computes at (its constants', format
  // 0.6.2: the input has been widened or narrowed to it).
  const bool f64 = dt == "FLOAT64"   ? true
                   : dt == "FLOAT32" ? false
                                     : !src.is_string() && wants_f64(src);
  OutBuf result(f64, n_rows, src.n_cols);
  for (int i = 0, n = static_cast<int>(src.numel()); i < n; ++i)
    result.set(i / nc, i % nc, value_at(i / nc, i % nc));
  vs.put(out[0], result.take());
  return {};
}

// Linear projection helpers used by TruncatedSVD, FastICA, FactorAnalysis, etc.
// components: [n_components, n_features], result: [n_rows, n_components]
// Y = (X - mean) @ comp.T, accumulated in double.
//
// Every operand is read through the dtype-generic get(), so a float64 input --
// or an undegraded float64 components matrix -- contributes its real value
// instead of being reinterpreted as float. The six decomposition operators
// that delegate here (PCA, SparsePCA, TruncatedSVD, FactorAnalysis, FastICA,
// KernelPCA) look dtype-neutral in their own bodies; this helper is where
// their precision is actually decided.
static Tensor linear_project(const Tensor& src, const Tensor& comp,
                             const Tensor* mean_t, int n_rows) {
  const int nf = comp.n_cols;
  const int nc = comp.n_rows;
  OutBuf result(wants_f64(src), n_rows, nc);
  for (int r = 0; r < n_rows; ++r) {
    for (int c = 0; c < nc; ++c) {
      double s = 0.0;
      for (int f = 0; f < nf; ++f) {
        const double x = src.get(r, f) - flat_get_or(mean_t, f, 0.0);
        s += x * comp.get(c, f);
      }
      result.set(r, c, s);
    }
  }
  return result.take();
}

static omle::rt::Status op_truncated_svd(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  const Tensor* comp_t =
      resolve_t64(vs, in, multi ? in.size() : 1, attrs, "components");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }
  vs.put(out[0], linear_project(src, *comp_t, nullptr, n_rows));
  return {};
}

static omle::rt::Status op_fast_ica(ValueStore& vs, int n_rows,
                                    const std::vector<std::string>& in,
                                    const std::vector<std::string>& out,
                                    const AttributeMap& attrs) {
  // Y = (X - mean) @ whitening.T @ components.T
  // Equivalently: Y = ((X - mean) @ whitening.T) @ components.T
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  auto rt64 = [&](size_t slot, const char* aname) {
    return resolve_t64(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* mean_t = rt64(1, "mean");
  const Tensor* white_t = rt64(2, "whitening");
  const Tensor* comp_t = rt64(3, "components");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }

  // Intermediate: center and apply whitening (if available).
  Tensor intermediate;
  if (white_t) {
    // white_t: [n_features, n_features], apply as X_w = (X - mean) @ white_t.T
    const int nf = white_t->n_rows;
    OutBuf mid(wants_f64(src), n_rows, nf);
    for (int r = 0; r < n_rows; ++r) {
      for (int c = 0; c < nf; ++c) {
        double s = 0.0;
        for (int f = 0; f < src.n_cols; ++f) {
          const double x = src.get(r, f) - flat_get_or(mean_t, f, 0.0);
          s += x * white_t->get(c, f);  // white_t is [nf_out, nf_in]
        }
        mid.set(r, c, s);
      }
    }
    intermediate = mid.take();
  } else {
    intermediate = src;
  }
  vs.put(out[0], linear_project(intermediate, *comp_t,
                                (white_t ? nullptr : mean_t), n_rows));
  return {};
}

static omle::rt::Status op_factor_analysis(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  // Y = (X - mean) @ components.T  (components = [n_components, n_features])
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  auto rt64 = [&](size_t slot, const char* aname) {
    return resolve_t64(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* mean_t = rt64(1, "mean");
  const Tensor* comp_t = rt64(2, "components");
  const Tensor* noise_t = rt64(3, "noise_variance");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }

  // FactorAnalysis.transform is not a projection onto components_. sklearn
  // computes the posterior mean of the latent variables:
  //
  //   Wpsi  = components_ / noise_variance_
  //   cov_z = inv(I + Wpsi @ components_.T)
  //   Z     = (X - mean_) @ Wpsi.T @ cov_z
  //
  // This used to project straight onto components_.T, ignoring the stored
  // noise_variance entirely, which is wrong by a wide margin (~0.27 on
  // standard-normal data) at any precision. Fold the two parameter matrices
  // into one effective [k, n_features] matrix here -- it depends only on the
  // model, not the data -- and hand that to the shared projection.
  if (noise_t && noise_t->numel() > 0) {
    const int k = comp_t->n_rows;
    const int nf = comp_t->n_cols;

    std::vector<double> wpsi(static_cast<std::size_t>(k) * nf);
    for (int i = 0; i < k; ++i)
      for (int f = 0; f < nf; ++f) {
        const double nv = flat_get(*noise_t, f);
        wpsi[static_cast<std::size_t>(i) * nf + f] =
            (nv != 0.0) ? comp_t->get(i, f) / nv : 0.0;
      }

    // M = I + Wpsi @ components.T, then invert in place by Gauss-Jordan with
    // partial pivoting. k is the number of latent factors -- single digits in
    // practice -- so an explicit inverse is cheaper than a factorisation.
    const std::size_t kk = static_cast<std::size_t>(k);
    std::vector<double> m(kk * kk, 0.0), inv(kk * kk, 0.0);
    for (int i = 0; i < k; ++i) {
      inv[static_cast<std::size_t>(i) * kk + i] = 1.0;
      for (int j = 0; j < k; ++j) {
        double s = (i == j) ? 1.0 : 0.0;
        for (int f = 0; f < nf; ++f)
          s += wpsi[static_cast<std::size_t>(i) * nf + f] * comp_t->get(j, f);
        m[static_cast<std::size_t>(i) * kk + j] = s;
      }
    }
    bool ok = true;
    for (int c = 0; c < k && ok; ++c) {
      int piv = c;
      for (int r = c + 1; r < k; ++r)
        if (std::fabs(m[static_cast<std::size_t>(r) * kk + c]) >
            std::fabs(m[static_cast<std::size_t>(piv) * kk + c]))
          piv = r;
      if (std::fabs(m[static_cast<std::size_t>(piv) * kk + c]) < 1e-300) {
        ok = false;
        break;
      }
      if (piv != c)
        for (std::size_t j = 0; j < kk; ++j) {
          std::swap(m[static_cast<std::size_t>(c) * kk + j],
                    m[static_cast<std::size_t>(piv) * kk + j]);
          std::swap(inv[static_cast<std::size_t>(c) * kk + j],
                    inv[static_cast<std::size_t>(piv) * kk + j]);
        }
      const double d = m[static_cast<std::size_t>(c) * kk + c];
      for (std::size_t j = 0; j < kk; ++j) {
        m[static_cast<std::size_t>(c) * kk + j] /= d;
        inv[static_cast<std::size_t>(c) * kk + j] /= d;
      }
      for (int r = 0; r < k; ++r) {
        if (r == c) continue;
        const double f2 = m[static_cast<std::size_t>(r) * kk + c];
        if (f2 == 0.0) continue;
        for (std::size_t j = 0; j < kk; ++j) {
          m[static_cast<std::size_t>(r) * kk + j] -=
              f2 * m[static_cast<std::size_t>(c) * kk + j];
          inv[static_cast<std::size_t>(r) * kk + j] -=
              f2 * inv[static_cast<std::size_t>(c) * kk + j];
        }
      }
    }

    if (ok) {
      // effective[i][f] = sum_j cov_z[i][j] * Wpsi[j][f]  (cov_z is symmetric,
      // so this is already the transpose the projection wants).
      std::vector<double> eff(static_cast<std::size_t>(k) * nf, 0.0);
      for (int i = 0; i < k; ++i)
        for (int f = 0; f < nf; ++f) {
          double s = 0.0;
          for (int j = 0; j < k; ++j)
            s += inv[static_cast<std::size_t>(i) * kk + j] *
                 wpsi[static_cast<std::size_t>(j) * nf + f];
          eff[static_cast<std::size_t>(i) * nf + f] = s;
        }
      const Tensor eff_t = Tensor::from_doubles(k, nf, std::move(eff));
      vs.put(out[0], linear_project(src, eff_t, mean_t, n_rows));
      return {};
    }
  }

  vs.put(out[0], linear_project(src, *comp_t, mean_t, n_rows));
  return {};
}

static omle::rt::Status op_pca(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap& attrs) {
  // Y = (X - mean) @ components.T  (components: [k, n_features])
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  auto rt64 = [&](size_t slot, const char* aname) {
    return resolve_t64(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* mean_t = rt64(1, "mean");
  const Tensor* comp_t = rt64(2, "components");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }
  vs.put(out[0], linear_project(src, *comp_t, mean_t, n_rows));
  return {};
}

static omle::rt::Status op_sparse_pca(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  // At inference: linear projection Y = (X - mean) @ components.T
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  auto rt64 = [&](size_t slot, const char* aname) {
    return resolve_t64(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* mean_t = rt64(1, "mean");
  const Tensor* comp_t = rt64(2, "components");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }
  vs.put(out[0], linear_project(src, *comp_t, mean_t, n_rows));
  return {};
}

// Solves A_PP z_P = b_P for the coordinates in P (z is 0 elsewhere) by
// Cholesky. Returns false when A_PP is not positive definite.
static bool solve_passive(const std::vector<double>& A,
                          const std::vector<double>& b,
                          const std::vector<char>& P, int k,
                          std::vector<double>& z, std::vector<int>& idx,
                          std::vector<double>& L) {
  idx.clear();
  for (int t = 0; t < k; ++t)
    if (P[t]) idx.push_back(t);
  const int p = static_cast<int>(idx.size());
  L.assign(static_cast<std::size_t>(p) * p, 0.0);
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = A[idx[i] * k + idx[j]];
      for (int c = 0; c < j; ++c) s -= L[i * p + c] * L[j * p + c];
      if (i == j) {
        if (!(s > 0.0)) return false;
        L[i * p + i] = std::sqrt(s);
      } else {
        L[i * p + j] = s / L[j * p + j];
      }
    }
  std::vector<double> y(p);
  for (int i = 0; i < p; ++i) {
    double s = b[idx[i]];
    for (int c = 0; c < i; ++c) s -= L[i * p + c] * y[c];
    y[i] = s / L[i * p + i];
  }
  std::fill(z.begin(), z.end(), 0.0);
  for (int i = p - 1; i >= 0; --i) {
    double s = y[i];
    for (int c = i + 1; c < p; ++c) s -= L[c * p + i] * z[idx[c]];
    z[idx[i]] = s / L[i * p + i];
  }
  return true;
}

// The minimizer over w >= 0 of 0.5 w^T A w - b^T w, by the Lawson-Hanson
// active-set method on the normal equations: exact, however badly A is
// conditioned. Returns false when a subproblem is not positive definite.
static bool nnls_normal(const std::vector<double>& A,
                        const std::vector<double>& b, int k,
                        std::vector<double>& w) {
  std::vector<char> P(k, 0);
  std::vector<double> z(k), g(k);
  std::vector<int> idx;
  std::vector<double> L;
  std::fill(w.begin(), w.end(), 0.0);
  const double tol = 16.0 * k * std::numeric_limits<double>::epsilon();
  for (int outer = 0; outer < 3 * k + 3; ++outer) {
    // The negative gradient b - A w; a coordinate at 0 whose gradient points
    // into w > 0 by more than rounding enters the passive set.
    int best = -1;
    double best_g = 0.0;
    for (int t = 0; t < k; ++t) {
      double s = b[t], scale = std::abs(b[t]);
      for (int u = 0; u < k; ++u) {
        s -= A[t * k + u] * w[u];
        scale += std::abs(A[t * k + u] * w[u]);
      }
      g[t] = s;
      if (!P[t] && s > tol * scale && s > best_g) {
        best = t;
        best_g = s;
      }
    }
    if (best < 0) return true;
    P[best] = 1;
    for (int inner = 0; inner <= k; ++inner) {
      if (!solve_passive(A, b, P, k, z, idx, L)) return false;
      bool feasible = true;
      for (int t : idx) feasible = feasible && z[t] > 0.0;
      if (feasible) {
        w = z;
        break;
      }
      if (inner == 0 && z[best] <= 0.0) {
        // Entering coordinate cannot move off 0: rounding, so stop here.
        P[best] = 0;
        return true;
      }
      // Step from w toward z until the first passive coordinate reaches 0;
      // it, and any other the step takes to 0, leave the passive set.
      double alpha = 1.0;
      int hit = -1;
      for (int t : idx)
        if (z[t] <= 0.0) {
          const double a = w[t] / (w[t] - z[t]);
          if (hit < 0 || a < alpha) {
            alpha = a;
            hit = t;
          }
        }
      for (int t : idx) {
        w[t] += alpha * (z[t] - w[t]);
        if (t == hit || w[t] <= 0.0) {
          w[t] = 0.0;
          P[t] = 0;
        }
      }
    }
  }
  return true;
}

// omle.feature/NMF: for each row x, the exact minimizer over w >= 0 of
// 0.5 ||x - w H||^2 + l1_reg sum(w) + 0.5 l2_reg ||w||^2, that is of
// 0.5 w^T A w - b^T w with A = H H^T + l2 I, b = H x - l1, by an active-set
// solve. (Coordinate descent from w = 0 was used before: its sweeps converge
// at about 1 - 1/cond(A) each, and a 100000-sweep cap stopped it far from the
// minimum on badly scaled columns. It remains the fallback when A is only
// positive semidefinite. Before that, max(0, X H^T), a different function.)
static omle::rt::Status op_nmf(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  const Tensor* H =
      resolve_t(vs, in, multi ? in.size() : 1, attrs, "components");
  if (!H)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/NMF: components are required"};
  const int k = H->n_rows, nf = H->n_cols;
  if (src.n_cols != nf)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/NMF: input has " + std::to_string(src.n_cols) +
                " features, components " + std::to_string(nf)};
  const double l1 = attr_float(attrs, "l1_reg", 0.0);
  const double l2 = attr_float(attrs, "l2_reg", 0.0);
  std::vector<double> A(static_cast<std::size_t>(k) * k), b(k), w(k);
  for (int t = 0; t < k; ++t)
    for (int u = 0; u < k; ++u) {
      double s = 0.0;
      for (int f = 0; f < nf; ++f) s += H->get(t, f) * H->get(u, f);
      A[t * k + u] = s + (t == u ? l2 : 0.0);
    }
  OutBuf result(wants_f64(src), n_rows, k);
  constexpr int kMaxSweeps = 100000;
  for (int r = 0; r < n_rows; ++r) {
    for (int t = 0; t < k; ++t) {
      double s = 0.0;
      for (int f = 0; f < nf; ++f) s += H->get(t, f) * src.get(r, f);
      b[t] = s - l1;
    }
    if (nnls_normal(A, b, k, w)) {
      for (int t = 0; t < k; ++t) result.set(r, t, w[t]);
      continue;
    }
    std::fill(w.begin(), w.end(), 0.0);
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
      bool moved = false;
      for (int t = 0; t < k; ++t) {
        if (A[t * k + t] == 0.0) continue;
        double g = -b[t];
        for (int u = 0; u < k; ++u) g += A[t * k + u] * w[u];
        const double next = std::max(0.0, w[t] - g / A[t * k + t]);
        if (next != w[t]) {
          moved = true;
          w[t] = next;
        }
      }
      if (!moved) break;
    }
    for (int t = 0; t < k; ++t) result.set(r, t, w[t]);
  }
  vs.put(out[0], result.take());
  return {};
}

// Digamma for x > 0: the recurrence psi(x) = psi(x + 1) - 1/x up to x >= 6,
// then the asymptotic series, good to about 1e-15 there.
static double digamma(double x) {
  double r = 0.0;
  while (x < 6.0) {
    r -= 1.0 / x;
    x += 1.0;
  }
  const double f = 1.0 / (x * x);
  return r + std::log(x) - 0.5 / x -
         f * (1.0 / 12 -
              f * (1.0 / 120 -
                   f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))));
}

// Latent Dirichlet allocation, document-topic inference: the variational
// E-step sklearn's LatentDirichletAllocation.transform runs, per document
//
//   Eb[k,w] = exp(psi(lambda[k,w]) - psi(sum_w lambda[k,w]))  (lambda:
//   components) gamma   = 1, Et = exp(psi(gamma) - psi(sum gamma)) repeat (at
//   most 100 times, until mean |change in gamma| < 1e-3):
//     phi_norm[w] = sum_k Et[k] Eb[k,w] + eps        over the words w present
//     gamma[k]    = Et[k] sum_w x[w] Eb[k,w] / phi_norm[w] + alpha
//     Et          = exp(psi(gamma) - psi(sum gamma))
//   output gamma / sum gamma
//
// alpha is doc_topic_prior (default 1/n_topics). The iteration limit and the
// tolerance are sklearn's defaults: the operator has no attributes for them.
// It used to return softmax(X . components^T), which is not this.
// The digamma approximations the frameworks use (the spec's LDA digamma
// attribute). scikit-learn's LDA computes with its own Cython psi; Spark, via
// Breeze, with Apache Commons Math 3's Gamma.digamma, whose series adds the
// 1/(120 x^4) term the true expansion subtracts. Each differs from the true
// digamma by about 3e-9, which reached LDA's output.
static double digamma_sklearn(double x) {
  if (x <= 1e-6) return -0.577215664901532860606512090082402431 - 1.0 / x;
  double r = 0.0;
  while (x < 6) {
    r -= 1.0 / x;
    x += 1;
  }
  double q = 1.0 / x;
  r += std::log(x) - 0.5 * q;
  q = q * q;
  r -= q * ((1. / 12.) - q * ((1. / 120.) - q * (1. / 252.)));
  return r;
}

static double digamma_commons(double x) {
  if (std::isnan(x) || std::isinf(x)) return x;
  if (x > 0 && x <= 1e-5) return -0.577215664901532860606512090082 - 1 / x;
  if (x >= 49) {
    const double inv = 1 / (x * x);
    return std::log(x) - 0.5 / x -
           inv * ((1.0 / 12) + inv * (1.0 / 120 - inv / 252));
  }
  // Recursive as Commons Math writes it: psi(x) = psi(x + 1) - 1/x, the
  // subtractions applied innermost first.
  return digamma_commons(x + 1) - 1 / x;
}

static omle::rt::Status op_lda(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor src_tmp;
  if (multi) src_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& src = multi ? src_tmp : vs.get(in[0]);
  const Tensor* comp_t =
      resolve_t64(vs, in, multi ? in.size() : 1, attrs, "components");
  if (!comp_t) {
    vs.put(out[0], src);
    return {};
  }
  const int k = comp_t->n_rows;
  const int nf = comp_t->n_cols;
  if (src.n_cols != nf)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/LatentDirichletAllocation: input has " +
                std::to_string(src.n_cols) + " features, components " +
                std::to_string(nf)};
  // doc_topic_prior and initial_doc_topic: one value for every topic, or K.
  auto per_topic = [&](const char* name, double def,
                       std::vector<double>& v) -> omle::rt::Status {
    v.assign(k, def);
    auto it = attrs.find(name);
    if (it == attrs.end()) return {};
    const AttrVal& a = it->second;
    if (a.kind == AttrVal::Kind::Float || a.kind == AttrVal::Kind::Int) {
      v.assign(k,
               a.kind == AttrVal::Kind::Float ? a.f : static_cast<double>(a.i));
      return {};
    }
    std::vector<double> got;
    if (a.kind == AttrVal::Kind::Floats) {
      got = a.floats;
    } else if (a.kind == AttrVal::Kind::Tensor) {
      const Tensor* t = resolve_t64(vs, {}, 0, attrs, name);
      if (t) {
        const int n = t->n_rows * (t->n_cols > 0 ? t->n_cols : 1);
        for (int i = 0; i < n; ++i) got.push_back(flat_get(*t, i));
      }
    }
    if (got.size() == 1) got.assign(k, got[0]);
    if (static_cast<int>(got.size()) != k)
      return {omle::rt::ErrorCode::InvalidArgument,
              std::string("omle.feature/LatentDirichletAllocation: ") + name +
                  " has " + std::to_string(got.size()) + " values, expected " +
                  std::to_string(k)};
    v = std::move(got);
    return {};
  };
  std::vector<double> alpha, gamma0;
  if (auto s = per_topic("doc_topic_prior", 1.0 / k, alpha); !s.ok()) return s;
  if (auto s = per_topic("initial_doc_topic", 1.0, gamma0); !s.ok()) return s;
  // 0 means no limit, as in Spark. The cap only stops a model that never
  // converges from hanging the process.
  const int64_t max_iter_attr = attr_int(attrs, "max_doc_update_iter", 100);
  const int64_t max_iter = max_iter_attr > 0 ? max_iter_attr : 1000000;
  const double tol = attr_float(attrs, "mean_change_tol", 1e-3);
  const double eps = attr_float(attrs, "phi_norm_epsilon",
                                std::numeric_limits<double>::epsilon());
  const bool empty_zeros = attr_s(attrs, "empty_document", "prior") == "zeros";
  const std::string psi_name = attr_s(attrs, "digamma", "exact");
  double (*psi)(double) = psi_name == "scikit-learn"   ? digamma_sklearn
                          : psi_name == "commons-math" ? digamma_commons
                                                       : digamma;
  if (psi_name != "exact" && psi_name != "scikit-learn" &&
      psi_name != "commons-math")
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/LatentDirichletAllocation: unknown digamma '" +
                psi_name + "'"};

  std::vector<double> eb(static_cast<size_t>(k) * nf);
  for (int t = 0; t < k; ++t) {
    double row_sum = 0.0;
    for (int w = 0; w < nf; ++w) row_sum += comp_t->get(t, w);
    const double psi_sum = psi(row_sum);
    for (int w = 0; w < nf; ++w)
      eb[static_cast<size_t>(t) * nf + w] =
          std::exp(psi(comp_t->get(t, w)) - psi_sum);
  }

  // The iterations run in double; the result keeps the input's width.
  Tensor result = wants_f64(src) ? Tensor::dense(DataType::Float64, n_rows, k)
                                 : Tensor(n_rows, k, 0.0f);
  std::vector<int> ids;
  std::vector<double> cnts, phi_norm, gamma(k), last(k), et(k), et0(k);
  {
    double gsum = 0.0;
    for (int t = 0; t < k; ++t) gsum += gamma0[t];
    const double psi_sum = psi(gsum);
    for (int t = 0; t < k; ++t) et0[t] = std::exp(psi(gamma0[t]) - psi_sum);
  }
  for (int r = 0; r < n_rows; ++r) {
    ids.clear();
    cnts.clear();
    for (int w = 0; w < nf; ++w) {
      const double v = src.get(r, w);
      if (v != 0.0) {
        ids.push_back(w);
        cnts.push_back(v);
      }
    }
    const int nw = static_cast<int>(ids.size());
    if (nw == 0 && empty_zeros) {
      for (int t = 0; t < k; ++t) set_at(result, r, t, 0.0);
      continue;
    }
    phi_norm.assign(nw, 0.0);
    gamma = gamma0;
    et = et0;
    for (int64_t it = 0; it < max_iter; ++it) {
      last = gamma;
      for (int j = 0; j < nw; ++j) {
        double s = eps;
        for (int t = 0; t < k; ++t)
          s += et[t] * eb[static_cast<size_t>(t) * nf + ids[j]];
        phi_norm[j] = cnts[j] / s;
      }
      double gsum = 0.0;
      for (int t = 0; t < k; ++t) {
        double s = 0.0;
        const double* row = &eb[static_cast<size_t>(t) * nf];
        for (int j = 0; j < nw; ++j) s += phi_norm[j] * row[ids[j]];
        gamma[t] = et[t] * s + alpha[t];
        gsum += gamma[t];
      }
      const double psi_sum = psi(gsum);
      double change = 0.0;
      for (int t = 0; t < k; ++t) {
        et[t] = std::exp(psi(gamma[t]) - psi_sum);
        change += std::fabs(gamma[t] - last[t]);
      }
      if (change / k < tol) break;
    }
    double total = 0.0;
    for (int t = 0; t < k; ++t) total += gamma[t];
    for (int t = 0; t < k; ++t) set_at(result, r, t, gamma[t] / total);
  }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_kernel_pca(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor X_tmp;
  if (multi) X_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& X = multi ? X_tmp : vs.get(in[0]);
  auto rt64 = [&](size_t slot, const char* aname) {
    return resolve_t64(vs, in, multi ? in.size() : slot, attrs, aname);
  };
  const Tensor* Xt_t = rt64(1, "fit_samples");     // [n_train, n_features]
  const Tensor* A_t = rt64(2, "dual_components");  // [n_components, n_train]
  // Kernel centering means
  const Tensor* kr_t = rt64(3, "kernel_center_row_mean");  // [n_train]
  const Tensor* ka_t = rt64(4, "kernel_center_all_mean");  // scalar

  const std::string kernel = attr_s(attrs, "kernel", "rbf");
  if (kernel != "linear" && kernel != "poly" && kernel != "polynomial" &&
      kernel != "sigmoid" && kernel != "rbf" && kernel != "cosine" &&
      kernel != "precomputed")
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.feature/KernelPCA: kernel '" + kernel + "' is not implemented"};
  if (!A_t || (!Xt_t && kernel != "precomputed"))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/KernelPCA: fit_samples and dual_components are "
            "required"};
  const double gamma =
      attr_float(attrs, "gamma", 1.0 / static_cast<double>(X.n_cols));
  int degree = attr_i(attrs, "degree", 3);
  const double coef0 = attr_float(attrs, "coef0", 1.0);

  const int n_train = A_t->n_cols;
  const int nf = Xt_t ? Xt_t->n_cols : X.n_cols;
  if (kernel == "precomputed" ? X.n_cols != n_train
                              : (Xt_t->n_rows != n_train || X.n_cols != nf))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/KernelPCA: input, fit_samples and dual_components "
            "disagree in size"};

  // The kernel matrix is a pure intermediate -- no caller ever sees it -- so
  // it is held in double unconditionally. It is also where the precision is
  // won or lost: an RBF kernel exponentiates a sum of squared differences,
  // and centering then subtracts two means of comparable size from every
  // entry, so float32 rounding here shows up amplified in the projection.
  std::vector<double> K(static_cast<std::size_t>(n_rows) * n_train, 0.0);
  auto Kat = [&](int i, int j) -> double& {
    return K[static_cast<std::size_t>(i) * n_train + j];
  };
  for (int i = 0; i < n_rows; ++i) {
    for (int j = 0; j < n_train; ++j) {
      double val = 0.0;
      if (kernel == "precomputed") {
        val = X.get(i, j);  // the input row is the kernel row itself
      } else if (kernel == "cosine") {
        double dot = 0.0, nx = 0.0, nt = 0.0;
        for (int f = 0; f < nf; ++f) {
          const double a = X.get(i, f), b = Xt_t->get(j, f);
          dot += a * b;
          nx += a * a;
          nt += b * b;
        }
        const double d = std::sqrt(nx) * std::sqrt(nt);
        val = d == 0.0 ? 0.0 : dot / d;
      } else if (kernel == "linear") {
        for (int f = 0; f < nf; ++f) val += X.get(i, f) * Xt_t->get(j, f);
      } else if (kernel == "poly" || kernel == "polynomial") {
        double dot = 0.0;
        for (int f = 0; f < nf; ++f) dot += X.get(i, f) * Xt_t->get(j, f);
        val = std::pow(gamma * dot + coef0, static_cast<double>(degree));
      } else if (kernel == "sigmoid") {
        double dot = 0.0;
        for (int f = 0; f < nf; ++f) dot += X.get(i, f) * Xt_t->get(j, f);
        val = std::tanh(gamma * dot + coef0);
      } else {  // rbf
        double sq = 0.0;
        for (int f = 0; f < nf; ++f) {
          const double d = X.get(i, f) - Xt_t->get(j, f);
          sq += d * d;
        }
        val = std::exp(-gamma * sq);
      }
      Kat(i, j) = val;
    }
  }

  // Center K: K_c = K - row_mean - col_mean + all_mean
  if (kr_t) {
    const double all_mean = ka_t ? flat_get(*ka_t, 0) : 0.0;
    for (int i = 0; i < n_rows; ++i) {
      double row_mean = 0.0;
      for (int j = 0; j < n_train; ++j) row_mean += Kat(i, j);
      row_mean /= n_train;
      for (int j = 0; j < n_train; ++j)
        Kat(i, j) += -row_mean - flat_get_or(kr_t, j, 0.0) + all_mean;
    }
  }

  // Project: Y = K @ A.T  where A: [n_components, n_train]
  const int nc = A_t->n_rows;
  OutBuf result(wants_f64(X), n_rows, nc);
  for (int i = 0; i < n_rows; ++i)
    for (int c = 0; c < nc; ++c) {
      double s = 0.0;
      for (int j = 0; j < n_train; ++j) s += Kat(i, j) * A_t->get(c, j);
      result.set(i, c, s);
    }
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_knn_imputer(ValueStore& vs, int n_rows,
                                       const std::vector<std::string>& in,
                                       const std::vector<std::string>& out,
                                       const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool multi = in.size() > 1;
  Tensor raw_query_tmp;
  if (multi) raw_query_tmp = concat_inputs(vs, in, n_rows);
  const Tensor& raw_query = multi ? raw_query_tmp : vs.get(in[0]);

  const std::string feat_name = attr_tensor(attrs, "train_features");
  if (feat_name.empty() || !vs.has(feat_name))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/KNNImputer: train_features is required"};

  const int k = attr_i(attrs, "n_neighbors", 5);
  const std::string weights = attr_s(attrs, "weights", "uniform");
  const std::string metric = attr_s(attrs, "metric", "nan_euclidean");
  const bool use_distance = (weights == "distance");
  const std::string formula = attr_s(attrs, "distance_formula", "direct");
  if (formula != "direct" && formula != "expanded")
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.feature/KNNImputer: unknown distance_formula '" + formula + "'"};
  const bool expanded = formula == "expanded";
  // A column with no training value has no donor: 0 with keep_empty_features
  // (scikit-learn's fill), else null (scikit-learn drops the column).
  const bool keep_empty = attr_b(attrs, "keep_empty_features", false);

  // The FLOAT64 copy: the narrowed one put imputed values 1e-6 away.
  const Tensor& train_x = *resolve_t(vs, {}, 0, attrs, "train_features");
  const int M = train_x.n_rows;
  const int D = train_x.n_cols;

  Tensor result = raw_query;  // copy; we'll fill in missing values
  // The node's precision: its inputs arrive at its constants' width.
  const bool f32 = !wants_f64(raw_query);
  // scikit-learn's KNNImputer, column by column. For a missing column f the
  // donors are the training rows where f is present. Of those, the
  // n = min(k, #donors) nearest by nan_euclidean distance are averaged
  // (uniform, or 1/distance with exact matches alone counting when any donor
  // is at distance 0); a donor sharing no coordinate with the row (NaN
  // distance) weighs 0. A row with no donor at a finite distance gets the
  // column's training mean. (The k nearest rows used to be chosen once per
  // row, before knowing which of them had f at all.)
  std::vector<double> col_mean(D, std::numeric_limits<double>::quiet_NaN());
  for (int f = 0; f < D; ++f) {
    double sum = 0.0;
    int n = 0;
    for (int i = 0; i < M; ++i) {
      const double v = train_x.get(i, f);
      if (!std::isnan(v)) {
        sum += v;
        ++n;
      }
    }
    if (n > 0) col_mean[f] = sum / n;
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> dist(M);
  std::vector<std::pair<double, int>> donors;
  donors.reserve(M);
  for (int s = 0; s < n_rows; ++s) {
    std::vector<int> missing_cols;
    for (int f = 0; f < D; ++f)
      if (std::isnan(result.get(s, f))) missing_cols.push_back(f);
    if (missing_cols.empty()) continue;

    // nan_euclidean: sqrt(D / present * s). 'direct': s is the sum of squared
    // differences over the coordinates both rows have. 'expanded':
    // scikit-learn's formula on zero-filled rows, in its order, so its
    // cancellation, which 1/d weights amplify, is reproduced.
    // In float32 both formulas round where scikit-learn's float32
    // nan_euclidean_distances does (the spec's float32 rule): 'expanded'
    // computes its first max in double and rounds it, the rest in float.
    for (int i = 0; i < M; ++i) {
      int cnt = 0;
      if (f32 && !expanded) {
        // volatile: each square rounded before it is added (no FMA), as in
        // every consumer.
        volatile float sq = 0.0f;
        for (int f = 0; f < D; ++f) {
          const float qv = static_cast<float>(raw_query.get(s, f)),
                      tv = static_cast<float>(train_x.get(i, f));
          if (std::isnan(qv) || std::isnan(tv)) continue;
          const float d = qv - tv;
          volatile float d2 = d * d;
          sq = sq + d2;
          ++cnt;
        }
        volatile float scaled = sq * static_cast<float>(D);
        dist[i] = cnt > 0 ? std::sqrt(scaled / static_cast<float>(cnt)) : nan;
        continue;
      }
      if (f32) {
        // Every rounding here is scikit-learn's and decides which donors
        // tie: volatile keeps -ffast-math from fusing a square into an FMA
        // (scikit-learn rounds X * X to float32 first) or regrouping a sum.
        double dot = 0.0, xx = 0.0, yy = 0.0;
        volatile float x_my = 0.0f, y_mx = 0.0f;
        for (int f = 0; f < D; ++f) {
          const float q = static_cast<float>(raw_query.get(s, f)),
                      t = static_cast<float>(train_x.get(i, f));
          const bool qm = std::isnan(q), tm = std::isnan(t);
          const float q0 = qm ? 0.0f : q, t0 = tm ? 0.0f : t;
          dot += static_cast<double>(q0) * t0;
          xx += static_cast<double>(q0) * q0;
          yy += static_cast<double>(t0) * t0;
          if (tm) {
            volatile float sq_q = q0 * q0;
            x_my = x_my + sq_q;
          }
          if (qm) {
            volatile float sq_t = t0 * t0;
            y_mx = y_mx + sq_t;
          }
          cnt += (!qm && !tm);
        }
        volatile double first = -2.0 * dot;
        first = first + xx;
        first = first + yy;
        volatile float sq = std::max(0.0f, static_cast<float>(first));
        sq = sq - x_my;
        sq = sq - y_mx;
        sq = std::max(0.0f, static_cast<float>(sq));
        dist[i] =
            cnt > 0
                ? std::sqrt(static_cast<float>(static_cast<double>(sq) / cnt) *
                            static_cast<float>(D))
                : nan;
        continue;
      }
      if (!expanded) {
        double sq = 0.0;
        for (int f = 0; f < D; ++f) {
          const double qv = raw_query.get(s, f), tv = train_x.get(i, f);
          if (std::isnan(qv) || std::isnan(tv)) continue;
          const double d = qv - tv;
          sq += d * d;
          ++cnt;
        }
        dist[i] = cnt > 0 ? std::sqrt(sq * D / cnt) : nan;
        continue;
      }
      double dot = 0.0, xx = 0.0, yy = 0.0, x_my = 0.0, y_mx = 0.0;
      for (int f = 0; f < D; ++f) {
        const double q = raw_query.get(s, f), t = train_x.get(i, f);
        const bool qm = std::isnan(q), tm = std::isnan(t);
        const double q0 = qm ? 0.0 : q, t0 = tm ? 0.0 : t;
        dot += q0 * t0;
        xx += q0 * q0;
        yy += t0 * t0;
        if (tm) x_my += q0 * q0;
        if (qm) y_mx += t0 * t0;
        cnt += (!qm && !tm);
      }
      double sq = std::max(0.0, (-2.0 * dot + xx) + yy);
      sq -= x_my;
      sq -= y_mx;
      sq = std::max(0.0, sq);
      dist[i] = cnt > 0 ? std::sqrt(sq / cnt * D) : nan;
    }

    for (int f : missing_cols) {
      donors.clear();
      for (int i = 0; i < M; ++i)
        if (!std::isnan(train_x.get(i, f))) donors.emplace_back(dist[i], i);
      if (donors.empty()) {
        if (keep_empty) set_at(result, s, f, 0.0);
        continue;
      }
      const int n = std::min(k, static_cast<int>(donors.size()));
      // NaN distances last, as numpy's argpartition puts them.
      std::partial_sort(
          donors.begin(), donors.begin() + n, donors.end(),
          [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
            const bool an = std::isnan(a.first), bn = std::isnan(b.first);
            if (an != bn) return bn;
            if (!an && a.first != b.first) return a.first < b.first;
            return a.second < b.second;
          });
      bool any_finite = false, any_zero = false;
      for (int j = 0; j < n; ++j) {
        any_finite = any_finite || !std::isnan(donors[j].first);
        any_zero = any_zero || donors[j].first == 0.0;
      }
      if (!any_finite) {
        set_at(result, s, f, col_mean[f]);
        continue;
      }
      // Nearest first (ties by training-row index), in the node's precision.
      if (f32) {
        // Each product rounded before it is added, as numpy's w * v does.
        volatile float num = 0.0f, den = 0.0f;
        for (int j = 0; j < n; ++j) {
          const float d = static_cast<float>(donors[j].first);
          if (std::isnan(d)) continue;
          const float w = !use_distance ? 1.0f
                          : any_zero    ? (d == 0.0f ? 1.0f : 0.0f)
                                        : 1.0f / d;
          volatile float wv =
              w * static_cast<float>(train_x.get(donors[j].second, f));
          num = num + wv;
          den = den + w;
        }
        set_at(result, s, f, num / den);
        continue;
      }
      double num = 0.0, den = 0.0;
      for (int j = 0; j < n; ++j) {
        const double d = donors[j].first;
        if (std::isnan(d)) continue;
        const double w = !use_distance ? 1.0
                         : any_zero    ? (d == 0.0 ? 1.0 : 0.0)
                                       : 1.0 / d;
        num += w * train_x.get(donors[j].second, f);
        den += w;
      }
      set_at(result, s, f, num / den);
    }
  }
  vs.put(out[0], std::move(result));
  return {};
}

// ---------------------------------------------------------------------------
// omle.ml operators
// ---------------------------------------------------------------------------

static omle::rt::Status op_knn(ValueStore& vs, int n_rows,
                               const std::vector<std::string>& in,
                               const std::vector<std::string>& out,
                               const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};

  const std::string feat_name = attr_tensor(attrs, "train_features");
  const std::string target_name = attr_tensor(attrs, "train_targets");
  if (feat_name.empty() || target_name.empty())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/KNN: train_features and train_targets are required"};

  // task_type is the spec's name; "task" ("regression" / "classification")
  // is what models written before it carry.
  std::string task = attr_s(attrs, "task_type", "");
  if (task.empty()) task = attr_s(attrs, "task", "classification");
  const bool regression = (task == "regression");
  const int k = attr_i(attrs, "n_neighbors", 5);
  const std::string metric = attr_s(attrs, "metric", "euclidean");
  const std::string wt = attr_s(attrs, "weights", "uniform");
  const bool use_distance = (wt == "distance");
  // "k_neighbors" is the spec's name, "knn" the older one.
  const bool is_radius =
      (attr_s(attrs, "neighbor_mode", "k_neighbors") == "radius");
  const double radius = attr_float(attrs, "radius", 1.0);

  if (metric != "euclidean" && metric != "manhattan" && metric != "minkowski" &&
      metric != "chebyshev" && metric != "cosine" && metric != "haversine")
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/KNN: metric '" + metric + "' is not supported"};
  if (wt != "uniform" && wt != "distance")
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/KNN: weights must be uniform or distance"};

  // Minkowski p: metric_param_names / metric_param_values, or the older "p".
  double p = attr_float(attrs, "p", 2.0);
  {
    auto names = attrs.find("metric_param_names");
    if (names != attrs.end()) {
      const Tensor* values = resolve_t(vs, {}, 0, attrs, "metric_param_values");
      for (size_t n = 0; n < names->second.strings.size(); ++n)
        if (names->second.strings[n] == "p" && values &&
            static_cast<int>(n) < values->n_rows * values->n_cols)
          p = values->get(static_cast<int>(n) / std::max(1, values->n_cols),
                          static_cast<int>(n) % std::max(1, values->n_cols));
    }
  }

  // An empty neighbourhood (radius mode): an error by default, else the
  // default_target; a classifier's outlier_label also stands for one.
  const std::string empty_policy =
      attr_s(attrs, "empty_neighbor_policy", "error");
  const Tensor* default_target =
      attr_tensor(attrs, "default_target").empty()
          ? nullptr
          : resolve_t(vs, {}, 0, attrs, "default_target");
  const std::string outlier_ref = attr_tensor(attrs, "outlier_label");
  const Tensor* outlier = outlier_ref.empty()
                              ? nullptr
                              : resolve_t(vs, {}, 0, attrs, "outlier_label");

  Tensor query_in = concat_inputs(vs, in, n_rows);
  const bool f64_out = wants_f64(query_in);
  // Distances decide the neighbour set, so both sides are float64.
  Tensor query = query_in.to_float64();
  Tensor train_x = resolve_t(vs, {}, 0, attrs, "train_features")->to_float64();
  const Tensor& train_y = *resolve_t(vs, {}, 0, attrs, "train_targets");

  const int M = train_x.n_rows;
  const int D = train_x.n_cols;
  if (M < 1 || D < 1)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/KNN: empty training set"};
  const int kk = std::min(k, M);
  // A regressor's targets are [M] or [M, T]: one output column per target.
  const int T = regression ? std::max(1, train_y.n_cols) : 1;

  if (metric == "haversine" && D != 2)
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/KNN: metric 'haversine' needs 2 features, [latitude, "
            "longitude] in radians"};
  auto compute_dist = [&](const double* q, const double* t) -> double {
    if (metric == "haversine") {
      // The great-circle distance on the unit sphere, as scikit-learn's
      // DistanceMetric computes it (omle.ml 0.5).
      const double s0 = std::sin(0.5 * (q[0] - t[0]));
      const double s1 = std::sin(0.5 * (q[1] - t[1]));
      return 2.0 * std::asin(std::sqrt(s0 * s0 + std::cos(q[0]) *
                                                     std::cos(t[0]) * s1 * s1));
    }
    if (metric == "manhattan") {
      double s = 0.0;
      for (int d = 0; d < D; ++d) s += std::fabs(q[d] - t[d]);
      return s;
    }
    if (metric == "chebyshev") {
      double s = 0.0;
      for (int d = 0; d < D; ++d) s = std::max(s, std::fabs(q[d] - t[d]));
      return s;
    }
    if (metric == "cosine") {
      double dot = 0.0, nq = 0.0, nt = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += q[d] * t[d];
        nq += q[d] * q[d];
        nt += t[d] * t[d];
      }
      const double denom = std::sqrt(nq) * std::sqrt(nt);
      return denom > 0.0 ? 1.0 - dot / denom : 1.0;
    }
    if (metric == "minkowski" && p != 2.0) {
      if (p == 1.0) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) s += std::fabs(q[d] - t[d]);
        return s;
      }
      double s = 0.0;
      for (int d = 0; d < D; ++d) s += std::pow(std::fabs(q[d] - t[d]), p);
      return std::pow(s, 1.0 / p);
    }
    double s = 0.0;
    for (int d = 0; d < D; ++d) {
      const double diff = q[d] - t[d];
      s += diff * diff;
    }
    return std::sqrt(s);
  };

  const int n_classes = attr_i(attrs, "n_classes", 2);
  const bool emit_prob = (out.size() > 1 && !regression);

  OutBuf result(f64_out, n_rows, T);
  OutBuf probs(f64_out, emit_prob ? n_rows : 0, emit_prob ? n_classes : 1);
  std::vector<std::pair<double, int>> dist_buf(M);
  std::vector<double> w;
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  auto by_distance = [](const std::pair<double, int>& a,
                        const std::pair<double, int>& b) {
    return a.first < b.first || (a.first == b.first && a.second < b.second);
  };

  for (int s = 0; s < n_rows; ++s) {
    const double* q = query.f64_row(s);
    for (int i = 0; i < M; ++i)
      dist_buf[i] = {compute_dist(q, train_x.f64_row(i)), i};

    int used;
    if (is_radius) {
      std::sort(dist_buf.begin(), dist_buf.end(), by_distance);
      used = 0;
      while (used < M && dist_buf[used].first <= radius) ++used;
    } else {
      std::partial_sort(dist_buf.begin(), dist_buf.begin() + kk, dist_buf.end(),
                        by_distance);
      used = kk;
    }

    if (used == 0) {
      if (!regression && outlier) {
        const double label = outlier->get(0, 0);
        result.set(s, 0, label);
        if (emit_prob) {
          const int c = static_cast<int>(label);
          for (int j = 0; j < n_classes; ++j)
            probs.set(s, j, (j == c) ? 1.0 : 0.0);
        }
        continue;
      }
      if (empty_policy == "default_value" && default_target) {
        for (int t = 0; t < T; ++t)
          result.set(
              s, t,
              default_target->get(0, std::min(t, default_target->n_cols - 1)));
        if (emit_prob)
          for (int j = 0; j < n_classes; ++j) probs.set(s, j, kNaN);
        continue;
      }
      return {omle::rt::ErrorCode::InvalidArgument,
              "omle.ml/KNN: a row has no neighbour within the radius"};
    }

    // scikit-learn's weights: 1/d, except that a row with a neighbour at
    // distance 0 weighs those neighbours 1 and the others 0.
    w.assign(used, 1.0);
    if (use_distance) {
      bool any_zero = false;
      for (int j = 0; j < used; ++j) any_zero |= (dist_buf[j].first == 0.0);
      for (int j = 0; j < used; ++j)
        w[j] = any_zero ? (dist_buf[j].first == 0.0 ? 1.0 : 0.0)
                        : 1.0 / dist_buf[j].first;
    }

    if (regression) {
      double denom = 0.0;
      for (int j = 0; j < used; ++j) denom += w[j];
      for (int t = 0; t < T; ++t) {
        double num = 0.0;
        for (int j = 0; j < used; ++j)
          num += w[j] * train_y.get(dist_buf[j].second, t);
        result.set(s, t, use_distance ? num / denom : num / used);
      }
      continue;
    }

    std::map<int, double> votes;  // ordered: a tie goes to the smaller label
    double total = 0.0;
    for (int j = 0; j < used; ++j) {
      votes[static_cast<int>(train_y.get(dist_buf[j].second, 0))] += w[j];
      total += w[j];
    }
    int best = votes.begin()->first;
    double best_w = votes.begin()->second;
    for (const auto& [c, cw] : votes)
      if (cw > best_w) {
        best = c;
        best_w = cw;
      }
    result.set(s, 0, static_cast<double>(best));
    if (emit_prob)
      for (int c = 0; c < n_classes; ++c) {
        auto it = votes.find(c);
        probs.set(
            s, c,
            (it != votes.end() && total > 0.0) ? it->second / total : 0.0);
      }
  }
  vs.put(out[0], result.take());
  if (emit_prob) vs.put(out[1], probs.take());
  return {};
}

// ---------------------------------------------------------------------------
// omle.text operators
// ---------------------------------------------------------------------------

// MurmurHash3_x86_32 on UTF-8 bytes, seed=42 (matches Spark's HashingTF).
static int32_t murmur3_x86_32(const char* data, int len, int32_t seed = 42) {
  auto rotl32 = [](uint32_t v, int n) -> uint32_t {
    return (v << n) | (v >> (32 - n));
  };
  const uint32_t C1 = 0xcc9e2d51u;
  const uint32_t C2 = 0x1b873593u;
  const uint32_t E = 0xe6546b64u;
  uint32_t h = static_cast<uint32_t>(seed);
  const int n_blocks = len / 4;
  const auto* blocks = reinterpret_cast<const uint32_t*>(data);
  for (int i = 0; i < n_blocks; ++i) {
    uint32_t k;
    std::memcpy(&k, blocks + i, 4);  // safe unaligned read, little-endian
    k *= C1;
    k = rotl32(k, 15);
    k *= C2;
    h ^= k;
    h = rotl32(h, 13);
    h = h * 5u + E;
  }
  const auto* tail = reinterpret_cast<const uint8_t*>(data + n_blocks * 4);
  uint32_t k = 0;
  switch (len & 3) {
    case 3:
      k ^= static_cast<uint32_t>(tail[2]) << 16;
      [[fallthrough]];
    case 2:
      k ^= static_cast<uint32_t>(tail[1]) << 8;
      [[fallthrough]];
    case 1:
      k ^= static_cast<uint32_t>(tail[0]);
      k *= C1;
      k = rotl32(k, 15);
      k *= C2;
      h ^= k;
  }
  h ^= static_cast<uint32_t>(len);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return static_cast<int32_t>(h);
}

static int hash_bucket(const std::string& word, int num_features,
                       int32_t seed = 42) {
  int32_t h = murmur3_x86_32(word.data(), static_cast<int>(word.size()), seed);
  int raw = static_cast<int>(h % num_features);
  return raw < 0 ? raw + num_features : raw;
}

// Extract non-empty tokens from a row of a 2-D string tensor.
static std::vector<std::string> row_tokens(const Tensor& t, int row) {
  std::vector<std::string> toks;
  for (int c = 0; c < t.n_cols; ++c) {
    const std::string& s = t.str_at(row, c);
    if (!s.empty()) toks.push_back(s);
  }
  return toks;
}

// Get the single text string from a row (Tokenizer / RegexTokenizer input).
// Input shape is [n_rows, 1] after the 1-D reshape fix.
static const std::string& row_text(const Tensor& t, int row) {
  return t.str_at(row, 0);
}

// Build a 2-D string tensor from per-row token lists, padded with "".
// ASCII-only character tests and case folding for the text operators. The
// <cctype> functions follow the process locale: in a single-byte one, tolower
// rewrites bytes 0x80-0xFF and isspace counts 0x85 and 0xA0 as spaces, so the
// bytes of a UTF-8 character get folded or split apart ("ü" is C3 BC).
static inline char ascii_lower(unsigned char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A'))
                                : static_cast<char>(c);
}
static inline bool ascii_space(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' ||
         c == '\r';
}

static Tensor tokens_to_tensor(
    const std::vector<std::vector<std::string>>& rows) {
  int n = static_cast<int>(rows.size());
  int w = 0;
  for (const auto& r : rows) w = std::max(w, static_cast<int>(r.size()));
  Tensor out = Tensor::strings(n, w);
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < static_cast<int>(rows[r].size()); ++c)
      out.str_at(r, c) = rows[r][c];
  return out;
}

// ── Elementwise string transforms ────────────────────────────────────────────
// Lowercase, Trim, NormalizeWhitespace, StringReplace and RegexReplace each map
// every string cell through a function and preserve the input shape, which is
// what the registry's same_shape(x) output rule requires.
//
// Case folding is ASCII-only, matching the rest of the runtime's text path
// (Tokenizer and RegexTokenizer fold with ascii_lower). Bytes outside ASCII
// pass through untouched, so UTF-8 text survives but non-ASCII letters are not
// case-folded.
static omle::rt::Status string_map(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const char* op_name,
    const std::function<std::string(const std::string&)>& fn) {
  if (in.empty() || out.empty()) return {};
  const Tensor& src = vs.get(in[0]);
  if (!src.is_string())
    return {omle::rt::ErrorCode::InvalidArgument,
            std::string("omle.text/") + op_name +
                ": input must be a string tensor"};
  const int n_cols = src.n_cols;
  Tensor dst = Tensor::strings(n_rows, n_cols);
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < n_cols; ++c) {
      if (src.str_is_null(r, c))
        dst.set_str_null(r, c);  // a null string stays null
      else
        dst.str_at(r, c) = fn(src.str_at(r, c));
    }
  vs.put(out[0], std::move(dst));
  return {};
}

// Full Unicode lowercase, as Python's str.lower() (scikit-learn's lowercase=)
// and Java's toLowerCase (Spark) give it, Greek final sigma included.
static std::string str_lowercase(const std::string& s) {
  return unicode::to_lower(s);
}

static std::string str_trim(const std::string& s) {
  std::size_t b = 0, e = s.size();
  while (b < e && ascii_space(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && ascii_space(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

// Collapse each run of whitespace to a single space. Leading and trailing runs
// are collapsed but not removed: the registry says to pair this with Trim for
// full normalization, so removing them here would make Trim unobservable.
static std::string str_normalize_ws(const std::string& s) {
  std::string t;
  t.reserve(s.size());
  bool in_ws = false;
  for (unsigned char c : s) {
    if (ascii_space(c)) {
      if (!in_ws) t.push_back(' ');
      in_ws = true;
    } else {
      t.push_back(static_cast<char>(c));
      in_ws = false;
    }
  }
  return t;
}

// Literal (non-regex) substring replacement. An empty `old` would match at
// every position, so it is treated as a no-op rather than looping forever.
static std::string str_replace_literal(const std::string& s,
                                       const std::string& old_s,
                                       const std::string& new_s,
                                       bool replace_all) {
  if (old_s.empty()) return s;
  std::string t;
  t.reserve(s.size());
  std::size_t pos = 0;
  while (true) {
    const std::size_t hit = s.find(old_s, pos);
    if (hit == std::string::npos) break;
    t.append(s, pos, hit - pos);
    t.append(new_s);
    pos = hit + old_s.size();
    if (!replace_all) break;
  }
  t.append(s, pos, std::string::npos);
  return t;
}

static omle::rt::Status op_lowercase(ValueStore& vs, int n_rows,
                                     const std::vector<std::string>& in,
                                     const std::vector<std::string>& out,
                                     const AttributeMap&) {
  return string_map(vs, n_rows, in, out, "Lowercase", str_lowercase);
}

static omle::rt::Status op_trim(ValueStore& vs, int n_rows,
                                const std::vector<std::string>& in,
                                const std::vector<std::string>& out,
                                const AttributeMap&) {
  return string_map(vs, n_rows, in, out, "Trim", str_trim);
}

static omle::rt::Status op_normalize_whitespace(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap&) {
  return string_map(vs, n_rows, in, out, "NormalizeWhitespace",
                    str_normalize_ws);
}

static omle::rt::Status op_string_replace(ValueStore& vs, int n_rows,
                                          const std::vector<std::string>& in,
                                          const std::vector<std::string>& out,
                                          const AttributeMap& attrs) {
  const std::string old_s = attr_s(attrs, "old", "");
  const std::string new_s = attr_s(attrs, "new", "");
  const bool all = attr_b(attrs, "replace_all", true);
  return string_map(vs, n_rows, in, out, "StringReplace",
                    [&](const std::string& v) {
                      return str_replace_literal(v, old_s, new_s, all);
                    });
}

static omle::rt::Status op_regex_replace(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  const std::string pat = attr_s(attrs, "pattern", "");
  const std::string rep = attr_s(attrs, "replacement", "");
  if (pat.empty())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.text/RegexReplace: pattern is required"};
  std::regex re;
  try {
    re = std::regex(pat);
  } catch (const std::regex_error& e) {
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.text/RegexReplace: invalid pattern: " + std::string(e.what())};
  }
  return string_map(
      vs, n_rows, in, out, "RegexReplace",
      [&](const std::string& v) { return std::regex_replace(v, re, rep); });
}

// A row's text as Tokenizer / RegexTokenizer see it: lowercased first when the
// lowercase attribute (default true) asks for it, with the full Unicode mapping
// the Lowercase operator uses.
static std::string tokenizer_text(const Tensor& src, int r, bool lowercase) {
  if (!src.is_string()) return {};
  return lowercase ? unicode::to_lower(row_text(src, r)) : row_text(src, r);
}

static omle::rt::Status op_tokenizer(ValueStore& vs, int n_rows,
                                     const std::vector<std::string>& in,
                                     const std::vector<std::string>& out,
                                     const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const bool lowercase = attr_b(attrs, "lowercase", true);
  const Tensor& src = vs.get(in[0]);
  std::vector<std::vector<std::string>> rows(n_rows);
  for (int r = 0; r < n_rows; ++r) {
    const std::string text = tokenizer_text(src, r, lowercase);
    // Spark splits on \s, ASCII whitespace. It also keeps the empty strings
    // between consecutive spaces as tokens; "" is padding here, so those drop.
    size_t i = 0;
    while (i < text.size()) {
      while (i < text.size() && ascii_space(text[i])) ++i;
      size_t j = i;
      while (j < text.size() && !ascii_space(text[j])) ++j;
      if (j > i) rows[r].emplace_back(text, i, j - i);
      i = j;
    }
  }
  vs.put(out[0], tokens_to_tensor(rows));
  return {};
}

// k when pat is a Unicode word-run pattern: (?u), an optional \b, k >= 1
// copies of \w with a + on the last, an optional \b. Such a pattern's matches,
// scanned left to right, are exactly the maximal runs of word characters of
// length >= k, with or without the \b anchors. 0 for any other pattern,
// including one without (?u): its \w is ASCII, as in RE2 and Java (Spark).
// Number of UTF-8 code points in s (bytes that do not continue a sequence).
static int code_points(const std::string& s) {
  int n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

static int word_run_min_length(std::string pat, int group = 0) {
  if (pat.rfind("(?u)", 0) != 0) return 0;
  pat.erase(0, 4);
  if (pat.rfind("\\b", 0) == 0) pat.erase(0, 2);
  if (pat.size() >= 2 && pat.compare(pat.size() - 2, 2, "\\b") == 0)
    pat.erase(pat.size() - 2);
  // One capturing group around the whole run: its text is the match.
  if (group == 1) {
    if (pat.size() < 2 || pat.front() != '(' || pat.back() != ')') return 0;
    pat = pat.substr(1, pat.size() - 2);
  } else if (group != 0) {
    return 0;
  }
  if (pat.empty() || pat.back() != '+') return 0;
  pat.pop_back();
  if (pat.empty() || pat.size() % 2 != 0) return 0;
  for (size_t i = 0; i < pat.size(); i += 2)
    if (pat.compare(i, 2, "\\w") != 0) return 0;
  return static_cast<int>(pat.size() / 2);
}

static omle::rt::Status op_regex_tokenizer(ValueStore& vs, int n_rows,
                                           const std::vector<std::string>& in,
                                           const std::vector<std::string>& out,
                                           const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  std::string pat = attr_s(attrs, "pattern", "\\s+");
  bool gaps = attr_b(attrs, "gaps", true);
  int min_len = attr_i(attrs, "min_token_length", 1);
  const bool lowercase = attr_b(attrs, "lowercase", true);
  // A token is the match, or with group = k its capturing group k (omle.text
  // 0.3; scikit-learn's token_pattern with one capturing group).
  const int group = static_cast<int>(attr_i(attrs, "group", 0));
  if (group < 0 || (group > 0 && gaps))
    return {
        omle::rt::ErrorCode::InvalidArgument,
        "omle.text/RegexTokenizer: group must be >= 0, and 0 when gaps = true"};
  const Tensor& src = vs.get(in[0]);

  // Word-run patterns, scikit-learn's default (?u)\b\w\w+\b among them, find
  // maximal runs of Unicode word characters (Python's \w) of at least k code
  // points. std::regex works on bytes with an ASCII \w, so it would cut
  // "\u00fcber" apart; these are matched natively instead.
  const int word_run = gaps ? 0 : word_run_min_length(pat, group);
  std::vector<std::vector<std::string>> rows(n_rows);
  if (word_run > 0) {
    for (int r = 0; r < n_rows; ++r) {
      const std::string text = tokenizer_text(src, r, lowercase);
      size_t i = 0;
      while (i < text.size()) {
        size_t start = i;
        if (!unicode::is_word(unicode::decode(text, i))) continue;
        int n = 1;
        size_t end = i;
        while (end < text.size()) {
          size_t next = end;
          if (!unicode::is_word(unicode::decode(text, next))) break;
          end = next;
          ++n;
        }
        if (n >= word_run && n >= min_len)
          rows[r].emplace_back(text, start, end - start);
        i = end;
      }
    }
    vs.put(out[0], tokens_to_tensor(rows));
    return {};
  }
  // Other patterns run on std::regex, byte by byte with ASCII classes; a (?u)
  // flag, which it does not accept, is dropped.
  if (pat.rfind("(?u)", 0) == 0) pat.erase(0, 4);
  std::regex re(pat);
  if (group > static_cast<int>(re.mark_count()))
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.text/RegexTokenizer: group is beyond the pattern's capturing "
            "groups"};
  for (int r = 0; r < n_rows; ++r) {
    const std::string text = tokenizer_text(src, r, lowercase);
    if (gaps) {
      // pattern is a delimiter — split on it
      auto it = std::sregex_token_iterator(text.begin(), text.end(), re, -1);
      auto end = std::sregex_token_iterator{};
      for (; it != end; ++it) {
        std::string tok = it->str();
        if (code_points(tok) >= min_len) rows[r].push_back(tok);
      }
    } else {
      // pattern is a token — find all matches
      auto it = std::sregex_iterator(text.begin(), text.end(), re);
      auto end = std::sregex_iterator{};
      for (; it != end; ++it) {
        std::string tok = (*it)[group].str();
        if (code_points(tok) >= min_len) rows[r].push_back(tok);
      }
    }
  }
  vs.put(out[0], tokens_to_tensor(rows));
  return {};
}

static omle::rt::Status op_ngram(ValueStore& vs, int n_rows,
                                 const std::vector<std::string>& in,
                                 const std::vector<std::string>& out,
                                 const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  int n_min = attr_i(attrs, "n_min", 1);  // the spec's default
  int n_max = attr_i(attrs, "n_max", 2);
  const Tensor& src = vs.get(in[0]);
  std::vector<std::vector<std::string>> rows(n_rows);
  for (int r = 0; r < n_rows; ++r) {
    auto toks = row_tokens(src, r);
    int nt = static_cast<int>(toks.size());
    for (int n = n_min; n <= n_max; ++n) {
      for (int i = 0; i + n <= nt; ++i) {
        std::string gram = toks[i];
        for (int j = 1; j < n; ++j) gram += " " + toks[i + j];
        rows[r].push_back(gram);
      }
    }
  }
  vs.put(out[0], tokens_to_tensor(rows));
  return {};
}

// omle.text/StripAccents (omle.text 0.3): mode "unicode" or "ascii".
static omle::rt::Status op_strip_accents(ValueStore& vs, int n_rows,
                                         const std::vector<std::string>& in,
                                         const std::vector<std::string>& out,
                                         const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const std::string mode = attr_s(attrs, "mode", "unicode");
  if (mode != "unicode" && mode != "ascii")
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.text/StripAccents: mode must be 'unicode' or 'ascii'"};
  const Tensor& src = vs.get(in[0]);
  if (!src.is_string())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.text/StripAccents: x must be a string tensor"};
  Tensor t = Tensor::strings(src.n_rows, src.n_cols);
  for (int r = 0; r < src.n_rows; ++r)
    for (int c = 0; c < src.n_cols; ++c) {
      if (src.str_is_null(r, c)) {
        t.set_str_null(r, c);
        continue;
      }
      t.str_at(r, c) =
          unicode::strip_accents(src.str_at(r, c), mode == "ascii");
    }
  vs.put(out[0], std::move(t));
  (void)n_rows;
  return {};
}

// omle.text/CharNGram (omle.text 0.3): a text's character n-grams, as
// scikit-learn's analyzer="char" (within_words false) and "char_wb" (true)
// make them. Whitespace is Python's str.isspace; each run of two or more is
// first one space, and a single whitespace code point stays. Within words,
// each word is padded with a space on either side, and a padded word no
// longer than n is one token, counted once (the larger n give it no more).
static omle::rt::Status op_char_ngram(ValueStore& vs, int n_rows,
                                      const std::vector<std::string>& in,
                                      const std::vector<std::string>& out,
                                      const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const int n_min = std::max(1, static_cast<int>(attr_i(attrs, "n_min", 1)));
  const int n_max = static_cast<int>(attr_i(attrs, "n_max", n_min));
  const bool within_words = attr_b(attrs, "within_words", false);
  const Tensor& src = vs.get(in[0]);
  const auto space = [](uint32_t c) {
    return unicode::in_ranges(unicode::kSpaceRanges, c);
  };
  std::vector<std::vector<std::string>> rows(n_rows);
  for (int r = 0; r < n_rows; ++r) {
    if (!src.is_string() || src.str_is_null(r, 0)) continue;
    const auto raw = unicode::code_points(src.str_at(r, 0));
    std::vector<uint32_t> t;  // runs of 2+ whitespace -> one space
    t.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
      size_t j = i;
      while (j < raw.size() && space(raw[j])) ++j;
      if (j - i >= 2) {
        t.push_back(' ');
        i = j;
      } else {
        t.push_back(raw[i++]);
      }
    }
    auto& row = rows[r];
    const auto gram = [&](const std::vector<uint32_t>& cps, size_t b,
                          size_t n) {
      row.push_back(unicode::to_utf8(cps, b, std::min(cps.size(), b + n)));
    };
    if (!within_words) {
      for (int n = n_min; n <= n_max; ++n)
        for (size_t i = 0; i + n <= t.size(); ++i) gram(t, i, n);
      continue;
    }
    for (size_t i = 0; i < t.size();) {
      while (i < t.size() && space(t[i])) ++i;
      if (i >= t.size()) break;
      size_t j = i;
      while (j < t.size() && !space(t[j])) ++j;
      std::vector<uint32_t> w;
      w.reserve(j - i + 2);
      w.push_back(' ');
      w.insert(w.end(), t.begin() + i, t.begin() + j);
      w.push_back(' ');
      for (int n = n_min; n <= n_max; ++n) {
        size_t off = 0;
        gram(w, off, n);
        while (off + n < w.size()) gram(w, ++off, n);
        if (off == 0) break;  // a short word is counted once
      }
      i = j;
    }
  }
  vs.put(out[0], tokens_to_tensor(rows));
  return {};
}

// omle.ml/AssociationRules: every rule whose antecedent a row contains adds
// the consequent items the row lacks, once each, in rule order (Spark's
// FPGrowthModel prediction). Rules arrive flat: rule r's antecedent is
// antecedents[antecedent_offsets[r] .. antecedent_offsets[r + 1]), likewise
// its consequent. The output is padded with "" to K, the number of distinct
// consequent items, so its width is fixed by the model.
static omle::rt::Status op_association_rules(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  auto strs = [&](const char* k) -> const std::vector<std::string>* {
    auto it = attrs.find(k);
    return it == attrs.end() ? nullptr : &it->second.strings;
  };
  auto ints = [&](const char* k) -> const std::vector<int64_t>* {
    auto it = attrs.find(k);
    return it == attrs.end() ? nullptr : &it->second.ints;
  };
  const auto* ante = strs("antecedents");
  const auto* cons = strs("consequents");
  const auto* ante_off = ints("antecedent_offsets");
  const auto* cons_off = ints("consequent_offsets");
  auto bad = [](const std::string& why) -> omle::rt::Status {
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.ml/AssociationRules: " + why};
  };
  if (!ante || !cons || !ante_off || !cons_off)
    return bad("antecedents, consequents and both offset lists are required");
  if (ante_off->empty() || ante_off->size() != cons_off->size())
    return bad(
        "antecedent_offsets and consequent_offsets need R + 1 entries each");
  auto offsets_ok = [](const std::vector<int64_t>& off, size_t total) {
    if (off.front() != 0 || static_cast<size_t>(off.back()) != total)
      return false;
    for (size_t i = 1; i < off.size(); ++i)
      if (off[i] < off[i - 1]) return false;
    return true;
  };
  if (!offsets_ok(*ante_off, ante->size()) ||
      !offsets_ok(*cons_off, cons->size()))
    return bad(
        "offsets must start at 0, never decrease and end at the item count");
  const size_t n_rules = ante_off->size() - 1;

  std::unordered_set<std::string> distinct(cons->begin(), cons->end());
  const int width = std::max<int>(1, static_cast<int>(distinct.size()));
  const Tensor& src = vs.get(in[0]);
  if (!src.is_string()) return bad("input must be a string tensor");
  Tensor result = Tensor::strings(n_rows, width);
  std::unordered_set<std::string> items, emitted;
  for (int r = 0; r < n_rows; ++r) {
    items.clear();
    emitted.clear();
    for (int c = 0; c < src.n_cols; ++c) {
      const std::string& s = src.str_at(r, c);
      if (!s.empty()) items.insert(s);
    }
    if (items.empty()) continue;
    int col = 0;
    for (size_t k = 0; k < n_rules; ++k) {
      bool holds = true;
      for (int64_t a = (*ante_off)[k]; a < (*ante_off)[k + 1] && holds; ++a)
        holds = items.count((*ante)[a]) > 0;
      if (!holds) continue;
      for (int64_t b = (*cons_off)[k]; b < (*cons_off)[k + 1]; ++b) {
        const std::string& item = (*cons)[b];
        if (items.count(item) || !emitted.insert(item).second) continue;
        result.str_at(r, col++) = item;
      }
    }
  }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_stop_words_remover(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  bool case_sensitive = attr_b(attrs, "case_sensitive", false);
  const Tensor* sw_t = resolve_t(vs, in, in.size(), attrs, "stop_words");
  std::unordered_set<std::string> stop_set;
  if (sw_t && sw_t->is_string()) {
    for (int i = 0; i < sw_t->n_rows * sw_t->n_cols; ++i) {
      std::string w = sw_t->str_data()[i];
      if (!case_sensitive) {
        std::transform(w.begin(), w.end(), w.begin(),
                       [](unsigned char c) { return ascii_lower(c); });
      }
      if (!w.empty()) stop_set.insert(w);
    }
  }
  const Tensor& src = vs.get(in[0]);
  std::vector<std::vector<std::string>> rows(n_rows);
  for (int r = 0; r < n_rows; ++r) {
    auto toks = row_tokens(src, r);
    for (auto& tok : toks) {
      std::string key = tok;
      if (!case_sensitive) {
        std::transform(key.begin(), key.end(), key.begin(),
                       [](unsigned char c) { return ascii_lower(c); });
      }
      if (!stop_set.count(key)) rows[r].push_back(tok);
    }
  }
  vs.put(out[0], tokens_to_tensor(rows));
  return {};
}

// A row-major [n_rows, width] buffer as a tensor of the output_dtype a text
// vectorizer asks for: FLOAT32 (the default), FLOAT64, INT32 or INT64.
static omle::rt::StatusOr<Tensor> vectorizer_output(
    const std::vector<double>& buf, int n_rows, int width,
    const AttributeMap& attrs, const char* op) {
  std::string dt = attr_s(attrs, "output_dtype", "FLOAT32");
  std::transform(dt.begin(), dt.end(), dt.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  const size_t n = static_cast<size_t>(n_rows) * width;
  if (dt == "FLOAT64") {
    Tensor t = Tensor::dense(DataType::Float64, n_rows, width);
    std::copy(buf.begin(), buf.begin() + n, t.f64_ptr());
    return t;
  }
  if (dt == "INT64") {
    Tensor t = Tensor::dense(DataType::Int64, n_rows, width);
    for (size_t i = 0; i < n; ++i)
      t.i64_ptr()[i] = static_cast<int64_t>(buf[i]);
    return t;
  }
  if (dt == "INT32") {
    Tensor t = Tensor::dense(DataType::Int32, n_rows, width);
    for (size_t i = 0; i < n; ++i)
      t.i32_ptr()[i] = static_cast<int32_t>(buf[i]);
    return t;
  }
  if (dt != "FLOAT32")
    return omle::rt::Status(omle::rt::ErrorCode::InvalidArgument,
                            std::string(op) + ": unknown output_dtype " + dt);
  Tensor t(n_rows, width);
  for (size_t i = 0; i < n; ++i) t.f32_ptr()[i] = static_cast<float>(buf[i]);
  return t;
}

static omle::rt::Status op_count_vectorizer(ValueStore& vs, int n_rows,
                                            const std::vector<std::string>& in,
                                            const std::vector<std::string>& out,
                                            const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  bool binary = attr_b(attrs, "binary", false);
  const Tensor* vocab_t = resolve_t(vs, in, in.size(), attrs, "vocabulary");
  if (!vocab_t || !vocab_t->is_string())
    return {omle::rt::ErrorCode::InvalidArgument,
            "CountVectorizer: missing vocabulary"};
  int vocab_size = vocab_t->n_rows * vocab_t->n_cols;
  std::unordered_map<std::string, int> vocab_index;
  for (int i = 0; i < vocab_size; ++i) vocab_index[vocab_t->str_data()[i]] = i;
  const Tensor& src = vs.get(in[0]);
  std::vector<double> dp(static_cast<size_t>(n_rows) * vocab_size, 0.0);
  for (int r = 0; r < n_rows; ++r) {
    auto toks = row_tokens(src, r);
    for (const auto& tok : toks) {
      auto it = vocab_index.find(tok);
      if (it != vocab_index.end()) {
        double& cell = dp[static_cast<size_t>(r) * vocab_size + it->second];
        if (binary)
          cell = 1.0;
        else
          cell += 1.0;
      }
    }
  }
  ASSIGN_OR_RETURN(auto result, vectorizer_output(dp, n_rows, vocab_size, attrs,
                                                  "CountVectorizer"));
  vs.put(out[0], std::move(result));
  return {};
}

// Java's Double.toString, which Spark uses to key a numeric categorical value:
// "1.0", "2.5"; scientific ("1.0E-5", "1.5E7") outside [1e-3, 1e7). Digits are
// the shortest round trip, as Java 19+ prints them; earlier Java can print
// more digits for some values.
static std::string java_double_string(double x) {
  const bool neg = sign_bit(x);  // not x < 0 or x == 0.0: see sign_bit
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return neg ? "-Infinity" : "Infinity";
  if (is_zero_bits(x)) return neg ? "-0.0" : "0.0";
  const double ax = std::fabs(x);
  if (ax >= 1e-3 && ax < 1e7) {
    std::string s = shortest_double(x, ShortestFormat::Fixed);
    if (s.find('.') == std::string::npos) s += ".0";
    return s;
  }
  const std::string s = shortest_double(x, ShortestFormat::Scientific);
  const size_t e = s.find('e');
  std::string mant = s.substr(0, e);
  if (mant.find('.') == std::string::npos) mant += ".0";
  return mant + "E" + std::to_string(std::stoi(s.substr(e + 1)));
}

// Spark's FeatureHasher: one dense row of num_features per input row.
//
//   numeric column      value added at hash(name)
//   string column       1 added at hash("name=value")
//   bool column         1 added at hash("name=true" / "name=false")
//   categorical numeric 1 added at hash("name=" + Java's string of the value)
//
// hash is MurmurHash3_x86_32 (seed 42) taken non-negatively mod num_features,
// as for HashingTF; collisions add. Missing values (NaN) are skipped. Whether a
// column is a string is read off its tensor: a saved Spark model does not
// record its input types. Attributes: num_features, column_names (one per
// input), categorical (0/1 per input, Spark's categoricalCols).
static omle::rt::Status op_feature_hasher(ValueStore& vs, int n_rows,
                                          const std::vector<std::string>& in,
                                          const std::vector<std::string>& out,
                                          const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const int nf = attr_i(attrs, "num_features", 1 << 18);
  std::vector<std::string> names;
  std::vector<int64_t> categorical;
  if (auto it = attrs.find("column_names"); it != attrs.end())
    names = it->second.strings;
  if (auto it = attrs.find("categorical"); it != attrs.end())
    categorical = it->second.ints;
  if (names.size() != in.size())
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.feature/FeatureHasher: column_names must name every input"};
  Tensor result = Tensor::dense(DataType::Float64, n_rows, nf);
  double* dp = result.f64_ptr();
  for (size_t c = 0; c < in.size(); ++c) {
    const Tensor& col = vs.get(in[c]);
    const bool is_cat = c < categorical.size() && categorical[c] != 0;
    const int name_bucket = hash_bucket(names[c], nf);
    for (int r = 0; r < n_rows; ++r) {
      double* row = dp + static_cast<size_t>(r) * nf;
      if (col.is_string()) {
        // A null value is skipped, as Spark skips a null.
        if (!col.str_is_null(r, 0))
          row[hash_bucket(names[c] + "=" + col.str_at(r, 0), nf)] += 1.0;
        continue;
      }
      const double v = col.get(r, 0);
      if (is_nan_safe(v)) continue;
      if (col.dtype == DataType::Bool) {
        row[hash_bucket(names[c] + (v != 0.0 ? "=true" : "=false"), nf)] += 1.0;
      } else if (is_cat) {
        const bool integral =
            col.dtype == DataType::Int32 || col.dtype == DataType::Int64;
        const std::string value =
            integral ? std::to_string(static_cast<long long>(v))
                     : java_double_string(v);
        row[hash_bucket(names[c] + "=" + value, nf)] += 1.0;
      } else {
        row[name_bucket] += v;
      }
    }
  }
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_hashing_vectorizer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const int num_features = attr_i(attrs, "num_features", 1 << 18);
  const bool binary = attr_b(attrs, "binary", false);
  const bool alternate_sign = attr_b(attrs, "alternate_sign", false);
  auto bad = [](const std::string& why) -> omle::rt::Status {
    return {omle::rt::ErrorCode::InvalidArgument,
            "omle.text/HashingVectorizer: " + why};
  };
  if (num_features < 1) return bad("num_features must be >= 1");
  // hash_function, seed and index_rule are required by the spec. A model
  // without them predates the attributes; the runtime always hashed it with
  // murmurhash3, seed 42 and the non-negative remainder (Spark's HashingTF),
  // so those stay the fallbacks.
  if (attr_s(attrs, "hash_function", "murmurhash3") != "murmurhash3")
    return bad("only hash_function 'murmurhash3' is implemented");
  const auto seed_it = attrs.find("seed");
  const int32_t seed =
      seed_it != attrs.end() && seed_it->second.kind == AttrVal::Kind::Int
          ? static_cast<int32_t>(static_cast<uint32_t>(seed_it->second.i))
          : 42;
  const std::string rule = attr_s(attrs, "index_rule", "non_negative_mod");
  if (rule != "non_negative_mod" && rule != "abs_mod")
    return bad("unknown index_rule '" + rule + "'");
  const bool abs_mod = rule == "abs_mod";
  const int64_t n = num_features;
  auto index_of = [&](int32_t h) -> int64_t {
    if (!abs_mod) return ((static_cast<int64_t>(h) % n) + n) % n;
    // scikit-learn: abs(h) % n, and for h = INT_MIN, whose abs overflows,
    // (INT_MAX - (n - 1)) % n.
    if (h == std::numeric_limits<int32_t>::min())
      return (static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
              (n - 1)) %
             n;
    return std::llabs(static_cast<int64_t>(h)) % n;
  };
  const Tensor& src = vs.get(in[0]);
  std::vector<double> dp(static_cast<size_t>(n_rows) * num_features, 0.0);
  for (int r = 0; r < n_rows; ++r) {
    for (const auto& tok : row_tokens(src, r)) {
      const int32_t h =
          murmur3_x86_32(tok.data(), static_cast<int>(tok.size()), seed);
      double& cell = dp[static_cast<size_t>(r) * num_features + index_of(h)];
      if (binary)
        cell = 1.0;
      else
        cell += alternate_sign && h < 0 ? -1.0 : 1.0;
    }
  }
  ASSIGN_OR_RETURN(auto result, vectorizer_output(dp, n_rows, num_features,
                                                  attrs, "HashingVectorizer"));
  vs.put(out[0], std::move(result));
  return {};
}

static omle::rt::Status op_tfidf_transformer(
    ValueStore& vs, int n_rows, const std::vector<std::string>& in,
    const std::vector<std::string>& out, const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor* idf_t = resolve_t64(vs, in, in.size(), attrs, "idf");
  if (!idf_t)
    return {omle::rt::ErrorCode::InvalidArgument,
            "TfIdfTransformer: missing idf"};
  const Tensor& src = vs.get(in[0]);
  int n_cols = src.n_cols;
  // src was read through f32_ptr(), which reinterprets a float64 term-count
  // matrix as float outright. get() reads whatever is actually stored, and
  // the idf weights -- log ratios, never exact in binary -- multiply in
  // double before the result is rounded to the input's width.
  OutBuf result(wants_f64(src), n_rows, n_cols);
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < n_cols; ++c)
      result.set(r, c, src.get(r, c) * idf_t->get(0, c));
  vs.put(out[0], result.take());
  return {};
}

static omle::rt::Status op_word2vec(ValueStore& vs, int n_rows,
                                    const std::vector<std::string>& in,
                                    const std::vector<std::string>& out,
                                    const AttributeMap& attrs) {
  if (in.empty() || out.empty()) return {};
  const Tensor* vocab_t = resolve_t(vs, in, in.size(), attrs, "vocabulary");
  const Tensor* emb_t = resolve_t64(vs, in, in.size(), attrs, "embeddings");
  if (!vocab_t || !vocab_t->is_string() || !emb_t)
    return {omle::rt::ErrorCode::InvalidArgument,
            "Word2Vec: missing vocabulary or embeddings"};
  int vocab_size = vocab_t->n_rows * vocab_t->n_cols;
  int embed_dim = emb_t->n_cols;
  std::unordered_map<std::string, int> vocab_index;
  for (int i = 0; i < vocab_size; ++i) vocab_index[vocab_t->str_data()[i]] = i;
  const Tensor& src = vs.get(in[0]);
  // The input is tokenised text, so there is no input width to follow -- the
  // document vector is float32 as before. The sum is accumulated in double
  // and divided once: a long document adds many embedding rows, and a running
  // float32 total loses low bits on every one of them before the mean is
  // taken.
  Tensor result(n_rows, embed_dim);
  float* dp = result.f32_ptr();
  std::vector<double> acc(static_cast<std::size_t>(embed_dim));
  for (int r = 0; r < n_rows; ++r) {
    auto toks = row_tokens(src, r);
    std::fill(acc.begin(), acc.end(), 0.0);
    int count = 0;
    for (const auto& tok : toks) {
      auto it = vocab_index.find(tok);
      if (it == vocab_index.end()) continue;
      int vocab_idx = it->second;
      for (int d = 0; d < embed_dim; ++d) acc[d] += emb_t->get(vocab_idx, d);
      ++count;
    }
    const double inv = (count > 1) ? 1.0 / count : 1.0;
    for (int d = 0; d < embed_dim; ++d)
      dp[r * embed_dim + d] = static_cast<float>(acc[d] * inv);
  }
  vs.put(out[0], std::move(result));
  return {};
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

namespace {
void register_builtin_operators_once();
}  // namespace

// The built-in operators, registered once however many models load, and from
// however many threads. Every load used to re-register them all, rewriting the
// global table while other loads wrote it and running models read it: two
// Spark partitions loading one model at once crashed in reg().
void register_builtin_operators() {
  static std::once_flag once;
  std::call_once(once, register_builtin_operators_once);
}

namespace {
void register_builtin_operators_once() {
  auto& r = OperatorRegistry::instance();

  // ── omle.core ─────────────────────────────────────────────────────────
  r.reg("omle.core", "Identity", op_identity);
  r.reg("omle.core", "Concat", op_concat);
  r.reg("omle.core", "Gather",
        op_gather);  // used internally, no registry entry
  r.reg("omle.core", "Clip", op_clip);
  r.reg("omle.core", "ArgMax", op_argmax);
  r.reg("omle.core", "SelectByPrimarySecondaryScore",
        op_select_by_primary_secondary_score);
  r.reg("omle.core", "Cast", op_cast);
  r.reg("omle.core", "Reshape", op_reshape);
  r.reg("omle.core", "Split", op_split);
  r.reg("omle.core", "TakeSlots", op_take_slots);
  r.reg("omle.runtime", "Field", op_field);  // field references (loader)
  r.reg("omle.core", "Derive", op_derive);
  r.reg("omle.core", "Select", op_select);
  r.reg("omle.core", "SparseToDense", op_sparse_to_dense);
  r.reg("omle.core", "DenseToSparse", op_dense_to_sparse);
  r.reg("omle.core", "Sum", op_sum);
  r.reg("omle.core", "Average", op_average);
  r.reg("omle.core", "Min", op_min);
  r.reg("omle.core", "Max", op_max);
  r.reg("omle.core", "Median", op_median);
  r.reg("omle.core", "WeightedSum", op_weighted_sum);
  r.reg("omle.core", "WeightedAverage", op_weighted_average);
  r.reg("omle.core", "WeightedMedian", op_weighted_median);
  r.reg("omle.core", "MajorityVote", op_majority_vote);
  r.reg("omle.core", "WeightedMajorityVote", op_weighted_majority_vote);
  r.reg("omle.core", "SoftVote", op_soft_vote);
  r.reg("omle.core", "SAMMEVote", op_samme_vote);

  // ── omle.feature ──────────────────────────────────────────────────────
  r.reg("omle.feature", "StandardScaler", op_standard_scaler);
  r.reg("omle.feature", "MinMaxScaler", op_minmax_scaler);
  r.reg("omle.feature", "RobustScaler", op_robust_scaler);
  r.reg("omle.feature", "MaxAbsScaler", op_max_abs_scaler);
  r.reg("omle.feature", "Normalizer", op_normalizer);
  r.reg("omle.feature", "PowerTransformer", op_power_transformer);
  r.reg("omle.feature", "QuantileTransformer", op_quantile_transformer);
  r.reg("omle.feature", "SplineTransformer", op_spline_transformer);
  r.reg("omle.feature", "PolynomialFeatures", op_polynomial_features);
  r.reg("omle.feature", "Binarizer", op_binarizer);
  r.reg("omle.feature", "Bucketizer", op_bucketizer);
  r.reg("omle.feature", "Discretizer", op_discretize);
  r.reg("omle.feature", "Imputer", op_simple_imputer);
  r.reg("omle.feature", "KNNImputer", op_knn_imputer);
  r.reg("omle.feature", "MissingIndicator", op_missing_indicator);
  r.reg("omle.feature", "OneHotEncoder",
        with_row_policies(op_one_hot_encoder, "categories", "category_offsets",
                          1));
  r.reg("omle.feature", "OrdinalEncoder",
        with_row_policies(op_ordinal_encoder, "categories", "category_offsets",
                          1));
  r.reg("omle.feature", "LabelEncoder",
        with_row_policies(op_label_encoder, "labels", "label_offsets", 1));
  r.reg("omle.feature", "LabelBinarizer", op_label_binarizer);
  r.reg("omle.feature", "MultiLabelBinarizer", op_multi_label_binarizer);
  r.reg("omle.feature", "TargetEncoder",
        with_row_policies(op_target_encoder, "categories", "category_offsets",
                          1));
  r.reg("omle.feature", "NormContinuous", op_norm_continuous);
  r.reg("omle.feature", "NormDiscrete", op_norm_discrete);
  r.reg("omle.feature", "MapValues",
        with_row_policies(op_map_values, "keys", nullptr, 1));
  r.reg("omle.feature", "TruncatedSVD", op_truncated_svd);
  r.reg("omle.feature", "FastICA", op_fast_ica);
  r.reg("omle.feature", "FactorAnalysis", op_factor_analysis);
  r.reg("omle.feature", "PCA", op_pca);
  r.reg("omle.feature", "KernelPCA", op_kernel_pca);
  r.reg("omle.feature", "SparsePCA", op_sparse_pca);
  r.reg("omle.feature", "NMF", op_nmf);
  r.reg("omle.feature", "LatentDirichletAllocation", op_lda);

  // ── backward-compat aliases (old names before registry refactor) ─────────
  r.reg("omle.feature", "Binarize", op_binarizer);
  r.reg("omle.feature", "Discretize", op_discretize);
  r.reg("omle.feature", "Impute", op_simple_imputer);
  r.reg("omle.feature", "SimpleImputer", op_simple_imputer);
  r.reg("omle.feature", "LabelEncode", op_label_encoder);
  r.reg("omle.feature", "OneHotEncode", op_one_hot_encoder);

  // ── omle.ml ───────────────────────────────────────────────────────────
  r.reg("omle.ml", "KNN", op_knn);
  r.reg("omle.ml", "AssociationRules", op_association_rules);

  // ── omle.text ─────────────────────────────────────────────────────────
  r.reg("omle.text", "Lowercase", op_lowercase);
  r.reg("omle.text", "Trim", op_trim);
  r.reg("omle.text", "NormalizeWhitespace", op_normalize_whitespace);
  r.reg("omle.text", "StringReplace", op_string_replace);
  r.reg("omle.text", "RegexReplace", op_regex_replace);
  r.reg("omle.text", "Tokenizer", op_tokenizer);
  r.reg("omle.text", "RegexTokenizer", op_regex_tokenizer);
  r.reg("omle.text", "NGram", op_ngram);
  r.reg("omle.text", "CharNGram", op_char_ngram);
  r.reg("omle.text", "StripAccents", op_strip_accents);
  r.reg("omle.text", "StopWordsRemover", op_stop_words_remover);
  r.reg("omle.text", "CountVectorizer", op_count_vectorizer);
  r.reg("omle.text", "HashingVectorizer", op_hashing_vectorizer);
  r.reg("omle.feature", "FeatureHasher", op_feature_hasher);
  r.reg("omle.text", "TfIdfTransformer", op_tfidf_transformer);
  r.reg("omle.text", "Word2Vec", op_word2vec);

  // ── omle.functions ────────────────────────────────────────────────────
  r.reg("omle.functions", "Compute",
        [](ValueStore& vs, int n_rows, const std::vector<std::string>& in_names,
           const std::vector<std::string>& out_names,
           const AttributeMap& attrs) -> omle::rt::Status {
          auto it = attrs.find("expr");
          if (it == attrs.end() || !it->second.expr)
            return {omle::rt::ErrorCode::InvalidArgument,
                    "omle.functions/Compute: missing 'expr' attribute"};
          ASSIGN_OR_RETURN(auto values,
                           eval_expr(*it->second.expr, vs, n_rows));
          Tensor t(n_rows, 1);
          if (any_f64(vs, in_names)) {
            t.set_doubles(std::move(values));
          } else {
            std::vector<float> narrowed(values.begin(), values.end());
            t.set_floats(std::move(narrowed));
          }
          if (!out_names.empty()) vs.put(out_names[0], std::move(t));
          return {};
        });
}
}  // namespace

// ---------------------------------------------------------------------------
// Explicit template instantiations
// ---------------------------------------------------------------------------

template void standard_scaler_impl<float>(float*, const float*, const float*,
                                          int);
template void standard_scaler_impl<double>(double*, const double*,
                                           const double*, int);

template void minmax_scaler_impl<float>(float*, const double*, const double*,
                                        double, double, int);
template void minmax_scaler_impl<double>(double*, const double*, const double*,
                                         double, double, int);

template void normalizer_impl<float>(float*, int, const std::string&, double,
                                     double);
template void normalizer_impl<double>(double*, int, const std::string&, double,
                                      double);

template void power_transformer_impl<float>(float*, const double*, int,
                                            const std::string&);
template void power_transformer_impl<double>(double*, const double*, int,
                                             const std::string&);

template double probit<double>(double);

template Tensor matmul<float>(const Tensor&, const Tensor&, int);
template Tensor matmul<double>(const Tensor&, const Tensor&, int);

}  // namespace omle::rt::impl
