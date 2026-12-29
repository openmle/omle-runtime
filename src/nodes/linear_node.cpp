#include "linear_node.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "../post_transform.h"
#include "../simd_traits.h"
#include "../width_dispatch.h"
#include "omle/port.h"

namespace omle::rt::impl {

// -----------------------------------------------------------------------
// Abstract Impl base — type-erased boundary seen by LinearNode::execute().
// -----------------------------------------------------------------------
struct LinearNode::Impl {
  virtual int n_features() const noexcept = 0;
  virtual int n_outputs() const noexcept = 0;
  virtual omle::rt::DataType dtype() const noexcept = 0;
  virtual PostTransform post_transform() const noexcept = 0;
  // Compute scores, post-transform applied. features and output must match
  // dtype().
  virtual void compute(const void* features, int n_rows,
                       void* output) const = 0;
  // The scores before the post-transform.
  virtual void compute_raw(const void* features, int n_rows,
                           void* output) const = 0;
  virtual ~Impl() = default;
};

// -----------------------------------------------------------------------
// Typed model storage
// -----------------------------------------------------------------------
template <typename T>
struct LinearModelT {
  std::vector<T> coefficients;  // [n_outputs * n_features], row-major
  std::vector<T> intercept;     // [n_outputs], may be empty
  PostTransform post_transform = PostTransform::Identity;
  int n_features = 0;
  int n_outputs = 1;
};

// -----------------------------------------------------------------------
// Templated compute kernels
// -----------------------------------------------------------------------
template <typename T>
static T dot(const T* OMLE_RESTRICT a, const T* OMLE_RESTRICT b,
             int n) noexcept {
  using ST = SimdTraits<T>;

#ifdef OMLE_AVX2
  const int aw = ST::AVX_WIDTH;
  auto acc0 = ST::zero(), acc1 = ST::zero();
  auto acc2 = ST::zero(), acc3 = ST::zero();
  int k = 0;
  for (; k + 4 * aw <= n; k += 4 * aw) {
    acc0 = ST::fmadd(ST::loadu(a + k), ST::loadu(b + k), acc0);
    acc1 = ST::fmadd(ST::loadu(a + k + aw), ST::loadu(b + k + aw), acc1);
    acc2 =
        ST::fmadd(ST::loadu(a + k + 2 * aw), ST::loadu(b + k + 2 * aw), acc2);
    acc3 =
        ST::fmadd(ST::loadu(a + k + 3 * aw), ST::loadu(b + k + 3 * aw), acc3);
  }
  acc0 = ST::add(ST::add(acc0, acc1), ST::add(acc2, acc3));
  for (; k + aw <= n; k += aw)
    acc0 = ST::fmadd(ST::loadu(a + k), ST::loadu(b + k), acc0);
  T result = ST::hsum(acc0);
  for (; k < n; ++k) result += a[k] * b[k];
  return result;

#elif defined(OMLE_NEON)
  const int nw = ST::NEON_WIDTH;
  auto acc0 = ST::nzero(), acc1 = ST::nzero();
  int k = 0;
  for (; k + 2 * nw <= n; k += 2 * nw) {
    acc0 = ST::nfma(acc0, ST::nloadu(a + k), ST::nloadu(b + k));
    acc1 = ST::nfma(acc1, ST::nloadu(a + k + nw), ST::nloadu(b + k + nw));
  }
  T result = ST::nhsum(ST::nadd(acc0, acc1));
  for (; k < n; ++k) result += a[k] * b[k];
  return result;

#else
  T result = T(0);
  for (int k = 0; k < n; ++k) result += a[k] * b[k];
  return result;
#endif
}

// Four rows dotted with one weight vector, each summed exactly as dot()
// sums it (so results are bit-identical). On NEON the four rows share each
// weight load and give eight independent FMA chains instead of two, which is
// what keeps a 64-wide dot from waiting on its own accumulator.
template <typename T>
static void dot4(const T* OMLE_RESTRICT r0, const T* OMLE_RESTRICT r1,
                 const T* OMLE_RESTRICT r2, const T* OMLE_RESTRICT r3,
                 const T* OMLE_RESTRICT b, int n,
                 T* OMLE_RESTRICT out) noexcept {
#if defined(OMLE_NEON) && !defined(OMLE_AVX2)
  using ST = SimdTraits<T>;
  const int nw = ST::NEON_WIDTH;
  auto a00 = ST::nzero(), a01 = ST::nzero(), a10 = ST::nzero(),
       a11 = ST::nzero();
  auto a20 = ST::nzero(), a21 = ST::nzero(), a30 = ST::nzero(),
       a31 = ST::nzero();
  int k = 0;
  for (; k + 2 * nw <= n; k += 2 * nw) {
    const auto w0 = ST::nloadu(b + k), w1 = ST::nloadu(b + k + nw);
    a00 = ST::nfma(a00, ST::nloadu(r0 + k), w0);
    a01 = ST::nfma(a01, ST::nloadu(r0 + k + nw), w1);
    a10 = ST::nfma(a10, ST::nloadu(r1 + k), w0);
    a11 = ST::nfma(a11, ST::nloadu(r1 + k + nw), w1);
    a20 = ST::nfma(a20, ST::nloadu(r2 + k), w0);
    a21 = ST::nfma(a21, ST::nloadu(r2 + k + nw), w1);
    a30 = ST::nfma(a30, ST::nloadu(r3 + k), w0);
    a31 = ST::nfma(a31, ST::nloadu(r3 + k + nw), w1);
  }
  T s0 = ST::nhsum(ST::nadd(a00, a01)), s1 = ST::nhsum(ST::nadd(a10, a11));
  T s2 = ST::nhsum(ST::nadd(a20, a21)), s3 = ST::nhsum(ST::nadd(a30, a31));
  for (; k < n; ++k) {
    s0 += r0[k] * b[k];
    s1 += r1[k] * b[k];
    s2 += r2[k] * b[k];
    s3 += r3[k] * b[k];
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
#else
  out[0] = dot<T>(r0, b, n);
  out[1] = dot<T>(r1, b, n);
  out[2] = dot<T>(r2, b, n);
  out[3] = dot<T>(r3, b, n);
#endif
}

// Four rows dotted with two weight vectors: sixteen independent FMA chains on
// NEON, which is what four-cycle FMA latency needs to keep the units busy.
// Each result is summed exactly as dot() sums it.
template <typename T>
static void dot4x2(const T* OMLE_RESTRICT row, int stride,
                   const T* OMLE_RESTRICT b0, const T* OMLE_RESTRICT b1, int n,
                   T* OMLE_RESTRICT out0, T* OMLE_RESTRICT out1) noexcept {
#if defined(OMLE_NEON) && !defined(OMLE_AVX2)
  using ST = SimdTraits<T>;
  using V = decltype(ST::nzero());
  const int nw = ST::NEON_WIDTH;
  V a[4][2][2];
  for (auto& r : a)
    for (auto& o : r) o[0] = o[1] = ST::nzero();
  int k = 0;
  for (; k + 2 * nw <= n; k += 2 * nw) {
    const V w00 = ST::nloadu(b0 + k), w01 = ST::nloadu(b0 + k + nw);
    const V w10 = ST::nloadu(b1 + k), w11 = ST::nloadu(b1 + k + nw);
    for (int i = 0; i < 4; ++i) {
      const T* r = row + static_cast<std::size_t>(i) * stride;
      const V x0 = ST::nloadu(r + k), x1 = ST::nloadu(r + k + nw);
      a[i][0][0] = ST::nfma(a[i][0][0], x0, w00);
      a[i][0][1] = ST::nfma(a[i][0][1], x1, w01);
      a[i][1][0] = ST::nfma(a[i][1][0], x0, w10);
      a[i][1][1] = ST::nfma(a[i][1][1], x1, w11);
    }
  }
  for (int i = 0; i < 4; ++i) {
    const T* r = row + static_cast<std::size_t>(i) * stride;
    T s0 = ST::nhsum(ST::nadd(a[i][0][0], a[i][0][1]));
    T s1 = ST::nhsum(ST::nadd(a[i][1][0], a[i][1][1]));
    for (int kk = k; kk < n; ++kk) {
      s0 += r[kk] * b0[kk];
      s1 += r[kk] * b1[kk];
    }
    out0[i] = s0;
    out1[i] = s1;
  }
#else
  for (int i = 0; i < 4; ++i) {
    out0[i] = dot<T>(row + static_cast<std::size_t>(i) * stride, b0, n);
    out1[i] = dot<T>(row + static_cast<std::size_t>(i) * stride, b1, n);
  }
#endif
}

template <typename T>
static void predict_single_output(const LinearModelT<T>& model,
                                  const T* OMLE_RESTRICT features,
                                  int n_samples, T* OMLE_RESTRICT output) {
  using ST = SimdTraits<T>;
  const T* w = model.coefficients.data();
  const int nf = model.n_features;
  const T b = model.intercept.empty() ? T(0) : model.intercept[0];

#ifdef OMLE_NEON
  const int nw = ST::NEON_WIDTH;
  int s = 0;
  for (; s + 4 <= n_samples; s += 4) {
    const T* x0 = features + (s + 0) * nf;
    const T* x1 = features + (s + 1) * nf;
    const T* x2 = features + (s + 2) * nf;
    const T* x3 = features + (s + 3) * nf;
    auto a0 = ST::nzero(), a1 = ST::nzero();
    auto b0 = ST::nzero(), b1 = ST::nzero();
    auto c0 = ST::nzero(), c1 = ST::nzero();
    auto d0 = ST::nzero(), d1 = ST::nzero();
    int k = 0;
    for (; k + 2 * nw <= nf; k += 2 * nw) {
      auto w0 = ST::nloadu(w + k);
      auto w1 = ST::nloadu(w + k + nw);
      a0 = ST::nfma(a0, ST::nloadu(x0 + k), w0);
      a1 = ST::nfma(a1, ST::nloadu(x0 + k + nw), w1);
      b0 = ST::nfma(b0, ST::nloadu(x1 + k), w0);
      b1 = ST::nfma(b1, ST::nloadu(x1 + k + nw), w1);
      c0 = ST::nfma(c0, ST::nloadu(x2 + k), w0);
      c1 = ST::nfma(c1, ST::nloadu(x2 + k + nw), w1);
      d0 = ST::nfma(d0, ST::nloadu(x3 + k), w0);
      d1 = ST::nfma(d1, ST::nloadu(x3 + k + nw), w1);
    }
    output[s + 0] = ST::nhsum(ST::nadd(a0, a1)) + b;
    output[s + 1] = ST::nhsum(ST::nadd(b0, b1)) + b;
    output[s + 2] = ST::nhsum(ST::nadd(c0, c1)) + b;
    output[s + 3] = ST::nhsum(ST::nadd(d0, d1)) + b;
    for (; k < nf; ++k) {
      output[s + 0] += x0[k] * w[k];
      output[s + 1] += x1[k] * w[k];
      output[s + 2] += x2[k] * w[k];
      output[s + 3] += x3[k] * w[k];
    }
  }
  for (; s < n_samples; ++s) output[s] = dot<T>(features + s * nf, w, nf) + b;

#elif defined(OMLE_AVX2)
  const int aw = ST::AVX_WIDTH;
  int s = 0;
  for (; s + 4 <= n_samples; s += 4) {
    const T* x0 = features + (s + 0) * nf;
    const T* x1 = features + (s + 1) * nf;
    const T* x2 = features + (s + 2) * nf;
    const T* x3 = features + (s + 3) * nf;
    auto a0 = ST::zero(), a1 = ST::zero();
    auto b0 = ST::zero(), b1 = ST::zero();
    auto c0 = ST::zero(), c1 = ST::zero();
    auto d0 = ST::zero(), d1 = ST::zero();
    int k = 0;
    for (; k + 2 * aw <= nf; k += 2 * aw) {
      auto w0 = ST::loadu(w + k);
      auto w1 = ST::loadu(w + k + aw);
      a0 = ST::fmadd(ST::loadu(x0 + k), w0, a0);
      a1 = ST::fmadd(ST::loadu(x0 + k + aw), w1, a1);
      b0 = ST::fmadd(ST::loadu(x1 + k), w0, b0);
      b1 = ST::fmadd(ST::loadu(x1 + k + aw), w1, b1);
      c0 = ST::fmadd(ST::loadu(x2 + k), w0, c0);
      c1 = ST::fmadd(ST::loadu(x2 + k + aw), w1, c1);
      d0 = ST::fmadd(ST::loadu(x3 + k), w0, d0);
      d1 = ST::fmadd(ST::loadu(x3 + k + aw), w1, d1);
    }
    output[s + 0] = ST::hsum(ST::add(a0, a1)) + b;
    output[s + 1] = ST::hsum(ST::add(b0, b1)) + b;
    output[s + 2] = ST::hsum(ST::add(c0, c1)) + b;
    output[s + 3] = ST::hsum(ST::add(d0, d1)) + b;
    for (; k < nf; ++k) {
      output[s + 0] += x0[k] * w[k];
      output[s + 1] += x1[k] * w[k];
      output[s + 2] += x2[k] * w[k];
      output[s + 3] += x3[k] * w[k];
    }
  }
  for (; s < n_samples; ++s) output[s] = dot<T>(features + s * nf, w, nf) + b;

#else
  for (int s = 0; s < n_samples; ++s)
    output[s] = dot<T>(features + s * nf, w, nf) + b;
#endif
}

template <typename T>
static void predict_multi_output(const LinearModelT<T>& model,
                                 const T* OMLE_RESTRICT features, int n_samples,
                                 T* OMLE_RESTRICT output) {
  const int nf = model.n_features;
  const int nout = model.n_outputs;
  const bool has_bias = !model.intercept.empty();

  // Rows outside, outputs inside: each row stays in L1 while it meets every
  // output's weights (n_out x n_features, a few KB). Outputs outside made one
  // pass over the whole batch per output -- ten for a ten-class model, 50 MB
  // of reads for 10 000 rows of 64 float64 features.
  const T* w = model.coefficients.data();
  int s = 0;
  for (; s + 4 <= n_samples; s += 4) {
    const T* row = features + static_cast<std::size_t>(s) * nf;
    T* out = output + static_cast<std::size_t>(s) * nout;
    int j = 0;
    for (; j + 2 <= nout; j += 2) {
      T d0[4], d1[4];
      dot4x2<T>(row, nf, w + static_cast<std::size_t>(j) * nf,
                w + static_cast<std::size_t>(j + 1) * nf, nf, d0, d1);
      const T b0 = has_bias ? model.intercept[j] : T(0);
      const T b1 = has_bias ? model.intercept[j + 1] : T(0);
      for (int i = 0; i < 4; ++i) {
        out[i * nout + j] = d0[i] + b0;
        out[i * nout + j + 1] = d1[i] + b1;
      }
    }
    for (; j < nout; ++j) {
      T d[4];
      dot4<T>(row, row + nf, row + 2 * nf, row + 3 * nf,
              w + static_cast<std::size_t>(j) * nf, nf, d);
      const T bj = has_bias ? model.intercept[j] : T(0);
      for (int i = 0; i < 4; ++i) out[i * nout + j] = d[i] + bj;
    }
  }
  for (; s < n_samples; ++s) {
    const T* row = features + static_cast<std::size_t>(s) * nf;
    T* out = output + static_cast<std::size_t>(s) * nout;
    for (int j = 0; j < nout; ++j)
      out[j] = dot<T>(row, w + static_cast<std::size_t>(j) * nf, nf) +
               (has_bias ? model.intercept[j] : T(0));
  }
}

// -----------------------------------------------------------------------
// Typed Impl
// -----------------------------------------------------------------------
template <typename T>
struct LinearImplT final : LinearNode::Impl {
  LinearModelT<T> model;

  int n_features() const noexcept override { return model.n_features; }
  int n_outputs() const noexcept override { return model.n_outputs; }
  PostTransform post_transform() const noexcept override {
    return model.post_transform;
  }
  omle::rt::DataType dtype() const noexcept override {
    return std::is_same<T, double>::value ? omle::rt::DataType::Float64
                                          : omle::rt::DataType::Float32;
  }

  void compute_raw(const void* features_raw, int n_rows,
                   void* output_raw) const override {
    const T* features = static_cast<const T*>(features_raw);
    T* output = static_cast<T*>(output_raw);
    if (model.n_outputs == 1)
      predict_single_output(model, features, n_rows, output);
    else
      predict_multi_output(model, features, n_rows, output);
  }

  void compute(const void* features_raw, int n_rows,
               void* output_raw) const override {
    compute_raw(features_raw, n_rows, output_raw);
    apply_post_transform(static_cast<T*>(output_raw), n_rows, model.n_outputs,
                         model.post_transform);
  }
};

// Explicit instantiations — linker finds these; no other TU instantiates them.
template struct LinearImplT<float>;
template struct LinearImplT<double>;

// -----------------------------------------------------------------------
// Factory functions
// -----------------------------------------------------------------------
std::unique_ptr<LinearNode::Impl> make_linear_impl(
    std::vector<float> coefficients, std::vector<float> intercept,
    PostTransform post_transform, int n_features, int n_outputs) {
  auto p = std::make_unique<LinearImplT<float>>();
  p->model.coefficients = std::move(coefficients);
  p->model.intercept = std::move(intercept);
  p->model.post_transform = post_transform;
  p->model.n_features = n_features;
  p->model.n_outputs = n_outputs;
  return p;
}

std::unique_ptr<LinearNode::Impl> make_linear_impl_f64(
    std::vector<double> coefficients, std::vector<double> intercept,
    PostTransform post_transform, int n_features, int n_outputs) {
  auto p = std::make_unique<LinearImplT<double>>();
  p->model.coefficients = std::move(coefficients);
  p->model.intercept = std::move(intercept);
  p->model.post_transform = post_transform;
  p->model.n_features = n_features;
  p->model.n_outputs = n_outputs;
  return p;
}

// Node-level wrappers — defined here where Impl is complete.
std::unique_ptr<LinearNode> make_linear_node(std::vector<float> coefficients,
                                             std::vector<float> intercept,
                                             PostTransform post_transform,
                                             int n_features, int n_outputs) {
  return std::make_unique<LinearNode>(
      make_linear_impl(std::move(coefficients), std::move(intercept),
                       post_transform, n_features, n_outputs));
}

std::unique_ptr<LinearNode> make_linear_node_f64(
    std::vector<double> coefficients, std::vector<double> intercept,
    PostTransform post_transform, int n_features, int n_outputs) {
  return std::make_unique<LinearNode>(
      make_linear_impl_f64(std::move(coefficients), std::move(intercept),
                           post_transform, n_features, n_outputs));
}

std::unique_ptr<LinearExecutor> make_linear_executor(
    std::vector<float> coefficients, std::vector<float> intercept,
    PostTransform post_transform, int n_features, int n_outputs) {
  return std::make_unique<LinearExecutor>(
      make_linear_impl(std::move(coefficients), std::move(intercept),
                       post_transform, n_features, n_outputs),
      n_features, n_outputs);
}

std::unique_ptr<LinearExecutor> make_linear_executor_f64(
    std::vector<double> coefficients, std::vector<double> intercept,
    PostTransform post_transform, int n_features, int n_outputs) {
  return std::make_unique<LinearExecutor>(
      make_linear_impl_f64(std::move(coefficients), std::move(intercept),
                           post_transform, n_features, n_outputs),
      n_features, n_outputs);
}

// -----------------------------------------------------------------------
// LinearNode
// -----------------------------------------------------------------------
LinearNode::LinearNode(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LinearNode::~LinearNode() = default;

omle::rt::Status LinearNode::execute(ValueStore& vs, int n_rows) const {
  const omle::rt::DataType dt = impl_->dtype();
  const SlotsRef features_ref(vs, in_names, n_rows, dt);
  const Tensor& features = features_ref.get();

  const int n_out = impl_->n_outputs();
  const bool f64 = (dt == omle::rt::DataType::Float64);
  omle::rt::Tensor scores = omle::rt::Tensor::dense(dt, n_rows, n_out);
  // A multiclass modified Huber's label is the largest decision value, not
  // the largest probability: clipping ties the probabilities of every class
  // whose value is 1 or more. Its labels come from the raw scores.
  const bool raw_label =
      impl_->post_transform() == PostTransform::ModifiedHuber && n_out > 1 &&
      out_names.size() == 2;
  std::vector<int64_t> raw_labels;
  with_width(f64, [&](auto tag) {
    using T = decltype(tag);
    if (!raw_label) {
      impl_->compute((const void*)data_w<T>(features), n_rows,
                     (void*)data_w<T>(scores));
      return;
    }
    T* sp = data_w<T>(scores);
    impl_->compute_raw((const void*)data_w<T>(features), n_rows, (void*)sp);
    raw_labels.resize(static_cast<std::size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) {
      const T* row = sp + static_cast<std::size_t>(r) * n_out;
      raw_labels[r] = static_cast<int64_t>(
          std::distance(row, std::max_element(row, row + n_out)));
    }
    apply_post_transform(sp, n_rows, n_out, PostTransform::ModifiedHuber);
  });

  if (out_names.size() == 2) {
    // Classification: [y_pred, y_prob]
    omle::rt::Tensor pred =
        omle::rt::Tensor::dense(omle::rt::DataType::Int64, n_rows, 1);
    int64_t* pp = pred.i64_ptr();
    if (n_out == 1 && score_output) {
      // Binary decision value d: the label is d > 0 (sklearn's
      // LinearClassifierMixin.predict), and d is the score itself.
      with_width(f64, [&](auto tag) {
        using T = decltype(tag);
        const T* sp = data_w<T>(scores);
        for (int r = 0; r < n_rows; ++r) pp[r] = sp[r] > T(0) ? 1 : 0;
      });
      vs.put(out_names[1], std::move(scores));
    } else if (n_out == 1) {
      // Binary: expand (n,1) → (n,2): [1-p, p]
      omle::rt::Tensor prob2 = omle::rt::Tensor::dense(dt, n_rows, 2);
      with_width(f64, [&](auto tag) {
        using T = decltype(tag);
        const T* sp = data_w<T>(scores);
        T* dp = data_w<T>(prob2);
        for (int r = 0; r < n_rows; ++r) {
          dp[r * 2] = T(1) - sp[r];
          dp[r * 2 + 1] = sp[r];
          // Strictly greater, not >=. sklearn's LinearClassifierMixin.predict
          // uses (decision_function > 0) for the binary case, and a decision
          // value of 0 is exactly p == 0.5, so a tie resolves to class 0.
          // That also matches np.argmax([0.5, 0.5]), which the multiclass
          // branch below relies on.
          pp[r] = sp[r] > T(0.5) ? 1 : 0;
        }
      });
      vs.put(out_names[1], std::move(prob2));
    } else {
      omle::rt::Tensor prob = scores;
      vs.put(out_names[1], std::move(prob));
      with_width(f64, [&](auto tag) {
        using T = decltype(tag);
        const T* sp = data_w<T>(scores);
        for (int r = 0; r < n_rows; ++r) {
          const T* row = sp + r * n_out;
          pp[r] = raw_label ? raw_labels[r]
                            : static_cast<int64_t>(std::distance(
                                  row, std::max_element(row, row + n_out)));
        }
      });
    }
    vs.put(out_names[0], std::move(pred));
  } else {
    // Single-output binary probability (e.g. OVR sub-model with PREDICTION
    // stripped): expand scalar sigmoid output [n, 1] → [n, 2] so
    // TakeSlots(indices=[1]) works.
    if (out_names.size() == 1 && n_out == 1 &&
        impl_->post_transform() == PostTransform::Sigmoid) {
      omle::rt::Tensor prob2 = omle::rt::Tensor::dense(dt, n_rows, 2);
      with_width(f64, [&](auto tag) {
        using T = decltype(tag);
        const T* sp = data_w<T>(scores);
        T* dp = data_w<T>(prob2);
        for (int r = 0; r < n_rows; ++r) {
          dp[r * 2] = T(1) - sp[r];
          dp[r * 2 + 1] = sp[r];
        }
      });
      vs.put(out_names[0], std::move(prob2));
      return {};
    }
    with_width(f64, [&](auto tag) {
      using T = decltype(tag);
      scatter_outputs(vs, out_names, data_w<T>(scores), n_rows, n_out);
    });
  }
  return {};
}

// -----------------------------------------------------------------------
// LinearExecutor (standalone ModelBase path)
// -----------------------------------------------------------------------
LinearExecutor::LinearExecutor(std::unique_ptr<LinearNode::Impl> impl,
                               int n_features, int n_outputs)
    : impl_(std::move(impl)),
      n_features_(n_features),
      n_outputs_(n_outputs),
      dtype_(impl_->dtype()) {}

LinearExecutor::~LinearExecutor() = default;

omle::rt::DataType LinearExecutor::dtype() const { return dtype_; }

void LinearExecutor::predict(const float* features, int n_samples,
                             float* output) const {
  if (dtype_ == omle::rt::DataType::Float64) {
    // float32 input to float64 model: upcast, compute, downcast.
    thread_local std::vector<double> feat_d, out_d;
    const int nf = n_features_;
    const int no = n_outputs_;
    feat_d.resize(static_cast<std::size_t>(n_samples) * nf);
    out_d.resize(static_cast<std::size_t>(n_samples) * no);
    upcast_f32_to_f64(features, feat_d.data(), n_samples * nf);
    impl_->compute(feat_d.data(), n_samples, out_d.data());
    downcast_f64_to_f32(out_d.data(), output, n_samples * no);
  } else {
    impl_->compute(features, n_samples, output);
  }
}

void LinearExecutor::predict(const double* features, int n_samples,
                             double* output) const {
  if (dtype_ == omle::rt::DataType::Float64) {
    // float64 input to float64 model: native path, no conversion.
    impl_->compute(features, n_samples, output);
  } else {
    // float64 input to float32 model: downcast, compute, upcast.
    thread_local std::vector<float> feat_f, out_f;
    const int nf = n_features_;
    const int no = n_outputs_;
    feat_f.resize(static_cast<std::size_t>(n_samples) * nf);
    out_f.resize(static_cast<std::size_t>(n_samples) * no);
    downcast_f64_to_f32(features, feat_f.data(), n_samples * nf);
    impl_->compute(feat_f.data(), n_samples, out_f.data());
    upcast_f32_to_f64(out_f.data(), output, n_samples * no);
  }
}

}  // namespace omle::rt::impl
