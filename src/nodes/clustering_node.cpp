#include "clustering_node.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "../post_transform.h"
#include "../simd_traits.h"
#include "../width_dispatch.h"

namespace omle::rt::impl {

// -----------------------------------------------------------------------
// Abstract Impl base
// -----------------------------------------------------------------------
struct ClusteringNode::Impl {
  virtual int n_features() const noexcept = 0;
  virtual int n_clusters() const noexcept = 0;
  // dtype() is the width the node computes in, for features and scores.
  virtual omle::rt::DataType dtype() const noexcept = 0;
  // pred_out: [n_rows] cluster indices; scores_out: [n_rows, n_clusters] of
  // dtype(), distances or mixture probabilities. (Scores used to be float32
  // whatever the model's width.)
  virtual void compute(const void* features, int n_rows, int32_t* pred_out,
                       void* scores_out) const = 0;
  virtual void set_probability_epsilon(double e) = 0;
  virtual void set_eigen(std::vector<double> root,
                         std::vector<double> log_const) = 0;
  virtual ~Impl() = default;
};

// -----------------------------------------------------------------------
// Typed model storage
// -----------------------------------------------------------------------
template <typename T>
struct ClusteringModelT {
  ClusterKind kind = ClusterKind::Prototype;
  ClusterDistance distance = ClusterDistance::Euclidean;
  ClusterCovType cov_type = ClusterCovType::Full;

  std::vector<T> centers;           // [n_clusters, n_features]
  std::vector<T> weights;           // [n_clusters] (GMM)
  std::vector<T> means;             // [n_clusters, n_features] (GMM)
  std::vector<T> covariances;       // layout depends on cov_type (GMM)
  std::vector<std::string> labels;  // optional cluster labels
  // Spark's density-space posterior epsilon; negative = softmax.
  double probability_epsilon = -1.0;
  // EIGEN_PSEUDO_INVERSE: R per component [K, F, F] and log constants [K].
  bool eigen = false;
  std::vector<T> eig_root, eig_logc;

  int n_clusters = 0;
  int n_features = 0;
};

// -----------------------------------------------------------------------
// Templated compute kernels
// -----------------------------------------------------------------------
template <typename T>
static T sq_t(T x) noexcept {
  return x * x;
}

template <typename T>
static int nearest_prototype_t(const T* x, const T* centers, int n_clusters,
                               int nf, ClusterDistance dist) {
  int best = 0;
  T best_d = std::numeric_limits<T>::infinity();

  for (int c = 0; c < n_clusters; ++c) {
    const T* ctr = centers + c * nf;
    T d = T(0);
    switch (dist) {
      case ClusterDistance::SquaredEuclidean:
        for (int f = 0; f < nf; ++f) d += sq_t<T>(x[f] - ctr[f]);
        break;
      case ClusterDistance::Euclidean:
        for (int f = 0; f < nf; ++f) d += sq_t<T>(x[f] - ctr[f]);
        d = std::sqrt(d);
        break;
      case ClusterDistance::Manhattan:
        for (int f = 0; f < nf; ++f) d += std::abs(x[f] - ctr[f]);
        break;
      case ClusterDistance::Cosine: {
        T dot = T(0), nx = T(0), nc2 = T(0);
        for (int f = 0; f < nf; ++f) {
          dot += x[f] * ctr[f];
          nx += sq_t<T>(x[f]);
          nc2 += sq_t<T>(ctr[f]);
        }
        T denom = std::sqrt(nx * nc2) + T(1e-12);
        d = T(1) - dot / denom;
        break;
      }
    }
    if (d < best_d) {
      best_d = d;
      best = c;
    }
  }
  return best;
}

template <typename T>
static T compute_distance_t(const T* x, const T* ctr, int nf,
                            ClusterDistance dist) {
  T d = T(0);
  switch (dist) {
    case ClusterDistance::SquaredEuclidean:
      for (int f = 0; f < nf; ++f) d += sq_t<T>(x[f] - ctr[f]);
      break;
    case ClusterDistance::Euclidean:
      for (int f = 0; f < nf; ++f) d += sq_t<T>(x[f] - ctr[f]);
      d = std::sqrt(d);
      break;
    case ClusterDistance::Manhattan:
      for (int f = 0; f < nf; ++f) d += std::abs(x[f] - ctr[f]);
      break;
    case ClusterDistance::Cosine: {
      T dot = T(0), nx = T(0), nc2 = T(0);
      for (int f = 0; f < nf; ++f) {
        dot += x[f] * ctr[f];
        nx += sq_t<T>(x[f]);
        nc2 += sq_t<T>(ctr[f]);
      }
      // As Spark computes it: the two norms separately, no epsilon.
      d = T(1) - dot / (std::sqrt(nx) * std::sqrt(nc2));
      break;
    }
  }
  return d;
}

// Log of multivariate Gaussian: -0.5 * (mahal^2 + log_det + k*log(2pi))
// log N(x; mean, covariance) for one component, as scikit-learn writes it.
// FULL: cov holds U, the upper Cholesky factor of the precision (the loader
// supplies it, from precisions_cholesky or by factoring the covariance), and
// y = x U - mean U, log det term = sum log diag(U). DIAGONAL: variances.
// SPHERICAL: one variance. (Diagonal and spherical used to add 1e-9 to the
// variances, the full branch 1e-12 inside the log, and log(2 pi) was cut to
// ten digits.)
template <typename T>
static T gmm_log_prob_t(const T* x, const T* mu, const T* cov, int nf,
                        ClusterCovType ct) {
  const T log2pi = static_cast<T>(1.8378770664093454835606594728112);
  T mahal = T(0), log_det = T(0);  // log_det: of the precision, halved
  switch (ct) {
    case ClusterCovType::Spherical: {
      const T var = cov[0];
      for (int f = 0; f < nf; ++f) mahal += sq_t<T>(x[f] - mu[f]) / var;
      log_det = T(-0.5) * nf * std::log(var);
      break;
    }
    case ClusterCovType::Diagonal: {
      for (int f = 0; f < nf; ++f) {
        mahal += sq_t<T>(x[f] - mu[f]) / cov[f];
        log_det += std::log(cov[f]);
      }
      log_det *= T(-0.5);
      break;
    }
    case ClusterCovType::Full: {
      for (int j = 0; j < nf; ++j) {
        T xu = T(0), mu_u = T(0);
        for (int i = 0; i <= j; ++i) {
          xu += x[i] * cov[i * nf + j];
          mu_u += mu[i] * cov[i * nf + j];
        }
        const T y = xu - mu_u;
        mahal += y * y;
        log_det += std::log(cov[j * nf + j]);
      }
      break;
    }
  }
  return T(-0.5) * (nf * log2pi + mahal) + log_det;
}

// -----------------------------------------------------------------------
// Typed Impl
// -----------------------------------------------------------------------
template <typename T>
struct ClusteringImplT final : ClusteringNode::Impl {
  ClusteringModelT<T> model;

  void set_probability_epsilon(double e) override {
    model.probability_epsilon = e;
  }
  void set_eigen(std::vector<double> root,
                 std::vector<double> log_const) override {
    model.eigen = true;
    model.eig_root.assign(root.begin(), root.end());
    model.eig_logc.assign(log_const.begin(), log_const.end());
  }
  int n_features() const noexcept override { return model.n_features; }
  int n_clusters() const noexcept override { return model.n_clusters; }
  omle::rt::DataType dtype() const noexcept override {
    return std::is_same<T, double>::value ? omle::rt::DataType::Float64
                                          : omle::rt::DataType::Float32;
  }

  void compute(const void* features_raw, int n_rows, int32_t* pred_out,
               void* scores_raw) const override {
    const T* X = static_cast<const T*>(features_raw);
    T* dist_out = static_cast<T*>(scores_raw);
    const int nc = model.n_clusters;
    const int nf = model.n_features;

    if (model.kind == ClusterKind::Prototype) {
      for (int r = 0; r < n_rows; ++r) {
        const T* x = X + r * nf;
        int best = nearest_prototype_t<T>(x, model.centers.data(), nc, nf,
                                          model.distance);
        pred_out[r] = static_cast<int32_t>(best);
        for (int c = 0; c < nc; ++c) {
          const T* ctr = model.centers.data() + c * nf;
          dist_out[r * nc + c] =
              compute_distance_t<T>(x, ctr, nf, model.distance);
        }
      }
    } else {
      // Gaussian mixture. Covariances: [K, F, F] (as U), [K, F] or [K].
      const int cov_stride = (model.cov_type == ClusterCovType::Spherical) ? 1
                             : (model.cov_type == ClusterCovType::Diagonal)
                                 ? nf
                                 : nf * nf;  // Full
      const bool spark = model.probability_epsilon >= 0.0;
      std::vector<T> lp(nc);
      for (int r = 0; r < n_rows; ++r) {
        const T* x = X + r * nf;
        T* post = dist_out + static_cast<std::size_t>(r) * nc;
        for (int c = 0; c < nc; ++c) {
          const T* mu = model.means.data() + c * nf;
          if (model.eigen) {
            // Spark's MultivariateGaussian.logpdf: v = R (x - mean), then
            // u + (v . v) * -0.5, the product accumulated column by column.
            const T* R =
                model.eig_root.data() + static_cast<std::size_t>(c) * nf * nf;
            T vv = T(0);
            for (int i = 0; i < nf; ++i) {
              T v = T(0);
              for (int j = 0; j < nf; ++j) v += (x[j] - mu[j]) * R[i * nf + j];
              vv += v * v;
            }
            lp[c] = model.eig_logc[c] + vv * T(-0.5);
          } else {
            lp[c] = gmm_log_prob_t<T>(x, mu,
                                      model.covariances.data() + c * cov_stride,
                                      nf, model.cov_type);
          }
        }
        int best = 0;
        if (spark) {
          // Spark: (eps + w * pdf) / sum, in density space.
          T sum = T(0);
          for (int c = 0; c < nc; ++c) {
            post[c] = static_cast<T>(model.probability_epsilon) +
                      model.weights[c] * std::exp(lp[c]);
            sum += post[c];
          }
          for (int c = 0; c < nc; ++c) {
            post[c] /= sum;
            if (post[c] > post[best]) best = c;
          }
        } else {
          // scikit-learn: log w + log density, then exp(v - logsumexp(v)).
          T vmax = -std::numeric_limits<T>::infinity();
          for (int c = 0; c < nc; ++c) {
            lp[c] += std::log(model.weights[c]);
            if (lp[c] > lp[best]) best = c;
            vmax = std::max(vmax, lp[c]);
          }
          T s = T(0);
          for (int c = 0; c < nc; ++c) s += std::exp(lp[c] - vmax);
          const T lse = vmax + std::log(s);
          for (int c = 0; c < nc; ++c) post[c] = std::exp(lp[c] - lse);
        }
        pred_out[r] = static_cast<int32_t>(best);
      }
    }
  }
};

// Explicit instantiations — linker finds these; no other TU instantiates them.
template struct ClusteringImplT<float>;
template struct ClusteringImplT<double>;

// -----------------------------------------------------------------------
// Factory functions
// -----------------------------------------------------------------------
std::unique_ptr<ClusteringNode::Impl> make_clustering_impl(
    ClusterKind kind, ClusterDistance distance, ClusterCovType cov_type,
    std::vector<float> centers, std::vector<float> weights,
    std::vector<float> means, std::vector<float> covariances,
    std::vector<std::string> labels, int n_clusters, int n_features) {
  auto p = std::make_unique<ClusteringImplT<float>>();
  p->model.kind = kind;
  p->model.distance = distance;
  p->model.cov_type = cov_type;
  p->model.centers = std::move(centers);
  p->model.weights = std::move(weights);
  p->model.means = std::move(means);
  p->model.covariances = std::move(covariances);
  p->model.labels = std::move(labels);
  p->model.n_clusters = n_clusters;
  p->model.n_features = n_features;
  return p;
}

std::unique_ptr<ClusteringNode::Impl> make_clustering_impl_f64(
    ClusterKind kind, ClusterDistance distance, ClusterCovType cov_type,
    std::vector<double> centers, std::vector<double> weights,
    std::vector<double> means, std::vector<double> covariances,
    std::vector<std::string> labels, int n_clusters, int n_features) {
  auto p = std::make_unique<ClusteringImplT<double>>();
  p->model.kind = kind;
  p->model.distance = distance;
  p->model.cov_type = cov_type;
  p->model.centers = std::move(centers);
  p->model.weights = std::move(weights);
  p->model.means = std::move(means);
  p->model.covariances = std::move(covariances);
  p->model.labels = std::move(labels);
  p->model.n_clusters = n_clusters;
  p->model.n_features = n_features;
  return p;
}

// Node-level wrappers — defined here where Impl is complete.
std::unique_ptr<ClusteringNode> make_clustering_node(
    ClusterKind kind, ClusterDistance distance, ClusterCovType cov_type,
    std::vector<float> centers, std::vector<float> weights,
    std::vector<float> means, std::vector<float> covariances,
    std::vector<std::string> labels, int n_clusters, int n_features) {
  return std::make_unique<ClusteringNode>(make_clustering_impl(
      kind, distance, cov_type, std::move(centers), std::move(weights),
      std::move(means), std::move(covariances), std::move(labels), n_clusters,
      n_features));
}

std::unique_ptr<ClusteringNode> make_clustering_node_f64(
    ClusterKind kind, ClusterDistance distance, ClusterCovType cov_type,
    std::vector<double> centers, std::vector<double> weights,
    std::vector<double> means, std::vector<double> covariances,
    std::vector<std::string> labels, int n_clusters, int n_features) {
  return std::make_unique<ClusteringNode>(make_clustering_impl_f64(
      kind, distance, cov_type, std::move(centers), std::move(weights),
      std::move(means), std::move(covariances), std::move(labels), n_clusters,
      n_features));
}

// -----------------------------------------------------------------------
// ClusteringNode
// -----------------------------------------------------------------------
ClusteringNode::ClusteringNode(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
ClusteringNode::~ClusteringNode() = default;

void ClusteringNode::set_probability_epsilon(double e) {
  impl_->set_probability_epsilon(e);
}

void ClusteringNode::set_eigen(std::vector<double> root,
                               std::vector<double> log_const) {
  impl_->set_eigen(std::move(root), std::move(log_const));
}

omle::rt::Status ClusteringNode::execute(ValueStore& vs, int n_rows) const {
  const omle::rt::DataType dt = impl_->dtype();
  const SlotsRef features_ref(vs, in_names, n_rows, dt);
  const Tensor& features = features_ref.get();

  const int nc = impl_->n_clusters();

  Tensor pred = Tensor::dense(omle::rt::DataType::Int32, n_rows, 1);
  Tensor dist_scores = omle::rt::Tensor::dense(dt, n_rows, nc);

  with_width(dt == omle::rt::DataType::Float64, [&](auto tag) {
    using T = decltype(tag);
    impl_->compute((const void*)data_w<T>(features), n_rows, pred.i32_ptr(),
                   (void*)data_w<T>(dist_scores));
  });

  if (!out_names.empty()) vs.put(out_names[0], std::move(pred));
  if (out_names.size() >= 2) vs.put(out_names[1], std::move(dist_scores));
  return {};
}

}  // namespace omle::rt::impl
