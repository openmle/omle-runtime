#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "runtime_tensor.h"
#include "tree_ensemble_node.h"

using namespace omle::rt::impl;

// -----------------------------------------------------------------------
// Typed fixture — instantiated for both float and double.
// -----------------------------------------------------------------------
template <typename T>
class TreeEnsembleTest : public ::testing::Test {
 protected:
  static FlatTree<T> make_stump(T threshold, T left_val, T right_val) {
    FlatTree<T> t;
    t.n_nodes = 3;
    t.leaf_width = 1;
    t.feature = {0, -1, -1};
    t.threshold = {threshold, T(0), T(0)};
    t.split_op = {SplitOp::LessThan, SplitOp::LessThan, SplitOp::LessThan};
    t.left_child = {1, -1, -1};
    t.right_child = {2, -1, -1};
    t.default_child = {2, -1, -1};
    t.leaf_value = {T(0), left_val, right_val};
    t.cat_offset = {0, 0, 0};
    t.cat_count = {0, 0, 0};
    t.all_less_than = true;
    t.default_right = true;
    return t;
  }

  static TreeEnsembleModel<T> make_model(
      std::vector<FlatTree<T>> trees, int n_features, int n_outputs,
      Aggregation agg = Aggregation::Sum,
      PostTransform pt = PostTransform::Identity,
      std::vector<T> base_scores = {}) {
    TreeEnsembleModel<T> m;
    m.trees = std::move(trees);
    m.n_trees = static_cast<int>(m.trees.size());
    m.n_features = n_features;
    m.n_outputs = n_outputs;
    m.aggregation = agg;
    m.post_transform = pt;
    m.base_scores = std::move(base_scores);
    return m;
  }

  static TreeEnsembleExecutor make_executor(const TreeEnsembleModel<T>& m) {
    if constexpr (std::is_same_v<T, float>)
      return TreeEnsembleExecutor(make_tree_ensemble_impl(m), m.n_features,
                                  m.n_outputs);
    else
      return TreeEnsembleExecutor(make_tree_ensemble_impl_f64(m), m.n_features,
                                  m.n_outputs);
  }

  static std::unique_ptr<TreeEnsembleNode> make_node(
      const TreeEnsembleModel<T>& m) {
    if constexpr (std::is_same_v<T, float>)
      return std::make_unique<TreeEnsembleNode>(make_tree_ensemble_impl(m));
    else
      return std::make_unique<TreeEnsembleNode>(make_tree_ensemble_impl_f64(m));
  }

  static T pred_at(const omle::rt::Tensor& t, int r, int c) {
    if constexpr (std::is_same_v<T, float>)
      return t.at(r, c);
    else
      return t.f64_at(r, c);
  }
};

using Precisions = ::testing::Types<float, double>;
TYPED_TEST_SUITE(TreeEnsembleTest, Precisions);

// -----------------------------------------------------------------------
// Predict tests
// -----------------------------------------------------------------------

TYPED_TEST(TreeEnsembleTest, SingleStumpRegression) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(1), TypeParam(-1))}, 1, 1);
  auto exec = this->make_executor(m);

  TypeParam features[] = {TypeParam(3), TypeParam(7)};
  TypeParam output[2] = {};
  exec.predict(features, 2, output);

  EXPECT_EQ(output[0], TypeParam(1));   // 3 < 5 → left
  EXPECT_EQ(output[1], TypeParam(-1));  // 7 >= 5 → right
}

TYPED_TEST(TreeEnsembleTest, TwoStumpsSum) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(1), TypeParam(-1)),
       this->make_stump(TypeParam(5), TypeParam(0.5), TypeParam(0.5))},
      1, 1);
  auto exec = this->make_executor(m);

  TypeParam x = TypeParam(3);
  TypeParam output = TypeParam(0);
  exec.predict(&x, 1, &output);

  EXPECT_EQ(output, TypeParam(1.5));  // 1.0 + 0.5
}

TYPED_TEST(TreeEnsembleTest, NaNRoutesToDefault) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(1), TypeParam(-1))}, 1, 1);
  auto exec = this->make_executor(m);

  TypeParam nan_val = std::numeric_limits<TypeParam>::quiet_NaN();
  TypeParam output = TypeParam(0);
  exec.predict(&nan_val, 1, &output);

  EXPECT_EQ(output, TypeParam(-1));  // NaN → default_child = right
}

TYPED_TEST(TreeEnsembleTest, AverageAggregation) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(4), TypeParam(0)),
       this->make_stump(TypeParam(5), TypeParam(8), TypeParam(0))},
      1, 1, Aggregation::Average);
  auto exec = this->make_executor(m);

  TypeParam x = TypeParam(1);
  TypeParam output = TypeParam(0);
  exec.predict(&x, 1, &output);

  EXPECT_EQ(output, TypeParam(6));  // (4+8)/2
}

TYPED_TEST(TreeEnsembleTest, BaseScore) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(0.1), TypeParam(0))}, 1, 1,
      Aggregation::Sum, PostTransform::Identity,
      std::vector<TypeParam>{TypeParam(0.5)});
  auto exec = this->make_executor(m);

  TypeParam x = TypeParam(1);
  TypeParam output = TypeParam(0);
  exec.predict(&x, 1, &output);

  EXPECT_NEAR(output, TypeParam(0.6), TypeParam(1e-6));  // 0.5 + 0.1
}
TYPED_TEST(TreeEnsembleTest, SigmoidPostTransform) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(5), TypeParam(0), TypeParam(0))}, 1, 1,
      Aggregation::Sum, PostTransform::Sigmoid);
  auto exec = this->make_executor(m);

  TypeParam x = TypeParam(1);
  TypeParam output = TypeParam(0);
  exec.predict(&x, 1, &output);

  EXPECT_NEAR(output, TypeParam(0.5), TypeParam(1e-5));  // sigmoid(0) = 0.5
}

// -----------------------------------------------------------------------
// DAG node test
// -----------------------------------------------------------------------

TYPED_TEST(TreeEnsembleTest, ExecuteViaValueStore) {
  auto m = this->make_model(
      {this->make_stump(TypeParam(0), TypeParam(10), TypeParam(-10))}, 1, 1);
  auto node = this->make_node(m);
  node->in_names = {"x"};
  node->out_names = {"pred"};

  ConstantStore cs;
  ValueStore vs(cs);
  Tensor x(2, 1);
  x.at(0, 0) = -1.0f;  // < 0 → left
  x.at(1, 0) = 1.0f;   // >= 0 → right
  vs.put("x", x);

  ASSERT_TRUE(node->execute(vs, 2).ok());

  const omle::rt::Tensor& pred = vs.get("pred");
  EXPECT_EQ(this->pred_at(pred, 0, 0), TypeParam(10));
  EXPECT_EQ(this->pred_at(pred, 1, 0), TypeParam(-10));
}

// -----------------------------------------------------------------------
// Vector-leaf forests (scikit-learn random forest classifiers): every leaf
// holds all n_out values, averaged across trees.
// -----------------------------------------------------------------------

// f0 <= a ? (f1 <= b ? leaf 3 : leaf 4) : leaf 2 -- uneven depth, as a
// random forest's trees are. Leaf k holds {k, 10k, 100k} * scale.
template <typename T>
static FlatTree<T> make_vector_tree(T a, T b, T scale, bool nan_left) {
  FlatTree<T> t;
  t.n_nodes = 5;
  t.leaf_width = 3;
  t.feature = {0, 1, -1, -1, -1};
  t.threshold = {a, b, T(0), T(0), T(0)};
  t.split_op = std::vector<SplitOp>(5, SplitOp::LessOrEqual);
  t.left_child = {1, 3, -1, -1, -1};
  t.right_child = {2, 4, -1, -1, -1};
  t.default_child = nan_left ? std::vector<int32_t>{1, 3, -1, -1, -1}
                             : std::vector<int32_t>{2, 4, -1, -1, -1};
  t.leaf_value = std::vector<T>(5, T(0));
  t.leaf_vector_index = {0, 0, 0, 3, 6};
  for (int leaf : {2, 3, 4})
    for (T m : {T(1), T(10), T(100)})
      t.leaf_vector.push_back(T(leaf) * m * scale);
  t.cat_offset = std::vector<int32_t>(5, 0);
  t.cat_count = std::vector<int32_t>(5, 0);
  t.all_less_equal = true;
  t.default_right = !nan_left;
  return t;
}

// The leaf a row reaches, NaN following the default child.
template <typename T>
static int walk(const FlatTree<T>& t, const T* row) {
  int n = 0;
  while (t.feature[n] >= 0) {
    const T v = row[t.feature[n]];
    n = std::isnan(v)
            ? t.default_child[n]
            : (v <= t.threshold[n] ? t.left_child[n] : t.right_child[n]);
  }
  return n;
}

template <typename T>
static void expect_forest_average(const std::vector<FlatTree<T>>& trees,
                                  const std::vector<T>& x, int n_rows,
                                  const std::vector<T>& got) {
  for (int r = 0; r < n_rows; ++r)
    for (int c = 0; c < 3; ++c) {
      T want = 0;
      for (const auto& t : trees)
        want += t.leaf_vector[t.leaf_vector_index[walk(t, &x[2 * r])] + c];
      want /= static_cast<T>(trees.size());
      ASSERT_NEAR(got[3 * r + c], want, std::abs(want) * 1e-6 + 1e-9)
          << "row " << r << " output " << c;
    }
}

TYPED_TEST(TreeEnsembleTest, VectorLeafForestWalksEachTreeOncePerRow) {
  // 1001 rows: whole 8-row groups, a tail, and more than one L1 block. The
  // trees used to be walked once per output on the general path.
  using T = TypeParam;
  std::vector<FlatTree<T>> trees = {
      make_vector_tree<T>(T(0.5), T(0.3), T(1), false),
      make_vector_tree<T>(T(0.2), T(0.7), T(2), false),
      make_vector_tree<T>(T(0.8), T(0.1), T(3), false)};
  const int n = 1001;
  std::vector<T> x(2 * n);
  for (int i = 0; i < 2 * n; ++i) x[i] = static_cast<T>((i * 37 % 101) / 100.0);
  auto exec =
      this->make_executor(this->make_model(trees, 2, 3, Aggregation::Average));
  std::vector<T> out(3 * n);
  exec.predict(x.data(), n, out.data());
  expect_forest_average(trees, x, n, out);
}

TYPED_TEST(TreeEnsembleTest, VectorLeafForestWithNaNFollowsDefaultChild) {
  // A tree that sends missing values left cannot take the fast walk, which
  // sends NaN right; the general path walks it once and scatters the vector.
  using T = TypeParam;
  std::vector<FlatTree<T>> trees = {
      make_vector_tree<T>(T(0.5), T(0.3), T(1), true),
      make_vector_tree<T>(T(0.2), T(0.7), T(2), false)};
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const int n = 20;
  std::vector<T> x(2 * n);
  for (int i = 0; i < 2 * n; ++i)
    x[i] = (i % 7 == 0) ? nan : static_cast<T>((i * 13 % 17) / 16.0);
  auto exec =
      this->make_executor(this->make_model(trees, 2, 3, Aggregation::Average));
  std::vector<T> out(3 * n);
  exec.predict(x.data(), n, out.data());
  expect_forest_average(trees, x, n, out);
}

TYPED_TEST(TreeEnsembleTest, ScalarAverageTakesTheFastPath) {
  // AVERAGE with scalar leaves (a random forest regressor) is the fast path's
  // sum scaled by 1/n_trees, at batch 1 and in blocks.
  using T = TypeParam;
  auto m = this->make_model(
      {this->make_stump(T(5), T(1), T(-1)), this->make_stump(T(2), T(4), T(8))},
      1, 1, Aggregation::Average);
  auto exec = this->make_executor(m);
  const int n = 300;
  std::vector<T> x(n), out(n);
  for (int i = 0; i < n; ++i) x[i] = static_cast<T>(i % 10);
  exec.predict(x.data(), n, out.data());
  for (int i = 0; i < n; ++i) {
    const T want =
        ((x[i] < 5 ? T(1) : T(-1)) + (x[i] < 2 ? T(4) : T(8))) / T(2);
    ASSERT_EQ(out[i], want) << "row " << i;
  }
  T one = T(1), single = 0;
  exec.predict(&one, 1, &single);
  EXPECT_EQ(single, T(2.5));
}

TYPED_TEST(TreeEnsembleTest, ForestLargerThanCacheTakesRowsInLargeBlocks) {
  // Over 2 MB of nodes: rows go in L2-sized blocks so each tree serves many
  // rows per load. The order of the sum changes, not its terms.
  using T = TypeParam;
  std::vector<FlatTree<T>> trees;
  const int n_trees = 50000;  // 2.4 MB of float nodes, 3.6 MB of double
  for (int t = 0; t < n_trees; ++t)
    trees.push_back(this->make_stump(T(t % 10), T(1), T(0)));  // x < t%10 -> 1
  auto exec =
      this->make_executor(this->make_model(trees, 1, 1, Aggregation::Average));
  const int n = 500;
  std::vector<T> x(n), out(n);
  for (int i = 0; i < n; ++i) x[i] = static_cast<T>(i % 11);
  exec.predict(x.data(), n, out.data());
  for (int i = 0; i < n; ++i) {
    // Fraction of thresholds 0..9 above x: max(0, 9 - floor(x)) / 10.
    const T want =
        static_cast<T>(std::max(0, 9 - static_cast<int>(x[i]))) / T(10);
    ASSERT_NEAR(out[i], want, T(1e-4)) << "row " << i;
  }
}

TYPED_TEST(TreeEnsembleTest, BatchKernelsMatchAPlainWalkAtEveryBatchSize) {
  // The block kernels take rows in groups of 32, 16 and 8 and the rest one at
  // a time. Every batch size up to 70 covers each mix of those; the trees are
  // uneven (a row may reach its leaf levels before its neighbours), include a
  // bare leaf, and values land exactly on thresholds, where < and <= differ.
  // Leaf values are multiples of 1/8, so their sums are exact in any order.
  using T = TypeParam;
  constexpr int kMaxRows = 70;
  for (const int n_feat : {3, 800}) {  // 800: blocks are capped by row width
    for (const bool le : {false, true}) {
      unsigned seed = 7;
      auto rnd = [&](int n) {
        seed = seed * 1103515245u + 12345u;
        return static_cast<int>((seed >> 16) % static_cast<unsigned>(n));
      };
      const SplitOp op = le ? SplitOp::LessOrEqual : SplitOp::LessThan;
      std::vector<FlatTree<T>> trees;
      for (int t = 0; t < 21; ++t) {
        FlatTree<T> tr;
        auto add_node = [&] {
          tr.feature.push_back(-1);
          tr.threshold.push_back(T(0));
          tr.split_op.push_back(op);
          tr.left_child.push_back(-1);
          tr.right_child.push_back(-1);
          tr.default_child.push_back(-1);
          tr.leaf_value.push_back(static_cast<T>(rnd(2000) - 1000) / T(8));
          tr.cat_offset.push_back(0);
          tr.cat_count.push_back(0);
          return tr.n_nodes++;
        };
        tr.leaf_width = 1;
        add_node();
        for (int s = 0; s < t; ++s) {  // tree 0 stays a bare leaf
          int at = rnd(tr.n_nodes);
          while (tr.feature[at] >= 0) at = (at + 1) % tr.n_nodes;
          const int l = add_node();
          const int r = add_node();
          tr.feature[at] = rnd(n_feat);
          tr.threshold[at] = static_cast<T>(rnd(5));
          tr.left_child[at] = l;
          tr.right_child[at] = r;
          tr.default_child[at] = r;
        }
        tr.all_less_than = !le || t == 0;
        tr.all_less_equal = le || t == 0;
        tr.default_right = true;
        trees.push_back(tr);
      }

      std::vector<T> x(static_cast<std::size_t>(kMaxRows) * n_feat);
      for (T& v : x) v = static_cast<T>(rnd(5));

      // Vector leaves (a random forest classifier): all outputs at each leaf.
      std::vector<FlatTree<T>> vector_trees = trees;
      for (FlatTree<T>& tr : vector_trees) {
        tr.leaf_width = 3;
        for (int n = 0; n < tr.n_nodes; ++n) {
          tr.leaf_vector_index.push_back(3 * n);
          for (int c = 0; c < 3; ++c)
            tr.leaf_vector.push_back(tr.leaf_value[n] + static_cast<T>(c));
        }
      }

      for (const int kind : {0, 1, 2}) {  // one output, grouped, vector leaves
        const bool vector_leaf = kind == 2;
        const int n_out = kind == 0 ? 1 : 3;
        auto m =
            this->make_model(vector_leaf ? vector_trees : trees, n_feat, n_out);
        if (kind == 1)
          for (int t = 0; t < m.n_trees; ++t) m.tree_group.push_back(t % n_out);
        std::vector<T> want(static_cast<std::size_t>(kMaxRows) * n_out, T(0));
        for (int i = 0; i < kMaxRows; ++i)
          for (int t = 0; t < m.n_trees; ++t) {
            const FlatTree<T>& tr = trees[t];
            int n = 0;
            while (tr.feature[n] >= 0) {
              const T v =
                  x[static_cast<std::size_t>(i) * n_feat + tr.feature[n]];
              const bool left = le ? v <= tr.threshold[n] : v < tr.threshold[n];
              n = left ? tr.left_child[n] : tr.right_child[n];
            }
            T* dst = &want[static_cast<std::size_t>(i) * n_out];
            if (vector_leaf)
              for (int c = 0; c < n_out; ++c)
                dst[c] += tr.leaf_value[n] + static_cast<T>(c);
            else
              dst[t % n_out] += tr.leaf_value[n];
          }
        auto exec = this->make_executor(m);
        for (int n = 1; n <= kMaxRows; ++n) {
          std::vector<T> out(static_cast<std::size_t>(n) * n_out);
          exec.predict(x.data(), n, out.data());
          for (std::size_t i = 0; i < out.size(); ++i)
            ASSERT_EQ(out[i], want[i])
                << "n_feat " << n_feat << " le " << le << " kind " << kind
                << " batch " << n << " value " << i;
        }
      }
    }
  }
}
