#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "omle.pb.h"
#include "omle/c_api.h"
#include "omle/runtime.h"
#include "omle_format_version.h"

namespace P = omle;        // proto types
using namespace omle::rt;  // public API: Model, Session, Tensor, LoadOptions

// -----------------------------------------------------------------------
// Fixture helpers
// -----------------------------------------------------------------------

// Build a single-stump proto Tree: feature[feat] < threshold → lv, else rv.
//
// children_index is a flat pool of child node IDs.
// children_offset[i] = starting index in that pool for node i's children.
// children_count[i]  = how many children node i has (0 for leaves).
// Node 0 (BRANCH): children_offset=0, children_count=2 → left=pool[0]=1,
// right=pool[1]=2. Nodes 1,2 (LEAF): children_count=0, children_offset=-1
// (unused).
static P::Tree make_stump(int feat, float threshold, float lv, float rv) {
  P::Tree t;
  t.set_num_nodes(3);
  // node kinds
  t.add_node_kind(P::Tree::BRANCH);
  t.add_node_kind(P::Tree::LEAF);
  t.add_node_kind(P::Tree::LEAF);
  // split fields (unused on leaf nodes)
  t.add_split_feature(feat);
  t.add_split_feature(0);
  t.add_split_feature(0);
  {
    auto* st = t.mutable_split_threshold()->mutable_tensor();
    st->mutable_float32_data()->add_values(threshold);
    st->mutable_float32_data()->add_values(0.0f);
    st->mutable_float32_data()->add_values(0.0f);
  }
  t.add_split_op(P::Tree::LESS_THAN);
  t.add_split_op(P::Tree::SPLIT_OP_UNSPECIFIED);
  t.add_split_op(P::Tree::SPLIT_OP_UNSPECIFIED);
  // children pool: [left=1, right=2]
  t.add_children_index(1);  // pool[0] = left  child of node 0
  t.add_children_index(2);  // pool[1] = right child of node 0
  // per-node offset into the pool (-1 = no children)
  t.add_children_offset(0);   // node 0: starts at pool[0]
  t.add_children_offset(-1);  // node 1: leaf, no children
  t.add_children_offset(-1);  // node 2: leaf, no children
  // per-node child count
  t.add_children_count(2);  // node 0 has 2 children
  t.add_children_count(0);  // node 1 is a leaf
  t.add_children_count(0);  // node 2 is a leaf
  // default child for missing values (route to right leaf = node 2)
  t.add_default_child(2);
  t.add_default_child(0);
  t.add_default_child(0);
  // leaf values (index matches node index; node 0 is a branch so its value is
  // unused)
  {
    auto* lf = t.mutable_leaf_value()->mutable_tensor();
    lf->mutable_float32_data()->add_values(0.0f);
    lf->mutable_float32_data()->add_values(lv);
    lf->mutable_float32_data()->add_values(rv);
  }
  return t;
}

// Serialise a graph-based OMLE model with one TreeEnsemble node.
//   n_features : total input features
//   stumps     : {feature_index, threshold, left_val, right_val}
static std::string make_model_bytes(
    int n_features,
    const std::vector<std::tuple<int, float, float, float>>& stumps) {
  P::OMLEModel proto;

  for (int i = 0; i < n_features; ++i)
    proto.add_inputs()->set_name("f" + std::to_string(i));
  proto.add_outputs()->set_name("score");

  auto* node = proto.add_nodes();
  node->set_domain("omle.ml");
  node->set_op("TreeEnsemble");
  for (int i = 0; i < n_features; ++i)
    node->add_inputs()->mutable_name()->set_value("f" + std::to_string(i));
  node->add_outputs()->set_name("score");

  auto* te = node->mutable_tree_ensemble();
  te->set_aggregation(P::TreeEnsemble::SUM);
  te->set_post_transform(P::IDENTITY);

  for (auto& [fi, thr, lv, rv] : stumps)
    *te->add_trees() = make_stump(fi, thr, lv, rv);

  std::string out;
  EXPECT_TRUE(proto.SerializeToString(&out));
  return out;
}

// Hand-compute the sum of all stump outputs for one sample.
static float expected_score(
    const std::vector<std::tuple<int, float, float, float>>& stumps,
    const float* x) {
  float total = 0.0f;
  for (auto& [fi, thr, lv, rv] : stumps) total += (x[fi] < thr) ? lv : rv;
  return total;
}

// -----------------------------------------------------------------------
// Tensor
// -----------------------------------------------------------------------

TEST(Tensor, DefaultConstruct) {
  Tensor t;
  EXPECT_EQ(t.n_rows, 0);
  EXPECT_EQ(t.n_cols, 1);
  EXPECT_EQ(t.data_bytes(), static_cast<std::size_t>(0));
}

TEST(Tensor, ShapeAndConstAccess) {
  Tensor t = Tensor::from_floats(3, 2, {1, 2, 3, 4, 5, 6});
  EXPECT_EQ(t.n_rows, 3);
  EXPECT_EQ(t.n_cols, 2);
  EXPECT_EQ(t.row(0)[0], 1.0f);
  EXPECT_EQ(t.row(0)[1], 2.0f);
  EXPECT_EQ(t.row(1)[0], 3.0f);
  EXPECT_EQ(t.row(2)[1], 6.0f);
}

TEST(Tensor, MutableRow) {
  Tensor t = Tensor::f32(2, 2, 0.f);
  t.row(1)[0] = 9.0f;
  EXPECT_EQ(t.at(1, 0), 9.0f);
}

TEST(Tensor, SingleRowShape) {
  Tensor t = Tensor::from_floats(1, 4, {1, 2, 3, 4});
  EXPECT_EQ(t.n_rows, 1);
  EXPECT_EQ(t.n_cols, 4);
  EXPECT_EQ(t.row(0)[3], 4.0f);
}

// -----------------------------------------------------------------------
// Model — loading and schema
// -----------------------------------------------------------------------

TEST(Model, LoadFromBytes) {
  auto bytes = make_model_bytes(4, {{0, 0.5f, 1.0f, -1.0f}});
  auto m = Model::load(bytes.data(), bytes.size());
  ASSERT_TRUE(m.ok());
  EXPECT_EQ(m.value()->num_inputs(), 4);
  EXPECT_EQ(m.value()->num_outputs(), 1);
}

TEST(Model, LoadFromFile_MissingPath) {
  auto r = Model::load("/nonexistent/path.omle");
  EXPECT_FALSE(r.ok());
}

TEST(Model, InputsOutputsIntrospection) {
  auto bytes = make_model_bytes(3, {{0, 0.0f, 1.0f, -1.0f}});
  auto m = Model::load(bytes.data(), bytes.size()).value();
  ASSERT_EQ(m->inputs().size(), 3u);
  EXPECT_EQ(m->inputs()[0].name, "f0");
  EXPECT_EQ(m->inputs()[2].name, "f2");
  ASSERT_EQ(m->outputs().size(), 1u);
  EXPECT_EQ(m->outputs()[0].name, "score");
}

TEST(Model, PredictBatch_KnownValues) {
  // Stump: feature 0 < 0.5 → +2, else -2
  auto bytes = make_model_bytes(2, {{0, 0.5f, 2.0f, -2.0f}});
  auto m = Model::load(bytes.data(), bytes.size()).value();

  Tensor input = Tensor::from_floats(2, 2, {0.0f, 0.0f, 1.0f, 0.0f});
  auto res = m->predict({{"input", input}}).value();
  const Tensor& out = res.begin()->second;
  EXPECT_FLOAT_EQ(out.row(0)[0], 2.0f);
  EXPECT_FLOAT_EQ(out.row(1)[0], -2.0f);
}

TEST(Model, PredictConvenienceReturnsTensor) {
  auto bytes = make_model_bytes(2, {{0, 0.5f, 2.0f, -2.0f}});
  auto m = Model::load(bytes.data(), bytes.size()).value();

  Tensor input = Tensor::from_floats(2, 2, {0.0f, 0.0f, 1.0f, 0.0f});
  auto result_map = m->predict({{"input", input}}).value();
  ASSERT_EQ(result_map.size(), 1u);
  const Tensor& result = result_map.begin()->second;
  EXPECT_EQ(result.n_rows, 2);
  EXPECT_EQ(result.n_cols, 1);
  EXPECT_FLOAT_EQ(result.row(0)[0], 2.0f);
  EXPECT_FLOAT_EQ(result.row(1)[0], -2.0f);
}

TEST(Model, MultipleStumps_SumAggregation) {
  std::vector<std::tuple<int, float, float, float>> stumps = {
      {0, 0.5f, 1.0f, -1.0f},
      {1, 0.5f, 2.0f, -2.0f},
      {0, 0.0f, 0.5f, -0.5f},
  };
  auto bytes = make_model_bytes(2, stumps);
  auto m = Model::load(bytes.data(), bytes.size()).value();

  std::vector<float> features = {0.0f, 0.0f, 0.0f, 1.0f,
                                 1.0f, 0.0f, 1.0f, 1.0f};
  auto res =
      m->predict({{"input", Tensor::from_floats(4, 2, features)}}).value();
  const Tensor& out = res.begin()->second;
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0],
                    expected_score(stumps, features.data() + i * 2))
        << "sample " << i;
}

TEST(Model, MultiThread_MatchesSingleThread) {
  std::vector<std::tuple<int, float, float, float>> stumps = {
      {0, 0.3f, 1.0f, -1.0f},
      {1, 0.7f, 0.5f, -0.5f},
      {2, 0.5f, 2.0f, -2.0f},
      {3, 0.4f, -1.0f, 1.0f},
  };
  auto bytes = make_model_bytes(4, stumps);

  LoadOptions opts1, opts4;
  opts1.n_threads = 1;
  opts4.n_threads = 4;
  opts4.min_parallel_rows = 1;  // force thread pool even for small batches

  auto m1 = Model::load(bytes.data(), bytes.size(), opts1).value();
  auto m4 = Model::load(bytes.data(), bytes.size(), opts4).value();

  const int n = 200;
  std::vector<float> features(n * 4);
  for (int i = 0; i < n * 4; ++i)
    features[i] = static_cast<float>(i % 10) / 10.0f;

  Tensor input = Tensor::from_floats(n, 4, features);
  auto res1 = m1->predict({{"input", input}}).value();
  auto res4 = m4->predict({{"input", input}}).value();
  const Tensor& t1 = res1.begin()->second;
  const Tensor& t4 = res4.begin()->second;
  for (int i = 0; i < n; ++i)
    EXPECT_FLOAT_EQ(t1.row(i)[0], t4.row(i)[0]) << "sample " << i;
}

// -----------------------------------------------------------------------
// Session
// -----------------------------------------------------------------------

class SessionTest : public ::testing::Test {
 protected:
  std::vector<std::tuple<int, float, float, float>> stumps = {
      {0, 0.5f, 1.0f, -1.0f},
      {1, 0.5f, 0.5f, -0.5f},
  };
  static constexpr int n_feat = 2;
  std::unique_ptr<Model> model;

  void SetUp() override {
    auto bytes = make_model_bytes(n_feat, stumps);
    model = Model::load(bytes.data(), bytes.size()).value();
  }
};

TEST_F(SessionTest, CreateAndSchema) {
  auto s = model->create_session();
  ASSERT_NE(s, nullptr);
  EXPECT_EQ(s->num_inputs(), n_feat);
  EXPECT_EQ(s->num_outputs(), 1);
}

TEST_F(SessionTest, RunOneSample) {
  auto s = model->create_session();
  std::vector<float> features = {0.0f, 0.0f};  // f0 < 0.5 → +1; f1 < 0.5 → +0.5
  s->bind_input("input", Tensor::from_floats(1, n_feat, features));
  ASSERT_TRUE(s->run().ok());
  EXPECT_FLOAT_EQ(s->results().begin()->second.row(0)[0],
                  expected_score(stumps, features.data()));
}

TEST_F(SessionTest, RunBatch_KnownValues) {
  auto s = model->create_session();
  std::vector<float> features = {
      0.0f, 0.0f,  // +1 + 0.5 = +1.5
      0.0f, 1.0f,  // +1 - 0.5 = +0.5
      1.0f, 0.0f,  // -1 + 0.5 = -0.5
      1.0f, 1.0f,  // -1 - 0.5 = -1.5
  };
  s->bind_input("input", Tensor::from_floats(4, n_feat, features));
  ASSERT_TRUE(s->run().ok());
  const Tensor& out = s->results().begin()->second;
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0],
                    expected_score(stumps, features.data() + i * n_feat))
        << "sample " << i;
}

TEST_F(SessionTest, RunTensorInterface) {
  auto s = model->create_session();

  std::vector<float> raw = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f};
  s->bind_input("input", Tensor::from_floats(3, n_feat, raw));
  ASSERT_TRUE(s->run().ok());

  const Tensor& result = s->results().begin()->second;
  EXPECT_EQ(result.n_rows, 3);
  EXPECT_EQ(result.n_cols, 1);
  for (int i = 0; i < 3; ++i)
    EXPECT_FLOAT_EQ(result.row(i)[0],
                    expected_score(stumps, raw.data() + i * n_feat))
        << "row " << i;
}

TEST_F(SessionTest, RunTwice_GivesIdenticalResults) {
  // Calling run() twice with the same input must give identical results.
  auto s = model->create_session();
  s->bind_input("input",
                Tensor::from_floats(2, n_feat, {0.0f, 0.0f, 1.0f, 1.0f}));

  ASSERT_TRUE(s->run().ok());
  float r1_0 = s->results().begin()->second.row(0)[0];
  float r1_1 = s->results().begin()->second.row(1)[0];

  ASSERT_TRUE(s->run().ok());
  EXPECT_FLOAT_EQ(s->results().begin()->second.row(0)[0], r1_0);
  EXPECT_FLOAT_EQ(s->results().begin()->second.row(1)[0], r1_1);
}

TEST_F(SessionTest, MatchesModelPredict) {
  // Session::run() (serial) and Model::predict() (potentially pooled)
  // must produce bit-identical results.
  auto s = model->create_session();

  const int n = 50;
  std::vector<float> features(n * n_feat);
  for (int i = 0; i < n * n_feat; ++i) features[i] = (i % 3 == 0) ? 0.2f : 0.8f;

  Tensor input = Tensor::from_floats(n, n_feat, features);
  auto model_res = model->predict({{"input", input}}).value();

  s->bind_input("input", input);
  ASSERT_TRUE(s->run().ok());

  const Tensor& m_out = model_res.begin()->second;
  const Tensor& s_out = s->results().begin()->second;
  for (int i = 0; i < n; ++i)
    EXPECT_FLOAT_EQ(m_out.row(i)[0], s_out.row(i)[0]) << "sample " << i;
}

TEST_F(SessionTest, OutlivesModel) {
  // Session must remain fully functional after its originating Model is
  // destroyed.
  auto s = model->create_session();

  Tensor input = Tensor::from_floats(1, n_feat, {0.0f, 0.0f});
  s->bind_input("input", input);
  ASSERT_TRUE(s->run().ok());
  float before = s->results().begin()->second.row(0)[0];

  model.reset();  // destroy the Model; Session keeps the graph alive

  s->bind_input("input", input);
  EXPECT_TRUE(s->run().ok());
  EXPECT_FLOAT_EQ(s->results().begin()->second.row(0)[0], before);
}

TEST_F(SessionTest, MultipleSessionsIndependent) {
  // Two sessions must produce identical results and not share mutable state.
  auto s1 = model->create_session();
  auto s2 = model->create_session();

  Tensor input = Tensor::from_floats(1, n_feat, {0.0f, 0.0f});
  s1->bind_input("input", input);
  s2->bind_input("input", input);
  ASSERT_TRUE(s1->run().ok());
  ASSERT_TRUE(s2->run().ok());
  EXPECT_FLOAT_EQ(s1->results().begin()->second.row(0)[0],
                  s2->results().begin()->second.row(0)[0]);
}

TEST_F(SessionTest, ConcurrentSessionsOnSharedModel) {
  // One session per thread; all must agree with the single-thread reference.
  auto ref_s = model->create_session();
  Tensor ref_input = Tensor::from_floats(1, n_feat, {0.0f, 1.0f});
  ref_s->bind_input("input", ref_input);
  ASSERT_TRUE(ref_s->run().ok());
  const float ref = ref_s->results().begin()->second.row(0)[0];

  const int n_threads = 4;
  std::vector<float> results(n_threads, 0.0f);
  std::vector<std::thread> threads;

  for (int t = 0; t < n_threads; ++t) {
    threads.emplace_back([&, t] {
      auto s = model->create_session();
      s->bind_input("input", Tensor::from_floats(1, n_feat, {0.0f, 1.0f}));
      for (int rep = 0; rep < 50; ++rep) ASSERT_TRUE(s->run().ok());
      results[t] = s->results().begin()->second.row(0)[0];
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < n_threads; ++t)
    EXPECT_FLOAT_EQ(results[t], ref) << "thread " << t;
}

TEST_F(SessionTest, BindOutput_FiltersResults) {
  // bind_output should restrict results to only the registered output names.
  auto s = model->create_session();
  s->bind_input("input", Tensor::from_floats(1, n_feat, {0.0f, 0.0f}));
  s->bind_output("score", Tensor{});
  ASSERT_TRUE(s->run().ok());
  EXPECT_EQ(s->results().size(), 1u);
  EXPECT_TRUE(s->get_output("score").ok());
}

TEST_F(SessionTest, ClearAndRebind) {
  // clear_inputs/clear_outputs then re-bind should work correctly.
  auto s = model->create_session();
  s->bind_input("input", Tensor::from_floats(1, n_feat, {0.0f, 0.0f}));
  ASSERT_TRUE(s->run().ok());
  float r1 = s->results().begin()->second.row(0)[0];

  s->clear_inputs();
  s->bind_input("input", Tensor::from_floats(1, n_feat, {0.0f, 0.0f}));
  ASSERT_TRUE(s->run().ok());
  EXPECT_FLOAT_EQ(s->results().begin()->second.row(0)[0], r1);
}

// -----------------------------------------------------------------------
// Multi-node graph tests — operator node + model node combinations
//
// Each test wires one or two omle.core / omle.feature operator nodes
// with a single TreeEnsemble model node.  Operators pre- or post-process
// the feature matrix; the model node does the actual prediction.
// -----------------------------------------------------------------------

// Helper: append a generic operator node (no structured body, uses attributes).
template <class Graph>
static P::Node* add_op_node(Graph& proto, const std::string& domain,
                            const std::string& op,
                            const std::vector<std::string>& in_names,
                            const std::vector<std::string>& out_names) {
  auto* node = proto.add_nodes();
  node->set_domain(domain);
  node->set_op(op);
  for (const auto& n : in_names)
    node->add_inputs()->mutable_name()->set_value(n);
  for (const auto& n : out_names) node->add_outputs()->set_name(n);
  return node;
}

// Helper: append the TreeEnsemble model node.
static void add_te_node(
    P::OMLEModel& proto, const std::vector<std::string>& in_names,
    const std::string& out_name,
    const std::vector<std::tuple<int, float, float, float>>& stumps) {
  auto* node = proto.add_nodes();
  node->set_domain("omle.ml");
  node->set_op("TreeEnsemble");
  for (const auto& n : in_names)
    node->add_inputs()->mutable_name()->set_value(n);
  node->add_outputs()->set_name(out_name);
  auto* te = node->mutable_tree_ensemble();
  te->set_aggregation(P::TreeEnsemble::SUM);
  te->set_post_transform(P::IDENTITY);
  for (auto& [fi, thr, lv, rv] : stumps)
    *te->add_trees() = make_stump(fi, thr, lv, rv);
}

// ---- Test 1: Binarizer → TreeEnsemble -----------------------------------
//
// Binarizer converts raw features to 0/1 before the model sees them.
// Stump: binarized_f0 < 0.5 → +2, else -2
// With threshold=0 the binarizer maps any positive value → 1, non-positive → 0.
// Raw f0=0.3 (≤0) → bin=0 < 0.5 → score=+2
// Raw f0=1.0 (>0) → bin=1 ≥ 0.5 → score=-2

TEST(MultiNode, BinarizerThenTreeEnsemble) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_outputs()->set_name("score");

  auto* bin =
      add_op_node(proto, "omle.feature", "Binarizer", {"f0"}, {"f0_bin"});
  auto* attr = bin->add_attributes();
  attr->set_name("threshold");
  attr->set_f32(0.0);  // values > 0 → 1, else → 0

  add_te_node(proto, {"f0_bin"}, "score", {{0, 0.5f, 2.0f, -2.0f}});

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();
  ASSERT_EQ(m->num_inputs(), 1);
  ASSERT_EQ(m->num_outputs(), 1);

  // Binarizer: v > threshold (0) → 1, else → 0
  // f0=-1 → 0 < 0.5 → +2; f0=0 → 0 < 0.5 → +2; f0=1 → 1 ≥ 0.5 → -2
  std::vector<float> feat = {-1.0f, 0.0f, 1.0f};
  float expected[] = {2.0f, 2.0f, -2.0f};
  auto res = m->predict({{"input", Tensor::from_floats(3, 1, feat)}}).value();
  const Tensor& out = res.begin()->second;
  for (int i = 0; i < 3; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0], expected[i]) << "sample " << i;
}

// ---- Test 2: Clip → TreeEnsemble ----------------------------------------
//
// Clip clamps raw features to [0, 1] before the model.
// Stump: f0 < 0.5 → +3, else -3
// f0=-5 → clipped=0 < 0.5 → +3
// f0=0.3 → clipped=0.3 < 0.5 → +3
// f0=2   → clipped=1 ≥ 0.5 → -3

TEST(MultiNode, ClipThenTreeEnsemble) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_outputs()->set_name("score");

  auto* clip = add_op_node(proto, "omle.core", "Clip", {"f0"}, {"f0_clipped"});
  {
    auto* a = clip->add_attributes();
    a->set_name("min");
    a->set_f32(0.0);
    auto* b = clip->add_attributes();
    b->set_name("max");
    b->set_f32(1.0);
  }

  add_te_node(proto, {"f0_clipped"}, "score", {{0, 0.5f, 3.0f, -3.0f}});

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();

  std::vector<float> feat = {-5.0f, 0.3f, 2.0f};
  float expected[] = {3.0f, 3.0f, -3.0f};
  auto res = m->predict({{"input", Tensor::from_floats(3, 1, feat)}}).value();
  const Tensor& out = res.begin()->second;
  for (int i = 0; i < 3; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0], expected[i]) << "sample " << i;
}

// ---- Test 3: Gather (feature selection) → TreeEnsemble ------------------
//
// Gather selects a subset of columns before the model.
// Two raw features [f0, f1]; model only sees f1 (column index 1).
// Stump on gathered column 0 (= raw f1): f1 < 0.5 → +1, else -1

TEST(MultiNode, GatherThenTreeEnsemble) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_inputs()->set_name("f1");
  proto.add_outputs()->set_name("score");

  // Concat f0 and f1 into a 2-column tensor, then gather only column 1.
  add_op_node(proto, "omle.core", "Concat", {"f0", "f1"}, {"features"});

  auto* gather =
      add_op_node(proto, "omle.core", "Gather", {"features"}, {"selected"});
  {
    auto* a = gather->add_attributes();
    a->set_name("indices");
    a->mutable_ints()->add_values(1);  // keep only column 1 (= f1)
  }

  add_te_node(proto, {"selected"}, "score", {{0, 0.5f, 1.0f, -1.0f}});

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();
  ASSERT_EQ(m->num_inputs(), 2);

  // f0 is ignored; score depends only on f1
  std::vector<float> feat = {99.0f, 0.0f, 99.0f, 1.0f, 0.0f, 0.2f};
  float expected[] = {1.0f, -1.0f, 1.0f};
  auto res = m->predict({{"input", Tensor::from_floats(3, 2, feat)}}).value();
  const Tensor& out = res.begin()->second;
  for (int i = 0; i < 3; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0], expected[i]) << "sample " << i;
}

// ---- Test 4: TreeEnsemble → Clip (post-processing) ----------------------
//
// The model node runs first; its raw score is then clamped by Clip.
// Stumps (SUM of two):
//   stump A: f0 < 0.5 → +3, else -3
//   stump B: f1 < 0.5 → +3, else -3
// Raw score range: {-6, 0, +6}
// Clip to [-4, 4]:
//   raw=+6 → clipped=+4
//   raw= 0 → clipped= 0
//   raw=-6 → clipped=-4

TEST(MultiNode, TreeEnsembleThenClip) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_inputs()->set_name("f1");
  proto.add_outputs()->set_name("score");

  add_te_node(proto, {"f0", "f1"}, "raw_score",
              {{0, 0.5f, 3.0f, -3.0f}, {1, 0.5f, 3.0f, -3.0f}});

  auto* clip =
      add_op_node(proto, "omle.core", "Clip", {"raw_score"}, {"score"});
  {
    auto* a = clip->add_attributes();
    a->set_name("min");
    a->set_f32(-4.0);
    auto* b = clip->add_attributes();
    b->set_name("max");
    b->set_f32(4.0);
  }

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();

  std::vector<float> feat = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
  float expected[] = {4.0f, 0.0f, 0.0f, -4.0f};
  auto res = m->predict({{"input", Tensor::from_floats(4, 2, feat)}}).value();
  const Tensor& out = res.begin()->second;
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(out.row(i)[0], expected[i]) << "sample " << i;
}

// ---- Test 5: Session runs operator + model graph correctly --------------
//
// Verifies Session::run(Tensor) on a Clip → TreeEnsemble graph.

TEST(MultiNode, SessionRunsOperatorAndModelGraph) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_outputs()->set_name("score");

  auto* clip = add_op_node(proto, "omle.core", "Clip", {"f0"}, {"f0_c"});
  {
    auto* a = clip->add_attributes();
    a->set_name("min");
    a->set_f32(0.0);
    auto* b = clip->add_attributes();
    b->set_name("max");
    b->set_f32(1.0);
  }

  add_te_node(proto, {"f0_c"}, "score", {{0, 0.5f, 5.0f, -5.0f}});

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();
  auto s = m->create_session();

  s->bind_input("input", Tensor::from_floats(4, 1,
                                             {-2.0f,     // clip→0 < 0.5 → +5
                                              0.3f,      // clip→0.3 < 0.5 → +5
                                              0.7f,      // clip→0.7 ≥ 0.5 → -5
                                              10.0f}));  // clip→1 ≥ 0.5 → -5
  float expected[] = {5.0f, 5.0f, -5.0f, -5.0f};

  ASSERT_TRUE(s->run().ok());
  const Tensor& result = s->results().begin()->second;
  EXPECT_EQ(result.n_rows, 4);
  EXPECT_EQ(result.n_cols, 1);
  for (int i = 0; i < 4; ++i)
    EXPECT_FLOAT_EQ(result.row(i)[0], expected[i]) << "row " << i;
}

// ---- Float64 verification inputs keep their precision -------------------
//
// build_tensor_entry_map() used to materialize every numeric tensor entry with
// extract_floats()/from_floats(), whatever dtype it declared. Verification and
// warmup feed those entries to the graph as inputs, so a recorded FLOAT64 value
// was narrowed to float32 before the first operator ran — even though
// run_graph()'s per-name branch takes care to preserve a Float64 input.
//
// Exposing that needs care, because run_verification() compares actual against
// expected in float32: the relative error from narrowing 0.1 is ~1.5e-8, below
// float32 resolution, so no amount of linear scaling survives the comparison.
// StandardScaler subtracting float32(0.1) from 0.1 cancels the leading digits
// instead, leaving exactly the quantization error as the output — ~1.5e-9 when
// the input arrives as float64, and exactly 0.0 when it has been narrowed.
//
// The narrowing goes through a volatile float rather than a constexpr cast.
// MSVC builds with /fp:fast (see the top-level CMakeLists), which permits
// eliding an intermediate rounding to float; folded at compile time, the
// quantization error becomes 0 and the premise of the test disappears — as a
// static_assert firing, or worse as a test that passes for the wrong reason.
// volatile forces the store to a float to actually happen.
//
// Tolerances leave three orders of magnitude of headroom for the same reason.
// The signal is the difference between ~1.5e-9 and 0, so rtol=1e-3 still fails
// the unfixed loader by a factor of ~1000 while tolerating any last-bit
// difference /fp:fast and /arch:AVX2 introduce.
//
// Deliberately not a tree split: P::Tree stores thresholds as float32, so a
// TreeEnsemble comparison narrows the feature by design, matching the source
// framework. That would pin the kernel's semantics rather than the loader's
// fidelity, which is what is at stake here.
TEST(Float64Fidelity, VerificationInputKeepsFloat64) {
  const double kInput = 0.1;
  volatile float narrowed = static_cast<float>(kInput);
  const double kMean = static_cast<double>(narrowed);
  const double kExpected = kInput - kMean;  // ≈ -1.49e-09

  ASSERT_NE(kExpected, 0.0)
      << "0.1 must not be representable in float32, or a narrowed input would "
         "produce the same answer and prove nothing";
  const double tol = std::fabs(kExpected) * 1e-3;

  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  proto.add_outputs()->set_name("y");

  auto add_f64_entry = [&proto](const char* id, const char* name, double v) {
    auto* e = proto.add_tensor_entries();
    e->set_id(id);
    auto* t = e->mutable_dense();
    t->set_name(name);
    t->mutable_type()->set_dtype(P::FLOAT64);
    t->mutable_type()->add_shape(1);
    t->mutable_float64_data()->add_values(v);
  };
  // kMean is exactly representable in float32, so narrowing it is harmless —
  // only the input entry's dtype decides the outcome.
  add_f64_entry("sc_mean", "sc_mean", kMean);
  add_f64_entry("sc_scale", "sc_scale", 1.0);
  add_f64_entry("verify_f0", "f0", kInput);
  add_f64_entry("verify_y", "y", kExpected);

  auto* node =
      add_op_node(proto, "omle.feature", "StandardScaler", {"f0"}, {"y"});
  node->add_attributes()->set_name("mean");
  node->mutable_attributes(0)->mutable_tensor_ref()->set_id("sc_mean");
  node->add_attributes()->set_name("scale");
  node->mutable_attributes(1)->mutable_tensor_ref()->set_id("sc_scale");

  auto* vc = proto.mutable_verification()->add_cases();
  vc->add_inputs()->set_id("verify_f0");
  vc->add_expected_outputs()->set_id("verify_y");
  auto* vtol = proto.mutable_verification()->mutable_tolerance();
  vtol->mutable_atol()->set_float_value(0.0f);
  vtol->mutable_rtol()->set_float_value(1e-3f);

  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));

  // Loading runs the verification case; a narrowed entry makes this throw.
  auto loaded = Model::load(bytes.data(), bytes.size());
  ASSERT_TRUE(loaded.ok()) << loaded.status().message();

  // The same value through the public API, so the recorded path and the caller
  // path cannot drift apart again without one of these assertions failing.
  Tensor x = Tensor::dense(DataType::Float64, 1, 1);
  x.f64_at(0, 0) = kInput;
  auto res = loaded.value()->predict({{"f0", std::move(x)}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_NEAR(res.value().begin()->second.get(0, 0), kExpected, tol);
}

// ---- Schema version: evidence before declaration ------------------------
//
// omle.proto tells consumers to reject a MAJOR they do not support, and warns
// that 0.x MINOR bumps may break compatibility. Taken literally that refuses
// models this build can demonstrably execute, so the version is consulted only
// when nothing better is available:
//
//   verification present and passing  → load silently, whatever it declares.
//       Reproducing the producer's recorded outputs is a demonstration that
//       this build runs this model correctly. A version string only says which
//       schema the producer targeted.
//
//   verification absent               → the version is all there is. A mismatch
//       becomes a warning on the model, not a refusal: protobuf drops unknown
//       fields silently, so a newer schema can change what an existing node
//       means, and the only symptom would be different numbers.
//
//   verification present and failing  → the existing error, with the version
//       named when it is the likely cause.
namespace {

// A stump that scores f0=1.0 to the right leaf, -1.0.
void add_version_stump(P::OMLEModel& proto) {
  proto.add_inputs()->set_name("f0");
  proto.add_outputs()->set_name("score");
  add_te_node(proto, {"f0"}, "score", {{0, 0.5f, 1.0f, -1.0f}});
}

// Records f0=1.0 → score=expected as a verification case.
void add_version_verification(P::OMLEModel& proto, float expected) {
  auto* in = proto.add_tensor_entries();
  in->set_id("v_f0");
  in->mutable_dense()->set_name("f0");
  in->mutable_dense()->mutable_type()->set_dtype(P::FLOAT32);
  in->mutable_dense()->mutable_type()->add_shape(1);
  in->mutable_dense()->mutable_float32_data()->add_values(1.0f);

  auto* out = proto.add_tensor_entries();
  out->set_id("v_score");
  out->mutable_dense()->set_name("score");
  out->mutable_dense()->mutable_type()->set_dtype(P::FLOAT32);
  out->mutable_dense()->mutable_type()->add_shape(1);
  out->mutable_dense()->mutable_float32_data()->add_values(expected);

  auto* vc = proto.mutable_verification()->add_cases();
  vc->add_inputs()->set_id("v_f0");
  vc->add_expected_outputs()->set_id("v_score");
}

omle::rt::StatusOr<std::unique_ptr<Model>> load_proto(
    const P::OMLEModel& proto) {
  std::string bytes;
  EXPECT_TRUE(proto.SerializeToString(&bytes));
  return Model::load(bytes.data(), bytes.size());
}

}  // namespace

TEST(Verification, NonFiniteValuesMustMatch) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  auto check = [](double actual, double expected, bool pass) {
    SCOPED_TRACE(::testing::Message() << actual << " vs " << expected);
    P::OMLEModel proto;
    proto.add_inputs()->set_name("x");
    proto.add_outputs()->set_name("y");
    add_op_node(proto, "omle.core", "Identity", {"x"}, {"y"});
    auto record = [&](const char* name, double value) {
      auto* entry = proto.add_tensor_entries();
      entry->set_id(name);
      auto* t = entry->mutable_dense();
      t->set_name(name);
      t->mutable_type()->set_dtype(P::FLOAT64);
      t->mutable_type()->add_shape(1);
      t->mutable_float64_data()->add_values(value);
    };
    record("x", actual);
    record("y", expected);
    auto* vc = proto.mutable_verification()->add_cases();
    vc->add_inputs()->set_id("x");
    vc->add_expected_outputs()->set_id("y");
    auto m = load_proto(proto);
    ASSERT_EQ(m.ok(), pass) << m.status().message();
    if (!pass)
      EXPECT_NE(m.status().message().find("output 'y' mismatch at element 0"),
                std::string::npos);
  };
  check(nan, nan, true);
  check(0, nan, false);
  check(nan, 2, false);
  check(inf, inf, true);
  check(-inf, -inf, true);
  check(inf, -inf, false);
  check(inf, 1, false);
  check(1e100, inf, false);
  check(1.000001, 1, true);
  check(1.1, 1, false);
}

// A batch split across threads comes back as one thread computes it, for
// every output dtype. The per-thread chunks used to be joined as float32 or
// float64 whatever their dtype: an INT64 output (a classifier's labels) came
// back with half its bytes copied and the rest garbage, and a STRING one
// crashed the process.
TEST(Threading, ChunksJoinAtEachOutputsDtype) {
  P::OMLEModel proto;
  auto* in = proto.add_inputs();
  in->set_name("i");
  in->mutable_type()->set_dtype(P::FLOAT64);
  in->mutable_type()->add_shape(-1);
  for (const char* o : {"label", "code", "x"}) proto.add_outputs()->set_name(o);
  auto* mv = add_op_node(proto, "omle.feature", "MapValues", {"i"}, {"label"});
  auto* keys = mv->add_attributes();
  keys->set_name("keys");
  keys->mutable_tensor()->mutable_type()->set_dtype(P::FLOAT64);
  keys->mutable_tensor()->mutable_type()->add_shape(3);
  auto* vals = mv->add_attributes();
  vals->set_name("values");
  vals->mutable_tensor()->mutable_type()->set_dtype(P::STRING);
  vals->mutable_tensor()->mutable_type()->add_shape(3);
  for (int k = 0; k < 3; ++k) {
    keys->mutable_tensor()->mutable_float64_data()->add_values(k);
    vals->mutable_tensor()->mutable_string_data()->add_values(
        std::string(k + 1, static_cast<char>('a' + k)));
  }
  // An INT64 output (Cast to an integer type keeps the float width, so that
  // NaN stays missing; MapValues with output_dtype INT64 does not).
  auto* codes =
      add_op_node(proto, "omle.feature", "MapValues", {"i"}, {"code"});
  auto* odt = codes->add_attributes();
  odt->set_name("output_dtype");
  odt->set_s("INT64");
  auto* ckeys = codes->add_attributes();
  ckeys->set_name("keys");
  ckeys->mutable_tensor()->mutable_type()->set_dtype(P::FLOAT64);
  ckeys->mutable_tensor()->mutable_type()->add_shape(4);
  auto* cvals = codes->add_attributes();
  cvals->set_name("values");
  cvals->mutable_tensor()->mutable_type()->set_dtype(P::INT64);
  cvals->mutable_tensor()->mutable_type()->add_shape(4);
  for (int k = 0; k < 4; ++k) {
    ckeys->mutable_tensor()->mutable_float64_data()->add_values(k);
    cvals->mutable_tensor()->mutable_int64_data()->add_values(
        (int64_t{1} << 40) + k);  // past float32's and int32's range
  }
  add_op_node(proto, "omle.core", "Identity", {"i"}, {"x"});
  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));

  LoadOptions opts1, opts4;
  opts1.n_threads = 1;
  opts4.n_threads = 4;
  opts4.min_parallel_rows = 1;
  auto m1 = Model::load(bytes.data(), bytes.size(), opts1).value();
  auto m4 = Model::load(bytes.data(), bytes.size(), opts4).value();

  // Uneven chunks (1001 rows over 4 threads); key 3 has no label: null.
  const int n = 1001;
  std::vector<double> idx(n);
  for (int r = 0; r < n; ++r) idx[r] = r % 4;
  Tensor input = Tensor::from_doubles(n, 1, idx);
  auto res1 = m1->predict({{"i", input}}).value();
  auto res4 = m4->predict({{"i", input}}).value();
  for (const char* o : {"label", "code", "x"}) {
    SCOPED_TRACE(o);
    const Tensor& a = res1.at(o);
    const Tensor& b = res4.at(o);
    ASSERT_EQ(a.dtype, b.dtype);
    ASSERT_EQ(a.n_rows, n);
    ASSERT_EQ(b.n_rows, n);
    ASSERT_EQ(a.n_cols, b.n_cols);
    for (int r = 0; r < n; ++r) {
      if (a.is_string()) {
        ASSERT_EQ(a.str_is_null(r, 0), b.str_is_null(r, 0)) << "row " << r;
        ASSERT_EQ(a.str_at(r, 0), b.str_at(r, 0)) << "row " << r;
      } else {
        ASSERT_EQ(a.get(r, 0), b.get(r, 0)) << "row " << r;
      }
    }
  }
  EXPECT_EQ(res4.at("code").dtype, omle::rt::DataType::Int64);
  EXPECT_EQ(res4.at("code").i64_ptr()[1000], int64_t{1} << 40);
  EXPECT_EQ(res4.at("code").i64_ptr()[999], (int64_t{1} << 40) + 3);
  EXPECT_EQ(res4.at("label").str_at(1000, 0), "a");
  EXPECT_TRUE(res4.at("label").str_is_null(999, 0));
}

TEST(CompositeLoader, OnlyDeclaredInputsAreVisibleUnderTheirLocalNames) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("X");
  proto.add_outputs()->set_name("y");
  add_op_node(proto, "omle.core", "Identity", {"X"}, {"X_f64"});
  auto* outer = add_op_node(proto, "omle.core", "Composite", {"X_f64"}, {"y"});
  outer->set_name("pipeline");
  auto* comp = outer->mutable_composite();
  auto* child = add_op_node(*comp, "omle.core", "Identity", {"X"}, {"y"});
  child->set_name("select");

  // The original input exists in the parent but is not imported. The loader
  // must detect this even when there are no verification or warmup cases.
  auto bad = load_proto(proto);
  ASSERT_FALSE(bad.ok());
  EXPECT_NE(bad.status().message().find("unknown input 'X'"),
            std::string::npos);
  auto* alias = comp->add_input_aliases();
  alias->set_from_name("X_f64");
  alias->set_to_name("X");
  auto good = load_proto(proto);
  ASSERT_TRUE(good.ok()) << good.status().message();
  child->mutable_inputs(0)->mutable_name()->set_value("X_f64");
  EXPECT_FALSE(load_proto(proto).ok());
}

TEST(CompositeLoader, NestedScopesDoNotOverwriteOuterValues) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("x");
  proto.add_inputs()->set_name("other");
  proto.add_outputs()->set_name("y");
  proto.add_outputs()->set_name("saved");
  auto* comp = add_op_node(proto, "omle.core", "Composite", {"x"}, {"y"})
                   ->mutable_composite();
  add_op_node(*comp, "omle.core", "Identity", {"x"}, {"other"});
  auto* inner = add_op_node(*comp, "omle.core", "Composite", {"other"}, {"y"})
                    ->mutable_composite();
  auto* alias = inner->add_output_aliases();
  alias->set_from_name("other");
  alias->set_to_name("y");
  add_op_node(proto, "omle.core", "Identity", {"other"}, {"saved"});

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto result = m.value()->predict({{"x", Tensor::from_floats(1, 1, {2})},
                                    {"other", Tensor::from_floats(1, 1, {7})}});
  ASSERT_TRUE(result.ok()) << result.status().message();
  EXPECT_EQ(result.value().at("y").get(0, 0), 2);
  EXPECT_EQ(result.value().at("saved").get(0, 0), 7);

  alias->set_from_name("x");  // visible only in the enclosing composite
  EXPECT_FALSE(load_proto(proto).ok());
}

TEST(CompositeLoader, SiblingsCanReuseNodeNamesWithDifferentThresholds) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("x");
  auto branch = [&](const char* name, float threshold) {
    proto.add_outputs()->set_name(name);
    auto* outer = add_op_node(proto, "omle.core", "Composite", {"x"}, {name});
    outer->set_name(name);
    auto* bin = add_op_node(*outer->mutable_composite(), "omle.feature",
                            "Binarizer", {"x"}, {name});
    bin->set_name("bin");
    auto* attr = bin->add_attributes();
    attr->set_name("thresholds");
    auto* tensor = attr->mutable_tensor();
    tensor->mutable_type()->set_dtype(P::FLOAT32);
    tensor->mutable_type()->add_shape(1);
    tensor->mutable_float32_data()->add_values(threshold);
  };
  branch("low", 1);
  branch("high", 3);
  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto result = m.value()->predict({{"x", Tensor::from_floats(1, 1, {2})}});
  ASSERT_TRUE(result.ok()) << result.status().message();
  EXPECT_EQ(result.value().at("low").get(0, 0), 1);
  EXPECT_EQ(result.value().at("high").get(0, 0), 0);
}

TEST(CompositeLoader, RejectsShadowingForwardReferencesAndInvalidAliases) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("x");
  proto.add_outputs()->set_name("y");
  auto* comp = add_op_node(proto, "omle.core", "Composite", {"x"}, {"y"})
                   ->mutable_composite();
  auto* first = add_op_node(*comp, "omle.core", "Identity", {"y"}, {"mid"});
  add_op_node(*comp, "omle.core", "Identity", {"mid"}, {"y"});
  EXPECT_FALSE(load_proto(proto).ok());
  first->mutable_inputs(0)->mutable_name()->set_value("x");
  ASSERT_TRUE(load_proto(proto).ok());
  first->mutable_outputs(0)->set_name("x");
  EXPECT_FALSE(load_proto(proto).ok());
  first->mutable_outputs(0)->set_name("mid");
  auto* alias = comp->add_output_aliases();
  alias->set_from_name("mid");
  alias->set_to_name("undeclared");
  EXPECT_FALSE(load_proto(proto).ok());
}

// The features of an input (InputSpec.features) are applied before any node:
// an [N] input's one feature, which sets no name, stands for the input itself.
TEST(InputFeatures, ColumnInputFeatureProcessesTheInput) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(OMLE_FORMAT_VERSION);
  auto* in = proto.add_inputs();
  in->set_name("x");
  in->mutable_type()->set_dtype(P::FLOAT32);
  in->mutable_type()->add_shape(-1);
  auto* f = in->add_features();  // no name: it is the input's
  f->set_missing_value_policy(P::Feature::MISSING_AS_VALUE);
  f->mutable_missing_replacement_value()->set_double_value(7.0);
  proto.add_outputs()->set_name("y");
  auto* node = proto.add_nodes();
  node->set_name("id");
  node->set_domain("omle.core");
  node->set_op("Identity");
  node->add_inputs()->mutable_name()->set_value("x");
  node->add_outputs()->set_name("y");

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto res =
      m.value()->predict({{"x", Tensor::from_floats(2, 1, {nan, 2.0f})}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  const Tensor& y = res.value().at("y");
  EXPECT_FLOAT_EQ(y.get(0, 0), 7.0f)
      << "missing replaced by the feature's policy";
  EXPECT_FLOAT_EQ(y.get(1, 0), 2.0f);
}

// A SAMMEVote model whose two outputs are declared in the given order, each
// with the given role (OUTPUT_ROLE_UNSPECIFIED for none).
static P::OMLEModel samme_vote_model(
    const std::vector<std::pair<std::string, P::OutputRole>>& outs) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(OMLE_FORMAT_VERSION);
  for (const char* name : {"v0", "v1"}) {
    auto* in = proto.add_inputs();
    in->set_name(name);
    in->mutable_type()->set_dtype(P::FLOAT32);
    in->mutable_type()->add_shape(-1);
  }
  auto* node = proto.add_nodes();
  node->set_name("vote");
  node->set_domain("omle.core");
  node->set_op("SAMMEVote");
  node->add_inputs()->mutable_name()->set_value("v0");
  node->add_inputs()->mutable_name()->set_value("v1");
  auto* w = node->add_attributes();
  w->set_name("weights");
  w->mutable_float64s()->add_values(3.0);
  w->mutable_float64s()->add_values(1.0);
  auto* k = node->add_attributes();
  k->set_name("n_classes");
  k->set_i(2);
  for (const auto& [name, role] : outs) {
    proto.add_outputs()->set_name(name);
    auto* o = node->add_outputs();
    o->set_name(name);
    o->set_role(role);
  }
  return proto;
}

// SAMMEVote's outputs follow the registry, prediction then probability. Each
// declared output is placed by its role, so a model written with the
// probability first (converters before 0.6.1) still gets each value right; one
// without roles is read in the registry's order.
TEST(Runtime, SAMMEVoteOutputsArePlacedByRole) {
  const auto check = [](const P::OMLEModel& proto, const std::string& pred,
                        const std::string& prob) {
    auto m = load_proto(proto);
    ASSERT_TRUE(m.ok()) << m.status().message();
    auto res = m.value()->predict({{"v0", Tensor::from_floats(1, 1, {1.0f})},
                                   {"v1", Tensor::from_floats(1, 1, {0.0f})}});
    ASSERT_TRUE(res.ok()) << res.status().message();
    // Label 1 gets 3/4 - 1/4 = 0.5, label 0 gets -0.5.
    const Tensor& y = res.value().at(pred);
    const Tensor& p = res.value().at(prob);
    EXPECT_EQ(y.n_cols, 1);
    EXPECT_FLOAT_EQ(y.get(0, 0), 1.0f);
    ASSERT_EQ(p.n_cols, 2);
    EXPECT_NEAR(p.get(0, 1), 1.0 / (1.0 + std::exp(-1.0)), 1e-6);
  };
  check(samme_vote_model({{"y", P::OutputRole::PREDICTION},
                          {"p", P::OutputRole::PROBABILITY}}),
        "y", "p");
  check(samme_vote_model({{"p", P::OutputRole::PROBABILITY},
                          {"y", P::OutputRole::PREDICTION}}),
        "y", "p");
  check(samme_vote_model({{"y", P::OutputRole::OUTPUT_ROLE_UNSPECIFIED},
                          {"p", P::OutputRole::OUTPUT_ROLE_UNSPECIFIED}}),
        "y", "p");
}

// A binary Linear classifier without probabilities (RidgeClassifier, a
// Perceptron): no post-transform, its second output a SCORE. The label is
// d > 0 and the score is d in one column; read as a probability, d = 0.3
// would have been labelled 0 and expanded to [0.7, 0.3].
TEST(Runtime, LinearScoreOutputIsTheDecisionValue) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(OMLE_FORMAT_VERSION);
  auto* in = proto.add_inputs();
  in->set_name("x");
  in->mutable_type()->set_dtype(P::FLOAT64);
  in->mutable_type()->add_shape(-1);
  auto* node = proto.add_nodes();
  node->set_name("ridge");
  node->set_domain("omle.ml");
  node->set_op("Linear");
  node->add_inputs()->mutable_name()->set_value("x");
  auto* lin = node->mutable_linear();
  lin->set_task_type(P::BINARY);
  auto* coef = lin->mutable_coefficients()->mutable_tensor();
  coef->mutable_type()->set_dtype(P::FLOAT64);
  coef->mutable_type()->add_shape(1);
  coef->mutable_float64_data()->add_values(1.0);
  for (const auto& [name, role] :
       std::vector<std::pair<std::string, P::OutputRole>>{
           {"y", P::OutputRole::PREDICTION}, {"d", P::OutputRole::SCORE}}) {
    proto.add_outputs()->set_name(name);
    auto* o = node->add_outputs();
    o->set_name(name);
    o->set_role(role);
  }
  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto x = Tensor::dense(omle::rt::DataType::Float64, 3, 1);
  x.f64_at(0, 0) = 0.3;
  x.f64_at(1, 0) = -0.2;
  x.f64_at(2, 0) = 0.0;
  auto res = m.value()->predict({{"x", std::move(x)}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  const Tensor& y = res.value().at("y");
  const Tensor& d = res.value().at("d");
  EXPECT_EQ(d.n_cols, 1);
  EXPECT_DOUBLE_EQ(d.get(0, 0), 0.3);
  EXPECT_DOUBLE_EQ(d.get(1, 0), -0.2);
  EXPECT_EQ(y.get(0, 0), 1.0);
  EXPECT_EQ(y.get(1, 0), 0.0);
  EXPECT_EQ(y.get(2, 0), 0.0) << "d = 0 is class 0, as in scikit-learn";
}

// A multiclass MODIFIED_HUBER Linear classifier: its label is the largest
// decision value, as SGDClassifier(loss="modified_huber").predict gives it.
// Decision values [1.5, 3, 0] give probabilities [0.4, 0.4, 0.2]: their first
// maximum is class 0, the decision values' is class 1.
TEST(Runtime, ModifiedHuberLabelIsTheLargestDecisionValue) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(OMLE_FORMAT_VERSION);
  auto* in = proto.add_inputs();
  in->set_name("x");
  in->mutable_type()->set_dtype(P::FLOAT64);
  in->mutable_type()->add_shape(-1);
  auto* node = proto.add_nodes();
  node->set_name("sgd");
  node->set_domain("omle.ml");
  node->set_op("Linear");
  node->add_inputs()->mutable_name()->set_value("x");
  auto* lin = node->mutable_linear();
  lin->set_task_type(P::MULTICLASS);
  lin->set_post_transform(P::MODIFIED_HUBER);
  auto* coef = lin->mutable_coefficients()->mutable_tensor();
  coef->mutable_type()->set_dtype(P::FLOAT64);
  coef->mutable_type()->add_shape(3);
  coef->mutable_type()->add_shape(1);
  for (double w : {1.5, 3.0, 0.0}) coef->mutable_float64_data()->add_values(w);
  for (const auto& [name, role] :
       std::vector<std::pair<std::string, P::OutputRole>>{
           {"y", P::OutputRole::PREDICTION},
           {"p", P::OutputRole::PROBABILITY}}) {
    proto.add_outputs()->set_name(name);
    auto* o = node->add_outputs();
    o->set_name(name);
    o->set_role(role);
  }
  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto x = Tensor::dense(omle::rt::DataType::Float64, 1, 1);
  x.f64_at(0, 0) = 1.0;
  auto res = m.value()->predict({{"x", std::move(x)}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  const Tensor& p = res.value().at("p");
  EXPECT_DOUBLE_EQ(p.get(0, 0), 0.4);
  EXPECT_DOUBLE_EQ(p.get(0, 1), 0.4);
  EXPECT_DOUBLE_EQ(p.get(0, 2), 0.2);
  EXPECT_EQ(res.value().at("y").get(0, 0), 1.0);
}

// Versions relative to the one this build reads (from omle.proto's header), so
// a format bump needs no edit here. This MAJOR at the same or an older MINOR,
// back to the oldest readable one (0.6, which renumbered fields), is read; a
// newer MINOR warns; an older MINOR than that, or another MAJOR, is refused.
static std::string fmt_version(int major, int minor, int patch) {
  return std::to_string(major) + "." + std::to_string(minor) + "." +
         std::to_string(patch);
}
static constexpr int kOldestMinor = 6;  // graph_loader.cpp's kOldestFormatMinor
static const std::string kCurrent = OMLE_FORMAT_VERSION;
static const std::string kCurrentLaterPatch =
    fmt_version(OMLE_FORMAT_VERSION_MAJOR, OMLE_FORMAT_VERSION_MINOR, 7);
static const std::string kCurrentShort =
    std::to_string(OMLE_FORMAT_VERSION_MAJOR) + "." +
    std::to_string(OMLE_FORMAT_VERSION_MINOR);
static const std::string kNewerMinor =
    fmt_version(OMLE_FORMAT_VERSION_MAJOR, OMLE_FORMAT_VERSION_MINOR + 1, 0);
static const std::string kNewerMajor =
    fmt_version(OMLE_FORMAT_VERSION_MAJOR + 1, 0, 0);

TEST(FormatVersion, CppAndCApisReportTheProtoVersion) {
  EXPECT_EQ(std::string(omle::rt::format_version()), kCurrent);
  EXPECT_EQ(std::string(omle_format_version()), kCurrent);
}

// The older MINORs of this MAJOR that are read (back to the oldest readable
// one), and those that are not.
static std::vector<std::string> older_minors(bool readable) {
  std::vector<std::string> v;
  for (int m = 0; m < OMLE_FORMAT_VERSION_MINOR; ++m)
    if ((m >= kOldestMinor) == readable) {
      v.push_back(fmt_version(OMLE_FORMAT_VERSION_MAJOR, m, 0));
      v.push_back(fmt_version(OMLE_FORMAT_VERSION_MAJOR, m, 3));
    }
  return v;
}

TEST(FormatVersion, SupportedVersionLoadsWithoutWarnings) {
  std::vector<std::string> supported = {kCurrent, kCurrentLaterPatch,
                                        kCurrentShort, std::string()};
  for (const auto& v : older_minors(true)) supported.push_back(v);
  for (const std::string& v : supported) {
    P::OMLEModel proto;
    if (!v.empty()) proto.mutable_metadata()->set_format_version(v);
    add_version_stump(proto);
    auto m = load_proto(proto);
    ASSERT_TRUE(m.ok()) << v << ": " << m.status().message();
    EXPECT_TRUE(m.value()->warnings().empty())
        << "version " << v << " should not warn: "
        << (m.value()->warnings().empty() ? "" : m.value()->warnings()[0]);
  }
}

TEST(FormatVersion, OlderThanTheOldestOrAnotherMajorIsRefused) {
  // Its fields may be numbered differently: the model is refused,
  // verification cases or not, and the error names its version.
  std::vector<std::string> others = older_minors(false);
  others.push_back(kNewerMajor);
  ASSERT_FALSE(others.empty());
  for (const std::string& v : others) {
    for (const bool verified : {false, true}) {
      P::OMLEModel proto;
      proto.mutable_metadata()->set_format_version(v);
      add_version_stump(proto);
      if (verified) add_version_verification(proto, -1.0f);
      auto m = load_proto(proto);
      ASSERT_FALSE(m.ok()) << v << " must be refused";
      const std::string msg = m.status().message();
      EXPECT_NE(msg.find(v), std::string::npos) << msg;
      EXPECT_NE(msg.find(kCurrentShort + ".x"), std::string::npos) << msg;
    }
  }
}

TEST(FormatVersion, PassingVerificationSilencesANewerMinor) {
  // The model proves itself, so the declared version stops mattering.
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(kNewerMinor);
  add_version_stump(proto);
  add_version_verification(proto, -1.0f);  // f0=1.0 ≥ 0.5 → right leaf
  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << kNewerMinor << ": " << m.status().message();
  EXPECT_TRUE(m.value()->warnings().empty())
      << "a verified model should load silently, but " << kNewerMinor
      << " warned";
}

TEST(FormatVersion, NewerMinorWarnsWhenNothingProvesTheModel) {
  for (const std::string& v :
       {kNewerMinor, fmt_version(OMLE_FORMAT_VERSION_MAJOR,
                                 OMLE_FORMAT_VERSION_MINOR + 5, 2)}) {
    P::OMLEModel proto;
    proto.mutable_metadata()->set_format_version(v);
    add_version_stump(proto);  // no verification cases
    auto m = load_proto(proto);
    ASSERT_TRUE(m.ok()) << v << " should load: " << m.status().message();
    ASSERT_EQ(m.value()->warnings().size(), 1u)
        << "expected one warning for " << v;
    const std::string& w = m.value()->warnings()[0];
    EXPECT_NE(w.find(v), std::string::npos)
        << "warning should name the version: " << w;
    EXPECT_NE(w.find("verification"), std::string::npos)
        << "warning should say why the version had to be trusted: " << w;
  }
}

TEST(FormatVersion, MalformedVersionWarnsRatherThanRefusing) {
  for (const char* v : {"abc", "0.1.x", "0..1", "0.1.", ".1", "0.1.2.3"}) {
    P::OMLEModel proto;
    proto.mutable_metadata()->set_format_version(v);
    add_version_stump(proto);
    auto m = load_proto(proto);
    ASSERT_TRUE(m.ok()) << v << " should load: " << m.status().message();
    EXPECT_EQ(m.value()->warnings().size(), 1u)
        << "expected a warning for '" << v << "'";
  }
}

TEST(FormatVersion, FailingVerificationNamesTheVersionAsLikelyCause) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(kNewerMinor);
  add_version_stump(proto);
  add_version_verification(proto, 1.0f);  // wrong leaf on purpose

  auto m = load_proto(proto);
  ASSERT_FALSE(m.ok()) << "a failing verification case must still be fatal";
  const std::string msg = m.status().message();
  EXPECT_NE(msg.find("mismatch"), std::string::npos) << msg;
  EXPECT_NE(msg.find(kNewerMinor), std::string::npos)
      << "the version should be offered as the likely cause: " << msg;
}

TEST(FormatVersion,
     FailingVerificationOnASupportedVersionKeepsThePlainMessage) {
  P::OMLEModel proto;
  proto.mutable_metadata()->set_format_version(kCurrent);
  add_version_stump(proto);
  add_version_verification(proto, 1.0f);  // wrong leaf

  auto m = load_proto(proto);
  ASSERT_FALSE(m.ok());
  // No version to blame, so no speculation about one.
  EXPECT_EQ(m.status().message().find("likely cause"), std::string::npos)
      << m.status().message();
}

// ---- Category tables: validated at load ---------------------------------
//
// OrdinalEncoder, TargetEncoder and OneHotEncoder index their lookup tables by
// bounds the model file supplies. A table that disagrees with itself or with
// the node's inputs used to be read past its end at predict time — omle-convert
// once emitted a category_encoders node with three per-column inputs and
// tables for two, and the runtime segfaulted. Such a model is now refused at
// load, naming the node.

namespace {

struct EncoderTables {
  std::vector<std::string> categories;
  std::vector<int64_t> offsets;        // empty: no category_offsets
  std::vector<double> encoded_values;  // empty: no encoded_values
  std::vector<double> default_values;  // empty: no default_values
};

void add_string_entry(P::OMLEModel& proto, const std::string& id,
                      const std::vector<std::string>& v) {
  auto* t = proto.add_tensor_entries();
  t->set_id(id);
  auto* d = t->mutable_dense();
  d->set_name(id);
  d->mutable_type()->set_dtype(P::STRING);
  d->mutable_type()->add_shape(static_cast<int64_t>(v.size()));
  for (const auto& s : v) d->mutable_string_data()->add_values(s);
}

void add_int64_entry(P::OMLEModel& proto, const std::string& id,
                     const std::vector<int64_t>& v) {
  auto* t = proto.add_tensor_entries();
  t->set_id(id);
  auto* d = t->mutable_dense();
  d->set_name(id);
  d->mutable_type()->set_dtype(P::INT64);
  d->mutable_type()->add_shape(static_cast<int64_t>(v.size()));
  for (auto x : v) d->mutable_int64_data()->add_values(x);
}

void add_f64_vec_entry(P::OMLEModel& proto, const std::string& id,
                       const std::vector<double>& v) {
  auto* t = proto.add_tensor_entries();
  t->set_id(id);
  auto* d = t->mutable_dense();
  d->set_name(id);
  d->mutable_type()->set_dtype(P::FLOAT64);
  d->mutable_type()->add_shape(static_cast<int64_t>(v.size()));
  for (auto x : v) d->mutable_float64_data()->add_values(x);
}

void ref_attr(P::Node* node, const std::string& name, const std::string& id) {
  auto* a = node->add_attributes();
  a->set_name(name);
  a->mutable_tensor_ref()->set_id(id);
}

// One per-column encoder node over inputs c0..c{n_inputs-1}, output "y".
std::string encoder_model(const std::string& op, int n_inputs,
                          const EncoderTables& t) {
  P::OMLEModel proto;
  std::vector<std::string> ins;
  for (int i = 0; i < n_inputs; ++i) {
    ins.push_back("c" + std::to_string(i));
    proto.add_inputs()->set_name(ins.back());
  }
  proto.add_outputs()->set_name("y");
  auto* node = add_op_node(proto, "omle.feature", op, ins, {"y"});
  node->set_name("enc");
  add_string_entry(proto, "cats", t.categories);
  ref_attr(node, "categories", "cats");
  if (!t.offsets.empty()) {
    add_int64_entry(proto, "offs", t.offsets);
    ref_attr(node, "category_offsets", "offs");
  }
  if (!t.encoded_values.empty()) {
    add_f64_vec_entry(proto, "vals", t.encoded_values);
    ref_attr(node, "encoded_values", "vals");
  }
  if (!t.default_values.empty()) {
    add_f64_vec_entry(proto, "defs", t.default_values);
    ref_attr(node, "default_values", "defs");
  }
  std::string bytes;
  EXPECT_TRUE(proto.SerializeToString(&bytes));
  return bytes;
}

// Two features: {a, b} and {x, y, z}, with a value per category.
EncoderTables two_feature_tables() {
  return {{"a", "b", "x", "y", "z"},
          {0, 2, 5},
          {1.0, 2.0, 10.0, 20.0, 30.0},
          {-1.0, -2.0}};
}

void expect_load_error(const std::string& bytes, const std::string& fragment) {
  auto m = Model::load(bytes.data(), bytes.size());
  ASSERT_FALSE(m.ok()) << "expected the load to fail with: " << fragment;
  EXPECT_NE(m.status().message().find("'enc'"), std::string::npos)
      << m.status().message();
  EXPECT_NE(m.status().message().find(fragment), std::string::npos)
      << m.status().message();
}

}  // namespace

TEST(CategoryTables, ConsistentPerColumnEncoderLoadsAndEncodes) {
  for (const char* op : {"OrdinalEncoder", "TargetEncoder"}) {
    SCOPED_TRACE(op);
    auto bytes = encoder_model(op, 2, two_feature_tables());
    auto m = Model::load(bytes.data(), bytes.size());
    ASSERT_TRUE(m.ok()) << m.status().message();
    auto res = m.value()->predict({{"c0", Tensor::strings(2, 1, {"b", "zz"})},
                                   {"c1", Tensor::strings(2, 1, {"z", "x"})}});
    ASSERT_TRUE(res.ok()) << res.status().message();
    const Tensor& y = res.value().begin()->second;
    EXPECT_DOUBLE_EQ(y.get(0, 0), 2.0);   // b
    EXPECT_DOUBLE_EQ(y.get(0, 1), 30.0);  // z
    EXPECT_DOUBLE_EQ(y.get(1, 0), -1.0);  // unseen → feature 0 default
    EXPECT_DOUBLE_EQ(y.get(1, 1), 10.0);  // x
  }
}

// A multiclass target: K = 2 values per category and per feature default.
TEST(CategoryTables, MulticlassTargetEncoderLoadsAndEncodesKColumnsPerFeature) {
  EncoderTables t{{"a", "b", "x", "y", "z"},
                  {0, 2, 5},
                  {.1, .9, .2, .8, .3, .7, .4, .6, .5, .5},
                  {-1, -2, -3, -4}};
  auto bytes = encoder_model("TargetEncoder", 2, t);
  P::OMLEModel proto;
  ASSERT_TRUE(proto.ParseFromString(bytes));
  auto* kind = proto.mutable_nodes(0)->add_attributes();
  kind->set_name("target_kind");
  kind->set_s("multiclass");
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size());
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto res = m.value()->predict({{"c0", Tensor::strings(2, 1, {"b", "zz"})},
                                 {"c1", Tensor::strings(2, 1, {"z", "x"})}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  const Tensor& y = res.value().begin()->second;
  ASSERT_EQ(y.n_cols, 4);
  EXPECT_DOUBLE_EQ(y.get(0, 0), .2);  // b
  EXPECT_DOUBLE_EQ(y.get(0, 1), .8);
  EXPECT_DOUBLE_EQ(y.get(0, 2), .5);  // z
  EXPECT_DOUBLE_EQ(y.get(0, 3), .5);
  EXPECT_DOUBLE_EQ(y.get(1, 0), -1);  // unseen: feature 0's defaults
  EXPECT_DOUBLE_EQ(y.get(1, 1), -2);
  EXPECT_DOUBLE_EQ(y.get(1, 2), .3);  // x
  EXPECT_DOUBLE_EQ(y.get(1, 3), .7);
}

TEST(CategoryTables, MulticlassTargetEncoderWithAShortTableIsRejected) {
  EncoderTables t{
      {"a", "b", "x", "y", "z"}, {0, 2, 5}, {.1, .9, .2}, {-1, -2, -3, -4}};
  auto bytes = encoder_model("TargetEncoder", 2, t);
  P::OMLEModel proto;
  ASSERT_TRUE(proto.ParseFromString(bytes));
  auto* kind = proto.mutable_nodes(0)->add_attributes();
  kind->set_name("target_kind");
  kind->set_s("multiclass");
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  expect_load_error(bytes, "encoded_values has 3 entries");
}

TEST(CategoryTables, MoreInputsThanFeaturesIsRejected) {
  // The omle-convert bug: every DataFrame column fed in, tables for two.
  for (const char* op : {"OrdinalEncoder", "TargetEncoder", "OneHotEncoder"}) {
    SCOPED_TRACE(op);
    auto t = two_feature_tables();
    if (std::string(op) == "OneHotEncoder")
      t.encoded_values.clear(), t.default_values.clear();
    expect_load_error(encoder_model(op, 3, t),
                      "has 3 inputs but its tables cover only 2 columns");
  }
}

// The OneHotEncoder fast path: several inputs give one output, their logical
// columns in order -- one per [N] input, every column of an [N, D] input. A
// null matches no category.
TEST(CategoryTables, OneHotEncoderReadsAColumnBesideAMatrix) {
  EncoderTables t{{"a", "b", "x", "y", "p", "q"}, {0, 2, 4, 6}, {}, {}};
  const auto bytes = encoder_model("OneHotEncoder", 2, t);
  auto m = Model::load(bytes.data(), bytes.size());
  ASSERT_TRUE(m.ok()) << m.status().message();
  Tensor c0 = Tensor::strings(2, 1, {"b", ""});
  c0.set_str_null(1, 0);
  Tensor c1 = Tensor::strings(2, 2, {"y", "p", "x", "q"});
  auto res = m.value()->predict({{"c0", c0}, {"c1", c1}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  const Tensor& y = res.value().at("y");
  ASSERT_EQ(y.n_cols, 6);
  const float want[2][6] = {{0, 1, 0, 1, 1, 0}, {0, 0, 1, 0, 0, 1}};
  for (int r = 0; r < 2; ++r)
    for (int k = 0; k < 6; ++k) EXPECT_FLOAT_EQ(y.get(r, k), want[r][k]);
}

TEST(CategoryTables, OffsetsMustCoverTheCategories) {
  auto t = two_feature_tables();
  t.offsets = {0, 2, 7};  // past the 5 categories
  expect_load_error(encoder_model("OrdinalEncoder", 2, t),
                    "category_offsets ends at 7 but categories has 5 entries");
}

TEST(CategoryTables, OffsetsMustStartAtZeroAndNotDecrease) {
  auto t = two_feature_tables();
  t.offsets = {1, 2, 5};
  expect_load_error(encoder_model("TargetEncoder", 2, t),
                    "category_offsets must start at 0");
  t.offsets = {0, 4, 3, 5};
  t.default_values = {0.0, 0.0, 0.0};
  expect_load_error(encoder_model("OrdinalEncoder", 3, t),
                    "category_offsets decreases at position 2");
}

TEST(CategoryTables, EncodedValuesNeedOneEntryPerCategory) {
  auto t = two_feature_tables();
  t.encoded_values.pop_back();
  expect_load_error(encoder_model("TargetEncoder", 2, t),
                    "encoded_values has 4 entries but categories has 5");
}

TEST(CategoryTables, DefaultValuesNeedOneEntryPerFeature) {
  auto t = two_feature_tables();
  t.default_values = {0.0};
  expect_load_error(encoder_model("OrdinalEncoder", 2, t),
                    "default_values has 1 entries but category_offsets "
                    "describes 2 features");
}

TEST(CategoryTables, MixedStringAndNumericColumnsFailInsteadOfCrashing) {
  // Tables are consistent, so the load succeeds; the second input is numeric
  // while the first is a string. Each encoder used to call str_at() on it.
  for (const char* op : {"OrdinalEncoder", "TargetEncoder"}) {
    SCOPED_TRACE(op);
    auto bytes = encoder_model(op, 2, two_feature_tables());
    auto m = Model::load(bytes.data(), bytes.size());
    ASSERT_TRUE(m.ok()) << m.status().message();
    auto res = m.value()->predict({{"c0", Tensor::strings(1, 1, {"a"})},
                                   {"c1", Tensor::from_floats(1, 1, {0.5f})}});
    ASSERT_FALSE(res.ok());
    EXPECT_NE(res.status().message().find("all be strings or all numeric"),
              std::string::npos)
        << res.status().message();
  }
}

// ---- Missing values in batch prediction ----------------------------------
//
// The batch kernels for all-< / all-<= forests compare without a NaN check, so
// a NaN fails every comparison and goes right. They were used whatever the
// trees' default children said, so a model sending missing values left — as
// XGBoost learns per split and CatBoost does under nan_mode=Min — predicted
// correctly one row at a time and wrongly in a batch.

namespace {

std::string stump_model_default_left(P::Tree::SplitOp op, int n_out) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("x");
  proto.add_outputs()->set_name("score");
  auto* node = proto.add_nodes();
  node->set_domain("omle.ml");
  node->set_op("TreeEnsemble");
  node->add_inputs()->mutable_name()->set_value("x");
  node->add_outputs()->set_name("score");
  auto* te = node->mutable_tree_ensemble();
  te->set_aggregation(P::TreeEnsemble::SUM);
  te->set_post_transform(P::IDENTITY);
  for (int k = 0; k < 2 * n_out; ++k) {
    P::Tree t = make_stump(0, 0.5f, 1.0f + k, -1.0f - k);
    t.set_split_op(0, op);
    t.set_default_child(0, 1);  // missing → left leaf
    *te->add_trees() = t;
    if (n_out > 1) te->add_tree_group(k % n_out);
  }
  std::string bytes;
  EXPECT_TRUE(proto.SerializeToString(&bytes));
  return bytes;
}

}  // namespace

TEST(MissingValues, BatchFollowsDefaultChild) {
  const float kNaNf = std::numeric_limits<float>::quiet_NaN();
  for (auto op : {P::Tree::LESS_THAN, P::Tree::LESS_OR_EQUAL}) {
    for (int n_out : {1, 2}) {
      SCOPED_TRACE(std::string(op == P::Tree::LESS_THAN ? "<" : "<=") +
                   " outputs=" + std::to_string(n_out));
      auto bytes = stump_model_default_left(op, n_out);
      auto m = Model::load(bytes.data(), bytes.size()).value();
      // 20 rows: enough for the 8-wide block kernels, NaN every third row.
      std::vector<float> x(20);
      for (int i = 0; i < 20; ++i)
        x[i] = (i % 3 == 0) ? kNaNf : (i % 2 ? 0.0f : 1.0f);
      auto batch = m->predict({{"x", Tensor::from_floats(20, 1, x)}}).value();
      const Tensor& b = batch.begin()->second;
      for (int i = 0; i < 20; ++i) {
        auto one =
            m->predict({{"x", Tensor::from_floats(1, 1, {x[i]})}}).value();
        const Tensor& o = one.begin()->second;
        for (int c = 0; c < b.n_cols; ++c)
          EXPECT_FLOAT_EQ(b.get(i, c), o.get(0, c))
              << "row " << i << " col " << c;
        if (std::isnan(x[i]))  // left leaf of every tree: positive scores
          EXPECT_GT(b.get(i, 0), 0.0) << "row " << i;
      }
    }
  }
}

// A walk from the root must end at a leaf. A missing value that leads back to
// the root (a converter once wrote default_child = 0 for every branch) looped
// forever on a NaN; a child index out of range read out of bounds. Both are
// refused at load time.
TEST(MissingValues, TreeWalkThatNeverEndsIsRefused) {
  for (int bad_child : {0, 7, -2}) {
    SCOPED_TRACE("default_child = " + std::to_string(bad_child));
    P::OMLEModel proto;
    proto.add_inputs()->set_name("x");
    proto.add_outputs()->set_name("score");
    auto* node = proto.add_nodes();
    node->set_domain("omle.ml");
    node->set_op("TreeEnsemble");
    node->add_inputs()->mutable_name()->set_value("x");
    node->add_outputs()->set_name("score");
    auto* te = node->mutable_tree_ensemble();
    te->set_aggregation(P::TreeEnsemble::SUM);
    te->set_post_transform(P::IDENTITY);
    P::Tree t = make_stump(0, 0.5f, 1.0f, -1.0f);
    t.set_default_child(0, bad_child);
    *te->add_trees() = t;
    std::string bytes;
    ASSERT_TRUE(proto.SerializeToString(&bytes));
    auto m = Model::load(bytes.data(), bytes.size());
    ASSERT_FALSE(m.ok());
    EXPECT_NE(m.status().message().find("TreeEnsemble"), std::string::npos)
        << m.status().message();
  }
}

// ---- Float32 thresholds with float64 leaves -------------------------------
//
// An ensemble runs at the width of its widest tensor, so float64 leaves make
// it compare in double. Float32 thresholds mean the training framework
// (CatBoost) compared features in float32: a float64 value just above the
// threshold rounds onto it and must go left. Float64 thresholds (sklearn,
// LightGBM, Spark) mean a double comparison, and the same value goes right.

namespace {

std::string stump_with_widths(bool f64_threshold) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("x");
  proto.add_outputs()->set_name("score");
  auto* node = proto.add_nodes();
  node->set_domain("omle.ml");
  node->set_op("TreeEnsemble");
  node->add_inputs()->mutable_name()->set_value("x");
  node->add_outputs()->set_name("score");
  auto* te = node->mutable_tree_ensemble();
  te->set_aggregation(P::TreeEnsemble::SUM);
  te->set_post_transform(P::IDENTITY);
  P::Tree t = make_stump(0, 0.1f, 1.0f, -1.0f);
  t.set_split_op(0, P::Tree::LESS_OR_EQUAL);
  auto* th = t.mutable_split_threshold()->mutable_tensor();
  if (f64_threshold) {
    th->clear_float32_data();
    for (double v : {static_cast<double>(0.1f), 0.0, 0.0})
      th->mutable_float64_data()->add_values(v);
  }
  auto* lv = t.mutable_leaf_value()->mutable_tensor();
  lv->clear_float32_data();
  for (double v : {0.0, 1.0, -1.0}) lv->mutable_float64_data()->add_values(v);
  *te->add_trees() = t;
  std::string bytes;
  EXPECT_TRUE(proto.SerializeToString(&bytes));
  return bytes;
}

}  // namespace

TEST(FeaturePrecision, Float32ThresholdsRoundFloat64Features) {
  const double thr = static_cast<double>(0.1f);
  const double above =
      thr + (static_cast<double>(std::nextafter(0.1f, 1.0f)) - thr) * 0.25;
  ASSERT_GT(above, thr);
  ASSERT_EQ(static_cast<float>(above), 0.1f);  // rounds onto the threshold

  for (bool f64_threshold : {false, true}) {
    SCOPED_TRACE(f64_threshold ? "float64 thresholds" : "float32 thresholds");
    auto bytes = stump_with_widths(f64_threshold);
    auto m = Model::load(bytes.data(), bytes.size()).value();
    // A batch of two, so the batch kernels run too, plus a single row.
    for (int rows : {1, 2}) {
      Tensor x = Tensor::dense(DataType::Float64, rows, 1);
      for (int r = 0; r < rows; ++r) x.f64_at(r, 0) = above;
      auto res = m->predict({{"x", std::move(x)}});
      ASSERT_TRUE(res.ok()) << res.status().message();
      const Tensor& y = res.value().begin()->second;
      for (int r = 0; r < rows; ++r)
        EXPECT_EQ(y.get(r, 0), f64_threshold ? -1.0 : 1.0) << "rows=" << rows;
    }
  }
}

// ---- Zero-row batches ------------------------------------------------------
//
// A batch with no rows used to come back with no outputs at all, so callers
// asking for one failed ("output not found", an IndexError in the Python
// wrapper). It now returns every requested output with zero rows.

TEST(ZeroRows, PredictAndSessionReturnEmptyOutputs) {
  P::OMLEModel proto;
  proto.add_inputs()->set_name("f0");
  auto* out = proto.add_outputs();
  out->set_name("score");
  out->mutable_type()->set_dtype(P::FLOAT64);
  out->mutable_type()->add_shape(-1);
  out->mutable_type()->add_shape(1);
  add_te_node(proto, {"f0"}, "score", {{0, 0.5f, 2.0f, -2.0f}});
  std::string bytes;
  ASSERT_TRUE(proto.SerializeToString(&bytes));
  auto m = Model::load(bytes.data(), bytes.size()).value();

  auto res = m->predict({{"f0", Tensor::from_floats(0, 1, {})}});
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().count("score"), 1u);
  const Tensor& y = res.value().at("score");
  EXPECT_EQ(y.n_rows, 0);
  EXPECT_EQ(y.n_cols, 1);
  EXPECT_EQ(y.dtype, DataType::Float64);

  auto s = m->create_session();
  ASSERT_TRUE(s->run_with_inputs({{"f0", Tensor::from_floats(0, 1, {})}}).ok());
  auto got = s->get_output("score");
  ASSERT_TRUE(got.ok()) << got.status().message();
  EXPECT_EQ(got.value().n_rows, 0);
}

// -----------------------------------------------------------------------
// Field references (format 0.7): NameRef.field reads one named column of
// an [N, D] value, with no TakeSlots node.
// -----------------------------------------------------------------------

namespace {

void add_f64_input(P::OMLEModel& proto, const std::string& name, int width) {
  auto* in = proto.add_inputs();
  in->set_name(name);
  in->mutable_type()->set_dtype(P::FLOAT64);
  in->mutable_type()->add_shape(-1);
  if (width > 0) in->mutable_type()->add_shape(width);
}

// Concat of a, b, c into "m" [N, 3], its columns named a_i, b_i, c_i.
P::OMLEModel three_column_model() {
  P::OMLEModel proto;
  for (const char* n : {"a", "b", "c"}) add_f64_input(proto, n, 0);
  auto* cat = add_op_node(proto, "omle.core", "Concat", {"a", "b", "c"}, {});
  auto* m = cat->add_outputs();
  m->set_name("m");
  m->mutable_type()->set_dtype(P::FLOAT64);
  m->mutable_type()->add_shape(-1);
  m->mutable_type()->add_shape(3);
  for (const char* f : {"a_i", "b_i", "c_i"}) m->add_field_names(f);
  return proto;
}

void field_input(P::Node* node, const std::string& value,
                 const std::string& field) {
  auto* ref = node->add_inputs()->mutable_name();
  ref->set_value(value);
  ref->set_field(field);
}

P::Expression field_ref(const std::string& value, const std::string& field) {
  P::Expression e;
  e.mutable_ref()->set_value(value);
  e.mutable_ref()->set_field(field);
  return e;
}

std::unordered_map<std::string, Tensor> abc_inputs() {
  return {{"a", Tensor::from_doubles(2, 1, {1.0, 2.0})},
          {"b", Tensor::from_doubles(2, 1, {10.0, 20.0})},
          {"c", Tensor::from_doubles(2, 1, {100.5, 200.25})}};
}

}  // namespace

TEST(FieldReference, DeriveReadsNamedColumnsOfAMatrix) {
  P::OMLEModel proto = three_column_model();
  proto.add_outputs()->set_name("d");
  auto* derive = proto.add_nodes();
  derive->set_domain("omle.core");
  derive->set_op("Derive");
  field_input(derive, "m", "c_i");
  field_input(derive, "m", "b_i");
  derive->add_outputs()->set_name("d");
  auto* expr = derive->add_attributes();
  expr->set_name("expr");
  auto* apply = expr->mutable_expr()->mutable_apply();
  apply->set_function("sub");
  *apply->add_arguments() = field_ref("m", "c_i");
  *apply->add_arguments() = field_ref("m", "b_i");

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto s = m.value()->create_session();
  ASSERT_TRUE(s->run_with_inputs(abc_inputs()).ok());
  auto d = s->get_output("d");
  ASSERT_TRUE(d.ok()) << d.status().message();
  EXPECT_EQ(d.value().dtype, DataType::Float64);
  EXPECT_EQ(d.value().n_cols, 1);
  EXPECT_DOUBLE_EQ(d.value().get(0, 0), 90.5);
  EXPECT_DOUBLE_EQ(d.value().get(1, 0), 180.25);
}

TEST(FieldReference, ReadsAMatrixInputsFeatureAndKeepsItsDtype) {
  P::OMLEModel proto;
  add_f64_input(proto, "X", 2);
  for (int k = 0; k < 2; ++k) {
    auto* f = proto.mutable_inputs(0)->add_features();
    f->set_name(k == 0 ? "age" : "income");
    f->set_index(k);
  }
  proto.add_outputs()->set_name("y");
  auto* id = proto.add_nodes();
  id->set_domain("omle.core");
  id->set_op("Identity");
  field_input(id, "X", "income");
  id->add_outputs()->set_name("y");

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto s = m.value()->create_session();
  ASSERT_TRUE(
      s->run_with_inputs({{"X", Tensor::from_doubles(2, 2, {1, 0.1, 2, 0.2})}})
          .ok());
  auto y = s->get_output("y");
  ASSERT_TRUE(y.ok()) << y.status().message();
  EXPECT_EQ(y.value().dtype, DataType::Float64);
  EXPECT_EQ(y.value().n_cols, 1);
  EXPECT_DOUBLE_EQ(y.value().get(0, 0), 0.1);
  EXPECT_DOUBLE_EQ(y.value().get(1, 0), 0.2);
}

TEST(FieldReference, CompositeInheritsTheWholeValueAndReadsAField) {
  P::OMLEModel proto = three_column_model();
  proto.add_outputs()->set_name("y");
  auto* comp = proto.add_nodes();
  comp->set_name("stage");
  comp->add_inputs()->mutable_name()->set_value("m");
  comp->add_outputs()->set_name("y");
  auto* inner = comp->mutable_composite()->add_nodes();
  inner->set_domain("omle.core");
  inner->set_op("Identity");
  field_input(inner, "m", "b_i");
  inner->add_outputs()->set_name("y");

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto s = m.value()->create_session();
  ASSERT_TRUE(s->run_with_inputs(abc_inputs()).ok());
  auto y = s->get_output("y");
  ASSERT_TRUE(y.ok()) << y.status().message();
  EXPECT_DOUBLE_EQ(y.value().get(0, 0), 10.0);
  EXPECT_DOUBLE_EQ(y.value().get(1, 0), 20.0);
}

TEST(FieldReference, TakeSlotsNamesAreItsInputsColumnNames) {
  P::OMLEModel proto = three_column_model();
  proto.add_outputs()->set_name("y");
  auto* take = add_op_node(proto, "omle.core", "TakeSlots", {"m"}, {"y"});
  auto* names = take->add_attributes();
  names->set_name("names");
  names->mutable_strings()->add_values("c_i");
  names->mutable_strings()->add_values("a_i");

  auto m = load_proto(proto);
  ASSERT_TRUE(m.ok()) << m.status().message();
  auto s = m.value()->create_session();
  ASSERT_TRUE(s->run_with_inputs(abc_inputs()).ok());
  auto y = s->get_output("y");
  ASSERT_TRUE(y.ok()) << y.status().message();
  ASSERT_EQ(y.value().n_cols, 2);
  EXPECT_DOUBLE_EQ(y.value().get(0, 0), 100.5);
  EXPECT_DOUBLE_EQ(y.value().get(0, 1), 1.0);
}

TEST(FieldReference, RefusesFieldsThatDoNotNameOneColumn) {
  auto with_identity = [](P::OMLEModel proto, const std::string& value,
                          const std::string& field) {
    proto.add_outputs()->set_name("y");
    auto* id = proto.add_nodes();
    id->set_domain("omle.core");
    id->set_op("Identity");
    field_input(id, value, field);
    id->add_outputs()->set_name("y");
    return proto;
  };
  // No column of that name.
  EXPECT_FALSE(load_proto(with_identity(three_column_model(), "m", "z")).ok());
  // An [N] value has no fields, even one named in field_names.
  EXPECT_FALSE(load_proto(with_identity(three_column_model(), "a", "a")).ok());
  // A name given to two columns.
  P::OMLEModel dup = three_column_model();
  dup.mutable_nodes(0)->mutable_outputs(0)->set_field_names(2, "b_i");
  EXPECT_FALSE(load_proto(with_identity(dup, "m", "b_i")).ok());
  // A composite's inputs are whole values.
  P::OMLEModel comp = three_column_model();
  comp.add_outputs()->set_name("y");
  auto* node = comp.add_nodes();
  node->set_name("stage");
  field_input(node, "m", "b_i");
  node->add_outputs()->set_name("y");
  auto* inner = node->mutable_composite()->add_nodes();
  inner->set_domain("omle.core");
  inner->set_op("Identity");
  inner->add_inputs()->mutable_name()->set_value("m");
  inner->add_outputs()->set_name("y");
  EXPECT_FALSE(load_proto(comp).ok());
}
