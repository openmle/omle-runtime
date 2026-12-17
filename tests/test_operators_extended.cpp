#include <clocale>

#include "op_test_fixture.h"

using namespace omle_test;

// =============================================================================
// omle.core
// =============================================================================

TEST_F(OpTest, ArgMax) {
  auto vs = make_vs();
  vs.put("x", Tf(3, 4, {1, 3, 2, 0, 5, 1, 4, 2, 0, 0, 0, 7}));
  exec_n(vs, 3, "omle.core", "ArgMax", {"x"}, {"y"});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 1);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);  // max=3 at col 1
  EXPECT_FLOAT_EQ(y.at(1, 0), 0.0f);  // max=5 at col 0
  EXPECT_FLOAT_EQ(y.at(2, 0), 3.0f);  // max=7 at col 3
}

TEST_F(OpTest, Cast_FloatPassthrough) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {1.7f, -2.3f, 0.0f}));
  exec_n(vs, 1, "omle.core", "Cast", {"x"}, {"y"},
         {{"output_dtype", astr("float32")}});
  const auto& y = vs.get("y");
  EXPECT_NEAR(y.at(0, 0), 1.7f, 1e-5f);
  EXPECT_NEAR(y.at(0, 1), -2.3f, 1e-5f);
}

TEST_F(OpTest, Cast_IntRounding) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {1.7f, -2.3f, 0.5f}));
  exec_n(vs, 1, "omle.core", "Cast", {"x"}, {"y"},
         {{"output_dtype", astr("int32")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 2.0f);   // round(1.7)
  EXPECT_FLOAT_EQ(y.at(0, 1), -2.0f);  // round(-2.3)
  EXPECT_FLOAT_EQ(y.at(0, 2), 1.0f);   // round(0.5)
}

TEST_F(OpTest, Reshape) {
  auto vs = make_vs();
  vs.put("x", Tf(2, 3, {1, 2, 3, 4, 5, 6}));
  exec_n(vs, 2, "omle.core", "Reshape", {"x"}, {"y"},
         {{"new_shape", aint({-1, 2})}});
  const auto& y = vs.get("y");
  EXPECT_EQ(y.n_rows, 3);
  EXPECT_EQ(y.n_cols, 2);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 1), 6.0f);
}

TEST_F(OpTest, Split) {
  auto vs = make_vs();
  vs.put("x", Tf(2, 4, {1, 2, 3, 4, 5, 6, 7, 8}));
  exec_n(vs, 2, "omle.core", "Split", {"x"}, {"a", "b"},
         {{"sections", aint({2, 2})}});
  const auto& a = vs.get("a");
  const auto& b = vs.get("b");
  ASSERT_EQ(a.n_cols, 2);
  ASSERT_EQ(b.n_cols, 2);
  EXPECT_FLOAT_EQ(a.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(a.at(0, 1), 2.0f);
  EXPECT_FLOAT_EQ(b.at(0, 0), 3.0f);
  EXPECT_FLOAT_EQ(b.at(0, 1), 4.0f);
  EXPECT_FLOAT_EQ(a.at(1, 0), 5.0f);
  EXPECT_FLOAT_EQ(b.at(1, 1), 8.0f);
}

TEST_F(OpTest, TakeSlots) {
  auto vs = make_vs();
  vs.put("a", Tf(2, 2, {1, 2, 3, 4}));
  vs.put("b", Tf(2, 2, {5, 6, 7, 8}));
  exec_n(vs, 2, "omle.core", "TakeSlots", {"a", "b"}, {"y"},
         {{"indices", aint({0, 2})}});  // col 0 from a, col 0 from b
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 5.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 3.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 7.0f);
}

TEST_F(OpTest, Select) {
  auto vs = make_vs();
  // sel: row 0 picks candidate 0, row 1 picks candidate 1
  vs.put("sel", Tf(2, 1, {0.0f, 1.0f}));
  vs.put("c0", Tf(2, 1, {10.0f, 10.0f}));
  vs.put("c1", Tf(2, 1, {20.0f, 20.0f}));
  exec_n(vs, 2, "omle.core", "Select", {"sel", "c0", "c1"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 10.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 20.0f);
}

TEST_F(OpTest, SparseToDense) {
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {1.0f, 2.0f, 3.0f, 4.0f}));
  exec_n(vs, 2, "omle.core", "SparseToDense", {"x"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 4.0f);
}

TEST_F(OpTest, Sum) {
  auto vs = make_vs();
  vs.put("a", Tf(2, 2, {1, 2, 3, 4}));
  vs.put("b", Tf(2, 2, {10, 20, 30, 40}));
  vs.put("c", Tf(2, 2, {100, 200, 300, 400}));
  exec_n(vs, 2, "omle.core", "Sum", {"a", "b", "c"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 111.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 222.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 333.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 444.0f);
}

TEST_F(OpTest, Average) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 2, {0.0f, 6.0f}));
  vs.put("b", Tf(1, 2, {6.0f, 0.0f}));
  exec_n(vs, 1, "omle.core", "Average", {"a", "b"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 3.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 3.0f);
}

TEST_F(OpTest, Min) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 2, {5.0f, 1.0f}));
  vs.put("b", Tf(1, 2, {3.0f, 7.0f}));
  vs.put("c", Tf(1, 2, {9.0f, 2.0f}));
  exec_n(vs, 1, "omle.core", "Min", {"a", "b", "c"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 3.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 1.0f);
}

TEST_F(OpTest, Max) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 2, {5.0f, 1.0f}));
  vs.put("b", Tf(1, 2, {3.0f, 7.0f}));
  vs.put("c", Tf(1, 2, {9.0f, 2.0f}));
  exec_n(vs, 1, "omle.core", "Max", {"a", "b", "c"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 9.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 7.0f);
}

TEST_F(OpTest, Median_Odd) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 1, {1.0f}));
  vs.put("b", Tf(1, 1, {5.0f}));
  vs.put("c", Tf(1, 1, {3.0f}));
  exec_n(vs, 1, "omle.core", "Median", {"a", "b", "c"}, {"y"});
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 3.0f);
}

TEST_F(OpTest, WeightedSum) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 1, {2.0f}));
  vs.put("b", Tf(1, 1, {3.0f}));
  exec_n(vs, 1, "omle.core", "WeightedSum", {"a", "b"}, {"y"},
         {{"weights", afloats({0.5, 2.0})}});
  // 0.5*2 + 2.0*3 = 1 + 6 = 7
  EXPECT_NEAR(vs.get("y").at(0, 0), 7.0f, 1e-5f);
}

TEST_F(OpTest, WeightedAverage) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 1, {0.0f}));
  vs.put("b", Tf(1, 1, {10.0f}));
  exec_n(vs, 1, "omle.core", "WeightedAverage", {"a", "b"}, {"y"},
         {{"weights", afloats({1.0, 3.0})}});
  // (1*0 + 3*10) / 4 = 7.5
  EXPECT_NEAR(vs.get("y").at(0, 0), 7.5f, 1e-5f);
}

TEST_F(OpTest, WeightedMedian) {
  // Values: 1,2,3 with weights 1,3,1 → weighted median = 2 (weight 3 > half of
  // 5)
  auto vs = make_vs();
  vs.put("a", Tf(1, 1, {1.0f}));
  vs.put("b", Tf(1, 1, {2.0f}));
  vs.put("c", Tf(1, 1, {3.0f}));
  exec_n(vs, 1, "omle.core", "WeightedMedian", {"a", "b", "c"}, {"y"},
         {{"weights", afloats({1.0, 3.0, 1.0})}});
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 2.0f);
}

TEST_F(OpTest, MajorityVote) {
  auto vs = make_vs();
  vs.put("v0", Tf(2, 1, {1.0f, 2.0f}));
  vs.put("v1", Tf(2, 1, {1.0f, 3.0f}));
  vs.put("v2", Tf(2, 1, {2.0f, 3.0f}));
  exec_n(vs, 2, "omle.core", "MajorityVote", {"v0", "v1", "v2"}, {"y"});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);  // 1,1,2 → 1 wins
  EXPECT_FLOAT_EQ(y.at(1, 0), 3.0f);  // 2,3,3 → 3 wins
}

TEST_F(OpTest, MajorityVoteTieGoesToTheSmallestLabel) {
  // Two voters disagreeing, in either order: scikit-learn's hard
  // VotingClassifier takes the smaller label (np.argmax of the counts).
  auto vs = make_vs();
  vs.put("v0", Tf(2, 1, {2.0f, 1.0f}));
  vs.put("v1", Tf(2, 1, {1.0f, 2.0f}));
  exec_n(vs, 2, "omle.core", "MajorityVote", {"v0", "v1"}, {"y"});
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(vs.get("y").at(1, 0), 1.0f);
  exec_n(vs, 2, "omle.core", "WeightedMajorityVote", {"v0", "v1"}, {"w"},
         {{"weights", afloats({0.5, 0.5})}});
  EXPECT_FLOAT_EQ(vs.get("w").at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(vs.get("w").at(1, 0), 1.0f);
}

TEST_F(OpTest, WeightedMajorityVote) {
  auto vs = make_vs();
  vs.put("v0", Tf(1, 1, {1.0f}));
  vs.put("v1", Tf(1, 1, {2.0f}));
  vs.put("v2", Tf(1, 1, {2.0f}));
  exec_n(vs, 1, "omle.core", "WeightedMajorityVote", {"v0", "v1", "v2"}, {"y"},
         {{"weights", afloats({10.0, 1.0, 1.0})}});
  // weight of class 1 = 10, class 2 = 2 → class 1 wins
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 1.0f);
}

TEST_F(OpTest, SoftVote) {
  auto vs = make_vs();
  vs.put("p0", Tf(1, 3, {0.6f, 0.3f, 0.1f}));
  vs.put("p1", Tf(1, 3, {0.2f, 0.5f, 0.3f}));
  exec_n(vs, 1, "omle.core", "SoftVote", {"p0", "p1"}, {"y"});
  // average: [0.4, 0.4, 0.2]
  EXPECT_NEAR(vs.get("y").at(0, 0), 0.4f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 1), 0.4f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 2), 0.2f, 1e-5f);
}

TEST_F(OpTest, SoftVote_Weighted) {
  auto vs = make_vs();
  vs.put("p0", Tf(1, 2, {1.0f, 0.0f}));
  vs.put("p1", Tf(1, 2, {0.0f, 1.0f}));
  exec_n(vs, 1, "omle.core", "SoftVote", {"p0", "p1"}, {"y"},
         {{"weights", afloats({3.0, 1.0})}});
  // (3*1+1*0)/4=0.75, (3*0+1*1)/4=0.25
  EXPECT_NEAR(vs.get("y").at(0, 0), 0.75f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 1), 0.25f, 1e-5f);
}

// =============================================================================
// omle.feature — scalers
// =============================================================================

TEST_F(OpTest, MinMaxScaler) {
  // data_min=[0,10], data_scale=[10,10] (data_max-data_min), feat_range=[0,1]
  put_const("dmin", 1, 2, {0.0f, 10.0f});
  put_const("dscale", 1, 2, {10.0f, 10.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {0.0f, 10.0f, 5.0f, 20.0f}));
  exec_n(vs, 2, "omle.feature", "MinMaxScaler", {"x"}, {"y"},
         {{"data_min", atensor("dmin")}, {"data_max", atensor("dscale")}});
  const auto& y = vs.get("y");
  EXPECT_NEAR(y.at(0, 0), 0.0f, 1e-5f);  // (0-0)/10
  EXPECT_NEAR(y.at(0, 1), 0.0f, 1e-5f);  // (10-10)/10
  EXPECT_NEAR(y.at(1, 0), 0.5f, 1e-5f);  // (5-0)/10
  EXPECT_NEAR(y.at(1, 1), 1.0f, 1e-5f);  // (20-10)/10
}

TEST_F(OpTest, MinMaxScaler_CustomRange) {
  put_const("dmin2", 1, 1, {0.0f});
  put_const("dscale2", 1, 1, {10.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {5.0f}));
  exec_n(vs, 1, "omle.feature", "MinMaxScaler", {"x"}, {"y"},
         {{"data_min", atensor("dmin2")},
          {"data_max", atensor("dscale2")},
          {"feature_range_min", aflt(-1.0)},
          {"feature_range_max", aflt(1.0)}});
  // (5-0)/10 * (1-(-1)) + (-1) = 0.5*2 - 1 = 0.0
  EXPECT_NEAR(vs.get("y").at(0, 0), 0.0f, 1e-5f);
}

TEST_F(OpTest, RobustScaler) {
  put_const("center", 1, 2, {5.0f, 0.0f});
  put_const("rscale", 1, 2, {2.0f, 4.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {7.0f, 8.0f, 3.0f, -4.0f}));
  exec_n(vs, 2, "omle.feature", "RobustScaler", {"x"}, {"y"},
         {{"center", atensor("center")}, {"scale", atensor("rscale")}});
  const auto& y = vs.get("y");
  EXPECT_NEAR(y.at(0, 0), 1.0f, 1e-5f);   // (7-5)/2
  EXPECT_NEAR(y.at(0, 1), 2.0f, 1e-5f);   // (8-0)/4
  EXPECT_NEAR(y.at(1, 0), -1.0f, 1e-5f);  // (3-5)/2
  EXPECT_NEAR(y.at(1, 1), -1.0f, 1e-5f);  // (-4-0)/4
}

TEST_F(OpTest, MaxAbsScaler) {
  put_const("mabs", 1, 2, {4.0f, 8.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 2, {2.0f, -4.0f}));
  exec_n(vs, 1, "omle.feature", "MaxAbsScaler", {"x"}, {"y"},
         {{"scale", atensor("mabs")}});
  const auto& y = vs.get("y");
  EXPECT_NEAR(y.at(0, 0), 0.5f, 1e-5f);   // 2/4
  EXPECT_NEAR(y.at(0, 1), -0.5f, 1e-5f);  // -4/8
}

TEST_F(OpTest, Normalizer_L1) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {1.0f, 2.0f, 3.0f}));
  exec_n(vs, 1, "omle.feature", "Normalizer", {"x"}, {"y"},
         {{"norm", astr("l1")}});
  // sum = 6; [1/6, 2/6, 3/6]
  EXPECT_NEAR(vs.get("y").at(0, 0), 1.0f / 6.0f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 1), 2.0f / 6.0f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 2), 3.0f / 6.0f, 1e-5f);
}

TEST_F(OpTest, Normalizer_Max) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {2.0f, 5.0f, 3.0f}));
  exec_n(vs, 1, "omle.feature", "Normalizer", {"x"}, {"y"},
         {{"norm", astr("max")}});
  // max = 5; [2/5, 5/5, 3/5]
  EXPECT_NEAR(vs.get("y").at(0, 0), 0.4f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 1), 1.0f, 1e-5f);
  EXPECT_NEAR(vs.get("y").at(0, 2), 0.6f, 1e-5f);
}

// =============================================================================
// omle.feature — transformers
// =============================================================================

TEST_F(OpTest, PowerTransformer_YeoJohnson_Positive) {
  // For x >= 0, lambda=2: ((x+1)^2 - 1) / 2
  put_const("pt_lam", 1, 1, {2.0f});
  put_const("pt_mean", 1, 1, {0.0f});
  put_const("pt_scale", 1, 1, {1.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {3.0f}));
  exec_n(vs, 1, "omle.feature", "PowerTransformer", {"x"}, {"y"},
         {{"lambdas", atensor("pt_lam")},
          {"mean", atensor("pt_mean")},
          {"scale", atensor("pt_scale")},
          {"method", astr("yeo_johnson")},
          {"standardize", abool(false)}});
  // ((3+1)^2 - 1)/2 = (16-1)/2 = 7.5
  EXPECT_NEAR(vs.get("y").at(0, 0), 7.5f, 1e-4f);
}

TEST_F(OpTest, PowerTransformer_BoxCox) {
  // For x>0, lambda=0: log(x)
  put_const("bc_lam", 1, 1, {0.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {std::exp(1.0f)}));
  exec_n(vs, 1, "omle.feature", "PowerTransformer", {"x"}, {"y"},
         {{"lambdas", atensor("bc_lam")},
          {"method", astr("box_cox")},
          {"standardize", abool(false)}});
  EXPECT_NEAR(vs.get("y").at(0, 0), 1.0f, 1e-4f);  // log(e) = 1
}

TEST_F(OpTest, QuantileTransformer_Uniform) {
  // Quantile levels: [0, 0.5, 1.0], references for 1 feature: [0, 5, 10]
  put_const("qt_q", 1, 3, {0.0f, 0.5f, 1.0f});
  put_const("qt_ref", 3, 1, {0.0f, 5.0f, 10.0f});  // [nq, nf] layout
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {0.0f, 5.0f, 10.0f}));
  exec_n(vs, 3, "omle.feature", "QuantileTransformer", {"x"}, {"y"},
         {{"quantiles", atensor("qt_q")}, {"references", atensor("qt_ref")}});
  EXPECT_NEAR(vs.get("y").at(0, 0), 0.0f, 1e-4f);
  EXPECT_NEAR(vs.get("y").at(1, 0), 0.5f, 1e-4f);
  EXPECT_NEAR(vs.get("y").at(2, 0), 1.0f, 1e-4f);
}

// Without powers: scikit-learn's terms in scikit-learn's order, the constant
// once. Expected values are sklearn's PolynomialFeatures on [2, 3, 5].
TEST_F(OpTest, PolynomialFeatures_ScikitLearnOrder) {
  struct Case {
    int min_degree, max_degree;
    bool include_bias, interaction_only;
    std::vector<float> expected;
  };
  const std::vector<Case> cases = {
      {0, 2, true, false, {1, 2, 3, 5, 4, 6, 10, 9, 15, 25}},  // min 0: one 1
      {1, 2, true, false, {1, 2, 3, 5, 4, 6, 10, 9, 15, 25}},
      {1,
       3,
       false,
       false,
       {2, 3, 5, 4, 6, 10, 9, 15, 25, 8, 12, 20, 18, 30, 50, 27, 45, 75, 125}},
      {2, 3, true, true, {1, 6, 10, 15, 30}},
      {2, 2, true, false, {1, 4, 6, 10, 9, 15, 25}},
  };
  for (const auto& c : cases) {
    auto vs = make_vs();
    vs.put("x", Tf(1, 3, {2.0f, 3.0f, 5.0f}));
    exec_n(vs, 1, "omle.feature", "PolynomialFeatures", {"x"}, {"y"},
           {{"min_degree", aint({c.min_degree})},
            {"max_degree", aint({c.max_degree})},
            {"include_bias", abool(c.include_bias)},
            {"interaction_only", abool(c.interaction_only)}});
    const auto& y = vs.get("y");
    ASSERT_EQ(y.n_cols, static_cast<int>(c.expected.size()));
    for (int k = 0; k < y.n_cols; ++k)
      EXPECT_FLOAT_EQ(y.at(0, k), c.expected[k]) << "column " << k;
  }
}

TEST_F(OpTest, Bucketizer) {
  auto vs = make_vs();
  vs.put("x", Tf(5, 1, {-1.0f, 0.0f, 1.5f, 3.0f, 5.0f}));
  exec_n(vs, 5, "omle.feature", "Bucketizer", {"x"}, {"y"},
         {{"boundaries", afloats({0.0, 2.0, 4.0})}});
  // boundaries: (-inf,0], (0,2], (2,4], (4,+inf) → buckets 0,1,2,3
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);  // -1  < 0
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);  // 0 not > 0 → bucket 1
  EXPECT_FLOAT_EQ(y.at(2, 0), 1.0f);  // 1.5 <= 2
  EXPECT_FLOAT_EQ(y.at(3, 0), 2.0f);  // 3 in (2,4]
  EXPECT_FLOAT_EQ(y.at(4, 0), 3.0f);  // 5 > 4
}

TEST_F(OpTest, Binarizer_PerColumnThresholds_OneOutput) {
  // Two columns into one [n, 2] output, each against its own threshold.
  put_const("bin_thr", 1, 2, {1.5f, 4.0f});
  auto vs = make_vs();
  vs.put("a", Tf(2, 1, {1.0f, 2.0f}));
  vs.put("b", Tf(2, 1, {4.0f, 5.0f}));
  exec_n(vs, 2, "omle.feature", "Binarizer", {"a", "b"}, {"y"},
         {{"thresholds", atensor("bin_thr")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);  // a=1 vs 1.5
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);  // a=2 vs 1.5
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);  // b=4 vs 4: not greater
  EXPECT_FLOAT_EQ(y.at(1, 1), 1.0f);  // b=5 vs 4
}

TEST_F(OpTest, Bucketizer_PerColumnInputs_OneOutput) {
  // Two columns, each with its own boundaries (offsets [0, 1, 3]), into one
  // [n, 2] output: column i is input i bucketed by its own boundaries.
  put_const("bk_offsets", 1, 3, {0.0f, 1.0f, 3.0f});
  auto vs = make_vs();
  vs.put("a", Tf(3, 1, {-1.0f, 0.5f, 9.0f}));
  vs.put("b", Tf(3, 1, {1.0f, 3.0f, 6.0f}));
  exec_n(vs, 3, "omle.feature", "Bucketizer", {"a", "b"}, {"y"},
         {{"boundaries", afloats({0.0, 2.0, 5.0})},
          {"boundary_offsets", atensor("bk_offsets")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);  // a=-1 < 0
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);  // a=0.5 >= 0
  EXPECT_FLOAT_EQ(y.at(2, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);  // b=1 < 2
  EXPECT_FLOAT_EQ(y.at(1, 1), 1.0f);  // b=3 in [2, 5)
  EXPECT_FLOAT_EQ(y.at(2, 1), 2.0f);  // b=6 >= 5
}

// =============================================================================
// omle.feature — imputers
// =============================================================================

TEST_F(OpTest, SimpleImputer_FillTensor) {
  put_const("stats", 1, 2, {99.0f, -1.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {1.0f, kNaN, kNaN, 5.0f}));
  exec_n(vs, 2, "omle.feature", "SimpleImputer", {"x"}, {"y"},
         {{"fill_tensor", atensor("stats")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), -1.0f);  // NaN → stats[1]
  EXPECT_FLOAT_EQ(y.at(1, 0), 99.0f);  // NaN → stats[0]
  EXPECT_FLOAT_EQ(y.at(1, 1), 5.0f);
}

TEST_F(OpTest, MissingIndicator_AllCols) {
  auto vs = make_vs();
  vs.put("x", Tf(2, 3, {1.0f, kNaN, 3.0f, kNaN, 2.0f, kNaN}));
  exec_n(vs, 2, "omle.feature", "MissingIndicator", {"x"}, {"y"});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 2), 1.0f);
}

TEST_F(OpTest, MissingIndicator_SelectedCols) {
  put_const("fi", 1, 2, {0.0f, 2.0f});  // indicate columns 0 and 2
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {kNaN, kNaN, 3.0f}));
  // Column 1 had no missing value when fitted; error_on_new off lets it pass.
  exec_n(vs, 1, "omle.feature", "MissingIndicator", {"x"}, {"y"},
         {{"feature_indices", atensor("fi")}, {"error_on_new", abool(false)}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);  // col 0 is NaN
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);  // col 2 is 3.0
}

TEST_F(OpTest, MissingIndicator_ErrorOnNew) {
  put_const("fi", 1, 1, {0.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 2, {1.0f, kNaN}));
  OperatorNode node;
  node.domain = "omle.feature";
  node.op = "MissingIndicator";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["feature_indices"] = atensor("fi");
  const auto st = node.execute(vs, 1);
  ASSERT_FALSE(st.ok());
  EXPECT_NE(st.message().find("error_on_new"), std::string::npos);
}

TEST_F(OpTest, MissingIndicator_All) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 3, {kNaN, 1.0f, kNaN}));
  exec_n(vs, 1, "omle.feature", "MissingIndicator", {"x"}, {"y"},
         {{"features_mode", astr("all")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 1.0f);
}

// =============================================================================
// omle.feature — encoders
// =============================================================================

TEST_F(OpTest, OrdinalEncoder_NumericCategories) {
  // categories: [10, 20, 30] → input 20 → ordinal 1
  put_const("oe_cats", 1, 3, {10.0f, 20.0f, 30.0f});
  put_const("oe_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {10.0f, 20.0f, 30.0f}));
  exec_n(vs, 3, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), 2.0f);
}

TEST_F(OpTest, OrdinalEncoder_StringInput) {
  // String tensor input: "dog" is at index 1 in ["cat","dog","fish"] → 1.0
  put_const_str("oe_cats", {"cat", "dog", "fish"});
  put_const("oe_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tstr(3, 1, {"cat", "dog", "fish"}));
  exec_n(vs, 3, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), 2.0f);
}

TEST_F(OpTest, OrdinalEncoder_StringInput_MultiFeature) {
  // 2 string features: cats_f0=["a","b"], cats_f1=["x","y","z"],
  // offsets=[0,2,5]
  put_const_str("oe_cats", {"a", "b", "x", "y", "z"});
  put_const("oe_offsets", 1, 3, {0.0f, 2.0f, 5.0f});
  auto vs = make_vs();
  vs.put("x", Tstr(2, 2, {"b", "z", "a", "x"}));
  exec_n(vs, 2, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  // f0: cats[0..2)=["a","b"], f1: cats[2..5)=["x","y","z"]
  // row0: f0="b"→1, f1="z"→2
  // row1: f0="a"→0, f1="x"→0
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 1.0f);  // "b" → 1
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 1), 2.0f);  // "z" → 2
  EXPECT_FLOAT_EQ(vs.get("y").at(1, 0), 0.0f);  // "a" → 0
  EXPECT_FLOAT_EQ(vs.get("y").at(1, 1), 0.0f);  // "x" → 0
}

TEST_F(OpTest, OrdinalEncoder_StringCategories) {
  // Numeric float input with string categories (non-numeric → NaN-encoded):
  // input 0/1/2 matches by ordinal index (NaN match path).
  put_const_str("oe_cats", {"cat", "dog", "fish"});
  put_const("oe_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {0.0f, 1.0f, 2.0f}));
  exec_n(vs, 3, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), 2.0f);
}

TEST_F(OpTest, OrdinalEncoder_MultiFeature) {
  // 2 features: cats_f0=[1,2], cats_f1=[10,20], offsets=[0,2,4]
  put_const("oe_cats", 1, 4, {1.0f, 2.0f, 10.0f, 20.0f});
  put_const("oe_offsets", 1, 3, {0.0f, 2.0f, 4.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {1.0f, 20.0f, 2.0f, 10.0f}));
  exec_n(vs, 2, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 0.0f);  // 1 → cat[0] in f0
  EXPECT_FLOAT_EQ(y.at(0, 1), 1.0f);  // 20 → cat[1] in f1
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);  // 2 → cat[1] in f0
  EXPECT_FLOAT_EQ(y.at(1, 1), 0.0f);  // 10 → cat[0] in f1
}

TEST_F(OpTest, OrdinalEncoder_PerColumnInputs_OneOutputEach) {
  // Two string columns, two outputs: ys[i] is column i, as the spec defines
  // ys. With unseen labels taking default_values (StringIndexer 'keep').
  put_const_str("oe_cats", {"a", "b", "x", "y", "z"});
  put_const("oe_offsets", 1, 3, {0.0f, 2.0f, 5.0f});
  put_const("oe_vals", 1, 5, {0.0f, 1.0f, 0.0f, 1.0f, 2.0f});
  put_const("oe_unseen", 1, 2, {2.0f, 3.0f});
  auto vs = make_vs();
  vs.put("s", Tstr(3, 1, {"b", "a", "q"}));
  vs.put("t", Tstr(3, 1, {"z", "q", "x"}));
  exec_n(vs, 3, "omle.feature", "OrdinalEncoder", {"s", "t"},
         {"s_idx", "t_idx"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")},
          {"encoded_values", atensor("oe_vals")},
          {"default_values", atensor("oe_unseen")}});
  const auto& s_idx = vs.get("s_idx");
  const auto& t_idx = vs.get("t_idx");
  ASSERT_EQ(s_idx.n_cols, 1);
  ASSERT_EQ(t_idx.n_cols, 1);
  EXPECT_DOUBLE_EQ(s_idx.get(0, 0), 1.0);  // "b"
  EXPECT_DOUBLE_EQ(s_idx.get(1, 0), 0.0);  // "a"
  EXPECT_DOUBLE_EQ(s_idx.get(2, 0), 2.0);  // unseen → default_values[0]
  EXPECT_DOUBLE_EQ(t_idx.get(0, 0), 2.0);  // "z"
  EXPECT_DOUBLE_EQ(t_idx.get(1, 0), 3.0);  // unseen → default_values[1]
  EXPECT_DOUBLE_EQ(t_idx.get(2, 0), 0.0);  // "x"
}

TEST_F(OpTest, OrdinalEncoder_PerColumnInputs_OneOutput) {
  // The same two columns into a single output: [n, 2], columns in order.
  put_const_str("oe_cats", {"a", "b", "x", "y", "z"});
  put_const("oe_offsets", 1, 3, {0.0f, 2.0f, 5.0f});
  auto vs = make_vs();
  vs.put("s", Tstr(2, 1, {"b", "a"}));
  vs.put("t", Tstr(2, 1, {"z", "x"}));
  exec_n(vs, 2, "omle.feature", "OrdinalEncoder", {"s", "t"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_DOUBLE_EQ(y.get(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(y.get(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(y.get(1, 0), 0.0);
  EXPECT_DOUBLE_EQ(y.get(1, 1), 0.0);
}

TEST_F(OpTest, OrdinalEncoder_Unknown_Returns_NaN) {
  put_const("oe_cats", 1, 3, {1.0f, 2.0f, 3.0f});
  put_const("oe_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {99.0f}));  // 99 not in categories
  exec_n(vs, 1, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("oe_cats")},
          {"category_offsets", atensor("oe_offsets")}});
  EXPECT_TRUE(std::isnan(vs.get("y").at(0, 0)));
}

TEST_F(OpTest, LabelEncoder_String) {
  // String tensor input: direct string→index lookup against labels list.
  // "C" is at index 2 in ["A","B","C"], so it returns 2.0 — not identity.
  put_const_str("le_labels", {"A", "B", "C"});
  put_const("le_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tstr(3, 1, {"A", "C", "B"}));
  exec_n(vs, 3, "omle.feature", "LabelEncoder", {"x"}, {"y"},
         {{"labels", atensor("le_labels")},
          {"label_offsets", atensor("le_offsets")}});
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 0.0f);  // "A" → 0
  EXPECT_FLOAT_EQ(vs.get("y").at(1, 0), 2.0f);  // "C" → 2
  EXPECT_FLOAT_EQ(vs.get("y").at(2, 0), 1.0f);  // "B" → 1
}

TEST_F(OpTest, LabelEncoder_Numeric) {
  // Numeric float input: labels parsed as floats, matched by value.
  // labels=["1","3","5"]: input 3.0 → index 1 (not 3)
  put_const_str("le_labels", {"1", "3", "5"});
  put_const("le_offsets", 1, 2, {0.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {1.0f, 3.0f, 5.0f}));
  exec_n(vs, 3, "omle.feature", "LabelEncoder", {"x"}, {"y"},
         {{"labels", atensor("le_labels")},
          {"label_offsets", atensor("le_offsets")}});
  EXPECT_FLOAT_EQ(vs.get("y").at(0, 0), 0.0f);  // 1.0 → index 0
  EXPECT_FLOAT_EQ(vs.get("y").at(1, 0), 1.0f);  // 3.0 → index 1
  EXPECT_FLOAT_EQ(vs.get("y").at(2, 0), 2.0f);  // 5.0 → index 2
}

TEST_F(OpTest, LabelBinarizer_Binary) {
  // Two classes: one column, pos_label where x is classes[1]. A numeric
  // column meets the string labels a converter records ("1" for 1.0).
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {0.0f, 1.0f, 7.0f}));
  exec_n(vs, 3, "omle.feature", "LabelBinarizer", {"x"}, {"y"},
         {{"classes", astrs({"0", "1"})}, {"neg_label", aint({-1})}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 1);
  EXPECT_FLOAT_EQ(y.at(0, 0), -1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), -1.0f);
}

TEST_F(OpTest, LabelBinarizer_Multiclass) {
  put_const("classes", 1, 3, {0.0f, 1.0f, 2.0f});
  auto vs = make_vs();
  vs.put("x", Tf(3, 1, {0.0f, 2.0f, 1.0f}));
  exec_n(vs, 3, "omle.feature", "LabelBinarizer", {"x", "classes"}, {"y"});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 2), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(2, 1), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 2), 0.0f);
}

TEST_F(OpTest, MultiLabelBinarizer) {
  put_const("mlb_classes", 1, 3, {10.0f, 20.0f, 30.0f});
  auto vs = make_vs();
  // Row 0 has labels {10, 30}, row 1 has {20}
  vs.put("x", Tf(2, 2, {10.0f, 30.0f, 20.0f, -1.0f}));  // -1 = no match
  exec_n(vs, 2, "omle.feature", "MultiLabelBinarizer", {"x", "mlb_classes"},
         {"y"});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 2), 0.0f);
}

TEST_F(OpTest, TargetEncoder) {
  // 1 feature, 3 categories
  // cats_flat: [1,2,3], enc_flat: [10,20,30], default: [15]
  put_const("te_cats", 1, 3, {1.0f, 2.0f, 3.0f});
  put_const("te_enc", 1, 3, {10.0f, 20.0f, 30.0f});
  put_const("te_def", 1, 1, {15.0f});
  auto vs = make_vs();
  vs.put("x", Tf(4, 1, {1.0f, 3.0f, 2.0f, 99.0f}));
  exec_n(vs, 4, "omle.feature", "TargetEncoder", {"x"}, {"y"},
         {{"categories", atensor("te_cats")},
          {"encoded_values", atensor("te_enc")},
          {"default_values", atensor("te_def")}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 10.0f);  // cat 1 → 10
  EXPECT_FLOAT_EQ(y.at(1, 0), 30.0f);  // cat 3 → 30
  EXPECT_FLOAT_EQ(y.at(2, 0), 20.0f);  // cat 2 → 20
  EXPECT_FLOAT_EQ(y.at(3, 0), 15.0f);  // unknown → default
}

// =============================================================================
// omle.feature — dimensionality reduction
// =============================================================================

TEST_F(OpTest, TruncatedSVD) {
  // components: [2 components, 3 features]
  // [[1,0,0],[0,1,0]] → project to 2D, dropping 3rd feature
  put_const("svd_comp", 2, 3, {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 3, {3.0f, 5.0f, 7.0f, 1.0f, 2.0f, 9.0f}));
  exec_n(vs, 2, "omle.feature", "TruncatedSVD", {"x"}, {"y"},
         {{"components", atensor("svd_comp")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 2);
  EXPECT_NEAR(y.at(0, 0), 3.0f, 1e-4f);
  EXPECT_NEAR(y.at(0, 1), 5.0f, 1e-4f);
  EXPECT_NEAR(y.at(1, 0), 1.0f, 1e-4f);
  EXPECT_NEAR(y.at(1, 1), 2.0f, 1e-4f);
}

TEST_F(OpTest, FactorAnalysis) {
  // Y = (X - mean) @ components.T
  put_const("fa_mean", 1, 2, {1.0f, 2.0f});
  put_const("fa_comp", 1, 2, {1.0f, 0.0f});  // 1 component, 2 features
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {3.0f, 5.0f, 1.0f, 2.0f}));
  exec_n(vs, 2, "omle.feature", "FactorAnalysis", {"x"}, {"y"},
         {{"mean", atensor("fa_mean")}, {"components", atensor("fa_comp")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 1);
  EXPECT_NEAR(y.at(0, 0), 2.0f, 1e-4f);  // (3-1)*1+(5-2)*0 = 2
  EXPECT_NEAR(y.at(1, 0), 0.0f, 1e-4f);  // (1-1)*1+(2-2)*0 = 0
}

TEST_F(OpTest, NMF) {
  // Non-negative least squares against fixed H = [[1, 2]]: w = h.x / h.h,
  // clipped at 0. x = [1, 1]: 3/5. x = [0, 0]: 0. With l2_reg = 5:
  // 3 / (5 + 5) = 0.3; with l1_reg = 1 as well: (3 - 1) / 10 = 0.2.
  put_const("nmf_comp", 1, 2, {1.0f, 2.0f});
  auto run = [&](AttributeMap extra) {
    auto vs = make_vs();
    vs.put("x", Tf(2, 2, {1.0f, 1.0f, 0.0f, 0.0f}));
    extra["components"] = atensor("nmf_comp");
    exec_n(vs, 2, "omle.feature", "NMF", {"x"}, {"y"}, extra);
    return std::make_pair(vs.get("y").get(0, 0), vs.get("y").get(1, 0));
  };
  EXPECT_NEAR(run({}).first, 0.6, 1e-7);
  EXPECT_EQ(run({}).second, 0.0);
  EXPECT_NEAR(run({{"l2_reg", aflt(5.0)}}).first, 0.3, 1e-7);
  EXPECT_NEAR(run({{"l2_reg", aflt(5.0)}, {"l1_reg", aflt(1.0)}}).first, 0.2,
              1e-7);
}

TEST_F(OpTest, LDA) {
  // sklearn's variational E-step. Reference: LatentDirichletAllocation with
  // components_ [[2, 1], [1, 3]] and doc_topic_prior 0.5 transforms [3, 1]
  // to [0.82306915, 0.17693085]. An empty document gets the prior alone:
  // uniform. (The operator used to return softmax(X . components^T).)
  put_const("lda_comp", 2, 2, {2.0f, 1.0f, 1.0f, 3.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {3.0f, 1.0f, 0.0f, 0.0f}));
  exec_n(vs, 2, "omle.feature", "LatentDirichletAllocation", {"x"}, {"y"},
         {{"components", atensor("lda_comp")}, {"doc_topic_prior", aflt(0.5)}});
  const auto& y = vs.get("y");
  EXPECT_NEAR(y.get(0, 0), 0.82306915, 1e-6);
  EXPECT_NEAR(y.get(0, 1), 0.17693085, 1e-6);
  EXPECT_NEAR(y.get(1, 0), 0.5, 1e-7);
  EXPECT_NEAR(y.get(1, 1), 0.5, 1e-7);
}

TEST_F(OpTest, LDASparkSettings) {
  // Spark's settings: a per-topic prior, a fixed starting gamma, no iteration
  // cap, 1e-100 in the phi normaliser and zeros for an empty document.
  // Reference values from the same iteration in numpy/scipy.
  put_const("lda_comp", 2, 2, {2.0f, 1.0f, 1.0f, 3.0f});
  auto run = [&](int64_t max_iter) {
    auto vs = make_vs();
    vs.put("x", Tf(2, 2, {3.0f, 1.0f, 0.0f, 0.0f}));
    AttrVal iters;
    iters.kind = AttrVal::Kind::Int;
    iters.i = max_iter;
    exec_n(vs, 2, "omle.feature", "LatentDirichletAllocation", {"x"}, {"y"},
           {{"components", atensor("lda_comp")},
            {"doc_topic_prior", afloats({0.3, 0.8})},
            {"initial_doc_topic", afloats({1.2, 0.7})},
            {"max_doc_update_iter", iters},
            {"phi_norm_epsilon", aflt(1e-100)},
            {"empty_document", astr("zeros")}});
    return vs.get("y");
  };
  const auto converged = run(0);  // 0 = until the mean change is below 1e-3
  EXPECT_NEAR(converged.get(0, 0), 0.67789734, 1e-7);
  EXPECT_NEAR(converged.get(0, 1), 0.32210266, 1e-7);
  EXPECT_EQ(converged.get(1, 0), 0.0);
  EXPECT_EQ(converged.get(1, 1), 0.0);
  const auto capped = run(2);
  EXPECT_NEAR(capped.get(0, 0), 0.67802114, 1e-7);
  EXPECT_NEAR(capped.get(0, 1), 0.32197886, 1e-7);
}

TEST_F(OpTest, KernelPCA_RBF) {
  // 1 training sample [0,0], 1 component
  // Query [0,0]: K = exp(0) = 1; K_centered ~ 0; result ~ 0 anyway
  put_const("kpca_train", 1, 2, {0.0f, 0.0f});
  put_const("kpca_dual", 1, 1, {1.0f});  // [1 comp, 1 train sample]
  auto vs = make_vs();
  vs.put("x", Tf(1, 2, {0.0f, 0.0f}));
  exec_n(vs, 1, "omle.feature", "KernelPCA", {"x"}, {"y"},
         {{"fit_samples", atensor("kpca_train")},
          {"dual_components", atensor("kpca_dual")},
          {"kernel", astr("rbf")},
          {"gamma", aflt(1.0)}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 1);
  EXPECT_NEAR(y.at(0, 0), 1.0f, 1e-4f);  // K(0,0)=1, dual=1 → 1*1=1
}

TEST_F(OpTest, SplineTransformer_Linear) {
  // degree=1, augmented knots=[0,0,1,2,2] (boundary knots repeated degree
  // times). n_t=5, n_basis=5-1-1=3, n_out=3 (include_bias=true)
  put_const("spline_knots", 5, 1, {0.0f, 0.0f, 1.0f, 2.0f, 2.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {1.5f}));
  exec_n(vs, 1, "omle.feature", "SplineTransformer", {"x"}, {"y"},
         {{"knots", atensor("spline_knots")},
          {"degree", aint({1})},
          {"include_bias", abool(true)}});
  const auto& y = vs.get("y");
  // 3 basis functions, sum should be 1 at a valid interior point
  float bsum = 0.0f;
  for (int c = 0; c < y.n_cols; ++c) bsum += y.at(0, c);
  EXPECT_NEAR(bsum, 1.0f, 1e-4f);
}

// =============================================================================
// OHE with multi-feature (2 features)
// =============================================================================

TEST_F(OpTest, OneHotEncoder_MultiFeature) {
  // f0 has 3 categories, f1 has 2 categories; offsets=[0,3,5]
  put_const("ohe_cats", 1, 5, {0.0f, 1.0f, 2.0f, 0.0f, 1.0f});
  put_const("ohe_offsets", 1, 3, {0.0f, 3.0f, 5.0f});
  auto vs = make_vs();
  vs.put("x", Tf(2, 2, {0.0f, 1.0f, 2.0f, 0.0f}));
  exec_n(vs, 2, "omle.feature", "OneHotEncoder", {"x"}, {"y"},
         {{"categories", atensor("ohe_cats")},
          {"category_offsets", atensor("ohe_offsets")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 5);
  // Row 0: f0=0 → [1,0,0], f1=1 → [0,1]
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 3), 0.0f);
  EXPECT_FLOAT_EQ(y.at(0, 4), 1.0f);
  // Row 1: f0=2 → [0,0,1], f1=0 → [1,0]
  EXPECT_FLOAT_EQ(y.at(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 2), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 3), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 4), 0.0f);
}

// -----------------------------------------------------------------------
// omle.text — elementwise string transforms
// -----------------------------------------------------------------------

namespace {

// Build a [n,1] string tensor, the rank-1 shape these operators declare.
Tensor str_col(const std::vector<std::string>& v) {
  Tensor t = Tensor::strings(static_cast<int>(v.size()), 1);
  for (int i = 0; i < static_cast<int>(v.size()); ++i) t.str_at(i, 0) = v[i];
  return t;
}

AttrVal s_attr(const std::string& v) {
  AttrVal a;
  a.kind = AttrVal::Kind::String;
  a.s = v;
  return a;
}

AttrVal b_attr(bool v) {
  AttrVal a;
  a.kind = AttrVal::Kind::Bool;
  a.b = v;
  return a;
}

}  // namespace

TEST_F(OpTest, TextLowercase) {
  auto vs = make_vs();
  vs.put("x", str_col({"Hello World", "ALL CAPS", "already"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "Lowercase";
  node.in_names = {"x"};
  node.out_names = {"y"};
  ASSERT_TRUE(node.execute(vs, 3).ok());

  const Tensor& y = vs.get("y");
  ASSERT_EQ(y.n_rows, 3);
  ASSERT_EQ(y.n_cols, 1);  // same_shape(x)
  EXPECT_EQ(y.str_at(0, 0), "hello world");
  EXPECT_EQ(y.str_at(1, 0), "all caps");
  EXPECT_EQ(y.str_at(2, 0), "already");
}

TEST_F(OpTest, TextTrim) {
  auto vs = make_vs();
  vs.put("x", str_col({"  padded  ", "\t tabs \n", "none", "   "}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "Trim";
  node.in_names = {"x"};
  node.out_names = {"y"};
  ASSERT_TRUE(node.execute(vs, 4).ok());

  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.str_at(0, 0), "padded");
  EXPECT_EQ(y.str_at(1, 0), "tabs");
  EXPECT_EQ(y.str_at(2, 0), "none");
  EXPECT_EQ(y.str_at(3, 0), "");  // all-whitespace collapses to empty
}

TEST_F(OpTest, TextNormalizeWhitespace) {
  auto vs = make_vs();
  vs.put("x", str_col({"a   b\t\tc", "  lead and trail  ", "single space"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "NormalizeWhitespace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  ASSERT_TRUE(node.execute(vs, 3).ok());

  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.str_at(0, 0), "a b c");
  // Runs collapse but are not removed — Trim is the operator that removes them.
  EXPECT_EQ(y.str_at(1, 0), " lead and trail ");
  EXPECT_EQ(y.str_at(2, 0), "single space");
}

TEST_F(OpTest, TextStringReplaceAll) {
  auto vs = make_vs();
  vs.put("x", str_col({"a-b-c", "no dashes"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "StringReplace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["old"] = s_attr("-");
  node.attrs["new"] = s_attr("+");
  ASSERT_TRUE(node.execute(vs, 2).ok());

  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.str_at(0, 0), "a+b+c");  // replace_all defaults to true
  EXPECT_EQ(y.str_at(1, 0), "no dashes");
}

TEST_F(OpTest, TextStringReplaceFirstOnly) {
  auto vs = make_vs();
  vs.put("x", str_col({"a-b-c"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "StringReplace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["old"] = s_attr("-");
  node.attrs["new"] = s_attr("+");
  node.attrs["replace_all"] = b_attr(false);
  ASSERT_TRUE(node.execute(vs, 1).ok());

  EXPECT_EQ(vs.get("y").str_at(0, 0), "a+b-c");
}

TEST_F(OpTest, TextStringReplaceEmptyOldIsNoOp) {
  auto vs = make_vs();
  vs.put("x", str_col({"unchanged"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "StringReplace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["old"] = s_attr("");
  node.attrs["new"] = s_attr("X");
  ASSERT_TRUE(node.execute(vs, 1).ok());

  EXPECT_EQ(vs.get("y").str_at(0, 0), "unchanged");
}

TEST_F(OpTest, TextRegexReplace) {
  auto vs = make_vs();
  vs.put("x", str_col({"abc123def456", "no digits"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "RegexReplace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["pattern"] = s_attr("[0-9]+");
  node.attrs["replacement"] = s_attr("#");
  ASSERT_TRUE(node.execute(vs, 2).ok());

  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.str_at(0, 0), "abc#def#");
  EXPECT_EQ(y.str_at(1, 0), "no digits");
}

TEST_F(OpTest, TextRegexReplaceInvalidPatternFails) {
  auto vs = make_vs();
  vs.put("x", str_col({"anything"}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "RegexReplace";
  node.in_names = {"x"};
  node.out_names = {"y"};
  node.attrs["pattern"] = s_attr("([unclosed");
  node.attrs["replacement"] = s_attr("");
  EXPECT_FALSE(node.execute(vs, 1).ok());
}

TEST_F(OpTest, TextTransformRejectsNumericInput) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {1.0f}));

  OperatorNode node;
  node.domain = "omle.text";
  node.op = "Lowercase";
  node.in_names = {"x"};
  node.out_names = {"y"};
  EXPECT_FALSE(node.execute(vs, 1).ok());
}

// -----------------------------------------------------------------------
// omle.core — SelectByPrimarySecondaryScore
// -----------------------------------------------------------------------

TEST_F(OpTest, SelectByPrimarySecondaryScore) {
  auto vs = make_vs();
  // row 0: primary picks class 2 outright.
  // row 1: classes 0 and 1 tie on primary; secondary favours 1.
  // row 2: classes 0 and 2 tie on both; the smallest index wins.
  vs.put("primary", Tf(3, 3, {1, 2, 5, 4, 4, 0, 7, 1, 7}));
  vs.put("secondary", Tf(3, 3, {9, 9, 0, 0.1f, 0.9f, 0, 0.5f, 9, 0.5f}));

  OperatorNode node;
  node.domain = "omle.core";
  node.op = "SelectByPrimarySecondaryScore";
  node.in_names = {"primary", "secondary"};
  node.out_names = {"y"};
  ASSERT_TRUE(node.execute(vs, 3).ok());

  const Tensor& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 1);
  EXPECT_FLOAT_EQ(y.at(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(y.at(1, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(2, 0), 0.0f);
}

TEST_F(OpTest, SelectByPrimarySecondaryScoreShapeMismatchFails) {
  auto vs = make_vs();
  vs.put("primary", Tf(2, 3, {1, 2, 3, 4, 5, 6}));
  vs.put("secondary", Tf(2, 2, {1, 2, 3, 4}));

  OperatorNode node;
  node.domain = "omle.core";
  node.op = "SelectByPrimarySecondaryScore";
  node.in_names = {"primary", "secondary"};
  node.out_names = {"y"};
  EXPECT_FALSE(node.execute(vs, 2).ok());
}

TEST_F(OpTest, AssociationRules) {
  // Rules, in order: {a} -> c, {a, b} -> d, {b} -> a, {e} -> c.
  // Row 0 {a, b}: c (rule 1), d (rule 2); rule 3's a is already in the row.
  // Row 1 {b, b, ""}: a. Row 2 {e, a}: c once, though two rules give it.
  // Row 3 has no items. K = |{c, d, a}| = 3.
  auto vs = make_vs();
  vs.put("x",
         Tstr(4, 3, {"a", "b", "", "b", "b", "", "e", "a", "", "", "", ""}));
  exec_n(vs, 4, "omle.ml", "AssociationRules", {"x"}, {"y"},
         {{"antecedents", astrs({"a", "a", "b", "b", "e"})},
          {"antecedent_offsets", aint({0, 1, 3, 4, 5})},
          {"consequents", astrs({"c", "d", "a", "c"})},
          {"consequent_offsets", aint({0, 1, 2, 3, 4})}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  const std::vector<std::vector<std::string>> want = {
      {"c", "d", ""}, {"a", "", ""}, {"c", "", ""}, {"", "", ""}};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 3; ++c)
      EXPECT_EQ(y.str_at(r, c), want[r][c]) << r << "," << c;
}

TEST_F(OpTest, TokenizerKeepsUtf8WholeInASingleByteLocale) {
  // Split on ASCII whitespace, lowercasing first unless lowercase = false. In a
  // Latin-1 locale std::tolower rewrote the bytes of "ü" (C3 BC) to E3 BC,
  // and std::isspace split on 0xA0, the second byte of "à" (C3 A0).
  const std::string old = std::setlocale(LC_CTYPE, nullptr);
  const bool latin1 = std::setlocale(LC_CTYPE, "en_US.ISO8859-1") != nullptr ||
                      std::setlocale(LC_CTYPE, "en_US.iso88591") != nullptr;
  auto run = [&](AttributeMap attrs) {
    auto vs = make_vs();
    vs.put("x", Tstr(1, 1,
                     {"\xc3\x9c"
                      "ber \xc3\xa0"
                      " la  Carte\tX"}));
    exec_n(vs, 1, "omle.text", "Tokenizer", {"x"}, {"y"}, attrs);
    std::vector<std::string> toks;
    for (int c = 0; c < vs.get("y").n_cols; ++c)
      toks.push_back(vs.get("y").str_at(0, c));
    return toks;
  };
  const auto lowered = run({});  // lowercase defaults to true: "Ü" -> "ü"
  const auto kept = run({{"lowercase", abool(false)}});
  std::setlocale(LC_CTYPE, old.c_str());
  EXPECT_EQ(lowered, (std::vector<std::string>{"\xc3\xbc"
                                               "ber",
                                               "\xc3\xa0", "la", "carte", "x"}))
      << "latin1 locale: " << latin1;
  EXPECT_EQ(kept, (std::vector<std::string>{"\xc3\x9c"
                                            "ber",
                                            "\xc3\xa0", "la", "Carte", "X"}));
}

TEST_F(OpTest, HashingVectorizerSeed) {
  // murmurhash3_x86_32 buckets (non-negative remainder mod 16) and signs, from
  // sklearn.utils.murmurhash3_32. Seed 0 is scikit-learn's, 42 Spark's; a
  // model without a seed predates the attribute and keeps the old 42.
  auto run = [&](std::vector<std::pair<std::string, AttrVal>> extra) {
    auto vs = make_vs();
    vs.put("x", Tstr(1, 4, {"abc", "hello", "world", "x"}));
    AttributeMap attrs{{"num_features", aint({16})},
                       {"alternate_sign", abool(true)}};
    for (auto& [k, v] : extra) attrs[k] = v;
    exec_n(vs, 1, "omle.text", "HashingVectorizer", {"x"}, {"y"}, attrs);
    std::vector<float> row(16);
    for (int c = 0; c < 16; ++c) row[c] = vs.get("y").at(0, c);
    return row;
  };
  AttrVal seed0, seed42;
  seed0.kind = seed42.kind = AttrVal::Kind::Int;
  seed0.i = 0;
  seed42.i = 42;
  std::vector<float> sk(16, 0.f), spark(16, 0.f);
  sk[10] = -1.f;  // abc
  sk[7] = 1.f;    // hello
  sk[11] = 0.f;   // world (-1) and x (+1) collide
  spark[8] = 1.f;
  spark[1] = -1.f;
  spark[0] = 1.f;
  spark[10] = 1.f;
  EXPECT_EQ(run({{"seed", seed0}}), sk);
  EXPECT_EQ(run({{"seed", seed42}}), spark);
  EXPECT_EQ(run({}), spark);
}

TEST_F(OpTest, HashingVectorizerAbsModIndex) {
  // scikit-learn: HashingVectorizer(n_features=16, alternate_sign=True,
  // norm=None) on "abc hello world x" gives these; its bucket is abs(h) % 16,
  // not the non-negative remainder Spark uses.
  auto vs = make_vs();
  vs.put("x", Tstr(1, 4, {"abc", "hello", "world", "x"}));
  AttrVal seed0;
  seed0.kind = AttrVal::Kind::Int;
  seed0.i = 0;
  exec_n(vs, 1, "omle.text", "HashingVectorizer", {"x"}, {"y"},
         {{"num_features", aint({16})},
          {"alternate_sign", abool(true)},
          {"hash_function", astr("murmurhash3")},
          {"seed", seed0},
          {"index_rule", astr("abs_mod")},
          {"output_dtype", astr("FLOAT64")}});
  const auto& y = vs.get("y");
  ASSERT_EQ(y.dtype, omle::rt::DataType::Float64);
  const std::vector<double> want = {0, 0, 0, 0, 0, -1, -1, 1,
                                    0, 0, 0, 1, 0, 0,  0,  0};
  for (int c = 0; c < 16; ++c) EXPECT_EQ(y.get(0, c), want[c]) << c;
}

TEST_F(OpTest, LowercaseIsUnicode) {
  // Python's str.lower(): "ÜBER Straße İSTANBUL Ǆ" ->
  // "über straße i̇stanbul ǆ" (İ lowers to two code points).
  auto vs = make_vs();
  vs.put("x", Tstr(1, 1,
                   {"\xc3\x9c"
                    "BER Stra\xc3\x9f"
                    "e \xc4\xb0STANBUL \xc7\x84"}));
  exec_n(vs, 1, "omle.text", "Lowercase", {"x"}, {"y"}, {});
  EXPECT_EQ(vs.get("y").str_at(0, 0),
            "\xc3\xbc"
            "ber stra\xc3\x9f"
            "e i\xcc\x87stanbul \xc7\x86");
}

TEST_F(OpTest, RegexTokenizerUnicodeWordRuns) {
  // re.findall(r"(?u)\b\w\w+\b", ...) == ["über", "cool", "日本語",
  // "x2", "naïve_x"]: the combining accent in "ét" is not a word
  // character, so "e" and "t" are runs of one.
  auto vs = make_vs();
  vs.put("x", Tstr(1, 1,
                   {"\xc3\xbc"
                    "ber-cool a \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e x2 "
                    "\xc2\xbd e\xcc\x81t na\xc3\xaf"
                    "ve_x"}));
  exec_n(vs, 1, "omle.text", "RegexTokenizer", {"x"}, {"y"},
         {{"pattern", astr("(?u)\\b\\w\\w+\\b")}, {"gaps", abool(false)}});
  const auto& y = vs.get("y");
  const std::vector<std::string> want = {
      "\xc3\xbc"
      "ber",
      "cool", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "x2",
      "na\xc3\xaf"
      "ve_x"};
  ASSERT_EQ(y.n_cols, static_cast<int>(want.size()));
  for (size_t i = 0; i < want.size(); ++i) EXPECT_EQ(y.str_at(0, i), want[i]);
}

// =============================================================================
// Spec conformance: Lowercase, Median, KernelPCA, Discretizer
// =============================================================================

TEST_F(OpTest, Lowercase_FinalSigma) {
  auto vs = make_vs();
  // ΣΑΣ Σ 'ΑΣ'. -- final where a word ends, case-ignorable ' and . skipped.
  vs.put("x",
         Tensor::strings(
             1, 1, {"\xCE\xA3\xCE\x91\xCE\xA3 \xCE\xA3 '\xCE\x91\xCE\xA3'."}));
  exec_n(vs, 1, "omle.text", "Lowercase", {"x"}, {"y"});
  EXPECT_EQ(vs.get("y").str_at(0, 0),
            "\xCF\x83\xCE\xB1\xCF\x82 \xCF\x83 '\xCE\xB1\xCF\x82'.");
}

TEST_F(OpTest, Median_EvenCountIsTheMeanOfTheMiddleTwo) {
  auto vs = make_vs();
  vs.put("a", Tf(1, 1, {1.0f}));
  vs.put("b", Tf(1, 1, {4.0f}));
  vs.put("c", Tf(1, 1, {3.0f}));
  vs.put("d", Tf(1, 1, {10.0f}));
  exec_n(vs, 1, "omle.core", "Median", {"a", "b", "c", "d"}, {"y"});
  EXPECT_FLOAT_EQ(vs.get("y").get(0, 0), 3.5f);
  exec_n(vs, 1, "omle.core", "Median", {"a", "b", "c"}, {"z"});
  EXPECT_FLOAT_EQ(vs.get("z").get(0, 0), 3.0f);
}

TEST_F(OpTest, KernelPCA_CosineAndPrecomputed) {
  // Two training rows; dual components the identity, so the output is the
  // (uncentred) kernel row itself.
  put_const("fit", 2, 2, {1.0f, 0.0f, 1.0f, 1.0f});
  put_const("dual", 2, 2, {1.0f, 0.0f, 0.0f, 1.0f});
  auto vs = make_vs();
  vs.put("x", Tf(1, 2, {0.0f, 2.0f}));
  exec_n(vs, 1, "omle.feature", "KernelPCA", {"x"}, {"y"},
         {{"fit_samples", atensor("fit")},
          {"dual_components", atensor("dual")},
          {"kernel", astr("cosine")}});
  EXPECT_NEAR(vs.get("y").get(0, 0), 0.0, 1e-7);
  EXPECT_NEAR(vs.get("y").get(0, 1), std::sqrt(0.5), 1e-7);
  vs.put("k", Tf(1, 2, {0.25f, 0.75f}));
  exec_n(
      vs, 1, "omle.feature", "KernelPCA", {"k"}, {"p"},
      {{"dual_components", atensor("dual")}, {"kernel", astr("precomputed")}});
  EXPECT_FLOAT_EQ(vs.get("p").get(0, 1), 0.75f);
  OperatorNode node;
  node.domain = "omle.feature";
  node.op = "KernelPCA";
  node.in_names = {"x"};
  node.out_names = {"q"};
  node.attrs = {{"fit_samples", atensor("fit")},
                {"dual_components", atensor("dual")},
                {"kernel", astr("laplacian")}};
  EXPECT_FALSE(node.execute(vs, 1).ok());
}

TEST_F(OpTest, Discretizer_IntervalsPerColumnAndOutputPerInput) {
  auto vs = make_vs();
  vs.put("a", Tf(2, 1, {0.5f, kNaN}));
  vs.put("b", Tf(2, 1, {0.5f, 9.0f}));
  exec_n(vs, 2, "omle.feature", "Discretizer", {"a", "b"}, {"ya", "yb"},
         {{"bin_left", afloats({0, 1, 0})},
          {"bin_right", afloats({1, 2, 5})},
          {"bin_values", afloats({10, 20, 30})},
          {"bin_offsets", aint({0, 2, 3})},
          {"default_value", aflt(-1)},
          {"map_missing_to", aflt(-9)}});
  EXPECT_FLOAT_EQ(vs.get("ya").get(0, 0), 10.0f);
  EXPECT_FLOAT_EQ(vs.get("ya").get(1, 0), -9.0f);
  EXPECT_FLOAT_EQ(vs.get("yb").get(0, 0), 30.0f);
  EXPECT_FLOAT_EQ(vs.get("yb").get(1, 0), -1.0f);
}

TEST_F(OpTest, MultiLabelBinarizer_StringLabels) {
  auto vs = make_vs();
  vs.put("x", Tensor::strings(2, 2, {"a", "", "c", "zz"}));
  exec_n(vs, 2, "omle.feature", "MultiLabelBinarizer", {"x"}, {"y"},
         {{"classes", astrs({"a", "b", "c"})}});
  const auto& y = vs.get("y");
  EXPECT_FLOAT_EQ(y.at(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(y.at(0, 2), 0.0f);
  EXPECT_FLOAT_EQ(y.at(1, 2), 1.0f);
  EXPECT_FLOAT_EQ(y.at(1, 1), 0.0f);
}
