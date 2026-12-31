// Float64 fidelity for the operator set.
//
// Every operator used to read its inputs through the float32 accessors
// (at(), row(), f32_ptr()), which reinterpret double storage as float rather
// than converting it. A narrowing shim in OperatorNode hid that by casting
// float64 inputs down before dispatch; these tests pin the behaviour that
// replaced it, so a kernel that goes back to reading float32 fails here
// instead of silently returning a different answer.
//
// Two properties are checked throughout:
//   * a value that float32 cannot represent survives the operator, and
//   * an operator that only moves or selects data keeps the input's dtype.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "op_test_fixture.h"

using namespace omle::rt::impl;
using omle_test::OpTest;

namespace {

// 2^24+1 is the first integer float32 cannot represent: it rounds to 2^24.
constexpr double kBeyondF32Int = 16777217.0;
// Not representable in float32 either; narrowing perturbs it by ~1.5e-9.
constexpr double kBeyondF32Frac = 0.1;

class OpF64Test : public OpTest {
 protected:
  Tensor Td(int rows, int cols, std::vector<double> data) {
    Tensor t = Tensor::dense(omle::rt::DataType::Float64, rows, cols);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        t.f64_at(r, c) = data[static_cast<std::size_t>(r) * cols + c];
    return t;
  }

  void put_const_f64(const std::string& name, int rows, int cols,
                     std::vector<double> data) {
    cs[name] = std::make_shared<Tensor>(Td(rows, cols, std::move(data)));
  }

  static bool is_f64(const Tensor& t) {
    return t.dtype == omle::rt::DataType::Float64;
  }
};

// ── pass-through operators keep both the value and the dtype ────────────────

TEST_F(OpF64Test, GatherKeepsFloat64) {
  auto vs = make_vs();
  vs.put("x", Td(1, 3, {kBeyondF32Int, 2.0, kBeyondF32Frac}));
  exec_n(vs, 1, "omle.core", "Gather", {"x"}, {"y"},
         {{"indices", aint({0, 2})}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.get(0, 0), kBeyondF32Int);
  EXPECT_EQ(y.get(0, 1), kBeyondF32Frac);
}

TEST_F(OpF64Test, SplitKeepsFloat64) {
  auto vs = make_vs();
  vs.put("x", Td(1, 4, {kBeyondF32Int, 1.0, kBeyondF32Frac, 3.0}));
  exec_n(vs, 1, "omle.core", "Split", {"x"}, {"a", "b"},
         {{"sections", aint({2, 2})}});
  EXPECT_TRUE(is_f64(vs.get("a")));
  EXPECT_EQ(vs.get("a").get(0, 0), kBeyondF32Int);
  EXPECT_EQ(vs.get("b").get(0, 0), kBeyondF32Frac);
}

TEST_F(OpF64Test, ReshapeKeepsFloat64) {
  auto vs = make_vs();
  vs.put("x", Td(2, 2, {kBeyondF32Int, 1.0, 2.0, kBeyondF32Frac}));
  exec_n(vs, 2, "omle.core", "Reshape", {"x"}, {"y"},
         {{"new_shape", aint({1, 4})}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.n_rows, 1);
  EXPECT_EQ(y.n_cols, 4);
  EXPECT_EQ(y.get(0, 0), kBeyondF32Int);
  EXPECT_EQ(y.get(0, 3), kBeyondF32Frac);
}

TEST_F(OpF64Test, SelectKeepsFloat64) {
  auto vs = make_vs();
  vs.put("sel", Td(2, 1, {0.0, 1.0}));
  vs.put("a", Td(2, 1, {kBeyondF32Int, 1.0}));
  vs.put("b", Td(2, 1, {2.0, kBeyondF32Frac}));
  exec_n(vs, 2, "omle.core", "Select", {"sel", "a", "b"}, {"y"});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.get(0, 0), kBeyondF32Int);
  EXPECT_EQ(y.get(1, 0), kBeyondF32Frac);
}

// Cast is the operator whose whole job is width, and it used to funnel
// everything through to_float32().
TEST_F(OpF64Test, CastToFloat64Widens) {
  auto vs = make_vs();
  vs.put("x", Tf(1, 1, {1.5f}));
  exec_n(vs, 1, "omle.core", "Cast", {"x"}, {"y"},
         {{"output_dtype", astr("float64")}});
  EXPECT_TRUE(is_f64(vs.get("y")));
  EXPECT_EQ(vs.get("y").get(0, 0), 1.5);
}

TEST_F(OpF64Test, CastToIntKeepsFloat64Width) {
  auto vs = make_vs();
  // Rounding this through float32 lands on 16777216, the wrong integer.
  vs.put("x", Td(1, 1, {kBeyondF32Int + 0.25}));
  exec_n(vs, 1, "omle.core", "Cast", {"x"}, {"y"},
         {{"output_dtype", astr("int64")}});
  EXPECT_TRUE(is_f64(vs.get("y")));
  EXPECT_EQ(vs.get("y").get(0, 0), kBeyondF32Int);
}

// ── decision-making operators: a narrowed read changes the answer ───────────

TEST_F(OpF64Test, ArgMaxUsesFullPrecision) {
  auto vs = make_vs();
  // The two scores are distinct doubles that collapse onto the same float32,
  // so a narrowed comparison keeps index 0 while the real maximum is index 1.
  const double a = 1.0000000000000002;
  vs.put("x", Td(1, 2, {1.0, a}));
  ASSERT_EQ(static_cast<float>(1.0), static_cast<float>(a));
  exec_n(vs, 1, "omle.core", "ArgMax", {"x"}, {"y"});
  EXPECT_EQ(vs.get("y").get(0, 0), 1.0);
}

TEST_F(OpF64Test, SelectByPrimarySecondaryScoreUsesFullPrecision) {
  auto vs = make_vs();
  const double a = 1.0000000000000002;
  vs.put("p", Td(1, 2, {1.0, a}));
  vs.put("s", Td(1, 2, {0.0, 0.0}));
  exec_n(vs, 1, "omle.core", "SelectByPrimarySecondaryScore", {"p", "s"},
         {"y"});
  EXPECT_EQ(vs.get("y").get(0, 0), 1.0);
}

TEST_F(OpF64Test, BucketizerBoundaryIsNotNarrowed) {
  auto vs = make_vs();
  // x sits just below the boundary in double, but both round to the same
  // float32 -- narrowed, the <= test puts it in the upper bucket.
  const double edge = 16777217.0;
  vs.put("x", Td(1, 1, {edge - 1.0}));
  exec_n(vs, 1, "omle.feature", "Bucketizer", {"x"}, {"y"},
         {{"boundaries", afloats({edge})}});
  EXPECT_EQ(vs.get("y").get(0, 0), 0.0);
}

// ── exact-equality lookups: probe and table must agree bit for bit ──────────

TEST_F(OpF64Test, OrdinalEncoderMatchesLargeIntegerCategories) {
  auto vs = make_vs();
  put_const_f64("cats", 1, 3,
                {kBeyondF32Int, kBeyondF32Int + 1.0, kBeyondF32Int + 2.0});
  put_const("offs", 1, 2, {0.f, 3.f});
  vs.put("x",
         Td(3, 1, {kBeyondF32Int + 2.0, kBeyondF32Int, kBeyondF32Int + 1.0}));
  exec_n(
      vs, 3, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
      {{"categories", atensor("cats")}, {"category_offsets", atensor("offs")}});
  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.get(0, 0), 2.0);
  EXPECT_EQ(y.get(1, 0), 0.0);
  EXPECT_EQ(y.get(2, 0), 1.0);
}

TEST_F(OpF64Test, LabelEncoderMatchesLargeIntegerLabels) {
  auto vs = make_vs();
  put_const_f64("labels", 1, 2, {kBeyondF32Int, kBeyondF32Int + 1.0});
  put_const("offs", 1, 2, {0.f, 2.f});
  vs.put("x", Td(2, 1, {kBeyondF32Int + 1.0, kBeyondF32Int}));
  exec_n(vs, 2, "omle.feature", "LabelEncoder", {"x"}, {"y"},
         {{"labels", atensor("labels")}, {"label_offsets", atensor("offs")}});
  EXPECT_EQ(vs.get("y").get(0, 0), 1.0);
  EXPECT_EQ(vs.get("y").get(1, 0), 0.0);
}

TEST_F(OpF64Test, MapValuesMatchesFloat64Keys) {
  auto vs = make_vs();
  put_const_f64("keys", 1, 2, {kBeyondF32Frac, kBeyondF32Int});
  put_const_f64("vals", 1, 2, {7.0, 9.0});
  vs.put("x", Td(2, 1, {kBeyondF32Int, kBeyondF32Frac}));
  exec_n(vs, 2, "omle.feature", "MapValues", {"x"}, {"y"},
         {{"keys", atensor("keys")}, {"values", atensor("vals")}});
  EXPECT_EQ(vs.get("y").get(0, 0), 9.0);
  EXPECT_EQ(vs.get("y").get(1, 0), 7.0);
}

TEST_F(OpF64Test, NormDiscreteComparesAtFullPrecision) {
  auto vs = make_vs();
  // Equal in float32, different in double: the indicator must be 0.
  vs.put("x", Td(1, 1, {kBeyondF32Int + 1.0}));
  exec_n(vs, 1, "omle.feature", "NormDiscrete", {"x"}, {"y"},
         {{"value", aflt(kBeyondF32Int)}});
  EXPECT_EQ(vs.get("y").get(0, 0), 0.0);
}

TEST_F(OpF64Test, MultiLabelBinarizerMatchesFloat64Classes) {
  auto vs = make_vs();
  put_const_f64("classes", 1, 2, {kBeyondF32Int, kBeyondF32Int + 1.0});
  vs.put("x", Td(1, 1, {kBeyondF32Int + 1.0}));
  exec_n(vs, 1, "omle.feature", "MultiLabelBinarizer", {"x"}, {"y"},
         {{"classes", atensor("classes")}});
  EXPECT_EQ(vs.get("y").get(0, 0), 0.0);
  EXPECT_EQ(vs.get("y").get(0, 1), 1.0);
}

// ── arithmetic operators compute in double and keep the width ───────────────

TEST_F(OpF64Test, PcaProjectsInDoubleAndKeepsFloat64) {
  auto vs = make_vs();
  // A coefficient with more significant digits than float32 can hold.
  const double c = 0.9628150866775175;
  put_const_f64("comp", 1, 1, {c});
  put_const_f64("mean", 1, 1, {0.0});
  vs.put("x", Td(1, 1, {3.0}));
  exec_n(vs, 1, "omle.feature", "PCA", {"x"}, {"y"},
         {{"components", atensor("comp")}, {"mean", atensor("mean")}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_DOUBLE_EQ(y.get(0, 0), 3.0 * c);
}

TEST_F(OpF64Test, PcaFloat32InputStillUsesExactCoefficients) {
  auto vs = make_vs();
  const double c = 0.9628150866775175;
  put_const_f64("comp", 1, 1, {c});
  vs.put("x", Tf(1, 1, {3.0f}));
  exec_n(vs, 1, "omle.feature", "PCA", {"x"}, {"y"},
         {{"components", atensor("comp")}});
  // float32 in, float32 out -- but the product is formed in double from the
  // undegraded coefficient and rounded once, not computed from a narrowed one.
  EXPECT_FALSE(is_f64(vs.get("y")));
  EXPECT_FLOAT_EQ(vs.get("y").get(0, 0), static_cast<float>(3.0 * c));
}

TEST_F(OpF64Test, NormContinuousKeepsFloat64) {
  auto vs = make_vs();
  put_const_f64("orig", 1, 2, {0.0, 1.0});
  put_const_f64("norm", 1, 2, {0.0, 1.0});
  put_const("offs", 1, 2, {0.f, 2.f});
  vs.put("x", Td(1, 1, {kBeyondF32Frac}));
  exec_n(vs, 1, "omle.feature", "NormContinuous", {"x"}, {"y"},
         {{"orig_points", atensor("orig")},
          {"norm_points", atensor("norm")},
          {"point_offsets", atensor("offs")}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_DOUBLE_EQ(y.get(0, 0), kBeyondF32Frac);
}

// Breakpoints (0, 0) (1, 2) (3, 4): slopes 2 then 1.
static const double kNormX[] = {
    -1.0, 0.0, 0.5, 1.0, 3.0, 5.0, std::numeric_limits<double>::quiet_NaN()};

TEST_F(OpF64Test, NormContinuousOutlierTreatments) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    const char* treatment;  // nullptr: the attribute left out
    bool map_missing;
    std::vector<double> want;
  };
  const std::vector<Case> cases = {
      // as_is, the spec's default: the end segments extend past the ends.
      {nullptr, false, {-2.0, 0.0, 1.0, 2.0, 4.0, 6.0, nan}},
      {"as_is", false, {-2.0, 0.0, 1.0, 2.0, 4.0, 6.0, nan}},
      {"as_extreme_values", false, {0.0, 0.0, 1.0, 2.0, 4.0, 4.0, nan}},
      // The end breakpoints are inside the range, not outliers.
      {"as_missing_values", false, {nan, 0.0, 1.0, 2.0, 4.0, nan, nan}},
      {"as_missing_values", true, {9.0, 0.0, 1.0, 2.0, 4.0, 9.0, 9.0}},
      {"as_is", true, {-2.0, 0.0, 1.0, 2.0, 4.0, 6.0, 9.0}},
  };
  for (const auto& c : cases) {
    auto vs = make_vs();
    put_const_f64("orig", 1, 3, {0.0, 1.0, 3.0});
    put_const_f64("norm", 1, 3, {0.0, 2.0, 4.0});
    put_const("offs", 1, 2, {0.f, 3.f});
    vs.put("x",
           Td(7, 1, std::vector<double>(std::begin(kNormX), std::end(kNormX))));
    AttributeMap attrs = {{"orig_points", atensor("orig")},
                          {"norm_points", atensor("norm")},
                          {"point_offsets", atensor("offs")}};
    if (c.treatment) attrs["outlier_treatment"] = astr(c.treatment);
    if (c.map_missing) attrs["map_missing_to"] = aflt(9.0);
    exec_n(vs, 7, "omle.feature", "NormContinuous", {"x"}, {"y"}, attrs);
    const Tensor& y = vs.get("y");
    for (int r = 0; r < 7; ++r) {
      SCOPED_TRACE(std::string(c.treatment ? c.treatment : "(default)") +
                   (c.map_missing ? " map_missing_to" : "") + " row " +
                   std::to_string(r));
      if (std::isnan(c.want[r]))
        EXPECT_TRUE(std::isnan(y.get(r, 0)));
      else
        EXPECT_DOUBLE_EQ(y.get(r, 0), c.want[r]);
    }
  }
}

TEST_F(OpF64Test, TfIdfTransformerKeepsFloat64) {
  auto vs = make_vs();
  const double idf = 1.4054651081081644;
  put_const_f64("idf", 1, 1, {idf});
  vs.put("x", Td(1, 1, {3.0}));
  exec_n(vs, 1, "omle.text", "TfIdfTransformer", {"x"}, {"y"},
         {{"idf", atensor("idf")}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_DOUBLE_EQ(y.get(0, 0), 3.0 * idf);
}

TEST_F(OpF64Test, DeriveEvaluatesInDoubleAndKeepsFloat64) {
  auto vs = make_vs();
  vs.put("x", Td(1, 1, {kBeyondF32Int}));
  // y = x + 1 -- in float32 both 2^24+1 and 2^24+2 collapse, so the result
  // would come back equal to the input.
  auto add = std::make_shared<Expr>();
  ExprApply ap;
  ap.function = "add";
  auto col = std::make_shared<Expr>();
  col->node = ExprColumn{"x"};
  auto one = std::make_shared<Expr>();
  ScalarVal sv;
  sv.kind = ScalarVal::Kind::Double;
  sv.d = 1.0;
  one->node = ExprLiteral{sv};
  ap.args = {col, one};
  add->node = ap;

  AttrVal expr_attr;
  expr_attr.expr = add;
  exec_n(vs, 1, "omle.core", "Derive", {"x"}, {"y"}, {{"expr", expr_attr}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.get(0, 0), kBeyondF32Int + 1.0);
}

TEST_F(OpF64Test, DeriveFromStringsAloneIsFloat64) {
  // map_values(g, "a", 1/3, "b", 2/3): a number computed from a string input
  // has no float32 input to take its width from, so it stays double.
  auto vs = make_vs();
  vs.put("g", Tensor::strings(2, 1, {"a", "b"}));
  auto lit = [](ScalarVal sv) {
    auto e = std::make_shared<Expr>();
    e->node = ExprLiteral{sv};
    return e;
  };
  auto str = [&](const char* v) {
    ScalarVal sv;
    sv.kind = ScalarVal::Kind::String;
    sv.s = v;
    return lit(sv);
  };
  auto dbl = [&](double v) { return lit(ScalarVal::from_double(v)); };
  auto col = std::make_shared<Expr>();
  col->node = ExprColumn{"g"};
  ExprApply ap;
  ap.function = "omle.functions.map_values";
  ap.args = {col, str("a"), dbl(1.0 / 3), str("b"), dbl(2.0 / 3)};
  auto expr = std::make_shared<Expr>();
  expr->node = ap;
  AttrVal expr_attr;
  expr_attr.expr = expr;
  exec_n(vs, 2, "omle.core", "Derive", {"g"}, {"y"}, {{"expr", expr_attr}});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.get(0, 0), 1.0 / 3);
  EXPECT_EQ(y.get(1, 0), 2.0 / 3);
}

TEST_F(OpF64Test, KnnRanksNeighboursInDouble) {
  auto vs = make_vs();
  // Two training points whose distances to the query differ only in double.
  put_const_f64("train_x", 3, 1, {0.0, kBeyondF32Frac, 100.0});
  put_const_f64("train_y", 3, 1, {10.0, 20.0, 30.0});
  vs.put("q", Td(1, 1, {kBeyondF32Frac}));
  exec_n(vs, 1, "omle.ml", "KNN", {"q"}, {"y"},
         {{"train_features", atensor("train_x")},
          {"train_targets", atensor("train_y")},
          {"n_neighbors", aint({1})},
          {"task", astr("regression")}});
  // The exact match must win: distance 0 to the second training row.
  EXPECT_DOUBLE_EQ(vs.get("y").get(0, 0), 20.0);
}

TEST_F(OpF64Test, ConcatOfMixedWidthsKeepsFloat64) {
  auto vs = make_vs();
  vs.put("a", Td(1, 1, {kBeyondF32Int}));
  vs.put("b", Tf(1, 1, {2.0f}));
  exec_n(vs, 1, "omle.core", "Concat", {"a", "b"}, {"y"});
  const Tensor& y = vs.get("y");
  EXPECT_TRUE(is_f64(y));
  EXPECT_EQ(y.get(0, 0), kBeyondF32Int);
}

}  // namespace

// ── OrdinalEncoder: indexed lookup for large tables ──────────────────────────
//
// Blocks of at least 32 categories are looked up through a hash index instead
// of a scan. The answers must not change: first occurrence of a duplicate wins,
// unseen values get the feature's default, a NaN probe matches nothing, and
// -0.0 finds the category 0.

TEST_F(OpF64Test, OrdinalEncoderLargeStringTableMatchesScan) {
  std::vector<std::string> cats;
  std::vector<double> vals;
  for (int i = 0; i < 100; ++i) {
    cats.push_back("c" + std::to_string(i));
    vals.push_back(10.0 + i);
  }
  cats[60] = "c7";  // duplicate: the first "c7" (position 7) must win
  put_const_str("cats", cats);
  put_const_f64("vals", 1, 100, vals);
  put_const_f64("defs", 1, 1, {-5.0});
  put_const("offs", 1, 2, {0.f, 100.f});
  auto vs = make_vs();
  vs.put("x", Tstr(4, 1, {"c0", "c99", "c7", "nope"}));
  exec_n(vs, 4, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("cats")},
          {"category_offsets", atensor("offs")},
          {"encoded_values", atensor("vals")},
          {"default_values", atensor("defs")}});
  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.get(0, 0), 10.0);
  EXPECT_EQ(y.get(1, 0), 109.0);
  EXPECT_EQ(y.get(2, 0), 17.0);  // first "c7", not position 60
  EXPECT_EQ(y.get(3, 0), -5.0);
}

TEST_F(OpF64Test, OrdinalEncoderLargeNumericTableMatchesScan) {
  const int n = 64;
  std::vector<double> cats, vals;
  for (int i = 0; i < n; ++i) {
    cats.push_back(i * 1000.0);  // 0, 1000, ..., 63000
    vals.push_back(0.5 + i);
  }
  put_const_f64("cats", 1, n, cats);
  put_const_f64("vals", 1, n, vals);
  put_const_f64("defs", 1, 1, {-1.0});
  put_const("offs", 1, 2, {0.f, static_cast<float>(n)});
  auto vs = make_vs();
  vs.put("x",
         Td(4, 1,
            {63000.0, -0.0, std::numeric_limits<double>::quiet_NaN(), 1234.0}));
  exec_n(vs, 4, "omle.feature", "OrdinalEncoder", {"x"}, {"y"},
         {{"categories", atensor("cats")},
          {"category_offsets", atensor("offs")},
          {"encoded_values", atensor("vals")},
          {"default_values", atensor("defs")}});
  const Tensor& y = vs.get("y");
  EXPECT_EQ(y.get(0, 0), 63.5);
  EXPECT_EQ(y.get(1, 0), 0.5);   // -0.0 == 0.0
  EXPECT_EQ(y.get(2, 0), -1.0);  // NaN matches nothing
  EXPECT_EQ(y.get(3, 0), -1.0);  // unseen
}

// ---- Paths the converters' models do not reach (from a coverage run) ------

namespace {

// column * 2, the literal FLOAT64 (double_value), FLOAT32 (float_value) or
// an integer.
std::shared_ptr<Expr> times_two(
    const std::string& column, ScalarVal::Kind kind = ScalarVal::Kind::Double) {
  auto e = std::make_shared<Expr>();
  ExprApply ap;
  ap.function = "mul";
  auto col = std::make_shared<Expr>();
  col->node = ExprColumn{column};
  auto two = std::make_shared<Expr>();
  ScalarVal sv = kind == ScalarVal::Kind::Float ? ScalarVal::from_float(2.0f)
                 : kind == ScalarVal::Kind::Int ? ScalarVal::from_int(2)
                                                : ScalarVal::from_double(2.0);
  two->node = ExprLiteral{sv};
  ap.args = {col, two};
  e->node = ap;
  return e;
}

}  // namespace

TEST_F(OpF64Test, DeriveLiteralsSetThePrecision) {
  // Format 0.6.2: float32 x times a FLOAT64 literal is float64, times a
  // FLOAT32 or an integer literal float32.
  for (auto [kind, f64] : {std::pair{ScalarVal::Kind::Double, true},
                           std::pair{ScalarVal::Kind::Float, false},
                           std::pair{ScalarVal::Kind::Int, false}}) {
    auto vs = make_vs();
    vs.put("x", Tf(2, 1, {1.5f, -2.0f}));
    AttrVal expr_attr;
    expr_attr.expr = times_two("x", kind);
    exec_n(vs, 2, "omle.core", "Derive", {"x"}, {"y"}, {{"expr", expr_attr}});
    const Tensor& y = vs.get("y");
    EXPECT_EQ(is_f64(y), f64) << static_cast<int>(kind);
    EXPECT_EQ(y.get(0, 0), 3.0);
    EXPECT_EQ(y.get(1, 0), -4.0);
  }
}

TEST_F(OpF64Test, ConstantsSetANodesPrecision) {
  // A FLOAT64 mean widens float32 data, a FLOAT32 one narrows float64 data.
  for (auto [x_f64, mean_f64] :
       {std::pair{false, true}, std::pair{true, false}}) {
    auto vs = make_vs();
    if (x_f64)
      vs.put("x", Td(1, 1, {0.1}));
    else
      vs.put("x", Tf(1, 1, {0.1f}));
    AttrVal mean;
    mean.kind = AttrVal::Kind::Floats;
    mean.floats = {0.0};
    OperatorNode node;
    node.domain = "omle.feature";
    node.op = "StandardScaler";
    node.in_names = {"x"};
    node.out_names = {"y"};
    node.attrs = {{"mean", mean}};
    node.const_width = mean_f64 ? 64 : 32;
    ASSERT_TRUE(node.execute(vs, 1).ok());
    EXPECT_EQ(is_f64(vs.get("y")), mean_f64);
    EXPECT_EQ(is_f64(vs.get("x")), x_f64);  // the input itself is unchanged
  }
}

TEST_F(OpF64Test, Float32ScalerRoundsAfterEachStep) {
  // FLOAT32 mean and scale: (x - mean) / scale in float32, rounded after the
  // subtraction as well, as scikit-learn computes it on float32 data. In
  // double with one rounding at the end, this row gives -1.5523269f.
  const float x = 14415.9609375f, m = 151833.265625f, s = 88523.4296875f;
  const float want = (x - m) / s;
  ASSERT_EQ(want, -1.552327036857605f);
  for (const char* op : {"StandardScaler", "RobustScaler"}) {
    auto vs = make_vs();
    vs.put("x", Tf(1, 1, {x}));
    put_const("m", 1, 1, {m});
    put_const("s", 1, 1, {s});
    OperatorNode node;
    node.domain = "omle.feature";
    node.op = op;
    node.in_names = {"x"};
    node.out_names = {"y"};
    const bool robust = std::string(op) == "RobustScaler";
    node.attrs = {{robust ? "center" : "mean", atensor("m")},
                  {"scale", atensor("s")}};
    node.const_width = 32;
    ASSERT_TRUE(node.execute(vs, 1).ok()) << op;
    EXPECT_FALSE(is_f64(vs.get("y"))) << op;
    EXPECT_EQ(vs.get("y").at(0, 0), want) << op;
  }
}

TEST_F(OpF64Test, Float32NormalizerDividesByTheNorm) {
  // A row divided by its max norm has an exact 1 where the maximum was.
  // Compiled as x * (1 / n), which -ffast-math allows, it came out
  // 0.99999994f; the build keeps divisions with -fno-reciprocal-math, and on
  // x86 with -mrecip=none (GCC's vectorized rcpps division).
  auto vs = make_vs();
  vs.put("x", Tf(1, 4, {0.40373525f, 76.542145f, 87672.555f, 10.123978f}));
  exec_n(vs, 1, "omle.feature", "Normalizer", {"x"}, {"y"},
         {{"norm", astr("max")}});
  const Tensor& y = vs.get("y");
  EXPECT_FALSE(is_f64(y));
  EXPECT_EQ(y.at(0, 2), 1.0f);
  EXPECT_EQ(y.at(0, 0), 0.40373525f / 87672.555f);
}

TEST_F(OpF64Test, DeriveWithoutAnExpressionIsAnError) {
  auto vs = make_vs();
  vs.put("x", Td(1, 1, {1.0}));
  OperatorNode node;
  node.domain = "omle.core";
  node.op = "Derive";
  node.in_names = {"x"};
  node.out_names = {"y"};
  EXPECT_FALSE(node.execute(vs, 1).ok());
}

TEST_F(OpF64Test, WeightedSumOfOneInputWeighsEachColumn) {
  // Spark's ElementwiseProduct: one input, a weight per column, as a float
  // list or as a tensor.
  auto vs = make_vs();
  vs.put("x", Td(2, 3, {1, 2, 3, 4, 5, 6}));
  exec_n(vs, 2, "omle.core", "WeightedSum", {"x"}, {"y"},
         {{"weights", afloats({2.0, 0.5, -1.0})}});
  const Tensor& y = vs.get("y");
  ASSERT_EQ(y.n_cols, 3);
  EXPECT_EQ(y.get(0, 0), 2.0);
  EXPECT_EQ(y.get(0, 1), 1.0);
  EXPECT_EQ(y.get(1, 2), -6.0);
  put_const("w", 1, 3, {3.0f, 1.0f, 0.0f});
  exec_n(vs, 2, "omle.core", "WeightedSum", {"x"}, {"z"},
         {{"weights", atensor("w")}});
  EXPECT_EQ(vs.get("z").get(1, 0), 12.0);
  EXPECT_EQ(vs.get("z").get(1, 2), 0.0);
}

TEST_F(OpF64Test, SplineTransformerFloat32AgreesWithFloat64InEveryMode) {
  // Cubic splines on knots 0 .. 4 (augmented by 3 on each side), evaluated
  // inside the range and on both sides of it.
  put_const(
      "knots3", 11, 1,
      {-3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
  const std::vector<double> xs = {-2.5, -0.25, 0.0, 1.3, 2.75, 4.0, 5.5};
  std::vector<float> xf(xs.begin(), xs.end());
  for (const char* mode :
       {"constant", "linear", "continue", "periodic", "error"}) {
    SCOPED_TRACE(mode);
    auto vs = make_vs();
    vs.put("xf", Tf(7, 1, xf));
    vs.put("xd", Td(7, 1, xs));
    const AttributeMap attrs = {{"knots", atensor("knots3")},
                                {"degree", aint({3})},
                                {"extrapolation", astr(mode)},
                                {"include_bias", abool(true)}};
    exec_n(vs, 7, "omle.feature", "SplineTransformer", {"xf"}, {"yf"}, attrs);
    exec_n(vs, 7, "omle.feature", "SplineTransformer", {"xd"}, {"yd"}, attrs);
    const Tensor& yf = vs.get("yf");
    const Tensor& yd = vs.get("yd");
    ASSERT_EQ(yf.n_cols, yd.n_cols);
    for (int r = 0; r < 7; ++r)
      for (int c = 0; c < yd.n_cols; ++c) {
        if (std::isnan(yd.get(r, c))) {
          EXPECT_TRUE(std::isnan(yf.get(r, c))) << r << "," << c;
        } else {
          EXPECT_NEAR(yf.get(r, c), yd.get(r, c), 1e-5) << r << "," << c;
        }
      }
  }
}

TEST_F(OpF64Test, SplineTransformerMissingValues) {
  put_const("knots1", 5, 1, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f});
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const char* policy : {"error", "zeros"}) {
    SCOPED_TRACE(policy);
    auto vs = make_vs();
    vs.put("x", Td(1, 1, {nan}));
    exec_n(vs, 1, "omle.feature", "SplineTransformer", {"x"}, {"y"},
           {{"knots", atensor("knots1")},
            {"degree", aint({1})},
            {"handle_missing", astr(policy)}});
    const Tensor& y = vs.get("y");
    for (int c = 0; c < y.n_cols; ++c) {
      if (std::string(policy) == "zeros")
        EXPECT_EQ(y.get(0, c), 0.0);
      else
        EXPECT_TRUE(std::isnan(y.get(0, c)));
    }
  }
}

TEST_F(OpF64Test, SplineTransformerRejectsMissingKnotsAndUnknownModes) {
  put_const("knots1", 5, 1, {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f});
  auto run = [&](AttributeMap attrs) {
    auto vs = make_vs();
    vs.put("x", Td(1, 1, {0.5}));
    OperatorNode node;
    node.domain = "omle.feature";
    node.op = "SplineTransformer";
    node.in_names = {"x"};
    node.out_names = {"y"};
    node.attrs = std::move(attrs);
    return node.execute(vs, 1);
  };
  EXPECT_FALSE(run({{"degree", aint({1})}}).ok());
  EXPECT_FALSE(run({{"knots", atensor("knots1")},
                    {"degree", aint({1})},
                    {"extrapolation", astr("mirror")}})
                   .ok());
}
