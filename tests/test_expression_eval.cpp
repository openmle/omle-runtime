#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "expression_eval.h"
#include "runtime_tensor.h"

using namespace omle::rt::impl;

// Helpers to build test ValueStore with a named column.
static ValueStore make_vs(const std::string& name, std::vector<float> vals) {
  static ConstantStore cs;
  ValueStore vs(cs);
  Tensor t(static_cast<int>(vals.size()), 1);
  for (int i = 0; i < (int)vals.size(); ++i) t.at(i, 0) = vals[i];
  vs.put(name, std::move(t));
  return vs;
}

static ExprPtr col(const std::string& name) { return make_column(name); }
static ExprPtr lit(double v) { return make_literal(ScalarVal::from_double(v)); }
static ExprPtr app(const std::string& fn, std::vector<ExprPtr> args) {
  return make_apply(fn, std::move(args));
}

// -----------------------------------------------------------------------
// Expression evaluation
// -----------------------------------------------------------------------

TEST(ExprEval, Literal) {
  ConstantStore cs;
  ValueStore vs(cs);
  auto e = lit(7.0);
  auto r = eval_expr(*e, vs, 3).value();
  ASSERT_EQ((int)r.size(), 3);
  for (float v : r) EXPECT_FLOAT_EQ(v, 7.0f);
}

TEST(ExprEval, Column) {
  auto vs = make_vs("x", {1.0f, 2.0f, 3.0f});
  auto e = col("x");
  auto r = eval_expr(*e, vs, 3).value();
  EXPECT_FLOAT_EQ(r[0], 1.0f);
  EXPECT_FLOAT_EQ(r[1], 2.0f);
  EXPECT_FLOAT_EQ(r[2], 3.0f);
}

TEST(ExprEval, AddSubMulDiv) {
  auto vs = make_vs("x", {4.0f, 6.0f});
  int n = 2;
  EXPECT_FLOAT_EQ(eval_expr(*app("add", {col("x"), lit(2)}), vs, n).value()[0],
                  6.0f);
  EXPECT_FLOAT_EQ(
      eval_expr(*app("subtract", {col("x"), lit(2)}), vs, n).value()[0], 2.0f);
  EXPECT_FLOAT_EQ(
      eval_expr(*app("multiply", {col("x"), lit(3)}), vs, n).value()[0], 12.0f);
  EXPECT_FLOAT_EQ(
      eval_expr(*app("divide", {col("x"), lit(2)}), vs, n).value()[0], 2.0f);
}

TEST(ExprEval, Negate_Abs) {
  auto vs = make_vs("x", {-3.0f, 3.0f});
  auto r_neg = eval_expr(*app("negate", {col("x")}), vs, 2).value();
  EXPECT_FLOAT_EQ(r_neg[0], 3.0f);
  EXPECT_FLOAT_EQ(r_neg[1], -3.0f);

  auto r_abs = eval_expr(*app("abs", {col("x")}), vs, 2).value();
  EXPECT_FLOAT_EQ(r_abs[0], 3.0f);
  EXPECT_FLOAT_EQ(r_abs[1], 3.0f);
}

TEST(ExprEval, ExpLog) {
  auto vs = make_vs("x", {0.0f, 1.0f});
  auto r_exp = eval_expr(*app("exp", {col("x")}), vs, 2).value();
  EXPECT_NEAR(r_exp[0], 1.0f, 1e-5f);
  EXPECT_NEAR(r_exp[1], std::exp(1.0f), 1e-5f);

  auto r_log = eval_expr(*app("log", {col("x")}), vs, 2).value();
  EXPECT_NEAR(r_log[1], 0.0f, 1e-5f);  // log(1) = 0
}

TEST(ExprEval, Sqrt) {
  auto vs = make_vs("x", {4.0f, 9.0f});
  auto r = eval_expr(*app("sqrt", {col("x")}), vs, 2).value();
  EXPECT_NEAR(r[0], 2.0f, 1e-5f);
  EXPECT_NEAR(r[1], 3.0f, 1e-5f);
}

TEST(ExprEval, MinMax) {
  auto vs = make_vs("x", {3.0f, 7.0f});
  auto r_min = eval_expr(*app("min", {col("x"), lit(5)}), vs, 2).value();
  EXPECT_FLOAT_EQ(r_min[0], 3.0f);
  EXPECT_FLOAT_EQ(r_min[1], 5.0f);

  auto r_max = eval_expr(*app("max", {col("x"), lit(5)}), vs, 2).value();
  EXPECT_FLOAT_EQ(r_max[0], 5.0f);
  EXPECT_FLOAT_EQ(r_max[1], 7.0f);
}

TEST(ExprEval, Ternary_If) {
  auto vs = make_vs("x", {-1.0f, 1.0f});
  // if(x > 0, 10, -10) implemented as if(gt(x,0), 10, -10)
  auto cond = app("greater", {col("x"), lit(0)});
  auto e = app("if", {std::move(cond), lit(10), lit(-10)});
  auto r = eval_expr(*e, vs, 2).value();
  EXPECT_FLOAT_EQ(r[0], -10.0f);
  EXPECT_FLOAT_EQ(r[1], 10.0f);
}

TEST(ExprEval, Clamp) {
  auto vs = make_vs("x", {-5.0f, 0.5f, 10.0f});
  auto e = app("clamp", {col("x"), lit(0), lit(1)});
  auto r = eval_expr(*e, vs, 3).value();
  EXPECT_FLOAT_EQ(r[0], 0.0f);
  EXPECT_FLOAT_EQ(r[1], 0.5f);
  EXPECT_FLOAT_EQ(r[2], 1.0f);
}

TEST(ExprEval, Sigmoid) {
  auto vs = make_vs("x", {0.0f});
  auto r = eval_expr(*app("sigmoid", {col("x")}), vs, 1).value();
  EXPECT_NEAR(r[0], 0.5f, 1e-5f);
}

TEST(ExprEval, Relu) {
  auto vs = make_vs("x", {-2.0f, 0.0f, 3.0f});
  auto r = eval_expr(*app("relu", {col("x")}), vs, 3).value();
  EXPECT_FLOAT_EQ(r[0], 0.0f);
  EXPECT_FLOAT_EQ(r[1], 0.0f);
  EXPECT_FLOAT_EQ(r[2], 3.0f);
}

// -----------------------------------------------------------------------
// Predicate evaluation
// -----------------------------------------------------------------------

static PredPtr simple_pred(const std::string& col, SimpleOp op, double val) {
  PredSimple ps;
  ps.column = col;
  ps.op = op;
  ps.value = ScalarVal::from_double(val);
  return std::make_shared<Pred>(Pred{std::move(ps)});
}

TEST(PredEval, TrueFalse) {
  ConstantStore cs;
  ValueStore vs(cs);
  auto rt = eval_pred(*make_true_pred(), vs, 3).value();
  auto rf = eval_pred(*make_false_pred(), vs, 3).value();
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(rt[i]);
    EXPECT_FALSE(rf[i]);
  }
}

TEST(PredEval, SimpleComparisons) {
  auto vs = make_vs("x", {1.0f, 5.0f, 10.0f});

  auto lt = eval_pred(*simple_pred("x", SimpleOp::LT, 5.0), vs, 3).value();
  EXPECT_TRUE(lt[0]);
  EXPECT_FALSE(lt[1]);
  EXPECT_FALSE(lt[2]);

  auto le = eval_pred(*simple_pred("x", SimpleOp::LE, 5.0), vs, 3).value();
  EXPECT_TRUE(le[0]);
  EXPECT_TRUE(le[1]);
  EXPECT_FALSE(le[2]);

  auto eq = eval_pred(*simple_pred("x", SimpleOp::EQ, 5.0), vs, 3).value();
  EXPECT_FALSE(eq[0]);
  EXPECT_TRUE(eq[1]);
  EXPECT_FALSE(eq[2]);

  auto ne = eval_pred(*simple_pred("x", SimpleOp::NE, 5.0), vs, 3).value();
  EXPECT_TRUE(ne[0]);
  EXPECT_FALSE(ne[1]);
  EXPECT_TRUE(ne[2]);
}

TEST(PredEval, IsMissingIsNotMissing) {
  auto vs = make_vs("x", {1.0f, std::numeric_limits<float>::quiet_NaN()});

  auto is_miss =
      eval_pred(*simple_pred("x", SimpleOp::IsMissing, 0.0), vs, 2).value();
  auto is_not_miss =
      eval_pred(*simple_pred("x", SimpleOp::IsNotMissing, 0.0), vs, 2).value();

  EXPECT_FALSE(is_miss[0]);
  EXPECT_TRUE(is_miss[1]);
  EXPECT_TRUE(is_not_miss[0]);
  EXPECT_FALSE(is_not_miss[1]);
}

TEST(PredEval, SetPredicate) {
  auto vs = make_vs("x", {1.0f, 2.0f, 3.0f, 4.0f});

  PredSet ps;
  ps.column = "x";
  ps.op = SetOp::In;
  ps.values = {ScalarVal::from_double(2.0), ScalarVal::from_double(4.0)};
  auto pred = std::make_shared<Pred>(Pred{std::move(ps)});
  auto r = eval_pred(*pred, vs, 4).value();

  EXPECT_FALSE(r[0]);
  EXPECT_TRUE(r[1]);
  EXPECT_FALSE(r[2]);
  EXPECT_TRUE(r[3]);
}

TEST(PredEval, CompoundAnd) {
  auto vs = make_vs("x", {1.0f, 5.0f, 10.0f});

  // x >= 2 AND x <= 8
  PredCompound pc;
  pc.op = BoolOp::And;
  pc.children.push_back(simple_pred("x", SimpleOp::GE, 2.0));
  pc.children.push_back(simple_pred("x", SimpleOp::LE, 8.0));
  auto pred = std::make_shared<Pred>(Pred{std::move(pc)});
  auto r = eval_pred(*pred, vs, 3).value();

  EXPECT_FALSE(r[0]);  // 1 < 2
  EXPECT_TRUE(r[1]);   // 2 <= 5 <= 8
  EXPECT_FALSE(r[2]);  // 10 > 8
}

TEST(PredEval, CompoundOr) {
  auto vs = make_vs("x", {1.0f, 5.0f, 10.0f});

  // x < 3 OR x > 8
  PredCompound pc;
  pc.op = BoolOp::Or;
  pc.children.push_back(simple_pred("x", SimpleOp::LT, 3.0));
  pc.children.push_back(simple_pred("x", SimpleOp::GT, 8.0));
  auto pred = std::make_shared<Pred>(Pred{std::move(pc)});
  auto r = eval_pred(*pred, vs, 3).value();

  EXPECT_TRUE(r[0]);
  EXPECT_FALSE(r[1]);
  EXPECT_TRUE(r[2]);
}

// -----------------------------------------------------------------------
// The omle.functions registry, as the spec defines each function
// -----------------------------------------------------------------------

namespace {
ExprPtr slit(const std::string& v) {
  return make_literal(ScalarVal::from_string(v));
}
const double kNull = std::numeric_limits<double>::quiet_NaN();
std::vector<double> num(const ExprPtr& e, const ValueStore& vs, int n) {
  return eval_expr(*e, vs, n).value();
}
std::vector<std::string> str(const ExprPtr& e, const ValueStore& vs, int n) {
  return eval_string_expr(*e, vs, n).value().v;  // a null reads as ""
}
// Which rows of a string expression are null.
std::vector<uint8_t> str_nulls(const ExprPtr& e, const ValueStore& vs, int n) {
  return eval_string_expr(*e, vs, n).value().null;
}
double one(const std::string& fn, std::vector<double> args) {
  ConstantStore cs;
  ValueStore vs(cs);
  std::vector<ExprPtr> a;
  for (double v : args) a.push_back(lit(v));
  return num(app(fn, std::move(a)), vs, 1)[0];
}
}  // namespace

TEST(Functions, ModTakesTheSignOfTheDividend) {
  EXPECT_EQ(one("mod", {7, 3}), 1);
  EXPECT_EQ(one("mod", {-7, 3}), -1);
  EXPECT_EQ(one("mod", {7, -3}), 1);
  EXPECT_EQ(one("mod", {5.5, 2}), 1.5);
  EXPECT_TRUE(std::isnan(one("mod", {1, 0})));
  EXPECT_EQ(one("floordiv", {-7, 2}), -4);
  EXPECT_TRUE(std::isnan(one("floordiv", {1, 0})));
  EXPECT_TRUE(std::isnan(one("div", {1, 0})));
}

TEST(Functions, NullsAreStrictExceptForAndOrAndTheNullTests) {
  EXPECT_TRUE(std::isnan(one("equal", {kNull, 1})));
  EXPECT_TRUE(std::isnan(one("less_than", {1, kNull})));
  EXPECT_TRUE(std::isnan(one("not", {kNull})));
  EXPECT_TRUE(std::isnan(one("xor", {kNull, 0})));
  EXPECT_TRUE(std::isnan(one("min", {kNull, 1})));
  EXPECT_TRUE(std::isnan(one("pow", {1, kNull})));
  EXPECT_TRUE(std::isnan(one("sign", {kNull})));
  EXPECT_EQ(one("and", {kNull, 0}), 0);
  EXPECT_TRUE(std::isnan(one("and", {kNull, 1})));
  EXPECT_EQ(one("or", {kNull, 1}), 1);
  EXPECT_TRUE(std::isnan(one("or", {kNull, 0})));
  EXPECT_TRUE(std::isinf(one("hypot", {INFINITY, kNull})));
  EXPECT_TRUE(std::isnan(one("if", {kNull, 1, 2})));
  EXPECT_EQ(one("isnull", {kNull}), 1);
  EXPECT_TRUE(std::isnan(one("log", {0})));
}

TEST(Functions, VariadicAndMembership) {
  EXPECT_EQ(one("sum", {1, 2, 3}), 6);
  EXPECT_EQ(one("avg", {1, 2, 6}), 3);
  EXPECT_EQ(one("product", {2, 3, 4}), 24);
  EXPECT_EQ(one("in", {2, 1, 2, 3}), 1);
  EXPECT_EQ(one("not_in", {2, 1, 2, 3}), 0);
  EXPECT_TRUE(std::isnan(one("in", {kNull, 1})));
  EXPECT_EQ(one("threshold", {2, 1}), 1);
  EXPECT_EQ(one("clip", {5, 0, 1}), 1);
}

TEST(Functions, Distributions) {
  EXPECT_NEAR(one("erf", {0.5}), 0.5204998778130465, 1e-15);
  EXPECT_NEAR(one("stdNormalPDF", {1}), 0.24197072451914337, 1e-15);
  EXPECT_NEAR(one("stdNormalCDF", {-1.5}), 0.06680720126885807, 1e-15);
  EXPECT_NEAR(one("stdNormalIDF", {0.975}), 1.959963984540054, 1e-12);
  EXPECT_TRUE(std::isinf(one("stdNormalIDF", {0})));
  EXPECT_TRUE(std::isnan(one("stdNormalIDF", {1.5})));
  EXPECT_NEAR(one("normalPDF", {3, 1, 2}), 0.12098536225957168, 1e-15);
  EXPECT_NEAR(one("normalCDF", {3, 1, 2}), 0.8413447460685429, 1e-15);
  EXPECT_NEAR(one("normalIDF", {0.5, 1, 2}), 1, 1e-15);
  EXPECT_TRUE(std::isnan(one("normalPDF", {3, 1, 0})));
}

TEST(Functions, Dates) {
  EXPECT_EQ(one("dateDaysSinceYear", {0, 1970}), 0);      // 1970-01-01
  EXPECT_EQ(one("dateDaysSinceYear", {19723, 2024}), 0);  // 2024-01-01
  EXPECT_EQ(one("dateDaysSinceYear", {19723, 2000}), 8766);
  EXPECT_EQ(one("dateDaysSinceYear", {-1, 1970}), -1);
  EXPECT_EQ(one("dateDaysSinceYear", {0, 1600}), 135140);
  EXPECT_EQ(one("dateSecondsSinceYear", {1704067261500.0, 2024}), 61.5);
  EXPECT_EQ(one("dateSecondsSinceMidnight", {3600}), 3600);
}

TEST(Functions, CastAndMapValues) {
  ConstantStore cs;
  ValueStore vs(cs);
  vs.put("s", Tensor::strings(3, 1, {" 2.5", "x", "-3"}));
  vs.put("x", Tensor::from_doubles(4, 1, {1.0, 2.0, 7.0, kNull}));
  auto c = num(app("cast", {col("s"), slit("INT64")}), vs, 3);
  EXPECT_EQ(c[0], 2);
  EXPECT_TRUE(std::isnan(c[1]));
  EXPECT_EQ(c[2], -3);
  EXPECT_FALSE(eval_expr(*app("cast", {lit(1), lit(2)}), vs, 1).ok());
  EXPECT_EQ(str(app("cast", {col("x"), slit("STRING")}), vs, 4),
            (std::vector<std::string>{"1", "2", "7", ""}));
  ConstantStore cs2;
  ValueStore v2(cs2);
  v2.put("y", Tensor::from_doubles(5, 1, {0.001, 1e-7, 100000, 1.5e21, -2.5}));
  EXPECT_EQ(
      str(app("cast", {col("y"), slit("STRING")}), v2, 5),
      (std::vector<std::string>{"0.001", "1e-7", "100000", "1.5e+21", "-2.5"}));
  // pairs, then a default; a null x stays null.
  auto m = num(
      app("map_values", {col("x"), lit(1), lit(10), lit(2), lit(20), lit(-1)}),
      vs, 4);
  EXPECT_EQ(m[0], 10);
  EXPECT_EQ(m[1], 20);
  EXPECT_EQ(m[2], -1);
  EXPECT_TRUE(std::isnan(m[3]));
  EXPECT_EQ(str(app("map_values", {col("s"), slit("x"), slit("ex"), slit("?")}),
                vs, 3),
            (std::vector<std::string>{"?", "ex", "?"}));
}

TEST(Functions, Strings) {
  ConstantStore cs;
  ValueStore vs(cs);
  vs.put("s", Tensor::strings(
                  2, 1,
                  {"\xCE\xA3\xCE\x99\xCE\xA3\xCE\xA5\xCE\xA6\xCE\x9F\xCE\xA3",
                   "  a b  "}));
  // Greek final sigma: ΣΙΣΥΦΟΣ lowers to σισυφος with ς last.
  EXPECT_EQ(str(app("lower", {col("s")}), vs, 2)[0],
            "\xCF\x83\xCE\xB9\xCF\x83\xCF\x85\xCF\x86\xCE\xBF\xCF\x82");
  EXPECT_EQ(str(app("trim", {col("s")}), vs, 2)[1], "a b");
  // substring is 0-based; a negative start or length is null ("").
  EXPECT_EQ(str(app("substring", {col("s"), lit(1), lit(2)}), vs, 2)[1], " a");
  EXPECT_EQ(str(app("substring", {col("s"), lit(-1), lit(2)}), vs, 2)[1], "");
  EXPECT_EQ(str(app("substring", {col("s"), lit(5), lit(99)}), vs, 2)[1], "  ");
  EXPECT_EQ(num(app("less_than", {slit("abc"), slit("abd")}), vs, 1)[0], 1);
  EXPECT_EQ(num(app("in", {slit("b"), slit("a"), slit("b")}), vs, 1)[0], 1);
  EXPECT_EQ(str(app("if", {lit(kNull), slit("t"), slit("f")}), vs, 1)[0], "");
}

// A null string (missing) is not the empty string: is_missing sees it,
// coalesce skips it, a comparison with it is missing, concat with it is null.
TEST(Functions, NullStrings) {
  ConstantStore cs;
  ValueStore vs(cs);
  Tensor s = Tensor::strings(3, 1, {"a", "", ""});
  s.set_str_null(2, 0);  // rows: "a", "" (a value), null
  vs.put("s", std::move(s));
  EXPECT_EQ(num(app("is_missing", {col("s")}), vs, 3),
            (std::vector<double>{0, 0, 1}));
  EXPECT_EQ(num(app("is_not_missing", {col("s")}), vs, 3),
            (std::vector<double>{1, 1, 0}));
  EXPECT_EQ(str(app("coalesce", {col("s"), slit("z")}), vs, 3),
            (std::vector<std::string>{"a", "", "z"}));
  const auto eq = num(app("equal", {col("s"), slit("")}), vs, 3);
  EXPECT_EQ(eq[0], 0);
  EXPECT_EQ(eq[1], 1) << "\"\" equals \"\"";
  EXPECT_TRUE(std::isnan(eq[2])) << "null compares as missing";
  EXPECT_EQ(str_nulls(app("concat", {col("s"), slit("!")}), vs, 3),
            (std::vector<uint8_t>{0, 0, 1}));
  EXPECT_EQ(str_nulls(app("upper", {col("s")}), vs, 3),
            (std::vector<uint8_t>{0, 0, 1}));
  // map_values: a null x gives null; "" is a key like any other.
  auto mv =
      app("map_values", {col("s"), slit(""), slit("empty"), slit("other")});
  EXPECT_EQ(str(mv, vs, 3), (std::vector<std::string>{"other", "empty", ""}));
  EXPECT_EQ(str_nulls(mv, vs, 3), (std::vector<uint8_t>{0, 0, 1}));
}
