#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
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

// ── String and regular-expression functions (omle.functions 0.3) ───────────
// Expected values are Spark's (Java), which the registry follows.

namespace {
std::string s1(const char* fn, std::vector<ExprPtr> args) {
  ConstantStore cs;
  ValueStore vs(cs);
  return str(app(fn, std::move(args)), vs, 1)[0];
}
double n1(const char* fn, std::vector<ExprPtr> args) {
  ConstantStore cs;
  ValueStore vs(cs);
  return num(app(fn, std::move(args)), vs, 1)[0];
}
}  // namespace

TEST(Regex, Replace) {
  // Empty matches count, one right after a non-empty match too.
  EXPECT_EQ(s1("regex_replace", {slit("abc"), slit("b*"), slit("-")}),
            "-a--c-");
  EXPECT_EQ(s1("regex_replace",
               {slit("john@x.com"), slit("(\\w+)@"), slit("$1 at ")}),
            "john at x.com");
  EXPECT_EQ(
      s1("regex_replace", {slit("a1"), slit("(a)(b)?"), slit("[$2|$$|$x]")}),
      "[|$|$x]1");
  EXPECT_EQ(s1("regex_replace", {slit("AbA"), slit("(?i)a"), slit("x")}),
            "xbx");
  // \w is ASCII unless (?u): "ü" is not a word character there.
  EXPECT_EQ(s1("regex_replace", {slit("\xC3\xBC"
                                      "ber"),
                                 slit("\\w+"), slit("W")}),
            "\xC3\xBC"
            "W");
  EXPECT_EQ(s1("regex_replace", {slit("\xC3\xBC"
                                      "ber"),
                                 slit("(?u)\\w+"), slit("W")}),
            "W");
  EXPECT_EQ(s1("regex_replace", {slit("a.b.c"), slit("\\."), slit("")}), "abc");
  EXPECT_EQ(s1("regex_replace", {slit("aaa"), slit("a{2}"), slit("x")}), "xa");
  EXPECT_EQ(s1("regex_replace", {slit("<a><b>"), slit("<.+?>"), slit("_")}),
            "__");
}

TEST(Regex, MatchesExtractAndSplit) {
  EXPECT_EQ(n1("regex_matches", {slit("a\n"), slit("a$")}),
            1);  // $ before a final \n
  EXPECT_EQ(n1("regex_matches", {slit("xa\nb"), slit("^a")}), 0);
  EXPECT_EQ(n1("regex_matches", {slit("x12"), slit("\\d+")}), 1);
  EXPECT_EQ(n1("regex_matches", {slit("a b"), slit("a\\bb")}), 0);
  EXPECT_EQ(n1("regex_matches", {slit("a b"), slit("a\\b\\sb")}), 1);
  // \s is ASCII unless (?u) (U+00A0 is not in it); . leaves out \n alone.
  EXPECT_EQ(n1("regex_matches", {slit("a\xC2\xA0"
                                      "b"),
                                 slit("a\\sb")}),
            0);
  EXPECT_EQ(n1("regex_matches", {slit("a\xC2\xA0"
                                      "b"),
                                 slit("(?u)a\\sb")}),
            1);
  EXPECT_EQ(n1("regex_matches", {slit("a\rb"), slit("a.b")}), 1);
  EXPECT_EQ(
      s1("regex_extract", {slit("2024-05-06"), slit("(\\d+)-(\\d+)"), lit(2)}),
      "05");
  EXPECT_EQ(
      s1("regex_extract", {slit("2024-05-06"), slit("(\\d+)-(\\d+)"), lit(0)}),
      "2024-05");
  EXPECT_EQ(s1("regex_extract", {slit("none"), slit("(\\d+)"), lit(1)}), "");
  EXPECT_EQ(s1("regex_extract", {slit("a"), slit("(a)|(b)"), lit(2)}), "");
  // Every part, empty ones and trailing ones too; negative from the end.
  EXPECT_EQ(s1("regex_split_part", {slit("a,b,,c,"), slit(","), lit(2)}), "");
  EXPECT_EQ(s1("regex_split_part", {slit("a,b,,c,"), slit(","), lit(3)}), "c");
  EXPECT_EQ(s1("regex_split_part", {slit("a,b,,c,"), slit(","), lit(-1)}), "");
  EXPECT_EQ(s1("regex_split_part", {slit("a,b,,c,"), slit(","), lit(-2)}), "c");
  EXPECT_EQ(s1("regex_split_part", {slit("a,b"), slit(","), lit(9)}), "");
  EXPECT_EQ(s1("regex_split_part", {slit("a1b22c"), slit("\\d+"), lit(2)}),
            "c");
  // An empty match at the very start makes no leading empty part.
  EXPECT_EQ(s1("regex_split_part", {slit("abc"), slit(""), lit(0)}), "a");
  EXPECT_EQ(s1("regex_split_part", {slit("abc"), slit(""), lit(-1)}), "");
}

TEST(Regex, AnInvalidOrNonLiteralPatternIsAnError) {
  ConstantStore cs;
  ValueStore vs(cs);
  vs.put("p", Tensor::strings(1, 1, {"a"}));
  EXPECT_FALSE(
      eval_string_expr(*app("regex_replace", {slit("a"), slit("(a"), slit("")}),
                       vs, 1)
          .ok());
  EXPECT_FALSE(
      eval_string_expr(
          *app("regex_replace", {slit("a"), slit("(a)\\1"), slit("")}), vs, 1)
          .ok());
  EXPECT_FALSE(
      eval_expr(*app("regex_matches", {slit("a"), col("p")}), vs, 1).ok());
}

TEST(Functions, LikeFindAndTests) {
  EXPECT_EQ(n1("like", {slit("abc"), slit("a%")}), 1);
  EXPECT_EQ(n1("like", {slit("abc"), slit("a_c")}), 1);
  EXPECT_EQ(n1("like", {slit("abc"), slit("%b%")}), 1);
  EXPECT_EQ(n1("like", {slit("ab"), slit("a")}), 0);
  EXPECT_EQ(n1("like", {slit("a%c"), slit("a\\%c")}), 1);
  EXPECT_EQ(n1("like", {slit("abc"), slit("a\\%c")}), 0);
  EXPECT_EQ(n1("like", {slit("abc"), slit("abc\\")}),
            0);  // a lone trailing escape
  EXPECT_EQ(n1("like", {slit("Abc"), slit("a%")}), 0);  // case-sensitive
  EXPECT_EQ(n1("find", {slit("hello"), slit("l"), lit(0)}), 2);
  EXPECT_EQ(n1("find", {slit("hello"), slit("l"), lit(3)}), 3);
  EXPECT_EQ(n1("find", {slit("hello"), slit("z"), lit(0)}), -1);
  EXPECT_EQ(n1("find", {slit("h\xC3\xA9llo"), slit("l"), lit(0)}),
            2);  // code points
  EXPECT_EQ(n1("find", {slit("abc"), slit(""), lit(5)}), 3);
  EXPECT_EQ(n1("find", {slit("abc"), slit("a"), lit(-4)}), 0);
  EXPECT_EQ(n1("starts_with", {slit("hello"), slit("he")}), 1);
  EXPECT_EQ(n1("starts_with", {slit("hello"), slit("")}), 1);
  EXPECT_EQ(n1("ends_with", {slit("hello"), slit("lo")}), 1);
  EXPECT_EQ(n1("ends_with", {slit("lo"), slit("hello")}), 0);
  EXPECT_EQ(n1("contains", {slit("hello"), slit("ell")}), 1);
  EXPECT_EQ(n1("contains", {slit("hello"), slit("L")}), 0);
}

TEST(Functions, PadTranslateInitcap) {
  EXPECT_EQ(s1("lpad", {slit("hi"), lit(5), slit("ab")}), "abahi");
  EXPECT_EQ(s1("rpad", {slit("hi"), lit(5), slit("ab")}), "hiaba");
  EXPECT_EQ(s1("lpad", {slit("hello"), lit(2), slit("?")}), "he");
  EXPECT_EQ(s1("rpad", {slit("hello"), lit(2), slit("?")}), "he");
  EXPECT_EQ(s1("lpad", {slit("hi"), lit(5), slit("")}), "hi");
  EXPECT_EQ(s1("lpad", {slit("hi"), lit(0), slit("x")}), "");
  EXPECT_EQ(s1("lpad", {slit("\xC3\xA9"), lit(3), slit("\xC3\xA0")}),
            "\xC3\xA0\xC3\xA0\xC3\xA9");
  EXPECT_EQ(s1("translate", {slit("hello"), slit("lo"), slit("0")}), "he00");
  EXPECT_EQ(s1("translate", {slit("aab"), slit("aa"), slit("xy")}), "xxb");
  EXPECT_EQ(s1("initcap", {slit("hELLO wORLD")}), "Hello World");
  EXPECT_EQ(s1("initcap", {slit("a-b  c\td")}), "A-b  C\td");
  EXPECT_EQ(s1("initcap", {slit("\xC7\x86"
                                "emal")}),
            "\xC7\x85"
            "emal");  // dž -> Dž
  EXPECT_EQ(s1("ltrim", {slit("  a ")}), "a ");
  EXPECT_EQ(s1("rtrim", {slit("  a ")}), "  a");
}

TEST(Functions, StringFunctionsPropagateNull) {
  ConstantStore cs;
  ValueStore vs(cs);
  Tensor s = Tensor::strings(2, 1, {"a", ""});
  s.set_str_null(1, 0);
  vs.put("s", std::move(s));
  EXPECT_EQ(
      str_nulls(app("regex_replace", {col("s"), slit("a"), slit("b")}), vs, 2),
      (std::vector<uint8_t>{0, 1}));
  EXPECT_EQ(str_nulls(app("lpad", {col("s"), lit(3), slit("x")}), vs, 2),
            (std::vector<uint8_t>{0, 1}));
  EXPECT_TRUE(
      std::isnan(num(app("regex_matches", {col("s"), slit("a")}), vs, 2)[1]));
  EXPECT_TRUE(
      std::isnan(num(app("contains", {col("s"), slit("a")}), vs, 2)[1]));
}

TEST(Functions, CastParsesDecimals) {
  // Correctly rounded, overflow to inf and underflow to a subnormal or -0;
  // inf and infinity in any case; nan, a suffix or a lone sign are null.
  // omle.js's tests/unit/engine/strings.test.ts has the same cases.
  const auto cast = [](const char* s) {
    return n1("cast", {slit(s), slit("FLOAT64")});
  };
  EXPECT_EQ(cast("1e400"), std::numeric_limits<double>::infinity());
  EXPECT_EQ(cast("-1e-400"), 0.0);
  // The sign is read from the bits: these tests are built with -ffast-math,
  // under which GCC takes std::signbit(x) to be x < 0, false for -0.
  const double minus_zero = cast("-1e-400");
  uint64_t bits = 0;
  std::memcpy(&bits, &minus_zero, sizeof(bits));
  EXPECT_EQ(bits, uint64_t{1} << 63);
  EXPECT_EQ(cast("1e-310"), 1e-310);
  EXPECT_EQ(cast("0.1"), 0.1);
  EXPECT_EQ(cast(" 5. "), 5.0);
  EXPECT_EQ(cast("+.5e-1"), 0.05);
  EXPECT_EQ(cast("INFINITY"), std::numeric_limits<double>::infinity());
  EXPECT_EQ(cast("-inf"), -std::numeric_limits<double>::infinity());
  for (const char* bad :
       {"nan", "1.5d", "+", ".", "1e", "e3", "0x1p3", "1 2", ""})
    EXPECT_TRUE(std::isnan(cast(bad))) << bad;
}

// Dates and times. The expected values are Python's datetime's; omle.js's
// tests/unit/engine/datetime.test.ts has the same cases.
namespace {

std::vector<double> dt_eval(const char* fn, std::vector<ExprPtr> args,
                            const std::vector<double>& x, char kind) {
  ConstantStore cs;
  ValueStore vs(cs);
  vs.put("x", Tensor::from_doubles(static_cast<int>(x.size()), 1, x));
  vs.set_temporal_kind("x", kind);
  args.insert(args.begin(), col("x"));
  return num(app(fn, std::move(args)), vs, static_cast<int>(x.size()));
}

const std::vector<double> kDays = {19782, 0, -1, 18630, 11322, -135080};

}  // namespace

TEST(Dates, PartsOfADate) {
  using V = std::vector<double>;
  EXPECT_EQ(dt_eval("year", {}, kDays, 'D'),
            (V{2024, 1970, 1969, 2021, 2000, 1600}));
  EXPECT_EQ(dt_eval("quarter", {}, kDays, 'D'), (V{1, 1, 4, 1, 4, 1}));
  EXPECT_EQ(dt_eval("month", {}, kDays, 'D'), (V{2, 1, 12, 1, 12, 3}));
  EXPECT_EQ(dt_eval("day", {}, kDays, 'D'), (V{29, 1, 31, 3, 31, 1}));
  EXPECT_EQ(dt_eval("day_of_week", {}, kDays, 'D'), (V{4, 4, 3, 7, 7, 3}));
  EXPECT_EQ(dt_eval("day_of_year", {}, kDays, 'D'),
            (V{60, 1, 365, 3, 366, 61}));
  EXPECT_EQ(dt_eval("week_of_year", {}, kDays, 'D'), (V{9, 1, 1, 53, 52, 9}));
}

TEST(Dates, PartsOfATimestampInAZone) {
  using V = std::vector<double>;
  const V ts = {1709249415250.0, -1.0};
  EXPECT_EQ(dt_eval("day", {}, ts, 'T'), (V{29, 31}));
  EXPECT_EQ(dt_eval("hour", {}, ts, 'T'), (V{23, 23}));
  EXPECT_EQ(dt_eval("minute", {}, ts, 'T'), (V{30, 59}));
  EXPECT_EQ(dt_eval("second", {}, ts, 'T'), (V{15, 59}));
  EXPECT_EQ(dt_eval("month", {slit("+05:30")}, ts, 'T'), (V{3, 1}));
  EXPECT_EQ(dt_eval("hour", {slit("+05:30")}, ts, 'T'), (V{5, 5}));
  EXPECT_EQ(dt_eval("minute", {slit("+05:30")}, ts, 'T'), (V{0, 29}));
  EXPECT_EQ(dt_eval("to_date", {slit("+05:30")}, ts, 'T'), (V{19783, 0}));
  EXPECT_EQ(dt_eval("to_date", {}, ts, 'T'), (V{19782, -1}));
  EXPECT_FALSE(
      eval_expr(*app("hour", {lit(1.0)}), ValueStore(ConstantStore{}), 1).ok());
}

TEST(Dates, Arithmetic) {
  using V = std::vector<double>;
  const V d = {19753, 19782};  // 2024-01-31, 2024-02-29
  EXPECT_EQ(dt_eval("add_months", {lit(1.0)}, d, 'D'),
            (V{19782, 19811}));  // 02-29, 03-29
  EXPECT_EQ(dt_eval("add_months", {lit(-13.0)}, d, 'D'),
            (V{19357, 19386}));  // 2022-12-31, 2023-01-29
  EXPECT_EQ(dt_eval("date_add", {lit(-31.0)}, d, 'D'), (V{19722, 19751}));
  EXPECT_EQ(dt_eval("last_day", {}, d, 'D'), (V{19753, 19782}));
  EXPECT_EQ(dt_eval("date_trunc", {slit("month")}, d, 'D'), (V{19723, 19754}));
  EXPECT_EQ(dt_eval("date_trunc", {slit("week")}, d, 'D'),
            (V{19751, 19779}));  // Mondays
  EXPECT_EQ(dt_eval("date_trunc", {slit("quarter")}, d, 'D'),
            (V{19723, 19723}));
  EXPECT_EQ(dt_eval("to_timestamp", {slit("-08:00")}, d, 'D'),
            (V{19753 * 86400000.0 + 8 * 3600000.0,
               19782 * 86400000.0 + 8 * 3600000.0}));
  // months_between(2024-03-31, 2024-02-29): both last days, a whole month;
  // (2024-03-15, 2024-02-29): 1 + (15 - 29) / 31.
  {
    ConstantStore cs;
    ValueStore vs(cs);
    vs.put("e", Tensor::from_doubles(2, 1, {19813, 19797}));
    vs.put("s", Tensor::from_doubles(2, 1, {19782, 19782}));
    vs.set_temporal_kind("e", 'D');
    vs.set_temporal_kind("s", 'D');
    const auto m = num(app("months_between", {col("e"), col("s")}), vs, 2);
    EXPECT_EQ(m[0], 1.0);
    EXPECT_DOUBLE_EQ(m[1], 1.0 - 14.0 / 31.0);
  }
  EXPECT_EQ(dt_eval("date_trunc", {slit("hour"), slit("+05:30")},
                    V{1709249415250.0}, 'T')[0],
            1709249415250.0 - 15250.0);
  EXPECT_EQ(n1("make_date", {lit(2024.0), lit(2.0), lit(29.0)}), 19782);
  EXPECT_TRUE(std::isnan(n1("make_date", {lit(2023.0), lit(2.0), lit(29.0)})));
  EXPECT_EQ(n1("from_unix_seconds", {lit(1.001)}), 1001);
  EXPECT_EQ(n1("from_unix_seconds", {lit(-0.0005)}), -1);
}

TEST(Dates, Parsing) {
  const auto date = [](const char* s, const char* p) {
    return p ? n1("parse_date", {slit(s), slit(p)})
             : n1("parse_date", {slit(s)});
  };
  const auto ts = [](const char* s, const char* p, const char* z) {
    return n1("parse_timestamp", {slit(s), slit(p), slit(z)});
  };
  EXPECT_EQ(date("2024-02-29", nullptr), 19782);
  EXPECT_EQ(date(" 2024-2-9 ", nullptr), 19762);
  EXPECT_EQ(date("2024", nullptr), 19723);
  EXPECT_EQ(date("2024-02-29T10:00:00Z", nullptr), 19782);
  EXPECT_EQ(date("29/02/24", "dd/MM/yy"), 19782);
  EXPECT_EQ(date("2024.2.9", "yyyy.M.d"), 19762);
  for (const char* bad : {"2023-02-29", "2024-13-01", "24-01-01", "2024-01-01x",
                          "2024/01/01", ""})
    EXPECT_TRUE(std::isnan(date(bad, nullptr))) << bad;
  EXPECT_TRUE(std::isnan(date("2024-1-05", "yyyy-MM-dd")));
  EXPECT_EQ(ts("2024-02-29 23:30:15.25", "", "UTC"), 1709249415250.0);
  EXPECT_EQ(ts("2024-03-01T05:00:15.250+05:30", "", "UTC"), 1709249415250.0);
  EXPECT_EQ(ts("2024-03-01 05:00:15.250", "", "+05:30"), 1709249415250.0);
  EXPECT_EQ(ts("2024-03-01 05:00:15.2509", "", "+05:30"), 1709249415250.0);
  EXPECT_EQ(ts("01/03/2024 05:00:15.250 +05:30", "dd/MM/yyyy HH:mm:ss.SSS XXX",
               "UTC"),
            1709249415250.0);
  EXPECT_EQ(ts("20240301 0500 o'clock", "yyyyMMdd HHmm 'o''clock'", "+05:30"),
            1709249400000.0);
  EXPECT_TRUE(std::isnan(ts("2024-03-01 24:00", "", "UTC")));
  EXPECT_FALSE(eval_expr(*app("parse_date", {slit("x"), slit("yyyy-MM-dd E")}),
                         ValueStore(ConstantStore{}), 1)
                   .ok());
}

// The ISO forms and fractions as Spark reads them; omle.js's
// tests/unit/engine/datetime.test.ts has the same cases.
TEST(Dates, IsoFormsAndFractions) {
  const auto ts = [](const char* s, const char* p = "") {
    return n1("parse_timestamp", {slit(s), slit(p), slit("UTC")});
  };
  const auto date = [](const char* s) { return n1("parse_date", {slit(s)}); };
  EXPECT_EQ(ts("2024-01-05 10"), 1704448800000.0);  // an hour alone
  EXPECT_EQ(ts("2024-01-05T1"), 1704416400000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00."), 1704448800000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00 +05:30"), 1704429000000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00\t+05:30"), 1704429000000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00 UTC"), 1704448800000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00.5 +05:30"), 1704429000500.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00.Z"), 1704448800000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00 +5"), 1704430800000.0);
  EXPECT_EQ(ts("2024-01-05 10:00:00 +0530"), 1704429000000.0);
  for (const char* bad :
       {"2024-01-05 10:", "2024-01-05 10:00Z", "2024-01-05 10:00 +05:30",
        "2024-01-05 10Z", "2024-01-05 10:00:00 x", "2024-01-05 garbage"})
    EXPECT_TRUE(std::isnan(ts(bad))) << bad;
  for (const char* ok : {"2024-01-05 garbage", "2024-01-05T", " 2024-01-05 x ",
                         "2024-01-05  x", "2024-01-05 10:00 +05:30"})
    EXPECT_EQ(date(ok), 19727) << ok;
  for (const char* bad :
       {"2024-01-05x", "2024-01 x", "2024 x", "2024-01-05\tx", "2024-02-30 x"})
    EXPECT_TRUE(std::isnan(date(bad))) << bad;
  // A fraction of 1 to as many digits as S letters.
  EXPECT_EQ(ts("10:00:00.1", "HH:mm:ss.SS"), 36000100.0);
  EXPECT_EQ(ts("10:00:00.12", "HH:mm:ss.SS"), 36000120.0);
  EXPECT_EQ(ts("10000012", "HHmmssSSS"), 36000120.0);
  EXPECT_EQ(ts("10:00:00.123456789", "HH:mm:ss.SSSSSSSSS"), 36000123.0);
  EXPECT_TRUE(std::isnan(ts("10:00:00.123", "HH:mm:ss.SS")));
  EXPECT_TRUE(std::isnan(ts("10:00:00.", "HH:mm:ss.SSS")));
}

// number_to_string: Java's Double.toString (JDK 19 and later) and
// Float.toString, the values as the JDK writes them. omle.js's
// tests/unit/engine/format.test.ts has the same cases.
TEST(Format, NumberToStringAsJava) {
  const auto js = [](double x, const char* style) {
    ConstantStore cs;
    ValueStore vs(cs);
    return str(app("number_to_string", {lit(x), slit(style)}), vs, 1)[0];
  };
  const std::vector<std::pair<double, const char*>> doubles = {
      {1.0, "1.0"}, {0.001, "0.001"}, {1.0e-4, "1.0E-4"}, {1.0e7, "1.0E7"},
      {9999999.0, "9999999.0"}, {123456789.0, "1.23456789E8"},
      {0.1 + 0.2, "0.30000000000000004"}, {2e-3, "0.002"}, {-0.0, "-0.0"},
      {5e-324, "4.9E-324"}, {1.7976931348623157e308, "1.7976931348623157E308"},
      {1e21, "1.0E21"}, {100.5, "100.5"}, {12345.678, "12345.678"},
      {1e23, "1.0E23"}, {-2.5, "-2.5"}, {1.0 / 0.0, "Infinity"}};
  for (const auto& [x, want] : doubles) EXPECT_EQ(js(x, "java_double"), want) << x;
  const std::vector<std::pair<double, const char*>> floats = {
      {0.1, "0.1"}, {1.0e7, "1.0E7"}, {3.4028235e38, "3.4028235E38"}, {1.5, "1.5"},
      {123456.79, "123456.79"}, {1.0e-5, "1.0E-5"}, {-0.0, "-0.0"},
      // an exact tie between ...62 and ...63: the even digit, as Java
      {-419025.625, "-419025.62"}};
  for (const auto& [x, want] : floats) EXPECT_EQ(js(x, "java_float"), want) << x;
}

// format_date, the values as Java's DateTimeFormatter writes them.
TEST(Format, FormatDate) {
  ConstantStore cs;
  ValueStore vs(cs);
  vs.put("t", Tensor::from_doubles(2, 1, {1709249415250.0, -1.0}));
  vs.set_temporal_kind("t", 'T');
  vs.put("d", Tensor::from_doubles(2, 1, {19782, 0}));
  vs.set_temporal_kind("d", 'D');
  const auto f = [&](const char* x, const char* p, const char* z = nullptr) {
    std::vector<ExprPtr> args;
    args.push_back(col(x));
    args.push_back(slit(p));
    if (z) args.push_back(slit(z));
    return str(app("format_date", std::move(args)), vs, 2);
  };
  using V = std::vector<std::string>;
  EXPECT_EQ(f("t", "yyyy-MM-dd HH:mm:ss.SSS"),
            (V{"2024-02-29 23:30:15.250", "1969-12-31 23:59:59.999"}));
  EXPECT_EQ(f("t", "yyyy-MM-dd'T'HH:mm:ssXXX", "+05:30"),
            (V{"2024-03-01T05:00:15+05:30", "1970-01-01T05:29:59+05:30"}));
  EXPECT_EQ(f("t", "d/M/yy H:m:s.S XX"), (V{"29/2/24 23:30:15.2 Z", "31/12/69 23:59:59.9 Z"}));
  EXPECT_EQ(f("d", "yyyy-MM-dd"), (V{"2024-02-29", "1970-01-01"}));
  EXPECT_EQ(f("d", "yyyyMMdd HH:mm XXX", "-08:00"), (V{"20240229 00:00 -08:00", "19700101 00:00 -08:00"}));
  EXPECT_EQ(f("t", "HH 'o''clock' SSSSSS"), (V{"23 o'clock 250000", "23 o'clock 999000"}));
}
