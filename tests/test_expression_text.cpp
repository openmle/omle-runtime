// The expression syntax's shared test vectors (omle's
// tests/expression_syntax/cases.json), run against the loader's parser, and
// a 0.8 model whose expressions are text.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "expression_text.h"

namespace {

// ── A minimal JSON reader, for the vectors
// ────────────────────────────────────

struct Json {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  std::string s;  // a string, or a number's text
  std::vector<Json> arr;
  std::map<std::string, Json> obj;
  const Json* get(const std::string& k) const {
    auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& t) : t_(t) {}
  Json value() {
    ws();
    const char c = t_[i_];
    if (c == '{') return object();
    if (c == '[') return array();
    if (c == '"') {
      Json j;
      j.kind = Json::Str;
      j.s = string();
      return j;
    }
    if (t_.compare(i_, 4, "true") == 0) return i_ += 4, lit(true);
    if (t_.compare(i_, 5, "false") == 0) return i_ += 5, lit(false);
    if (t_.compare(i_, 4, "null") == 0) return i_ += 4, Json{};
    Json j;
    j.kind = Json::Num;
    const size_t start = i_;
    while (i_ < t_.size() &&
           std::string("+-0123456789.eE").find(t_[i_]) != std::string::npos)
      ++i_;
    j.s = t_.substr(start, i_ - start);
    return j;
  }

 private:
  const std::string& t_;
  size_t i_ = 0;
  static Json lit(bool b) {
    Json j;
    j.kind = Json::Bool;
    j.b = b;
    return j;
  }
  void ws() {
    while (i_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[i_])))
      ++i_;
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  std::string string() {
    std::string out;
    ++i_;
    while (t_[i_] != '"') {
      if (t_[i_] == '\\') {
        const char e = t_[++i_];
        if (e == 'n')
          out += '\n';
        else if (e == 't')
          out += '\t';
        else if (e == 'r')
          out += '\r';
        else if (e == 'b')
          out += '\b';
        else if (e == 'f')
          out += '\f';
        else if (e == 'u') {
          unsigned cp = std::stoul(t_.substr(i_ + 1, 4), nullptr, 16);
          i_ += 4;
          if (cp >= 0xD800 && cp < 0xDC00) {  // a surrogate pair
            const unsigned lo = std::stoul(t_.substr(i_ + 3, 4), nullptr, 16);
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            i_ += 6;
          }
          utf8(out, cp);
        } else {
          out += e;
        }
        ++i_;
      } else {
        out += t_[i_++];
      }
    }
    ++i_;
    return out;
  }
  Json array() {
    Json j;
    j.kind = Json::Arr;
    ++i_;
    ws();
    if (t_[i_] == ']') return ++i_, j;
    for (;;) {
      j.arr.push_back(value());
      ws();
      if (t_[i_++] == ']') return j;
    }
  }
  Json object() {
    Json j;
    j.kind = Json::Obj;
    ++i_;
    ws();
    if (t_[i_] == '}') return ++i_, j;
    for (;;) {
      ws();
      std::string k = string();
      ws();
      ++i_;  // ':'
      j.obj[k] = value();
      ws();
      if (t_[i_++] == '}') return j;
    }
  }
};

double json_double(const Json& j) {
  if (j.kind == Json::Str) {
    if (j.s == "NaN") return std::nan("");
    if (j.s == "Infinity") return INFINITY;
    if (j.s == "-Infinity") return -INFINITY;
    if (j.s == "-0") return -0.0;
  }
  return std::strtod(j.s.c_str(), nullptr);
}

bool same_double(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  return a == b && std::signbit(a) == std::signbit(b);
}

// Whether tree is the one the vector's JSON (omle's Expression.to_dict)
// describes; where says where the first difference is.
bool matches(const omle::expression_text::Node& e, const Json& j,
             std::string& where) {
  using Kind = omle::expression_text::Node::Kind;
  if (const Json* lit = j.get("literal")) {
    if (e.kind != Kind::Literal) return where = "not a literal", false;
    const auto& l = e.literal;
    if (const Json* v = lit->get("int_value"))
      return l.value_case() == omle::Scalar::kIntValue &&
                     l.int_value() == std::strtoll(v->s.c_str(), nullptr, 10)
                 ? true
                 : (where = "int " + v->s, false);
    if (const Json* v = lit->get("double_value"))
      return l.value_case() == omle::Scalar::kDoubleValue &&
                     same_double(l.double_value(), json_double(*v))
                 ? true
                 : (where = "double " + v->s, false);
    if (const Json* v = lit->get("float_value"))
      return l.value_case() == omle::Scalar::kFloatValue &&
                     same_double(l.float_value(),
                                 static_cast<float>(json_double(*v)))
                 ? true
                 : (where = "float " + v->s, false);
    if (const Json* v = lit->get("string_value"))
      return l.value_case() == omle::Scalar::kStringValue &&
                     l.string_value() == v->s
                 ? true
                 : (where = "string " + v->s, false);
    if (const Json* v = lit->get("bool_value"))
      return l.value_case() == omle::Scalar::kBoolValue &&
                     l.bool_value() == v->b
                 ? true
                 : (where = "bool", false);
    return where = "literal kind", false;
  }
  if (const Json* ref = j.get("ref")) {
    if (e.kind != Kind::Ref) return where = "not a ref", false;
    const std::string value =
        ref->kind == Json::Str ? ref->s : ref->get("value")->s;
    const std::string field =
        ref->kind == Json::Obj && ref->get("field") ? ref->get("field")->s : "";
    return e.ref.value() == value && e.ref.field() == field
               ? true
               : (where = "ref " + value + "." + field, false);
  }
  const Json* ap = j.get("apply");
  if (!ap || e.kind != Kind::Call) return where = "not a call", false;
  if (e.function != ap->get("function")->s)
    return where = "function " + e.function, false;
  const Json* args = ap->get("arguments");
  const size_t n = args ? args->arr.size() : 0;
  if (e.args.size() != n) return where = "arity of " + e.function, false;
  for (size_t k = 0; k < n; ++k)
    if (!matches(e.args[k], args->arr[k], where)) return false;
  return true;
}

const Json& vectors() {
  static const Json doc = [] {
    std::ifstream f(OMLE_SPEC_DIR "/tests/expression_syntax/cases.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    return JsonReader(text).value();
  }();
  return doc;
}

}  // namespace

TEST(ExpressionText, SharedVectors) {
  const Json* cases = vectors().get("cases");
  ASSERT_NE(cases, nullptr) << "no vectors at " OMLE_SPEC_DIR;
  int n_ok = 0, n_bad = 0;
  for (const Json& c : cases->arr) {
    const std::string& text = c.get("text")->s;
    if (const Json* tree = c.get("tree")) {
      ++n_ok;
      try {
        std::string where;
        EXPECT_TRUE(matches(omle::expression_text::parse(text), *tree, where))
            << text << ": " << where;
        EXPECT_TRUE(matches(omle::expression_text::parse(c.get("canonical")->s),
                            *tree, where))
            << c.get("canonical")->s << ": " << where;
      } catch (const std::exception& e) {
        ADD_FAILURE() << text << ": " << e.what();
      }
    } else {
      ++n_bad;
      const Json* err = c.get("error");
      try {
        omle::expression_text::parse(text);
        ADD_FAILURE() << text << " parsed";
      } catch (const omle::expression_text::SyntaxError& e) {
        EXPECT_EQ(e.line(), std::atoi(err->get("line")->s.c_str())) << text;
        EXPECT_EQ(e.column(), std::atoi(err->get("column")->s.c_str()))
            << text << ": " << e.what();
      }
    }
  }
  EXPECT_GT(n_ok, 50);
  EXPECT_GT(n_bad, 10);
}

TEST(ExpressionText, BareNamesResolveToTheModelsFunctionsFirst) {
  omle::expression_text::FunctionScope scope;
  scope.local.insert("twice");
  const auto e = omle::expression_text::parse("twice(x) + sqrt(x)", scope);
  EXPECT_EQ(e.args[0].function, "twice");
  EXPECT_EQ(e.args[1].function, "omle.functions.sqrt");
  EXPECT_THROW(omle::expression_text::parse("twice(x)"),
               omle::expression_text::SyntaxError);
}
