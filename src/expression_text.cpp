// The expression syntax's parser (omle docs/expression-syntax.md), the C++
// twin of omle's omle/ir/expression_text.py and omle.js's
// src/expression_text.ts; all three run omle's
// tests/expression_syntax/cases.json.
#include "expression_text.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

#include "function_names.h"

namespace omle::expression_text {
namespace {

constexpr const char* kStd = "omle.functions";

enum class Kind { Num, Str, Name, QName, Kw, Op, End };
enum class NumKind { Int, F32, F64 };

struct Tok {
  Kind kind;
  std::string text;  // source text; a keyword upper-cased; a name's value
  int line, col;
  NumKind num = NumKind::Int;
  int64_t i = 0;
  uint64_t magnitude = 0;  // an integer's digits, before a sign is applied
  bool int_overflow = false;
  double d = 0;
  float f = 0;
};

bool is_ident_start(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}
bool is_ident(char c) { return is_ident_start(c) || (c >= '0' && c <= '9'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

std::string upper(std::string s) {
  for (auto& c : s)
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

bool is_keyword(const std::string& up) {
  static const std::unordered_set<std::string> kw = {
      "AND",   "OR",  "NOT",      "IN",   "TRUE",
      "FALSE", "NAN", "INFINITY", "NANF", "INFINITYF"};
  return kw.count(up) > 0;
}

// A UTF-8 code point's length from its first byte.
int utf8_len(unsigned char c) {
  return c < 0x80         ? 1
         : (c >> 5) == 6  ? 2
         : (c >> 4) == 14 ? 3
         : (c >> 3) == 30 ? 4
                          : 1;
}

std::vector<Tok> lex(const std::string& text) {
  std::vector<Tok> toks;
  size_t i = 0;
  const size_t n = text.size();
  int line = 1, col = 1;
  auto err = [&](const std::string& m) { return SyntaxError(m, line, col); };
  // Advance over [from, to), counting lines and columns in code points.
  auto advance = [&](size_t from, size_t to) {
    for (size_t k = from; k < to;) {
      if (text[k] == '\n') {
        ++line;
        col = 1;
        ++k;
      } else {
        ++col;
        k += utf8_len(static_cast<unsigned char>(text[k]));
      }
    }
  };
  while (i < n) {
    const char c = text[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      advance(i, i + 1);
      ++i;
      continue;
    }
    Tok t{Kind::End, "", line, col};
    if (c == '\'' || c == '`') {
      const char q = c;
      std::string buf;
      size_t j = i + 1;
      for (;;) {
        if (j >= n)
          throw err(q == '\'' ? "unterminated string"
                              : "unterminated quoted name");
        if (text[j] == q) {
          if (j + 1 < n && text[j + 1] == q) {
            buf += q;
            j += 2;
            continue;
          }
          break;
        }
        buf += text[j++];
      }
      if (q == '`' && buf.empty()) throw err("empty quoted name");
      t.kind = q == '\'' ? Kind::Str : Kind::QName;
      t.text = std::move(buf);
      toks.push_back(std::move(t));
      advance(i, j + 1);
      i = j + 1;
      continue;
    }
    if (c == '"')
      throw err(
          "double quotes are not name quotes: quote a name with `backticks`, a "
          "string with 'single quotes'");
    if (is_digit(c) || (c == '.' && i + 1 < n && is_digit(text[i + 1]))) {
      size_t j = i;
      bool is_float = false;
      while (j < n && is_digit(text[j])) ++j;
      if (j < n && text[j] == '.') {
        is_float = true;
        ++j;
        while (j < n && is_digit(text[j])) ++j;
      }
      if (j < n && (text[j] == 'e' || text[j] == 'E')) {
        size_t k = j + 1;
        if (k < n && (text[k] == '+' || text[k] == '-')) ++k;
        if (k < n && is_digit(text[k])) {
          is_float = true;
          j = k;
          while (j < n && is_digit(text[j])) ++j;
        }
      }
      const std::string digits = text.substr(i, j - i);
      const bool f32 = j < n && (text[j] == 'f' || text[j] == 'F');
      if (f32) ++j;
      if (j < n && is_ident(text[j]))
        throw err(std::string("unexpected '") + text[j] +
                  "' after the number '" + text.substr(i, j - i) + "'");
      t.kind = Kind::Num;
      t.text = text.substr(i, j - i);
      if (f32) {
        t.num = NumKind::F32;
        t.f = std::strtof(digits.c_str(), nullptr);  // correctly rounded
      } else if (is_float) {
        t.num = NumKind::F64;
        t.d = std::strtod(digits.c_str(), nullptr);
      } else {
        t.num = NumKind::Int;
        uint64_t v = 0;
        for (char ch : digits) {
          const uint64_t d = static_cast<uint64_t>(ch - '0');
          if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) {
            t.int_overflow = true;
            break;
          }
          v = v * 10 + d;
        }
        t.magnitude = v;
      }
      toks.push_back(std::move(t));
      advance(i, j);
      i = j;
      continue;
    }
    if (is_ident_start(c)) {
      size_t j = i + 1;
      while (j < n && is_ident(text[j])) ++j;
      if (j < n && static_cast<unsigned char>(text[j]) >= 0x80)
        throw SyntaxError(
            "unexpected '" +
                text.substr(j, utf8_len(static_cast<unsigned char>(text[j]))) +
                "'",
            line, col + static_cast<int>(j - i));
      const std::string word = text.substr(i, j - i);
      const std::string up = upper(word);
      if (up == "NAN" || up == "NANF" || up == "INFINITY" ||
          up == "INFINITYF") {
        t.kind = Kind::Num;
        t.text = word;
        const bool f = up.back() == 'F';
        const double v = up.rfind("NAN", 0) == 0
                             ? std::numeric_limits<double>::quiet_NaN()
                             : std::numeric_limits<double>::infinity();
        t.num = f ? NumKind::F32 : NumKind::F64;
        t.d = v;
        t.f = static_cast<float>(v);
      } else if (is_keyword(up)) {
        t.kind = Kind::Kw;
        t.text = up;
      } else {
        t.kind = Kind::Name;
        t.text = word;
      }
      toks.push_back(std::move(t));
      advance(i, j);
      i = j;
      continue;
    }
    if (static_cast<unsigned char>(c) >= 0x80)
      throw err("unexpected '" +
                text.substr(i, utf8_len(static_cast<unsigned char>(c))) + "'");
    const std::string two = text.substr(i, 2);
    if (two == "<=" || two == ">=" || two == "!=" || two == "<>" ||
        two == "==") {
      t.kind = Kind::Op;
      t.text = two;
      toks.push_back(std::move(t));
      advance(i, i + 2);
      i += 2;
      continue;
    }
    if (std::string_view("+-*/%=<>(),.").find(c) != std::string_view::npos) {
      t.kind = Kind::Op;
      t.text = std::string(1, c);
      toks.push_back(std::move(t));
      advance(i, i + 1);
      ++i;
      continue;
    }
    throw err(std::string("unexpected character '") + c + "'");
  }
  toks.push_back(Tok{Kind::End, "", line, col});
  return toks;
}

const char* binary_fn(const std::string& op) {
  if (op == "+") return "add";
  if (op == "-") return "sub";
  if (op == "*") return "mul";
  if (op == "/") return "div";
  if (op == "%") return "mod";
  if (op == "=" || op == "==") return "equal";
  if (op == "!=" || op == "<>") return "not_equal";
  if (op == "<") return "less_than";
  if (op == "<=") return "less_or_equal";
  if (op == ">") return "greater_than";
  if (op == ">=") return "greater_or_equal";
  return nullptr;
}

bool is_comparison(const std::string& op) {
  return op == "=" || op == "==" || op == "!=" || op == "<>" || op == "<" ||
         op == "<=" || op == ">" || op == ">=";
}

class Parser {
 public:
  Parser(const std::string& text, const FunctionScope& scope)
      : toks_(lex(text)), scope_(scope) {}

  Node top() {
    if (tok().kind == Kind::End) throw err("empty expression");
    Node e = or_();
    if (tok().kind != Kind::End) throw err("unexpected '" + tok().text + "'");
    return e;
  }

 private:
  std::vector<Tok> toks_;
  size_t k_ = 0;
  const FunctionScope& scope_;

  const Tok& tok() const { return toks_[k_]; }
  const Tok& peek(size_t ahead = 1) const {
    return toks_[std::min(k_ + ahead, toks_.size() - 1)];
  }
  const Tok& next() { return toks_[k_++]; }
  SyntaxError err(const std::string& m) const { return err(m, tok()); }
  static SyntaxError err(const std::string& m, const Tok& t) {
    return SyntaxError(m, t.line, t.col);
  }
  bool is_op(const char* s) const {
    return tok().kind == Kind::Op && tok().text == s;
  }
  bool is_kw(const char* s) const {
    return tok().kind == Kind::Kw && tok().text == s;
  }

  void expect(const char* sign, const Tok* opened = nullptr) {
    if (is_op(sign)) {
      next();
      return;
    }
    std::string m = std::string("expected '") + sign + "'";
    if (opened)
      m += " to close '" + opened->text + "' at " +
           std::to_string(opened->line) + ":" + std::to_string(opened->col);
    m += tok().kind == Kind::End ? ", found the end of the text"
                                 : ", found '" + tok().text + "'";
    throw err(m);
  }

  static Node call(const std::string& fn, std::vector<Node> args) {
    Node e;
    e.kind = Node::Kind::Call;
    e.function = fn;
    e.args = std::move(args);
    return e;
  }
  static Node std_call(const char* fn, std::vector<Node> args) {
    return call(std::string(kStd) + "." + fn, std::move(args));
  }

  Node or_() {
    Node e = and_();
    while (is_kw("OR")) {
      next();
      e = std_call("or", {std::move(e), and_()});
    }
    return e;
  }
  Node and_() {
    Node e = not_();
    while (is_kw("AND")) {
      next();
      e = std_call("and", {std::move(e), not_()});
    }
    return e;
  }
  Node not_() {
    if (is_kw("NOT")) {
      next();
      return std_call("not", {not_()});
    }
    return comparison();
  }
  Node comparison() {
    Node e = additive();
    if (tok().kind == Kind::Op && is_comparison(tok().text)) {
      const std::string op = next().text;
      e = std_call(binary_fn(op), {std::move(e), additive()});
    } else if (is_kw("IN") || (is_kw("NOT") && peek().kind == Kind::Kw &&
                               peek().text == "IN")) {
      const bool negate = is_kw("NOT");
      if (negate) next();
      next();
      const Tok opened = tok();
      expect("(");
      std::vector<Node> args;
      args.push_back(std::move(e));
      args.push_back(or_());
      while (is_op(",")) {
        next();
        args.push_back(or_());
      }
      expect(")", &opened);
      e = std_call(negate ? "not_in" : "in", std::move(args));
    }
    if ((tok().kind == Kind::Op && is_comparison(tok().text)) || is_kw("IN"))
      throw err("comparisons do not chain: parenthesize one of them");
    return e;
  }
  Node additive() {
    Node e = term();
    while (is_op("+") || is_op("-")) {
      const std::string op = next().text;
      e = std_call(binary_fn(op), {std::move(e), term()});
    }
    return e;
  }
  Node term() {
    Node e = unary();
    while (is_op("*") || is_op("/") || is_op("%")) {
      const std::string op = next().text;
      e = std_call(binary_fn(op), {std::move(e), unary()});
    }
    return e;
  }
  Node unary() {
    if (is_op("-")) {
      const Tok minus = next();
      if (tok().kind == Kind::Num) return number(next(), true, &minus);
      return std_call("neg", {unary()});
    }
    if (is_op("+")) throw err("there is no unary '+'");
    return primary();
  }

  Node number(const Tok& t, bool negative, const Tok* at = nullptr) {
    Node e;
    auto* lit = &e.literal;
    switch (t.num) {
      case NumKind::Int: {
        const uint64_t limit =
            negative ? uint64_t{1} << 63 : (uint64_t{1} << 63) - 1;
        if (t.int_overflow || t.magnitude > limit)
          throw err("the integer " + std::string(negative ? "-" : "") + t.text +
                        " is outside int64",
                    at ? *at : t);
        lit->set_int_value(negative ? static_cast<int64_t>(0 - t.magnitude)
                                    : static_cast<int64_t>(t.magnitude));
        break;
      }
      case NumKind::F32:
        lit->set_float_value(negative ? -t.f : t.f);
        break;
      case NumKind::F64:
        lit->set_double_value(negative ? -t.d : t.d);
        break;
    }
    return e;
  }

  Node primary() {
    const Tok t = tok();
    if (t.kind == Kind::Num) {
      next();
      return number(t, false);
    }
    if (t.kind == Kind::Str) {
      next();
      Node e;
      e.literal.set_string_value(t.text);
      return e;
    }
    if (is_kw("TRUE") || is_kw("FALSE")) {
      next();
      Node e;
      e.literal.set_bool_value(t.text == "TRUE");
      return e;
    }
    if (is_op("(")) {
      next();
      Node e = or_();
      expect(")", &t);
      return e;
    }
    if (t.kind == Kind::Name || t.kind == Kind::QName) {
      std::vector<Tok> parts{next()};
      while (is_op(".") &&
             (peek().kind == Kind::Name || peek().kind == Kind::QName)) {
        next();
        parts.push_back(next());
      }
      if (is_op("(")) return call_of(parts);
      if (parts.size() > 2) {
        std::string joined;
        for (size_t k = 0; k < parts.size(); ++k)
          joined += (k ? "." : "") + parts[k].text;
        throw err("'" + joined +
                      "' is not a name: a reference is a value or value.field; "
                      "quote a "
                      "name that holds a dot",
                  parts[0]);
      }
      Node e;
      e.kind = Node::Kind::Ref;
      e.ref.set_value(parts[0].text);
      if (parts.size() == 2) e.ref.set_field(parts[1].text);
      return e;
    }
    if (t.kind == Kind::End)
      throw err("expected an operand, found the end of the text");
    throw err("expected an operand, found '" + t.text + "'");
  }

  std::vector<std::string> candidates(const std::string& bare) const {
    std::vector<std::string> out;
    for (const auto& ns : scope_.namespaces)
      for (const auto& known : omle::function_names::kNamespaces) {
        if (known.name != ns) continue;
        for (int k = 0; k < known.n_functions; ++k)
          if (known.functions[k] == bare) out.push_back(ns + "." + bare);
      }
    return out;
  }

  Node call_of(const std::vector<Tok>& parts) {
    const Tok opened = next();
    std::vector<Node> args;
    if (!is_op(")")) {
      args.push_back(or_());
      while (is_op(",")) {
        next();
        args.push_back(or_());
      }
    }
    expect(")", &opened);
    std::string name;
    if (parts.size() > 1) {
      for (size_t k = 0; k < parts.size(); ++k)
        name += (k ? "." : "") + parts[k].text;
    } else if (scope_.local.count(parts[0].text)) {
      name = parts[0].text;
    } else {
      const auto c = candidates(parts[0].text);
      if (c.size() == 1) {
        name = c[0];
      } else if (c.empty()) {
        throw err("unknown function '" + parts[0].text + "'", parts[0]);
      } else {
        std::string list;
        for (size_t k = 0; k < c.size(); ++k) list += (k ? ", " : "") + c[k];
        throw err("function '" + parts[0].text +
                      "' is in more than one imported namespace (" + list +
                      "): qualify it",
                  parts[0]);
      }
    }
    return call(name, std::move(args));
  }
};

}  // namespace

Node parse(const std::string& text, const FunctionScope& scope) {
  return Parser(text, scope).top();
}

}  // namespace omle::expression_text
