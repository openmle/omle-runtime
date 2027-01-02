// The expression syntax (omle docs/expression-syntax.md): text to tree.
//
// Format 0.8 stores an expression (a Derive's expr, a DefineFunction's body)
// as text. The loader parses each into a Node tree, and works on trees from
// then on.
#pragma once

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "omle.pb.h"

namespace omle::expression_text {

// A text that does not parse, or names no function (validation rule 12.12).
class SyntaxError : public std::runtime_error {
 public:
  SyntaxError(const std::string& message, int line, int column)
      : std::runtime_error(std::to_string(line) + ":" + std::to_string(column) +
                           ": " + message),
        message_(message),
        line_(line),
        column_(column) {}
  const std::string& message() const { return message_; }
  int line() const { return line_; }
  int column() const { return column_; }

 private:
  std::string message_;
  int line_, column_;
};

// What a bare function name can mean: the model's own functions, then the
// imported function namespaces (section 5).
struct FunctionScope {
  std::unordered_set<std::string> local;
  std::vector<std::string> namespaces{"omle.functions"};
};

// The tree an expression's text parses to (docs/expression-syntax.md,
// section 10): a literal, a reference, or a call of a function on its
// arguments.
struct Node {
  enum class Kind { Literal, Ref, Call } kind = Kind::Literal;
  omle::Scalar literal;    // Kind::Literal
  omle::NameRef ref;       // Kind::Ref: the value, and a field of it
  std::string function;    // Kind::Call: qualified, or a model function's
  std::vector<Node> args;  // Kind::Call
};

// The tree text means. Throws SyntaxError.
Node parse(const std::string& text, const FunctionScope& scope = {});

}  // namespace omle::expression_text
