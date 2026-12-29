#ifndef OMLE_EXPRESSION_EVAL_H_
#define OMLE_EXPRESSION_EVAL_H_

#include <string>
#include <unordered_map>
#include <vector>

#include "ast_types.h"
#include "omle/status.h"
#include "runtime_tensor.h"

namespace omle::rt::impl {

// A column of strings, each possibly null (missing): an empty string is an
// ordinary value, distinct from null. Indexes and iterates as its strings.
struct StrCol {
  std::vector<std::string> v;
  std::vector<uint8_t> null;  // 1 where row i is null; as long as v

  StrCol() = default;
  explicit StrCol(int n, const std::string& s = std::string())
      : v(static_cast<std::size_t>(n), s),
        null(static_cast<std::size_t>(n), 0) {}
  std::string& operator[](std::size_t i) { return v[i]; }
  const std::string& operator[](std::size_t i) const { return v[i]; }
  std::size_t size() const noexcept { return v.size(); }
  auto begin() { return v.begin(); }
  auto end() { return v.end(); }
  bool is_null(std::size_t i) const noexcept { return null[i] != 0; }
  void set_null(std::size_t i) {
    null[i] = 1;
    v[i].clear();
  }
};

// -----------------------------------------------------------------------
// User-defined functions (compiled from DefineFunction proto messages).
// -----------------------------------------------------------------------

struct UserFunction {
  std::vector<std::string> params;  // parameter names in declaration order
  ExprPtr body;                     // compiled body expression
};

using UserFunctionMap = std::unordered_map<std::string, UserFunction>;

// RAII context guard: activates a UserFunctionMap for the calling thread.
// eval_apply resolves unknown function names through the active context.
// Contexts nest (destroying a guard restores the previous context).
class UserFunctionContext {
 public:
  explicit UserFunctionContext(const UserFunctionMap& map) noexcept;
  ~UserFunctionContext() noexcept;

  // Returns the currently active map for this thread, or nullptr.
  static const UserFunctionMap* current() noexcept;

 private:
  const UserFunctionMap* prev_;
};

// -----------------------------------------------------------------------
// Expression and predicate evaluation
// -----------------------------------------------------------------------

// Evaluate an expression over all N rows.  Returns a [N]-length double
// column. The DSL evaluates in double whatever the column's storage width:
// its 61 primitives compose, so a float32 rounding at every step compounds
// through the expression rather than happening once at the end.
omle::rt::StatusOr<std::vector<double>> eval_expr(const Expr& expr,
                                                  const ValueStore& vs,
                                                  int n_rows);

// True when the expression yields strings (a string literal or column, or a
// string function such as concat); evaluate those with eval_string_expr.
bool is_string_expr(const Expr& expr, const ValueStore& vs);

// Format 0.6.2: the precision a numeric call's floating-point literals set:
// 32 when it has FLOAT32 literals and no FLOAT64 one, 64 when it has a
// FLOAT64 literal, 0 when it has none (or the function is not numeric:
// conversions, conditionals, mappings, strings and the rest).
int literal_width(const std::string& function,
                  const std::vector<ExprPtr>& args);

// The precision of a numeric expression's result: 32 or 64, or 0 when nothing
// in it sets one (a boolean or string result, a number from strings alone).
// A literal sets the precision of its call; otherwise a call follows its
// operands, the widest deciding; an integer column counts as FLOAT64.
int expr_width(const Expr& expr, const ValueStore& vs);

omle::rt::StatusOr<StrCol> eval_string_expr(const Expr& expr,
                                            const ValueStore& vs, int n_rows);

inline omle::rt::StatusOr<std::vector<double>> eval_expr(const ExprPtr& ep,
                                                         const ValueStore& vs,
                                                         int n_rows) {
  return eval_expr(*ep, vs, n_rows);
}

// Evaluate a predicate over all N rows.
// Returns a [N]-length byte vector: 1 = true, 0 = false.
omle::rt::StatusOr<std::vector<uint8_t>> eval_pred(const Pred& pred,
                                                   const ValueStore& vs,
                                                   int n_rows);

inline omle::rt::StatusOr<std::vector<uint8_t>> eval_pred(const PredPtr& pp,
                                                          const ValueStore& vs,
                                                          int n_rows) {
  return eval_pred(*pp, vs, n_rows);
}

}  // namespace omle::rt::impl

#endif  // OMLE_EXPRESSION_EVAL_H_
