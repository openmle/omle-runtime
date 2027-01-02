#include "graph_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "ast_types.h"
#include "expression_eval.h"
#include "expression_text.h"
#include "graph_executor.h"
#include "model_schema.h"
#include "nodes/anomaly_detection_node.h"
#include "nodes/clustering_node.h"
#include "nodes/composite_node.h"
#include "nodes/linear_node.h"
#include "nodes/naive_bayes_node.h"
#include "nodes/neural_network_node.h"
#include "nodes/ohe_node.h"
#include "nodes/operator_node.h"
#include "nodes/svm_node.h"
#include "nodes/tree_ensemble_node.h"
#include "omle.pb.h"
#include "omle/status.h"
#include "omle_format_version.h"
#include "operator_registry.h"
#include "thread_pool.h"

namespace omle::rt::impl {

namespace {

namespace P = omle;

// ---------------------------------------------------------------------------
// Helpers (duplicated from model_loader.cpp — keep them local)
// ---------------------------------------------------------------------------

using ConstantMap = std::unordered_map<std::string, const P::Tensor*>;

// Resolve a TensorValue to a const Tensor*.
// Returns nullptr if tv is unset, a SparseTensor, or the tensor_ref id is not
// in raw.
static const P::Tensor* unwrap_tv(const P::TensorValue& tv,
                                  const ConstantMap& raw) {
  switch (tv.value_case()) {
    case P::TensorValue::kTensor:
      return &tv.tensor();
    case P::TensorValue::kTensorRef: {
      auto it = raw.find(tv.tensor_ref().id());
      return (it != raw.end()) ? it->second : nullptr;
    }
    default:
      return nullptr;
  }
}

static void extract_csr_floats(const P::CSRMatrix& csr,
                               std::vector<float>& dst) {
  dst.clear();
  if (!csr.raw_data().empty()) {
    const auto& raw = csr.raw_data();
    const auto* p = reinterpret_cast<const float*>(raw.data());
    dst.assign(p, p + raw.size() / sizeof(float));
  } else if (csr.has_float32_data()) {
    const auto& vals = csr.float32_data().values();
    dst.assign(vals.begin(), vals.end());
  } else if (csr.has_float64_data()) {
    for (double v : csr.float64_data().values())
      dst.push_back(static_cast<float>(v));
  } else if (csr.has_int32_data()) {
    for (int32_t v : csr.int32_data().values())
      dst.push_back(static_cast<float>(v));
  } else if (csr.has_int64_data()) {
    for (int64_t v : csr.int64_data().values())
      dst.push_back(static_cast<float>(v));
  }
}

// ---------------------------------------------------------------------------
// Forward declarations
// ---------------------------------------------------------------------------
PredPtr convert_predicate(const P::Predicate& p);
static std::unique_ptr<GraphNode> convert_node_impl(const P::Node& node,
                                                    const ConstantStore& cstore,
                                                    const ConstantMap& raw);

static void extract_floats(const P::Tensor& tensor, std::vector<float>& dst) {
  dst.clear();
  if (!tensor.raw_data().empty()) {
    const auto& raw = tensor.raw_data();
    if (tensor.type().dtype() == P::FLOAT32) {
      const auto* p = reinterpret_cast<const float*>(raw.data());
      dst.assign(p, p + raw.size() / sizeof(float));
    } else if (tensor.type().dtype() == P::FLOAT64) {
      const auto* p = reinterpret_cast<const double*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(double); ++i)
        dst.push_back(static_cast<float>(p[i]));
    } else if (tensor.type().dtype() == P::INT32) {
      const auto* p = reinterpret_cast<const int32_t*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(int32_t); ++i)
        dst.push_back(static_cast<float>(p[i]));
    } else if (tensor.type().dtype() == P::INT64) {
      const auto* p = reinterpret_cast<const int64_t*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(int64_t); ++i)
        dst.push_back(static_cast<float>(p[i]));
    }
  } else if (tensor.has_float32_data()) {
    const auto& vals = tensor.float32_data().values();
    dst.assign(vals.begin(), vals.end());
  } else if (tensor.has_float64_data()) {
    for (double v : tensor.float64_data().values())
      dst.push_back(static_cast<float>(v));
  } else if (tensor.has_int32_data()) {
    for (int32_t v : tensor.int32_data().values())
      dst.push_back(static_cast<float>(v));
  } else if (tensor.has_int64_data()) {
    for (int64_t v : tensor.int64_data().values())
      dst.push_back(static_cast<float>(v));
  }
}

// Key suffix under which a FLOAT64 constant keeps its undegraded copy.
static constexpr const char* kF64Suffix = "\001f64";

static void extract_doubles(const P::Tensor& tensor, std::vector<double>& dst) {
  dst.clear();
  if (!tensor.raw_data().empty()) {
    const auto& raw = tensor.raw_data();
    if (tensor.type().dtype() == P::FLOAT64) {
      const auto* p = reinterpret_cast<const double*>(raw.data());
      dst.assign(p, p + raw.size() / sizeof(double));
    } else if (tensor.type().dtype() == P::FLOAT32) {
      const auto* p = reinterpret_cast<const float*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(float); ++i)
        dst.push_back(static_cast<double>(p[i]));
    } else if (tensor.type().dtype() == P::INT32) {
      const auto* p = reinterpret_cast<const int32_t*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(int32_t); ++i)
        dst.push_back(static_cast<double>(p[i]));
    } else if (tensor.type().dtype() == P::INT64) {
      const auto* p = reinterpret_cast<const int64_t*>(raw.data());
      for (size_t i = 0; i < raw.size() / sizeof(int64_t); ++i)
        dst.push_back(static_cast<double>(p[i]));
    }
  } else if (tensor.has_float64_data()) {
    const auto& vals = tensor.float64_data().values();
    dst.assign(vals.begin(), vals.end());
  } else if (tensor.has_float32_data()) {
    for (float v : tensor.float32_data().values())
      dst.push_back(static_cast<double>(v));
  } else if (tensor.has_int32_data()) {
    for (int32_t v : tensor.int32_data().values())
      dst.push_back(static_cast<double>(v));
  } else if (tensor.has_int64_data()) {
    for (int64_t v : tensor.int64_data().values())
      dst.push_back(static_cast<double>(v));
  }
}

// Whether a constant gets a full-precision (double) twin beside its float32
// copy: FLOAT64, and the integer types, which float32 cannot hold past 2^24.
static bool keeps_full_precision(const P::Tensor& t) {
  const auto dt = t.type().dtype();
  return dt == P::FLOAT64 || dt == P::INT64 || dt == P::INT32;
}

// Returns true when the tensor's stored dtype is float64.
static bool tensor_is_f64(const P::Tensor& tensor) {
  if (tensor.type().dtype() == P::FLOAT64) return true;
  if (!tensor.raw_data().empty()) return false;  // already handled above
  return tensor.has_float64_data() && !tensor.has_float32_data();
}

static bool tensor_is_f64(const P::TensorValue& tv, const ConstantMap& raw) {
  const P::Tensor* t = unwrap_tv(tv, raw);
  return t && tensor_is_f64(*t);
}

static std::vector<float> resolve_tensor(const P::TensorValue& tv,
                                         const ConstantMap& raw) {
  const P::Tensor* t = unwrap_tv(tv, raw);
  if (!t) throw std::runtime_error("graph_loader: TensorValue not resolvable");
  std::vector<float> v;
  extract_floats(*t, v);
  return v;
}

static PostTransform convert_pt(P::PostTransform pt) {
  switch (pt) {
    case P::IDENTITY:
      return PostTransform::Identity;
    case P::SIGMOID:
      return PostTransform::Sigmoid;
    case P::SOFTMAX:
      return PostTransform::Softmax;
    case P::EXP:
      return PostTransform::Exp;
    case P::LOGIT:
      return PostTransform::Logit;
    case P::PROBIT:
      return PostTransform::Probit;
    case P::CLOGLOG:
      return PostTransform::CLogLog;
    case P::CAUCHIT:
      return PostTransform::Cauchit;
    case P::LOGLOG:
      return PostTransform::LogLog;
    case P::SIGMOID_BINARY:
      return PostTransform::SigmoidBinary;
    case P::SIGMOID_NORMALIZED:
      return PostTransform::SigmoidNormalized;
    case P::MODIFIED_HUBER:
      return PostTransform::ModifiedHuber;
    default:
      return PostTransform::Identity;
  }
}

// StringList.null_indices: the null (missing) strings of a string tensor.
static void apply_null_strings(const P::StringList& sl, Tensor& t) {
  const int64_t n = static_cast<int64_t>(t.n_rows) * t.n_cols;
  for (const int64_t i : sl.null_indices())
    if (i >= 0 && i < n)
      t.set_str_null(static_cast<int>(i / t.n_cols),
                     static_cast<int>(i % t.n_cols));
}

static ScalarVal scalar_val(const P::Scalar& s) {
  switch (s.value_case()) {
    case P::Scalar::kIntValue:
      return ScalarVal::from_int(s.int_value());
    case P::Scalar::kFloatValue:
      return ScalarVal::from_float(s.float_value());
    case P::Scalar::kDoubleValue:
      return ScalarVal::from_double(s.double_value());
    case P::Scalar::kStringValue:
      return ScalarVal::from_string(s.string_value());
    case P::Scalar::kBoolValue:
      return ScalarVal::from_bool(s.bool_value());
    default:
      return ScalarVal::from_double(0.0);
  }
}

// ---------------------------------------------------------------------------
// Expression conversion
// ---------------------------------------------------------------------------

// A call, with a FLOAT32 literal's precision applied (format 0.6.2): its
// numeric call's other operands are narrowed to float32 first.
static ExprPtr numeric_aware_call(const std::string& fn,
                                  std::vector<ExprPtr> args) {
  if (literal_width(fn, args) == 32) {
    for (auto& a : args)
      if (!std::holds_alternative<ExprLiteral>(a->node))
        a = make_apply("cast",
                       {a, make_literal(ScalarVal::from_string("FLOAT32"))});
  }
  return make_apply(fn, std::move(args));
}

// omle.functions 0.3's SQL conditionals, in the functions they are defined by,
// which the evaluator and its row errors already implement (the registry:
// "a shorthand for functions already in the registry"):
//   case_when(c1, v1, ..., d)  if(coalesce(c1, 0), v1, ... d): a null
//                              condition is not true
//   between(x, lo, hi)         and(x >= lo, x <= hi)
//   nullif(x, y)               x, with a null condition where x = y (the
//                              format has no null literal of every type)
// nullptr when fn is none of them (or has the wrong arity; the validator
// reports that).
// An omle.functions function's bare name ("omle.functions.if" or "if").
static std::string std_function_name(const std::string& fn) {
  static const std::string prefix = "omle.functions.";
  return fn.compare(0, prefix.size(), prefix) == 0 ? fn.substr(prefix.size())
                                                   : fn;
}

static ExprPtr expand_sql_conditional(const std::string& base,
                                      std::vector<ExprPtr>& args) {
  const auto zero = [] { return make_literal(ScalarVal::from_double(0.0)); };
  if (base == "case_when" && args.size() >= 3 && args.size() % 2 == 1) {
    ExprPtr e = args.back();
    for (size_t k = args.size() - 1; k >= 2; k -= 2)
      e = make_apply("if", {make_apply("coalesce", {args[k - 2], zero()}),
                            args[k - 1], e});
    return e;
  }
  if (base == "between" && args.size() == 3)
    return make_apply(
        "and", {numeric_aware_call("greater_or_equal", {args[0], args[1]}),
                numeric_aware_call("less_or_equal", {args[0], args[2]})});
  if (base == "nullif" && args.size() == 2) {
    const auto nan = make_literal(
        ScalarVal::from_double(std::numeric_limits<double>::quiet_NaN()));
    ExprPtr cond = make_apply(
        "if",
        {make_apply("coalesce",
                    {numeric_aware_call("equal", {args[0], args[1]}), zero()}),
         nan, make_literal(ScalarVal::from_double(1.0))});
    return make_apply("if", {cond, args[0], args[0]});
  }
  return nullptr;
}

// ── Parsed expressions ────────────────────────────────────────────────────
//
// A model's expressions are text (format 0.8). Each is parsed once, at the
// start of a load (parse_expression_texts), into an expression_text::Node
// kept here for the load, by the Attribute or DefineFunction it belongs to:
// the passes below read the trees, and resolve_fields rewrites their field
// references in place.
namespace et = omle::expression_text;
using ParsedExpressions = std::unordered_map<const void*, et::Node>;
thread_local ParsedExpressions* g_parsed = nullptr;

const et::Node* parsed_of(const void* owner) {
  if (!g_parsed) return nullptr;
  auto it = g_parsed->find(owner);
  return it == g_parsed->end() ? nullptr : &it->second;
}
et::Node* parsed_of_mut(const void* owner) {
  return const_cast<et::Node*>(parsed_of(owner));
}

// A copy of nodes (to) gets the trees of the originals' (from) attributes,
// node by node, composites included. resolve_fields later moves nodes, which
// keeps their attributes where they are (a protobuf move swaps internals).
void carry_parsed(const google::protobuf::RepeatedPtrField<P::Node>& from,
                  const google::protobuf::RepeatedPtrField<P::Node>& to) {
  if (!g_parsed) return;
  for (int i = 0; i < from.size() && i < to.size(); ++i) {
    const P::Node& f = from[i];
    const P::Node& t = to[i];
    for (int k = 0; k < f.attributes_size() && k < t.attributes_size(); ++k)
      if (const et::Node* e = parsed_of(&f.attributes(k)))
        (*g_parsed)[&t.attributes(k)] = *e;
    if (f.has_composite() && t.has_composite())
      carry_parsed(f.composite().nodes(), t.composite().nodes());
  }
}

// The model's own functions (DefineFunction), by name, for the load: a call
// of one is its body, each parameter replaced by the call's argument
// (inline_call). Rule 13.7 forbids recursion; the depth guard keeps a model
// that breaks it from recursing without end.
struct InlineFunction {
  std::vector<std::string> params;
  const et::Node* body;
};
thread_local const std::unordered_map<std::string, InlineFunction>*
    g_functions = nullptr;

et::Node substitute(const et::Node& body,
                    const std::vector<std::string>& params,
                    const std::vector<et::Node>& args) {
  if (body.kind == et::Node::Kind::Ref && body.ref.field().empty())
    for (size_t k = 0; k < params.size(); ++k)
      if (body.ref.value() == params[k]) return args[k];
  et::Node out = body;
  for (auto& a : out.args) a = substitute(a, params, args);
  return out;
}

// e with every call of a model function replaced by its body.
et::Node inline_calls(const et::Node& e, int depth = 0) {
  if (e.kind != et::Node::Kind::Call) return e;
  et::Node out = e;
  for (auto& a : out.args) a = inline_calls(a, depth);
  if (!g_functions) return out;
  const auto it = g_functions->find(out.function);
  if (it == g_functions->end()) return out;
  const InlineFunction& fn = it->second;
  if (out.args.size() != fn.params.size())
    throw std::runtime_error("omle: function '" + out.function + "' takes " +
                             std::to_string(fn.params.size()) +
                             " argument(s), got " +
                             std::to_string(out.args.size()));
  if (depth > 64)
    throw std::runtime_error("omle: function '" + out.function +
                             "' calls itself (rule 13.7)");
  return inline_calls(substitute(*fn.body, fn.params, out.args), depth + 1);
}

ExprPtr convert_expression(const et::Node& e) {
  if (e.kind == et::Node::Kind::Call && g_functions &&
      g_functions->count(e.function))
    return convert_expression(inline_calls(e));
  switch (e.kind) {
    case et::Node::Kind::Literal:
      return make_literal(scalar_val(e.literal));
    case et::Node::Kind::Ref:
      return make_column(e.ref.value());
    case et::Node::Kind::Call: {
      std::vector<ExprPtr> args;
      for (const auto& arg : e.args) args.push_back(convert_expression(arg));
      if (ExprPtr x =
              expand_sql_conditional(std_function_name(e.function), args))
        return x;
      // A FLOAT32 literal sets the precision of a numeric call (format
      // 0.6.2): its other operands are narrowed to float32 first. The
      // evaluator computes in double, which a FLOAT64 literal needs no
      // rewrite for.
      if (literal_width(e.function, args) == 32) {
        for (auto& a : args)
          if (!std::holds_alternative<ExprLiteral>(a->node))
            a = make_apply(
                "cast", {a, make_literal(ScalarVal::from_string("FLOAT32"))});
      }
      return make_apply(e.function, std::move(args));
    }
  }
  return make_literal(ScalarVal::from_double(0.0));
}

// ---------------------------------------------------------------------------
// Predicate conversion
// ---------------------------------------------------------------------------

static SimpleOp convert_simple_op(P::SimplePredicate::Operator op) {
  switch (op) {
    case P::SimplePredicate::LESS_THAN:
      return SimpleOp::LT;
    case P::SimplePredicate::LESS_OR_EQUAL:
      return SimpleOp::LE;
    case P::SimplePredicate::GREATER_THAN:
      return SimpleOp::GT;
    case P::SimplePredicate::GREATER_OR_EQUAL:
      return SimpleOp::GE;
    case P::SimplePredicate::EQUAL:
      return SimpleOp::EQ;
    case P::SimplePredicate::NOT_EQUAL:
      return SimpleOp::NE;
    case P::SimplePredicate::IS_MISSING:
      return SimpleOp::IsMissing;
    case P::SimplePredicate::IS_NOT_MISSING:
      return SimpleOp::IsNotMissing;
    default:
      return SimpleOp::EQ;
  }
}

PredPtr convert_predicate(const P::Predicate& p) {
  switch (p.kind_case()) {
    case P::Predicate::kTruePredicate:
      return make_true_pred();
    case P::Predicate::kFalsePredicate:
      return make_false_pred();
    case P::Predicate::kSimple: {
      const auto& s = p.simple();
      PredSimple ps;
      ps.column = s.column().value();
      ps.op = convert_simple_op(s.op());
      ps.value = scalar_val(s.value());
      return std::make_shared<Pred>(Pred{std::move(ps)});
    }
    case P::Predicate::kSimpleSet: {
      const auto& ss = p.simple_set();
      PredSet ps;
      ps.column = ss.column().value();
      ps.op = (ss.op() == P::SimpleSetPredicate::IN) ? SetOp::In : SetOp::NotIn;
      for (const auto& v : ss.values()) ps.values.push_back(scalar_val(v));
      return std::make_shared<Pred>(Pred{std::move(ps)});
    }
    case P::Predicate::kCompound: {
      const auto& cp = p.compound();
      PredCompound pc;
      switch (cp.op()) {
        case P::CompoundPredicate::AND:
          pc.op = BoolOp::And;
          break;
        case P::CompoundPredicate::OR:
          pc.op = BoolOp::Or;
          break;
        case P::CompoundPredicate::XOR:
          pc.op = BoolOp::Xor;
          break;
        case P::CompoundPredicate::SURROGATE:
          pc.op = BoolOp::Surrogate;
          break;
        default:
          pc.op = BoolOp::And;
          break;
      }
      for (const auto& child : cp.predicates())
        pc.children.push_back(convert_predicate(child));
      return std::make_shared<Pred>(Pred{std::move(pc)});
    }
    default:
      return make_true_pred();
  }
}

// ---------------------------------------------------------------------------
// Attribute conversion
// ---------------------------------------------------------------------------

static void register_tensor_in_cstore(const P::Tensor& t,
                                      const std::string& key,
                                      ConstantStore& cstore) {
  int64_t rows = 1, cols = 1;
  const auto& shape = t.type().shape();
  if (shape.size() >= 1) cols = shape[shape.size() - 1];
  if (shape.size() >= 2) rows = shape[shape.size() - 2];
  if (shape.size() == 1) {
    rows = 1;
    cols = shape[0];
  }
  std::shared_ptr<Tensor> rt;
  if (t.type().dtype() == P::STRING && t.has_string_data()) {
    std::vector<std::string> sv(t.string_data().values().begin(),
                                t.string_data().values().end());
    rt = std::make_shared<Tensor>(Tensor::strings(
        static_cast<int>(rows), static_cast<int>(cols), std::move(sv)));
    apply_null_strings(t.string_data(), *rt);
  } else {
    std::vector<float> data;
    extract_floats(t, data);
    rt = std::make_shared<Tensor>(Tensor::from_floats(
        static_cast<int>(rows), static_cast<int>(cols), std::move(data)));
  }
  cstore[key] = rt;

  // Narrowing every constant to float silently rewrites float64 parameters
  // before any operator runs: a StandardScaler scale of 1.118033988749895
  // becomes 1.1180340051651001, enough to put a scaled value one ulp off a
  // tree split threshold and send the row down the wrong branch. Keep a
  // full-precision twin for the operators that need it. The float32 entry
  // above stays the default so every existing kernel is unaffected.
  // INT32 and INT64 constants too: float32 holds integers exactly only up
  // to 2^24, so larger MapValues keys or integer labels (IDs, codes) used to
  // round onto a neighbour, and two keys could collide.
  if (keeps_full_precision(t)) {
    std::vector<double> d64;
    extract_doubles(t, d64);
    cstore[key + kF64Suffix] = std::make_shared<Tensor>(Tensor::from_doubles(
        static_cast<int>(rows), static_cast<int>(cols), std::move(d64)));
  }
}

static AttributeMap convert_attributes(
    const google::protobuf::RepeatedPtrField<P::Attribute>& attrs,
    ConstantStore& cstore, const std::string& node_name) {
  AttributeMap m;
  for (const auto& a : attrs) {
    AttrVal val;
    switch (a.value_case()) {
      case P::Attribute::kI:
        val.kind = AttrVal::Kind::Int;
        val.i = a.i();
        break;
      case P::Attribute::kF32:
        val.kind = AttrVal::Kind::Float;
        val.f = static_cast<double>(a.f32());
        break;
      case P::Attribute::kF64:
        val.kind = AttrVal::Kind::Float;
        val.f = a.f64();  // already double — no truncation
        break;
      case P::Attribute::kS:
        val.kind = AttrVal::Kind::String;
        val.s = a.s();
        break;
      case P::Attribute::kB:
        val.kind = AttrVal::Kind::Bool;
        val.b = a.b();
        break;
      case P::Attribute::kInts:
        val.kind = AttrVal::Kind::Ints;
        for (auto x : a.ints().values()) val.ints.push_back(x);
        break;
      case P::Attribute::kFloat32S:
        val.kind = AttrVal::Kind::Floats;
        for (auto x : a.float32s().values())
          val.floats.push_back(static_cast<double>(x));
        break;
      case P::Attribute::kFloat64S:
        val.kind = AttrVal::Kind::Floats;
        for (double x : a.float64s().values())
          val.floats.push_back(x);  // no truncation
        break;
      case P::Attribute::kStrings:
        val.kind = AttrVal::Kind::Strings;
        for (const auto& x : a.strings().values()) val.strings.push_back(x);
        break;
      case P::Attribute::kBools:
        val.kind = AttrVal::Kind::Ints;
        for (auto x : a.bools().values()) val.ints.push_back(x ? 1 : 0);
        break;
      case P::Attribute::kTensorRef:
        val.kind = AttrVal::Kind::Tensor;
        val.tensor_name = a.tensor_ref().id();
        break;
      case P::Attribute::kTensor: {
        // Node names are local to a composite, but inline constants share a
        // model-wide store. Sibling nodes can have identically named weights.
        std::string key = node_name + "::" + a.name();
        if (cstore.count(key)) {
          key += "#" + std::to_string(cstore.size());
          while (cstore.count(key)) key += '_';
        }
        register_tensor_in_cstore(a.tensor(), key, cstore);
        val.kind = AttrVal::Kind::Tensor;
        val.tensor_name = std::move(key);
        break;
      }
      case P::Attribute::kExpr: {
        const et::Node* e = parsed_of(&a);
        if (!e)
          throw std::runtime_error("omle: attribute '" + a.name() +
                                   "' was not parsed");
        val.kind = AttrVal::Kind::Expr;
        val.expr = convert_expression(*e);
        break;
      }
      case P::Attribute::kPredicate:
        val.kind = AttrVal::Kind::Pred;
        val.pred = convert_predicate(a.predicate());
        break;
      default:
        val.kind = AttrVal::Kind::Int;
        break;
    }
    m[a.name()] = std::move(val);
  }
  return m;
}

// The precision a generic node's floating-point constants set (format
// 0.6.2): 64 when any FLOAT64 constant (attribute, inline tensor or tensor
// entry) is present, 32 when all are FLOAT32, 0 when there is none. Integer,
// string and boolean constants set no precision; an expression's literals set
// the precision of their own calls (see convert_expression).
static int constant_width(const P::Node& node, const ConstantMap& raw) {
  int w = 0;
  auto see = [&](P::DataType dt) {
    if (dt == P::FLOAT64)
      w = 64;
    else if (dt == P::FLOAT32 && w == 0)
      w = 32;
  };
  for (const auto& a : node.attributes()) {
    switch (a.value_case()) {
      case P::Attribute::kF32:
      case P::Attribute::kFloat32S:
        see(P::FLOAT32);
        break;
      case P::Attribute::kF64:
      case P::Attribute::kFloat64S:
        see(P::FLOAT64);
        break;
      case P::Attribute::kTensor:
        see(a.tensor().type().dtype());
        break;
      case P::Attribute::kTensorRef: {
        auto it = raw.find(a.tensor_ref().id());
        if (it != raw.end() && it->second) see(it->second->type().dtype());
        break;
      }
      default:
        break;
    }
  }
  return w;
}

// ---------------------------------------------------------------------------
// Node-body converters
// ---------------------------------------------------------------------------

static std::unique_ptr<GraphNode> convert_naive_bayes(const P::Node& node,
                                                      const ConstantMap& raw) {
  const auto& nb = node.naive_bayes();

  bool f64 = tensor_is_f64(nb.class_log_priors(), raw);

  NaiveBayesVariant variant = NaiveBayesVariant::Gaussian;
  std::optional<double> variance_epsilon;
  std::optional<double> binarize_threshold;

  switch (nb.implementation_case()) {
    case P::NaiveBayes::kGaussian:
      variant = NaiveBayesVariant::Gaussian;
      if (nb.gaussian().has_variance_epsilon())
        variance_epsilon =
            scalar_val(nb.gaussian().variance_epsilon()).as_double();
      break;
    case P::NaiveBayes::kMultinomial:
      variant = NaiveBayesVariant::Multinomial;
      break;
    case P::NaiveBayes::kBernoulli:
      variant = NaiveBayesVariant::Bernoulli;
      if (nb.bernoulli().has_binarize_threshold())
        binarize_threshold =
            scalar_val(nb.bernoulli().binarize_threshold()).as_double();
      break;
    case P::NaiveBayes::kCategorical:
      variant = NaiveBayesVariant::Categorical;
      break;
    default:
      break;
  }

  std::unique_ptr<NaiveBayesNode> gn;
  if (f64) {
    std::vector<double> class_log_priors, means, variances, feature_log_prob,
        category_log_prob;
    std::vector<int32_t> category_offset, category_count;
    if (const P::Tensor* t = unwrap_tv(nb.class_log_priors(), raw))
      extract_doubles(*t, class_log_priors);
    const int n_classes = static_cast<int>(class_log_priors.size());
    switch (nb.implementation_case()) {
      case P::NaiveBayes::kGaussian: {
        if (const P::Tensor* t = unwrap_tv(nb.gaussian().means(), raw))
          extract_doubles(*t, means);
        if (const P::Tensor* t = unwrap_tv(nb.gaussian().variances(), raw))
          extract_doubles(*t, variances);
        break;
      }
      case P::NaiveBayes::kMultinomial: {
        if (const P::Tensor* t =
                unwrap_tv(nb.multinomial().feature_log_prob(), raw))
          extract_doubles(*t, feature_log_prob);
        break;
      }
      case P::NaiveBayes::kBernoulli: {
        if (const P::Tensor* t =
                unwrap_tv(nb.bernoulli().feature_log_prob(), raw))
          extract_doubles(*t, feature_log_prob);
        break;
      }
      case P::NaiveBayes::kCategorical: {
        if (const P::Tensor* t =
                unwrap_tv(nb.categorical().category_log_prob(), raw))
          extract_doubles(*t, category_log_prob);
        category_offset.assign(nb.categorical().category_offset().begin(),
                               nb.categorical().category_offset().end());
        category_count.assign(nb.categorical().category_count().begin(),
                              nb.categorical().category_count().end());
        break;
      }
      default:
        break;
    }
    int n_features = 0;
    if (!means.empty() && n_classes > 0)
      n_features = static_cast<int>(means.size()) / n_classes;
    else if (!feature_log_prob.empty() && n_classes > 0)
      n_features = static_cast<int>(feature_log_prob.size()) / n_classes;
    else if (!category_count.empty())
      n_features = static_cast<int>(category_count.size());
    gn = make_naive_bayes_node_f64(
        variant, std::move(class_log_priors), std::move(means),
        std::move(variances), variance_epsilon, std::move(feature_log_prob),
        binarize_threshold, std::move(category_log_prob),
        std::move(category_offset), std::move(category_count), n_classes,
        n_features);
  } else {
    std::vector<float> class_log_priors, means, variances, feature_log_prob,
        category_log_prob;
    std::vector<int32_t> category_offset, category_count;
    class_log_priors = resolve_tensor(nb.class_log_priors(), raw);
    const int n_classes = static_cast<int>(class_log_priors.size());
    switch (nb.implementation_case()) {
      case P::NaiveBayes::kGaussian:
        means = resolve_tensor(nb.gaussian().means(), raw);
        variances = resolve_tensor(nb.gaussian().variances(), raw);
        break;
      case P::NaiveBayes::kMultinomial:
        feature_log_prob =
            resolve_tensor(nb.multinomial().feature_log_prob(), raw);
        break;
      case P::NaiveBayes::kBernoulli:
        feature_log_prob =
            resolve_tensor(nb.bernoulli().feature_log_prob(), raw);
        break;
      case P::NaiveBayes::kCategorical: {
        category_log_prob =
            resolve_tensor(nb.categorical().category_log_prob(), raw);
        category_offset.assign(nb.categorical().category_offset().begin(),
                               nb.categorical().category_offset().end());
        category_count.assign(nb.categorical().category_count().begin(),
                              nb.categorical().category_count().end());
        break;
      }
      default:
        break;
    }
    int n_features = 0;
    if (!means.empty() && n_classes > 0)
      n_features = static_cast<int>(means.size()) / n_classes;
    else if (!feature_log_prob.empty() && n_classes > 0)
      n_features = static_cast<int>(feature_log_prob.size()) / n_classes;
    else if (!category_count.empty())
      n_features = static_cast<int>(category_count.size());
    gn = make_naive_bayes_node(
        variant, std::move(class_log_priors), std::move(means),
        std::move(variances), variance_epsilon, std::move(feature_log_prob),
        binarize_threshold, std::move(category_log_prob),
        std::move(category_offset), std::move(category_count), n_classes,
        n_features);
  }

  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

// Spark's MultivariateGaussian constants for each FULL covariance: the
// symmetric eigendecomposition (cyclic Jacobi), tol = eps * max(d) * F,
// R = diag(1/sqrt(d_i) for d_i > tol, else 0) U^T, and the log constant
// -0.5 * (F log(2 pi) + sum of log(d_i) over d_i > tol).
static void gmm_eigen_constants(const std::vector<double>& cov, int k, int f,
                                std::vector<double>& root,
                                std::vector<double>& log_const) {
  if (static_cast<int>(cov.size()) != k * f * f)
    throw std::runtime_error(
        "omle: GaussianMixtureClustering FULL covariances must be [K, F, F]");
  root.assign(static_cast<std::size_t>(k) * f * f, 0.0);
  log_const.assign(k, 0.0);
  std::vector<double> A(f * f), V(f * f);
  const double log2pi = std::log(2.0 * 3.14159265358979323846);
  for (int c = 0; c < k; ++c) {
    std::copy(cov.begin() + static_cast<std::ptrdiff_t>(c) * f * f,
              cov.begin() + static_cast<std::ptrdiff_t>(c + 1) * f * f,
              A.begin());
    std::fill(V.begin(), V.end(), 0.0);
    for (int i = 0; i < f; ++i) V[i * f + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
      double off = 0.0;
      for (int p = 0; p < f; ++p)
        for (int q = p + 1; q < f; ++q) off += A[p * f + q] * A[p * f + q];
      if (off == 0.0) break;
      for (int p = 0; p < f; ++p)
        for (int q = p + 1; q < f; ++q) {
          const double apq = A[p * f + q];
          if (apq == 0.0) continue;
          const double theta = (A[q * f + q] - A[p * f + p]) / (2.0 * apq);
          const double t = (theta >= 0 ? 1.0 : -1.0) /
                           (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
          const double cs = 1.0 / std::sqrt(t * t + 1.0), sn = t * cs;
          for (int r = 0; r < f; ++r) {  // A = J^T A J
            const double arp = A[r * f + p], arq = A[r * f + q];
            A[r * f + p] = cs * arp - sn * arq;
            A[r * f + q] = sn * arp + cs * arq;
          }
          for (int r = 0; r < f; ++r) {
            const double apr = A[p * f + r], aqr = A[q * f + r];
            A[p * f + r] = cs * apr - sn * aqr;
            A[q * f + r] = sn * apr + cs * aqr;
          }
          for (int r = 0; r < f; ++r) {  // V = V J
            const double vrp = V[r * f + p], vrq = V[r * f + q];
            V[r * f + p] = cs * vrp - sn * vrq;
            V[r * f + q] = sn * vrp + cs * vrq;
          }
        }
    }
    // Eigenvalues ascending, as Spark (Breeze eigSym) orders them.
    std::vector<int> order(f);
    for (int i = 0; i < f; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return A[a * f + a] < A[b * f + b]; });
    double dmax = 0.0;
    for (int i = 0; i < f; ++i) dmax = std::max(dmax, A[i * f + i]);
    const double tol = std::numeric_limits<double>::epsilon() * dmax * f;
    double log_pdet = 0.0;
    double* R = root.data() + static_cast<std::size_t>(c) * f * f;
    for (int ii = 0; ii < f; ++ii) {
      const int i = order[ii];
      const double d = A[i * f + i];
      if (!(d > tol)) continue;  // row stays 0
      log_pdet += std::log(d);
      const double r = std::sqrt(1.0 / d);
      for (int j = 0; j < f; ++j) R[ii * f + j] = r * V[j * f + i];
    }
    log_const[c] = -0.5 * (f * log2pi + log_pdet);
  }
}

// The covariance data the clustering node works from. FULL: U, the upper
// Cholesky factor of each component's precision -- the stored
// precisions_cholesky when present, else factored from the covariances as
// scikit-learn does (L = cholesky(cov), U = (L^-1)^T). DIAGONAL: the [K, F]
// variances. SPHERICAL: the [K] variances.
static std::vector<double> gmm_covariance_storage(
    const P::GaussianMixtureClustering& gm, const ConstantMap& raw,
    ClusterCovType cov_type, int k, int f) {
  std::vector<double> cov;
  if (cov_type == ClusterCovType::Full &&
      gm.factorization() == P::GaussianMixtureClustering::EIGEN_PSEUDO_INVERSE)
    return std::vector<double>(static_cast<std::size_t>(k) * f * f, 0.0);
  if (cov_type == ClusterCovType::Full && gm.has_precisions_cholesky()) {
    if (const P::Tensor* t = unwrap_tv(gm.precisions_cholesky(), raw))
      extract_doubles(*t, cov);
    return cov;
  }
  if (const P::Tensor* t = unwrap_tv(gm.covariances(), raw))
    extract_doubles(*t, cov);
  if (cov_type != ClusterCovType::Full) return cov;
  if (static_cast<int>(cov.size()) != k * f * f)
    throw std::runtime_error(
        "omle: GaussianMixtureClustering FULL covariances must be [K, F, F]");
  std::vector<double> out(cov.size(), 0.0), L(f * f), Li(f * f);
  for (int c = 0; c < k; ++c) {
    const double* S = cov.data() + static_cast<std::size_t>(c) * f * f;
    std::fill(L.begin(), L.end(), 0.0);
    for (int i = 0; i < f; ++i)
      for (int j = 0; j <= i; ++j) {
        double s = S[i * f + j];
        for (int m = 0; m < j; ++m) s -= L[i * f + m] * L[j * f + m];
        if (i == j) {
          if (!(s > 0.0))
            throw std::runtime_error(
                "omle: GaussianMixtureClustering covariance is not positive "
                "definite");
          L[i * f + i] = std::sqrt(s);
        } else {
          L[i * f + j] = s / L[j * f + j];
        }
      }
    // Li = L^-1 (lower), column by column by forward substitution.
    std::fill(Li.begin(), Li.end(), 0.0);
    for (int col = 0; col < f; ++col)
      for (int i = col; i < f; ++i) {
        double s = (i == col) ? 1.0 : 0.0;
        for (int m = col; m < i; ++m) s -= L[i * f + m] * Li[m * f + col];
        Li[i * f + col] = s / L[i * f + i];
      }
    double* U = out.data() + static_cast<std::size_t>(c) * f * f;
    for (int i = 0; i < f; ++i)
      for (int j = 0; j < f; ++j) U[i * f + j] = Li[j * f + i];
  }
  return out;
}

static std::unique_ptr<GraphNode> convert_clustering(const P::Node& node,
                                                     const ConstantMap& raw) {
  const auto& cl = node.clustering();

  ClusterKind kind = ClusterKind::Prototype;
  ClusterDistance distance = ClusterDistance::Euclidean;
  ClusterCovType cov_type = ClusterCovType::Full;
  int n_clusters = 0;
  int n_features = 0;
  bool f64 = false;
  std::vector<std::string> labels;

  if (cl.has_prototype()) {
    kind = ClusterKind::Prototype;
    if (const P::Tensor* t = unwrap_tv(cl.prototype().centers(), raw)) {
      f64 = tensor_is_f64(*t);
      const auto& shape = t->type().shape();
      if (shape.size() == 2) {
        n_clusters = static_cast<int>(shape[0]);
        n_features = static_cast<int>(shape[1]);
      }
    }
    switch (cl.prototype().distance_measure()) {
      case P::PrototypeClustering::SQUARED_EUCLIDEAN:
        distance = ClusterDistance::SquaredEuclidean;
        break;
      case P::PrototypeClustering::MANHATTAN:
        distance = ClusterDistance::Manhattan;
        break;
      case P::PrototypeClustering::COSINE:
        distance = ClusterDistance::Cosine;
        break;
      default:
        distance = ClusterDistance::Euclidean;
        break;
    }
    for (const auto& lbl : cl.prototype().cluster_labels()) {
      if (lbl.value_case() == P::Scalar::kStringValue)
        labels.push_back(lbl.string_value());
      else
        labels.push_back(std::to_string(labels.size()));
    }
    if (n_clusters == 0) n_clusters = static_cast<int>(labels.size());
  } else if (cl.has_gaussian_mixture()) {
    kind = ClusterKind::GaussianMixture;
    switch (cl.gaussian_mixture().covariance_type()) {
      case P::GaussianMixtureClustering::DIAGONAL:
        cov_type = ClusterCovType::Diagonal;
        break;
      case P::GaussianMixtureClustering::SPHERICAL:
        cov_type = ClusterCovType::Spherical;
        break;
      default:
        cov_type = ClusterCovType::Full;
        break;
    }
    if (const P::Tensor* t = unwrap_tv(cl.gaussian_mixture().means(), raw)) {
      f64 = tensor_is_f64(*t);
      const auto& shape = t->type().shape();
      if (shape.size() == 2) {
        n_clusters = static_cast<int>(shape[0]);
        n_features = static_cast<int>(shape[1]);
      }
    }
    for (const auto& lbl : cl.gaussian_mixture().component_labels()) {
      if (lbl.value_case() == P::Scalar::kStringValue)
        labels.push_back(lbl.string_value());
      else
        labels.push_back(std::to_string(labels.size()));
    }
  }

  std::unique_ptr<ClusteringNode> gn;
  if (f64) {
    std::vector<double> centers, weights, means, covariances;
    if (cl.has_prototype()) {
      if (const P::Tensor* t = unwrap_tv(cl.prototype().centers(), raw)) {
        extract_doubles(*t, centers);
        if (n_clusters > 0 && n_features == 0 && !centers.empty())
          n_features = static_cast<int>(centers.size()) / n_clusters;
      }
    } else if (cl.has_gaussian_mixture()) {
      if (const P::Tensor* t =
              unwrap_tv(cl.gaussian_mixture().weights(), raw)) {
        extract_doubles(*t, weights);
        if (n_clusters == 0) n_clusters = static_cast<int>(weights.size());
      }
      if (const P::Tensor* t = unwrap_tv(cl.gaussian_mixture().means(), raw)) {
        extract_doubles(*t, means);
        if (n_clusters > 0 && n_features == 0 && !means.empty())
          n_features = static_cast<int>(means.size()) / n_clusters;
      }
      covariances = gmm_covariance_storage(cl.gaussian_mixture(), raw, cov_type,
                                           n_clusters, n_features);
    }
    gn = make_clustering_node_f64(kind, distance, cov_type, std::move(centers),
                                  std::move(weights), std::move(means),
                                  std::move(covariances), std::move(labels),
                                  n_clusters, n_features);
  } else {
    std::vector<float> centers, weights, means, covariances;
    if (cl.has_prototype()) {
      centers = resolve_tensor(cl.prototype().centers(), raw);
      if (n_clusters > 0 && n_features == 0 && !centers.empty())
        n_features = static_cast<int>(centers.size()) / n_clusters;
    } else if (cl.has_gaussian_mixture()) {
      weights = resolve_tensor(cl.gaussian_mixture().weights(), raw);
      means = resolve_tensor(cl.gaussian_mixture().means(), raw);
      if (n_clusters == 0) n_clusters = static_cast<int>(weights.size());
      if (n_clusters > 0 && n_features == 0 && !means.empty())
        n_features = static_cast<int>(means.size()) / n_clusters;
      const std::vector<double> c64 = gmm_covariance_storage(
          cl.gaussian_mixture(), raw, cov_type, n_clusters, n_features);
      covariances.assign(c64.begin(), c64.end());
    }
    gn = make_clustering_node(kind, distance, cov_type, std::move(centers),
                              std::move(weights), std::move(means),
                              std::move(covariances), std::move(labels),
                              n_clusters, n_features);
  }

  if (cl.has_gaussian_mixture() &&
      cl.gaussian_mixture().has_probability_epsilon())
    gn->set_probability_epsilon(cl.gaussian_mixture().probability_epsilon());
  if (cl.has_gaussian_mixture() && cov_type == ClusterCovType::Full &&
      cl.gaussian_mixture().factorization() ==
          P::GaussianMixtureClustering::EIGEN_PSEUDO_INVERSE) {
    std::vector<double> cov, root, log_const;
    if (const P::Tensor* t =
            unwrap_tv(cl.gaussian_mixture().covariances(), raw))
      extract_doubles(*t, cov);
    gmm_eigen_constants(cov, n_clusters, n_features, root, log_const);
    gn->set_eigen(std::move(root), std::move(log_const));
  }
  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

using Names = std::unordered_set<std::string>;

// Check references before execution, even for models without verification
// cases. A name in the constant store (including recorded examples) does not
// declare a graph input. TensorRef attributes access constants independently.
static void validate_node_scope(const P::Node& node, const Names& visible,
                                const std::string& scope) {
  const std::string where = scope + " / " + node.name();
  auto require = [&](const std::string& name) {
    if (name.empty() || !visible.count(name))
      throw std::runtime_error(where + ": unknown input '" + name + "'");
  };
  for (const auto& input : node.inputs()) require(input.name().value());

  // Derive and predicate attributes can reference values by name directly.
  auto expr = [&](auto& self, const et::Node& e) -> void {
    if (e.kind == et::Node::Kind::Ref) require(e.ref.value());
    for (const auto& arg : e.args) self(self, arg);
  };
  auto pred = [&](auto& self, const P::Predicate& p) -> void {
    if (p.has_simple()) require(p.simple().column().value());
    if (p.has_simple_set()) require(p.simple_set().column().value());
    if (p.has_compound())
      for (const auto& child : p.compound().predicates()) self(self, child);
  };
  for (const auto& attr : node.attributes()) {
    if (const et::Node* e = parsed_of(&attr)) expr(expr, *e);
    if (attr.has_predicate()) pred(pred, attr.predicate());
  }
  if (!node.has_composite()) return;

  const auto& comp = node.composite();
  Names inputs, outputs, local;
  for (const auto& in : node.inputs()) inputs.insert(in.name().value());
  for (const auto& out : node.outputs()) {
    if (!outputs.insert(out.name()).second)
      throw std::runtime_error(where + ": duplicate output '" + out.name() +
                               "'");
  }
  auto declare = [&](const std::string& name) {
    if (name.empty()) throw std::runtime_error(where + ": empty local name");
    if (!local.insert(name).second)
      throw std::runtime_error(where + ": duplicate local name '" + name + "'");
  };
  // Only unaliased inputs retain their external names.
  for (const auto& alias : comp.input_aliases()) {
    if (!inputs.erase(alias.from_name()))
      throw std::runtime_error(where + ": invalid input alias for '" +
                               alias.from_name() + "'");
    declare(alias.to_name());
  }
  for (const auto& name : inputs) declare(name);
  for (const auto& child : comp.nodes()) {
    validate_node_scope(child, local, where);
    for (const auto& out : child.outputs()) declare(out.name());
  }
  auto publish = [&](const std::string& name) {
    if (!local.count(name))
      throw std::runtime_error(where + ": unknown local output '" + name + "'");
  };
  for (const auto& alias : comp.output_aliases()) {
    if (!outputs.erase(alias.to_name()))
      throw std::runtime_error(where + ": invalid output alias for '" +
                               alias.to_name() + "'");
    publish(alias.from_name());
  }
  for (const auto& name : outputs) publish(name);
}

// ── Field references ────────────────────────────────────────────────────────
//
// A NameRef with field set reads one named column of an [N, D] value: a
// NodeOutput's field_names, or a matrix input's feature names (format 0.7,
// validation rules 8.9-8.11). Before the graph is built, each one is replaced
// by a reference to a value of its own, which an omle.runtime/Field node
// placed ahead of its first reader extracts from the named value, keeping its
// dtype. TakeSlots "names" resolve against its inputs' column names.

static std::string expand_range_name(const P::NameRange& r, int i);

struct FieldValue {
  bool known = false;              // its shape or column names are declared
  bool column = false;             // declared [N]: it has no fields
  int width = -1;                  // its slot count, -1 when unknown
  std::vector<std::string> names;  // per column, "" for an unnamed one
};
using FieldScope = std::unordered_map<std::string, FieldValue>;

static int declared_width(const P::TensorType& t) {
  if (t.shape_size() <= 1) return 1;
  int64_t w = 1;
  for (int d = 1; d < t.shape_size(); ++d) {
    if (t.shape(d) < 0) return -1;
    w *= t.shape(d);
  }
  return static_cast<int>(w);
}

static FieldValue input_field_value(const P::InputSpec& in) {
  FieldValue v;
  v.known = in.has_type();
  v.column = in.type().shape_size() <= 1;
  v.width = declared_width(in.type());
  if (v.column) {
    v.names = {in.name()};
    return v;
  }
  if (v.width > 0) v.names.assign(v.width, "");
  for (const auto& f : in.features()) {
    std::vector<std::string> names;
    if (f.naming_case() == P::Feature::kRange)
      for (int i = f.range().start(); i < f.range().end(); ++i)
        names.push_back(expand_range_name(f.range(), i));
    else
      names.push_back(f.name());
    for (std::size_t k = 0; k < names.size(); ++k) {
      const std::size_t col = static_cast<std::size_t>(f.index()) + k;
      if (col >= v.names.size()) v.names.resize(col + 1);
      v.names[col] = names[k];
    }
  }
  return v;
}

static FieldValue output_field_value(const P::NodeOutput& out) {
  FieldValue v;
  v.known = out.has_type() || out.field_names_size() > 0;
  v.column = out.has_type() && out.type().shape_size() <= 1;
  v.width = out.has_type() ? declared_width(out.type()) : -1;
  v.names.assign(out.field_names().begin(), out.field_names().end());
  return v;
}

static bool has_field_ref(const P::Node& node) {
  for (const auto& in : node.inputs())
    if (in.has_name() && !in.name().field().empty()) return true;
  bool found = false;
  auto expr = [&](auto& self, const et::Node& e) -> void {
    if (e.kind == et::Node::Kind::Ref && !e.ref.field().empty()) found = true;
    for (const auto& arg : e.args) self(self, arg);
  };
  auto pred = [&](auto& self, const P::Predicate& p) -> void {
    if (p.has_simple() && !p.simple().column().field().empty()) found = true;
    if (p.has_simple_set() && !p.simple_set().column().field().empty())
      found = true;
    if (p.has_compound())
      for (const auto& child : p.compound().predicates()) self(self, child);
  };
  for (const auto& a : node.attributes()) {
    if (const et::Node* e = parsed_of(&a)) expr(expr, *e);
    if (a.has_predicate()) pred(pred, a.predicate());
  }
  auto trees = [&](const P::Tree& t) {
    for (const auto& cp : t.complex_predicates()) pred(pred, cp.predicate());
  };
  if (node.has_tree()) trees(node.tree());
  if (node.has_tree_ensemble())
    for (const auto& t : node.tree_ensemble().trees()) trees(t);
  if (node.op() == "TakeSlots")
    for (const auto& a : node.attributes())
      if (a.name() == "names") found = true;
  if (node.has_composite())
    for (const auto& child : node.composite().nodes())
      found = found || has_field_ref(child);
  return found;
}

// The column a field reference names, or an error naming the reference.
static int resolve_field(const FieldScope& scope, const P::NameRef& ref,
                         const std::string& where) {
  const std::string label = "'" + ref.value() + "' field '" + ref.field() + "'";
  const auto it = scope.find(ref.value());
  if (it == scope.end())
    throw std::runtime_error(where + ": unknown input " + label);
  const FieldValue& v = it->second;
  if (v.column)
    throw std::runtime_error(where + ": " + label + ": '" + ref.value() +
                             "' is an [N] value, which has no fields");
  int col = -1, count = 0;
  for (int k = 0; k < static_cast<int>(v.names.size()); ++k)
    if (v.names[k] == ref.field()) {
      if (count++ == 0) col = k;
    }
  if (count != 1)
    throw std::runtime_error(
        where + ": " + label +
        (count == 0
             ? ": no column of that name"
             : ": the name is given to " + std::to_string(count) + " columns"));
  if (v.width >= 0 && col >= v.width)
    throw std::runtime_error(where + ": " + label + " is column " +
                             std::to_string(col) + ", past its " +
                             std::to_string(v.width) + " columns");
  return col;
}

// The flat slot names of a node's inputs, or false when one is not known.
static bool slot_names(const FieldScope& scope, const P::Node& node,
                       std::vector<std::string>& out) {
  for (const auto& in : node.inputs()) {
    if (!in.has_name()) return false;
    const auto it = scope.find(in.name().value());
    if (it == scope.end()) return false;
    const FieldValue& v = it->second;
    if (v.column || v.width == 1) {
      // An [N] value's slot is named by its one field_names entry, else by
      // its name.
      out.push_back(v.names.size() == 1 && !v.names[0].empty()
                        ? v.names[0]
                        : in.name().value());
      continue;
    }
    if (v.width < 0 || static_cast<int>(v.names.size()) != v.width)
      return false;
    out.insert(out.end(), v.names.begin(), v.names.end());
  }
  return true;
}

static void resolve_fields(google::protobuf::RepeatedPtrField<P::Node>* nodes,
                           FieldScope scope, const std::string& where_scope) {
  google::protobuf::RepeatedPtrField<P::Node> out;
  std::unordered_set<std::string> made;
  for (auto& node : *nodes) {
    const std::string where = where_scope + " / " + node.name();
    // A reference with a field becomes one to the value a Field node
    // extracts, made the first time the column is read in this scope.
    auto use = [&](P::NameRef* ref) {
      if (ref->field().empty()) return;
      const int col = resolve_field(scope, *ref, where);
      const std::string name = ref->value() + "\x1f" + ref->field();
      if (made.insert(name).second) {
        P::Node* f = out.Add();
        f->set_name(
            "\x1f"
            "field " +
            name);
        f->set_domain("omle.runtime");
        f->set_op("Field");
        f->add_inputs()->mutable_name()->set_value(ref->value());
        f->add_outputs()->set_name(name);
        auto* a = f->add_attributes();
        a->set_name("column");
        a->set_i(col);
        FieldValue v;
        v.known = true;
        v.column = true;
        v.width = 1;
        scope[name] = v;
      }
      ref->set_value(name);
      ref->clear_field();
    };
    auto expr = [&](auto& self, et::Node* e) -> void {
      if (e->kind == et::Node::Kind::Ref) use(&e->ref);
      for (auto& arg : e->args) self(self, &arg);
    };
    auto pred = [&](auto& self, P::Predicate* p) -> void {
      if (p->has_simple()) use(p->mutable_simple()->mutable_column());
      if (p->has_simple_set()) use(p->mutable_simple_set()->mutable_column());
      if (p->has_compound())
        for (auto& child : *p->mutable_compound()->mutable_predicates())
          self(self, &child);
    };

    if (node.has_composite()) {
      // A composite's inputs are whole values (rule 11.17); its internal
      // nodes read fields of what it inherits, under its local names.
      FieldScope local;
      std::unordered_map<std::string, std::string> alias;
      for (const auto& a : node.composite().input_aliases())
        alias[a.from_name()] = a.to_name();
      for (const auto& in : node.inputs()) {
        if (!in.has_name()) continue;
        if (!in.name().field().empty())
          throw std::runtime_error(where + ": a composite's input '" +
                                   in.name().value() + "' names field '" +
                                   in.name().field() +
                                   "': its inputs are whole values");
        const auto it = scope.find(in.name().value());
        const auto al = alias.find(in.name().value());
        const std::string& local_name =
            al == alias.end() ? in.name().value() : al->second;
        if (it != scope.end()) local[local_name] = it->second;
      }
      resolve_fields(node.mutable_composite()->mutable_nodes(),
                     std::move(local), where);
    } else {
      for (auto& in : *node.mutable_inputs())
        if (in.has_name()) use(in.mutable_name());
      for (auto& a : *node.mutable_attributes()) {
        if (et::Node* e = parsed_of_mut(&a)) expr(expr, e);
        if (a.has_predicate()) pred(pred, a.mutable_predicate());
      }
      auto trees = [&](P::Tree* t) {
        for (auto& cp : *t->mutable_complex_predicates())
          pred(pred, cp.mutable_predicate());
      };
      if (node.has_tree()) trees(node.mutable_tree());
      if (node.has_tree_ensemble())
        for (auto& t : *node.mutable_tree_ensemble()->mutable_trees())
          trees(&t);
      // TakeSlots names are the column names of its own inputs, resolved to
      // indices here.
      if (node.op() == "TakeSlots" &&
          (node.domain().empty() || node.domain() == "omle.core")) {
        auto& attrs = *node.mutable_attributes();
        for (int k = 0; k < attrs.size(); ++k) {
          if (attrs[k].name() != "names" || !attrs[k].has_strings()) continue;
          std::vector<std::string> slots;
          if (!slot_names(scope, node, slots))
            throw std::runtime_error(
                where +
                ": TakeSlots names need its inputs' columns: each input "
                "must declare its shape and name every column");
          P::Int64List idx;
          for (const auto& nm : attrs[k].strings().values()) {
            int at = -1, count = 0;
            for (int j = 0; j < static_cast<int>(slots.size()); ++j)
              if (slots[j] == nm && count++ == 0) at = j;
            if (count != 1)
              throw std::runtime_error(
                  where + ": TakeSlots name '" + nm + "' " +
                  (count == 0 ? "names no column of its inputs"
                              : "names " + std::to_string(count) +
                                    " columns of its inputs"));
            idx.add_values(at);
          }
          attrs[k].set_name("indices");
          *attrs[k].mutable_ints() = std::move(idx);
          break;
        }
      }
    }
    for (const auto& o : node.outputs())
      scope[o.name()] = output_field_value(o);
    *out.Add() = std::move(node);
  }
  nodes->Swap(&out);
}

static std::unique_ptr<GraphNode> convert_composite(const P::Node& node,
                                                    const ConstantStore& cstore,
                                                    const ConstantMap& raw) {
  const auto& comp = node.composite();
  auto cn = std::make_unique<CompositeNode>();

  for (const auto& alias : comp.input_aliases())
    cn->input_aliases.emplace_back(alias.from_name(), alias.to_name());
  for (const auto& alias : comp.output_aliases())
    cn->output_aliases.emplace_back(alias.from_name(), alias.to_name());

  for (const auto& child : comp.nodes())
    cn->nodes.push_back(convert_node_impl(child, cstore, raw));

  for (const auto& i : node.inputs()) cn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) cn->out_names.push_back(o.name());
  cn->node_name = node.name();
  return cn;
}

static SplitOp convert_split_op_gl(P::Tree::SplitOp op) {
  switch (op) {
    case P::Tree::LESS_THAN:
      return SplitOp::LessThan;
    case P::Tree::LESS_OR_EQUAL:
      return SplitOp::LessOrEqual;
    case P::Tree::GREATER_THAN:
      return SplitOp::GreaterThan;
    case P::Tree::GREATER_OR_EQUAL:
      return SplitOp::GreaterOrEqual;
    case P::Tree::EQUAL:
      return SplitOp::Equal;
    case P::Tree::NOT_EQUAL:
      return SplitOp::NotEqual;
    case P::Tree::IN_SET:
      return SplitOp::InSet;
    case P::Tree::NOT_IN_SET:
      return SplitOp::NotInSet;
    case P::Tree::IS_MISSING:
      return SplitOp::IsMissing;
    default:
      return SplitOp::LessThan;
  }
}

// Build a FlatTree<double> from a proto Tree message.
// Always stores threshold and leaf_value as double (factory narrows to float if
// needed).
// Every walk from the root must reach a leaf. Traversal follows left, right
// and default (missing value) edges without a step limit, so a child index out
// of range reads out of bounds and an edge back to an ancestor loops forever:
// a converter once set default_child to 0, the root, for every branch, and a
// single NaN feature hung the process. Reject such a tree at load time.
static void check_tree_walk_ends(const FlatTree<double>& ft) {
  const int n = ft.n_nodes;
  if (n <= 0) return;
  auto fail = [](const std::string& why) {
    throw std::runtime_error("TreeEnsemble: " + why);
  };
  // 0 = unvisited, 1 = on the current path, 2 = done.
  std::vector<uint8_t> state(n, 0);
  std::vector<std::pair<int, int>> stack;  // node, next edge to follow
  stack.emplace_back(0, 0);
  state[0] = 1;
  while (!stack.empty()) {
    auto& [node, edge] = stack.back();
    if (ft.feature[node] < 0 || edge == 3) {  // a leaf, or all edges done
      state[node] = 2;
      stack.pop_back();
      continue;
    }
    const int child = edge == 0   ? ft.left_child[node]
                      : edge == 1 ? ft.right_child[node]
                                  : ft.default_child[node];
    ++edge;
    if (child < 0 || child >= n)
      fail("node " + std::to_string(node) + " has child index " +
           std::to_string(child) + " outside [0, " + std::to_string(n) + ")");
    if (state[child] == 1)
      fail("node " + std::to_string(node) + " leads back to node " +
           std::to_string(child) + ", an ancestor: a walk would never end");
    if (state[child] == 0) {
      state[child] = 1;
      stack.emplace_back(child, 0);
    }
  }
}

static FlatTree<double> convert_flat_tree_input(const P::Tree& t,
                                                const ConstantMap& raw) {
  const int n = t.num_nodes();
  FlatTree<double> ft;
  ft.n_nodes = n;
  ft.leaf_width = std::max(1, t.leaf_width());
  ft.feature.resize(n, -1);
  ft.threshold.resize(n, 0.0);
  ft.left_child.resize(n, -1);
  ft.right_child.resize(n, -1);
  ft.default_child.resize(n, -1);
  ft.split_op.resize(n, SplitOp::LessThan);

  auto is_leaf = [&](int i) {
    return i < t.node_kind_size() && t.node_kind(i) == P::Tree::LEAF;
  };
  std::vector<double> split_thresholds;
  if (const P::Tensor* st = unwrap_tv(t.split_threshold(), raw))
    extract_doubles(*st, split_thresholds);
  for (int i = 0; i < n; ++i) {
    if (is_leaf(i)) continue;
    ft.feature[i] = (i < t.split_feature_size()) ? t.split_feature(i) : -1;
    ft.threshold[i] =
        (i < (int)split_thresholds.size()) ? split_thresholds[i] : 0.0;
    ft.split_op[i] = (i < t.split_op_size())
                         ? convert_split_op_gl(t.split_op(i))
                         : SplitOp::LessThan;
    int off = (i < t.children_offset_size()) ? t.children_offset(i) : -1;
    int cnt = (i < t.children_count_size()) ? t.children_count(i) : 0;
    if (off >= 0 && cnt >= 1 && off < t.children_index_size())
      ft.left_child[i] = t.children_index(off);
    if (off >= 0 && cnt >= 2 && off + 1 < t.children_index_size())
      ft.right_child[i] = t.children_index(off + 1);
    ft.default_child[i] =
        (i < t.default_child_size()) ? t.default_child(i) : ft.right_child[i];
  }
  if (ft.leaf_width == 1) {
    std::vector<double> leaf_values;
    if (const P::Tensor* lv = unwrap_tv(t.leaf_value(), raw))
      extract_doubles(*lv, leaf_values);
    ft.leaf_value.resize(n, 0.0);
    for (int i = 0; i < std::min(n, (int)leaf_values.size()); ++i)
      ft.leaf_value[i] = leaf_values[i];
  } else {
    if (const P::Tensor* lvec = unwrap_tv(t.leaf_vector(), raw))
      extract_doubles(*lvec, ft.leaf_vector);
    ft.leaf_vector_index.resize(n, -1);
    for (int i = 0; i < std::min(n, t.leaf_vector_index_size()); ++i)
      ft.leaf_vector_index[i] = t.leaf_vector_index(i);
  }
  ft.cat_offset.resize(n, 0);
  ft.cat_count.resize(n, 0);
  for (int i = 0; i < std::min(n, t.category_set_offset_size()); ++i)
    ft.cat_offset[i] = t.category_set_offset(i);
  for (int i = 0; i < std::min(n, t.category_set_count_size()); ++i)
    ft.cat_count[i] = t.category_set_count(i);
  ft.category_set.assign(t.category_set().begin(), t.category_set().end());

  for (const auto& cp : t.complex_predicates())
    ft.complex_preds[cp.node_index()] = convert_predicate(cp.predicate());
  ft.has_complex = !ft.complex_preds.empty();

  ft.all_less_than = true;
  ft.all_less_equal = true;
  ft.default_right = true;
  for (int i = 0; i < n; ++i) {
    if (ft.feature[i] < 0) continue;
    if (ft.has_complex && ft.complex_preds.count(i)) {
      ft.all_less_than = false;
      ft.all_less_equal = false;
      continue;
    }
    if (ft.split_op[i] == SplitOp::LessThan)
      ft.all_less_equal = false;
    else if (ft.split_op[i] == SplitOp::LessOrEqual)
      ft.all_less_than = false;
    else {
      ft.all_less_than = false;
      ft.all_less_equal = false;
    }
    if (ft.default_child[i] != ft.right_child[i]) ft.default_right = false;
    if (!ft.all_less_than && !ft.all_less_equal && !ft.default_right) break;
  }
  check_tree_walk_ends(ft);
  return ft;
}

// Detect whether any tree in the ensemble stores float64 thresholds/leaves.
static bool tree_ensemble_is_f64(const P::TreeEnsemble& te,
                                 const ConstantMap& raw) {
  for (const auto& t : te.trees()) {
    auto check = [&](const P::TensorValue& tv) {
      const P::Tensor* tp = unwrap_tv(tv, raw);
      return tp && tensor_is_f64(*tp);
    };
    if (check(t.split_threshold())) return true;
    if (check(t.leaf_value())) return true;
    if (check(t.leaf_vector())) return true;
  }
  return false;
}

// True when every tree's split thresholds are stored as float32: the training
// framework compared features in float32 (see
// TreeEnsembleNode::set_round_features_to_f32).
static bool thresholds_are_f32(const P::TensorValue& tv,
                               const ConstantMap& raw) {
  const P::Tensor* tp = unwrap_tv(tv, raw);
  return tp && !tensor_is_f64(*tp);
}

static bool tree_ensemble_thresholds_f32(const P::TreeEnsemble& te,
                                         const ConstantMap& raw) {
  if (te.trees_size() == 0) return false;
  for (const auto& t : te.trees())
    if (!thresholds_are_f32(t.split_threshold(), raw)) return false;
  return true;
}

// Wrap a standalone Tree as a single-tree sum ensemble (no post-transform,
// base=0).
// A tree's leaf output (omle.ml 0.5): an output after the first whose role is
// TRANSFORMED_VALUE, or "" when the node gives none. Outputs are identified by
// role (rule 17.7); the first is the prediction, whatever role a producer gave
// it (MinHashLSH's hashes are a TreeEnsemble prediction marked
// TRANSFORMED_VALUE).
static std::string leaf_output_of(const P::Node& node) {
  for (int k = 1; k < node.outputs_size(); ++k)
    if (node.outputs(k).role() == P::OutputRole::TRANSFORMED_VALUE)
      return node.outputs(k).name();
  return {};
}

static std::unique_ptr<GraphNode> convert_tree(const P::Node& node,
                                               const ConstantMap& raw) {
  TreeEnsembleModel<double> inp;
  inp.aggregation = Aggregation::Sum;
  inp.post_transform = PostTransform::Identity;
  inp.trees.push_back(convert_flat_tree_input(node.tree(), raw));
  inp.n_trees = 1;
  inp.n_outputs = (inp.trees[0].leaf_width > 1) ? inp.trees[0].leaf_width : 1;
  inp.n_features = 0;

  auto tree_tv_is_f64 = [&](const P::TensorValue& tv) {
    const P::Tensor* tp = unwrap_tv(tv, raw);
    return tp && tensor_is_f64(*tp);
  };
  // A float64 leaf vector (a classifier's probabilities, a multi-target
  // regressor's values) keeps the tree in float64, as a float64 leaf value
  // does and as the ensemble's check has it.
  const bool f64 = tree_tv_is_f64(node.tree().split_threshold()) ||
                   tree_tv_is_f64(node.tree().leaf_value()) ||
                   tree_tv_is_f64(node.tree().leaf_vector());
  auto impl = f64 ? make_tree_ensemble_impl_f64(inp)
                  : make_tree_ensemble_impl(narrow_tree_ensemble_model(inp));
  auto gn = std::make_unique<TreeEnsembleNode>(std::move(impl));
  gn->set_round_features_to_f32(
      f64 && thresholds_are_f32(node.tree().split_threshold(), raw));
  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->leaf_output = leaf_output_of(node);
  gn->node_name = node.name();
  return gn;
}

static std::unique_ptr<GraphNode> convert_tree_ensemble(
    const P::Node& node, const ConstantMap& raw) {
  const auto& te = node.tree_ensemble();
  TreeEnsembleModel<double> inp;
  inp.aggregation = [&] {
    switch (te.aggregation()) {
      case P::TreeEnsemble::SUM:
        return Aggregation::Sum;
      case P::TreeEnsemble::AVERAGE:
        return Aggregation::Average;
      case P::TreeEnsemble::WEIGHTED_SUM:
        return Aggregation::WeightedSum;
      case P::TreeEnsemble::WEIGHTED_AVERAGE:
        return Aggregation::WeightedAvg;
      case P::TreeEnsemble::MAJORITY_VOTE:
        return Aggregation::MajorityVote;
      case P::TreeEnsemble::SOFT_VOTE:
        return Aggregation::SoftVote;
      case P::TreeEnsemble::MIN:
        return Aggregation::Min;
      case P::TreeEnsemble::MAX:
        return Aggregation::Max;
      default:
        return Aggregation::Sum;
    }
  }();
  inp.post_transform = convert_pt(te.post_transform());
  if (te.has_base_scores()) {
    if (const P::Tensor* bs = unwrap_tv(te.base_scores(), raw))
      extract_doubles(*bs, inp.base_scores);
  }
  if (te.has_tree_weights()) {
    if (const P::Tensor* tw = unwrap_tv(te.tree_weights(), raw))
      extract_doubles(*tw, inp.tree_weights);
  }
  inp.tree_group.assign(te.tree_group().begin(), te.tree_group().end());
  inp.trees.reserve(te.trees_size());
  for (const auto& t : te.trees())
    inp.trees.push_back(convert_flat_tree_input(t, raw));
  inp.n_trees = static_cast<int>(inp.trees.size());
  if (!inp.tree_group.empty())
    inp.n_outputs =
        *std::max_element(inp.tree_group.begin(), inp.tree_group.end()) + 1;
  else if (!inp.trees.empty() && inp.trees[0].leaf_width > 1)
    inp.n_outputs = inp.trees[0].leaf_width;
  else
    inp.n_outputs = 1;
  if (inp.post_transform == PostTransform::SigmoidBinary) inp.n_outputs = 2;

  // n_outputs is only known here, so the shape of base_scores is checked now.
  // A length that is neither 1 nor n_outputs cannot be applied meaningfully,
  // and quietly using part of it would shift every prediction by a constant --
  // the exact failure this field replaced.
  if (!inp.base_scores.empty() && inp.base_scores.size() != 1 &&
      static_cast<int>(inp.base_scores.size()) != inp.n_outputs) {
    throw std::runtime_error(
        "omle: TreeEnsemble base_scores has " +
        std::to_string(inp.base_scores.size()) + " values; expected 1 or " +
        std::to_string(inp.n_outputs) + " (one per output)");
  }
  inp.n_features = 0;

  const bool f64 = tree_ensemble_is_f64(te, raw);
  auto impl = f64 ? make_tree_ensemble_impl_f64(inp)
                  : make_tree_ensemble_impl(narrow_tree_ensemble_model(inp));
  auto gn = std::make_unique<TreeEnsembleNode>(std::move(impl));
  gn->set_round_features_to_f32(f64 && tree_ensemble_thresholds_f32(te, raw));
  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->leaf_output = leaf_output_of(node);
  gn->node_name = node.name();
  return gn;
}

static std::unique_ptr<GraphNode> convert_linear(const P::Node& node,
                                                 const ConstantMap& raw) {
  const auto& lin = node.linear();
  int n_features = 0, n_outputs = 1;

  const P::Tensor* coef_ptr = unwrap_tv(lin.coefficients(), raw);
  if (coef_ptr) {
    const auto& shape = coef_ptr->type().shape();
    if (shape.size() == 1) {
      n_outputs = 1;
      n_features = static_cast<int>(shape[0]);
    } else if (shape.size() == 2) {
      n_outputs = static_cast<int>(shape[0]);
      n_features = static_cast<int>(shape[1]);
    }
  }
  PostTransform pt = convert_pt(lin.post_transform());

  // Choose float64 when the coefficient tensor is stored as float64.
  const bool f64 = coef_ptr && tensor_is_f64(*coef_ptr);

  std::unique_ptr<LinearNode> gn;
  if (f64) {
    std::vector<double> coeff, intercept;
    extract_doubles(*coef_ptr, coeff);
    if (lin.has_intercept()) {
      if (const P::Tensor* t = unwrap_tv(lin.intercept(), raw))
        extract_doubles(*t, intercept);
    }
    gn = make_linear_node_f64(std::move(coeff), std::move(intercept), pt,
                              n_features, n_outputs);
  } else {
    std::vector<float> coeff, intercept;
    if (coef_ptr) extract_floats(*coef_ptr, coeff);
    if (lin.has_intercept()) {
      if (const P::Tensor* t = unwrap_tv(lin.intercept(), raw))
        extract_floats(*t, intercept);
    }
    gn = make_linear_node(std::move(coeff), std::move(intercept), pt,
                          n_features, n_outputs);
  }
  gn->score_output = node.outputs_size() == 2 &&
                     node.outputs(1).role() == P::OutputRole::SCORE;

  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

static std::unique_ptr<GraphNode> convert_svm(const P::Node& node,
                                              const ConstantMap& raw) {
  const auto& ps = node.svm();
  PostTransform pt = convert_pt(ps.post_transform());

  SVMKind kind = SVMKind::Linear;
  KernelType kernel_type = KernelType::Linear;
  double gamma = 1.0;
  int degree = 3;
  double coef0 = 0.0;
  int n_sv = 0;
  int n_features = 0;
  int n_outputs = 1;
  bool f64 = false;

  if (ps.has_linear()) {
    kind = SVMKind::Linear;
    if (const P::Tensor* t = unwrap_tv(ps.linear().coefficients(), raw)) {
      f64 = tensor_is_f64(*t);
      const auto& shape = t->type().shape();
      if (shape.size() == 1) {
        n_outputs = 1;
        n_features = static_cast<int>(shape[0]);
      } else if (shape.size() == 2) {
        n_outputs = static_cast<int>(shape[0]);
        n_features = static_cast<int>(shape[1]);
      }
    }
  } else if (ps.has_kernel()) {
    kind = SVMKind::Kernel;
    const auto& pk = ps.kernel();
    switch (pk.kernel_type()) {
      case P::KernelSVM::POLY:
        kernel_type = KernelType::Poly;
        break;
      case P::KernelSVM::RBF:
        kernel_type = KernelType::RBF;
        break;
      case P::KernelSVM::SIGMOID:
        kernel_type = KernelType::Sigmoid;
        break;
      default:
        kernel_type = KernelType::Linear;
        break;
    }
    if (pk.has_gamma()) gamma = scalar_val(pk.gamma()).as_double();
    if (pk.has_degree()) degree = pk.degree();
    if (pk.has_coef0()) coef0 = scalar_val(pk.coef0()).as_double();
    if (const P::Tensor* t = unwrap_tv(pk.support_vectors(), raw)) {
      f64 = tensor_is_f64(*t);
      const auto& shape = t->type().shape();
      if (shape.size() == 2) {
        n_sv = static_cast<int>(shape[0]);
        n_features = static_cast<int>(shape[1]);
      }
    }
    if (const P::Tensor* t = unwrap_tv(pk.dual_coefficients(), raw)) {
      const auto& shape = t->type().shape();
      if (shape.size() == 1)
        n_outputs = 1;
      else if (shape.size() == 2)
        n_outputs = static_cast<int>(shape[0]);
    }
  }

  // Extract per-class SV counts for multiclass OVO.
  std::vector<int> n_support;
  if (ps.has_kernel()) {
    const auto& pk = ps.kernel();
    for (int i = 0; i < pk.n_support_size(); ++i)
      n_support.push_back(static_cast<int>(pk.n_support(i)));
  }

  std::unique_ptr<SVMNode> gn;
  if (f64) {
    std::vector<double> coefficients, intercept, support_vectors,
        dual_coefficients;
    std::vector<double> prob_a, prob_b;
    if (ps.has_linear()) {
      if (const P::Tensor* t = unwrap_tv(ps.linear().coefficients(), raw))
        extract_doubles(*t, coefficients);
      if (ps.linear().has_intercept()) {
        if (const P::Tensor* t = unwrap_tv(ps.linear().intercept(), raw))
          extract_doubles(*t, intercept);
      }
    } else if (ps.has_kernel()) {
      const auto& pk = ps.kernel();
      if (const P::Tensor* t = unwrap_tv(pk.support_vectors(), raw))
        extract_doubles(*t, support_vectors);
      if (const P::Tensor* t = unwrap_tv(pk.dual_coefficients(), raw))
        extract_doubles(*t, dual_coefficients);
      if (pk.has_intercept()) {
        if (const P::Tensor* t = unwrap_tv(pk.intercept(), raw))
          extract_doubles(*t, intercept);
      }
      if (pk.has_prob_a()) {
        if (const P::Tensor* t = unwrap_tv(pk.prob_a(), raw))
          extract_doubles(*t, prob_a);
      }
      if (pk.has_prob_b()) {
        if (const P::Tensor* t = unwrap_tv(pk.prob_b(), raw))
          extract_doubles(*t, prob_b);
      }
    }
    gn = make_svm_node_f64(kind, kernel_type, std::move(coefficients),
                           std::move(intercept), std::move(support_vectors),
                           std::move(dual_coefficients), gamma, degree, coef0,
                           n_sv, n_features, n_outputs, pt, std::move(prob_a),
                           std::move(prob_b), n_support);
  } else {
    std::vector<float> coefficients, intercept, support_vectors,
        dual_coefficients;
    std::vector<float> prob_a, prob_b;
    if (ps.has_linear()) {
      coefficients = resolve_tensor(ps.linear().coefficients(), raw);
      if (ps.linear().has_intercept()) {
        if (const P::Tensor* t = unwrap_tv(ps.linear().intercept(), raw))
          extract_floats(*t, intercept);
      }
    } else if (ps.has_kernel()) {
      const auto& pk = ps.kernel();
      support_vectors = resolve_tensor(pk.support_vectors(), raw);
      dual_coefficients = resolve_tensor(pk.dual_coefficients(), raw);
      if (pk.has_intercept()) {
        if (const P::Tensor* t = unwrap_tv(pk.intercept(), raw))
          extract_floats(*t, intercept);
      }
      if (pk.has_prob_a()) {
        if (const P::Tensor* t = unwrap_tv(pk.prob_a(), raw))
          extract_floats(*t, prob_a);
      }
      if (pk.has_prob_b()) {
        if (const P::Tensor* t = unwrap_tv(pk.prob_b(), raw))
          extract_floats(*t, prob_b);
      }
    }
    gn = make_svm_node(kind, kernel_type, std::move(coefficients),
                       std::move(intercept), std::move(support_vectors),
                       std::move(dual_coefficients), gamma, degree, coef0, n_sv,
                       n_features, n_outputs, pt, std::move(prob_a),
                       std::move(prob_b));
  }

  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

static std::unique_ptr<GraphNode> convert_neural_network(
    const P::Node& node, const ConstantMap& raw) {
  const auto& pnn = node.neural_network();
  int n_features = 0;
  int n_outputs = 0;

  bool f64 = false;
  if (pnn.layers_size() > 0) {
    f64 = tensor_is_f64(pnn.layers(0).weights(), raw);
  }

  auto act_from_proto = [](int a) -> NNActivation {
    switch (a) {
      case P::NeuralNetwork::LOGISTIC:
        return NNActivation::Logistic;
      case P::NeuralNetwork::TANH:
        return NNActivation::Tanh;
      case P::NeuralNetwork::RELU:
        return NNActivation::Relu;
      case P::NeuralNetwork::SOFTMAX:
        return NNActivation::Softmax;
      default:
        return NNActivation::Identity;
    }
  };

  std::unique_ptr<NeuralNetworkNode> gn;
  if (f64) {
    std::vector<NNLayerDataF64> layers;
    for (const auto& pl : pnn.layers()) {
      NNLayerDataF64 layer;
      layer.activation = act_from_proto(pl.activation());
      if (const P::Tensor* t = unwrap_tv(pl.weights(), raw)) {
        extract_doubles(*t, layer.weights);
        const auto& shape = t->type().shape();
        if (shape.size() == 2) {
          layer.out_features = static_cast<int>(shape[0]);
          layer.in_features = static_cast<int>(shape[1]);
        }
      }
      if (pl.has_bias()) {
        if (const P::Tensor* t = unwrap_tv(pl.bias(), raw))
          extract_doubles(*t, layer.bias);
      }
      layers.push_back(std::move(layer));
    }
    if (!layers.empty()) {
      n_features = layers.front().in_features;
      n_outputs = layers.back().out_features;
    }
    gn = make_neural_network_node_f64(std::move(layers), n_features, n_outputs);
  } else {
    std::vector<NNLayerDataF32> layers;
    for (const auto& pl : pnn.layers()) {
      NNLayerDataF32 layer;
      layer.activation = act_from_proto(pl.activation());
      if (const P::Tensor* t = unwrap_tv(pl.weights(), raw)) {
        extract_floats(*t, layer.weights);
        const auto& shape = t->type().shape();
        if (shape.size() == 2) {
          layer.out_features = static_cast<int>(shape[0]);
          layer.in_features = static_cast<int>(shape[1]);
        }
      }
      if (pl.has_bias()) {
        if (const P::Tensor* t = unwrap_tv(pl.bias(), raw))
          extract_floats(*t, layer.bias);
      }
      layers.push_back(std::move(layer));
    }
    if (!layers.empty()) {
      n_features = layers.front().in_features;
      n_outputs = layers.back().out_features;
    }
    gn = make_neural_network_node(std::move(layers), n_features, n_outputs);
  }

  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

// Read one isolation-forest Tree message into the flattened runtime form.
static IsolationTree convert_isolation_tree(const P::Tree& pt,
                                            const ConstantMap& raw) {
  IsolationTree t;
  const int n = pt.num_nodes();
  t.is_leaf.resize(n, 0);
  t.split_feature.assign(n, -1);
  t.children_offset.assign(n, -1);
  t.children_count.assign(n, 0);
  for (int i = 0; i < n && i < pt.node_kind_size(); ++i)
    t.is_leaf[i] = (pt.node_kind(i) == P::Tree::LEAF) ? 1 : 0;
  for (int i = 0; i < n && i < pt.split_feature_size(); ++i)
    t.split_feature[i] = pt.split_feature(i);
  for (int i = 0; i < n && i < pt.children_offset_size(); ++i)
    t.children_offset[i] = pt.children_offset(i);
  for (int i = 0; i < n && i < pt.children_count_size(); ++i)
    t.children_count[i] = pt.children_count(i);
  t.children_index.assign(pt.children_index().begin(),
                          pt.children_index().end());
  if (const P::Tensor* st = unwrap_tv(pt.split_threshold(), raw)) {
    extract_doubles(*st, t.split_threshold);
    t.compare_f32 = !tensor_is_f64(*st);
  }
  if (const P::Tensor* lv = unwrap_tv(pt.leaf_value(), raw))
    extract_doubles(*lv, t.leaf_value);
  t.split_threshold.resize(n, 0.0);
  t.leaf_value.resize(n, 0.0);
  return t;
}

// SAMMEVote's outputs in the registry's order, prediction then probability,
// each placed by its declared role; an output without one keeps its position.
// A slot the node does not declare is empty. Converters before 0.6.1 wrote
// the probability first, so position alone would swap the two.
static std::vector<std::string> samme_vote_outputs(const P::Node& node) {
  std::vector<std::string> out(2);
  std::vector<std::string> unplaced;
  for (const auto& o : node.outputs()) {
    if (o.role() == P::OutputRole::PREDICTION && out[0].empty())
      out[0] = o.name();
    else if (o.role() == P::OutputRole::PROBABILITY && out[1].empty())
      out[1] = o.name();
    else
      unplaced.push_back(o.name());
  }
  std::size_t next = 0;
  for (auto& slot : out)
    if (slot.empty() && next < unplaced.size()) slot = unplaced[next++];
  return out;
}

// Map declared node outputs to the score / decision_value / prediction roles of
// the omle.ml/AnomalyDetection contract. Role is taken from the output's
// declared role first, then its name; a single unlabelled output means score.
static std::vector<AnomalyOutput> anomaly_output_roles(const P::Node& node) {
  std::vector<AnomalyOutput> roles;
  for (const auto& o : node.outputs()) {
    const std::string& name = o.name();
    if (o.role() == P::OutputRole::PREDICTION ||
        name.find("prediction") != std::string::npos) {
      roles.push_back(AnomalyOutput::Prediction);
    } else if (name.find("decision") != std::string::npos) {
      roles.push_back(AnomalyOutput::DecisionValue);
    } else {
      roles.push_back(AnomalyOutput::Score);
    }
  }
  if (roles.empty()) roles.push_back(AnomalyOutput::Score);
  return roles;
}

static std::unique_ptr<GraphNode> convert_anomaly_detection(
    const P::Node& node, const ConstantMap& raw) {
  const auto& ad = node.anomaly_detection();
  std::vector<AnomalyOutput> roles = anomaly_output_roles(node);
  std::unique_ptr<AnomalyDetectionNode> gn;

  if (ad.has_isolation_forest()) {
    const auto& iso = ad.isolation_forest();
    std::vector<IsolationTree> trees;
    trees.reserve(static_cast<std::size_t>(iso.trees_size()));
    for (const auto& pt : iso.trees())
      trees.push_back(convert_isolation_tree(pt, raw));
    const double offset =
        iso.has_offset()
            ? scalar_val(iso.offset()).as_double()
            : (ad.has_threshold() ? scalar_val(ad.threshold()).as_double()
                                  : 0.0);
    gn = make_isolation_forest_node(std::move(trees), iso.max_samples(), offset,
                                    std::move(roles));
  }

  if (ad.has_elliptic_envelope()) {
    const auto& ee = ad.elliptic_envelope();
    std::vector<double> location, precision;
    if (const P::Tensor* t = unwrap_tv(ee.location(), raw))
      extract_doubles(*t, location);
    if (ee.has_precision()) {
      if (const P::Tensor* t = unwrap_tv(ee.precision(), raw))
        extract_doubles(*t, precision);
    }
    const int nf = static_cast<int>(location.size());
    // precision is optional in the proto; without it there is nothing to invert
    // a covariance with here, so fall back to the identity (plain Euclidean).
    if (static_cast<int>(precision.size()) != nf * nf) {
      precision.assign(static_cast<std::size_t>(nf) * nf, 0.0);
      for (int i = 0; i < nf; ++i)
        precision[static_cast<std::size_t>(i) * nf + i] = 1.0;
    }
    const double offset =
        ee.has_offset()
            ? scalar_val(ee.offset()).as_double()
            : (ad.has_threshold() ? scalar_val(ad.threshold()).as_double()
                                  : 0.0);
    gn = make_elliptic_envelope_node(std::move(location), std::move(precision),
                                     nf, offset, std::move(roles));
  }

  if (ad.has_linear_one_class_svm()) {
    const auto& ls = ad.linear_one_class_svm();
    std::vector<double> coefficients, intercept;
    if (const P::Tensor* t = unwrap_tv(ls.coefficients(), raw))
      extract_doubles(*t, coefficients);
    if (ls.has_intercept()) {
      if (const P::Tensor* t = unwrap_tv(ls.intercept(), raw))
        extract_doubles(*t, intercept);
    }
    const double offset =
        ls.has_offset()
            ? scalar_val(ls.offset()).as_double()
            : (ad.has_threshold() ? scalar_val(ad.threshold()).as_double()
                                  : 0.0);
    const int nf = static_cast<int>(coefficients.size());
    gn = make_linear_one_class_svm_node(std::move(coefficients),
                                        intercept.empty() ? 0.0 : intercept[0],
                                        offset, nf, std::move(roles));
  }

  if (ad.has_one_class_svm()) {
    const auto& oc = ad.one_class_svm();
    const auto& k = oc.kernel_svm();
    AnomalyKernel kernel = AnomalyKernel::RBF;
    switch (k.kernel_type()) {
      case P::KernelSVM::LINEAR:
        kernel = AnomalyKernel::Linear;
        break;
      case P::KernelSVM::POLY:
        kernel = AnomalyKernel::Poly;
        break;
      case P::KernelSVM::SIGMOID:
        kernel = AnomalyKernel::Sigmoid;
        break;
      default:
        kernel = AnomalyKernel::RBF;
        break;
    }
    std::vector<double> sv, dual, intercept;
    int n_sv = 0, nf = 0;
    if (const P::Tensor* t = unwrap_tv(k.support_vectors(), raw)) {
      extract_doubles(*t, sv);
      const auto& shape = t->type().shape();
      if (shape.size() == 2) {
        n_sv = static_cast<int>(shape[0]);
        nf = static_cast<int>(shape[1]);
      }
    }
    if (const P::Tensor* t = unwrap_tv(k.dual_coefficients(), raw))
      extract_doubles(*t, dual);
    if (k.has_intercept()) {
      if (const P::Tensor* t = unwrap_tv(k.intercept(), raw))
        extract_doubles(*t, intercept);
    }
    const double offset =
        oc.has_offset()
            ? scalar_val(oc.offset()).as_double()
            : (ad.has_threshold() ? scalar_val(ad.threshold()).as_double()
                                  : 0.0);
    gn = make_one_class_svm_node(
        kernel, std::move(sv), std::move(dual),
        intercept.empty() ? 0.0 : intercept[0],
        k.has_gamma() ? scalar_val(k.gamma()).as_double() : 1.0,
        k.has_degree() ? k.degree() : 3,
        k.has_coef0() ? scalar_val(k.coef0()).as_double() : 0.0, n_sv, nf,
        offset, std::move(roles));
  }

  if (ad.has_local_outlier_factor()) {
    const auto& lof = ad.local_outlier_factor();
    std::vector<double> ref;
    int n_ref = 0, nf = 0;
    if (const P::Tensor* t = unwrap_tv(lof.reference_samples(), raw)) {
      extract_doubles(*t, ref);
      const auto& shape = t->type().shape();
      if (shape.size() == 2) {
        n_ref = static_cast<int>(shape[0]);
        nf = static_cast<int>(shape[1]);
      }
    }
    double p = 2.0;
    auto it = lof.metric_params().find("p");
    if (it != lof.metric_params().end()) {
      try {
        p = std::stod(it->second);
      } catch (...) {
        p = 2.0;
      }
    }
    const double offset =
        lof.has_offset()
            ? scalar_val(lof.offset()).as_double()
            : (ad.has_threshold() ? scalar_val(ad.threshold()).as_double()
                                  : 0.0);
    gn = make_local_outlier_factor_node(std::move(ref), n_ref, nf,
                                        lof.n_neighbors(), lof.metric(), p,
                                        offset, std::move(roles));
  }

  if (!gn) return nullptr;
  for (const auto& i : node.inputs()) gn->in_names.push_back(i.name().value());
  for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
  gn->node_name = node.name();
  return gn;
}

// ---------------------------------------------------------------------------
// Category-table validation
// ---------------------------------------------------------------------------

// OneHotEncoder, OrdinalEncoder and TargetEncoder index their lookup tables by
// bounds read from the model file: category_offsets says where each feature's
// block of categories starts, encoded_values and default_values are read at
// those positions, and in per-column mode every input is one feature. Nothing
// at run time can tell a short table from a long one, so a table that disagrees
// with itself or with the node's inputs is rejected here, at load, with the
// node named — rather than read past its end on the first predict.
//
// A node with no categories attribute is an ordinal pass-through and has
// nothing to index. Tables passed as input slots instead of attributes are not
// checked: their size is only known at run time.
static void validate_category_tables(const P::Node& node,
                                     const AttributeMap& attrs,
                                     const ConstantStore& cstore) {
  auto find = [&](const char* key) -> const Tensor* {
    const std::string& name = attr_tensor(attrs, key);
    if (name.empty()) return nullptr;
    auto it = cstore.find(name);
    return it == cstore.end() ? nullptr : it->second.get();
  };
  const Tensor* cats = find("categories");
  if (!cats) return;
  auto fail = [&](const std::string& why) {
    throw std::runtime_error(node.domain() + "/" + node.op() + " node '" +
                             node.name() + "': " + why);
  };
  const long long n_cats = static_cast<long long>(cats->numel());

  long long n_feat = -1;  // unknown without category_offsets
  if (const Tensor* offs = find("category_offsets")) {
    const long long n_offs = static_cast<long long>(offs->numel());
    if (n_offs < 1) fail("category_offsets is empty");
    n_feat = n_offs - 1;
    long long prev = 0;
    for (long long i = 0; i < n_offs; ++i) {
      const long long v =
          static_cast<long long>(offs->get(0, static_cast<int>(i)));
      if (i == 0 && v != 0)
        fail("category_offsets must start at 0, not " + std::to_string(v));
      if (v < prev)
        fail("category_offsets decreases at position " + std::to_string(i));
      prev = v;
    }
    if (prev != n_cats)
      fail("category_offsets ends at " + std::to_string(prev) +
           " but categories has " + std::to_string(n_cats) + " entries");
  }
  // TargetEncoder with a multiclass target holds K values per category
  // ([C_total, K]) and per feature default ([F, K]).
  long long per_cat = 1;
  if (const auto it = attrs.find("target_kind");
      it != attrs.end() && it->second.s == "multiclass") {
    if (const Tensor* vals = find("encoded_values"); vals && n_cats > 0)
      per_cat = std::max<long long>(
          1, static_cast<long long>(vals->numel()) / n_cats);
  }
  if (const Tensor* vals = find("encoded_values")) {
    if (static_cast<long long>(vals->numel()) != n_cats * per_cat)
      fail("encoded_values has " + std::to_string(vals->numel()) +
           " entries but categories has " + std::to_string(n_cats));
  }
  if (const Tensor* defs = find("default_values"); defs && n_feat >= 0) {
    if (static_cast<long long>(defs->numel()) != n_feat * per_cat)
      fail("default_values has " + std::to_string(defs->numel()) +
           " entries but category_offsets describes " + std::to_string(n_feat) +
           " features");
  }
  // Every input holds at least one logical column (an [N, D] input holds D,
  // which is known only when it runs), so the tables cover at least as many
  // columns as there are inputs.
  const long long n_in = node.inputs_size();
  if (n_in > 1 && n_feat >= 0 && n_in > n_feat)
    fail("has " + std::to_string(n_in) + " inputs but its tables cover only " +
         std::to_string(n_feat) + " columns");
}

// Main per-node dispatch
static std::unique_ptr<GraphNode> convert_node_impl(const P::Node& node,
                                                    const ConstantStore& cstore,
                                                    const ConstantMap& raw) {
  switch (node.body_case()) {
    case P::Node::kTree:
      return convert_tree(node, raw);
    case P::Node::kTreeEnsemble:
      return convert_tree_ensemble(node, raw);
    case P::Node::kLinear:
      return convert_linear(node, raw);
    case P::Node::kNaiveBayes:
      return convert_naive_bayes(node, raw);
    case P::Node::kClustering:
      return convert_clustering(node, raw);
    case P::Node::kSvm:
      return convert_svm(node, raw);
    case P::Node::kNeuralNetwork:
      return convert_neural_network(node, raw);
    case P::Node::kAnomalyDetection:
      return convert_anomaly_detection(node, raw);
    case P::Node::kComposite:
      return convert_composite(node, cstore, raw);
    default: {
      // Check if this is a OneHotEncoder op we can accelerate with pre-built
      // hash maps.
      // A node with a row policy (on_unknown / on_missing) takes the
      // registered operator, which raises its row errors.
      bool has_policy = false;
      for (const auto& a : node.attributes())
        has_policy =
            has_policy || a.name() == "on_unknown" || a.name() == "on_missing";
      const bool is_ohe =
          (node.domain() == "omle.feature") && !has_policy &&
          (node.op() == "OneHotEncoder" || node.op() == "OneHotEncode");
      if (is_ohe) {
        AttributeMap attrs = convert_attributes(
            node.attributes(), const_cast<ConstantStore&>(cstore), node.name());
        validate_category_tables(node, attrs, cstore);
        const std::string& cats_name = attr_tensor(attrs, "categories");
        auto cit = (!cats_name.empty()) ? cstore.find(cats_name) : cstore.end();
        if (cit != cstore.end() && cit->second->is_string()) {
          auto ohe = std::make_unique<OHENode>();
          for (const auto& i : node.inputs())
            ohe->in_names.push_back(i.name().value());
          for (const auto& o : node.outputs())
            ohe->out_names.push_back(o.name());
          ohe->node_name = node.name();

          const Tensor* cats_t = cit->second.get();

          const std::string& offs_name = attr_tensor(attrs, "category_offsets");
          const Tensor* offs_t = nullptr;
          if (!offs_name.empty()) {
            auto oit = cstore.find(offs_name);
            if (oit != cstore.end()) offs_t = oit->second.get();
          }

          // One logical column per category list.
          const int actual_nf =
              offs_t ? static_cast<int>(offs_t->numel()) - 1 : 1;

          ohe->cat_maps.resize(actual_nf);
          ohe->null_cat.assign(actual_nf, -1);
          ohe->feat_widths.resize(actual_nf, 0);
          ohe->total_output_cols = 0;

          for (int f = 0; f < actual_nf; ++f) {
            const int lo =
                (offs_t && offs_t->numel() > static_cast<std::size_t>(f))
                    ? static_cast<int>(offs_t->get(0, f))
                    : 0;
            const int hi =
                (offs_t && offs_t->numel() > static_cast<std::size_t>(f + 1))
                    ? static_cast<int>(offs_t->get(0, f + 1))
                    : (f == 0 ? static_cast<int>(cats_t->numel()) : lo);
            const int w = hi - lo;
            ohe->feat_widths[f] = w;
            ohe->total_output_cols += w;
            ohe->cat_maps[f].reserve(w);
            for (int k = lo; k < hi; ++k) {
              if (cats_t->str_is_null(0, k))
                ohe->null_cat[f] = k - lo;  // a null category
              else
                ohe->cat_maps[f].emplace(cats_t->str_at(0, k), k - lo);
            }
          }
          return ohe;
        }
      }

      // Generic operator node
      auto gn = std::make_unique<OperatorNode>();
      gn->domain = node.domain();
      gn->op = node.op();
      gn->attrs = convert_attributes(
          node.attributes(), const_cast<ConstantStore&>(cstore), node.name());
      gn->const_width = constant_width(node, raw);
      if (node.domain() == "omle.feature" &&
          (node.op() == "OrdinalEncoder" || node.op() == "TargetEncoder" ||
           node.op() == "OneHotEncoder" || node.op() == "OneHotEncode"))
        validate_category_tables(node, gn->attrs, cstore);
      for (const auto& i : node.inputs())
        gn->in_names.push_back(i.name().value());
      for (const auto& o : node.outputs()) gn->out_names.push_back(o.name());
      if (node.domain() == "omle.core" && node.op() == "SAMMEVote")
        gn->out_names = samme_vote_outputs(node);
      gn->node_name = node.name();
      return gn;
    }
  }
}

// ---------------------------------------------------------------------------
// Model schema builder
// ---------------------------------------------------------------------------

static std::string expand_range_name(const P::NameRange& r, int i) {
  std::string suffix = std::to_string(i);
  if (r.width() > 0)
    while (static_cast<int>(suffix.size()) < r.width()) suffix = "0" + suffix;
  return r.prefix() + suffix;
}

static CompiledDomain build_domain(const P::ValueDomain& pd) {
  CompiledDomain dom;
  if (pd.has_continuous()) {
    dom.kind = CompiledDomain::Kind::Continuous;
    for (const auto& iv : pd.continuous().intervals()) {
      CompiledInterval ci;
      if (iv.has_left_margin())
        ci.left = scalar_val(iv.left_margin()).as_double();
      if (iv.has_right_margin())
        ci.right = scalar_val(iv.right_margin()).as_double();
      switch (iv.closure()) {
        case P::Interval::OPEN_CLOSED:
          ci.left_open = true;
          ci.right_open = false;
          break;
        case P::Interval::CLOSED_OPEN:
          ci.left_open = false;
          ci.right_open = true;
          break;
        case P::Interval::CLOSED_CLOSED:
          ci.left_open = false;
          ci.right_open = false;
          break;
        default:  // OPEN_OPEN
          ci.left_open = true;
          ci.right_open = true;
          break;
      }
      dom.intervals.push_back(ci);
    }
  } else if (pd.has_discrete()) {
    dom.kind = CompiledDomain::Kind::Discrete;
    for (const auto& dv : pd.discrete().values()) {
      const bool str = dv.value().value_case() == P::Scalar::kStringValue;
      const double fv = str ? 0.0 : scalar_val(dv.value()).as_double();
      const std::string& sv = dv.value().string_value();
      switch (dv.property()) {
        case P::DomainValue::INVALID:
          str ? (void)dom.invalid_str.insert(sv)
              : (void)dom.invalid_set.insert(fv);
          break;
        case P::DomainValue::MISSING:
          str ? (void)dom.missing_str.insert(sv)
              : (void)dom.missing_set.insert(fv);
          break;
        default:
          str ? (void)dom.valid_str.insert(sv) : (void)dom.valid_set.insert(fv);
          break;
      }
    }
  }
  return dom;
}

// Compile one feature of an input into one or more SchemaFeature entries. An
// [N] input's feature sets no name: it is the input's.
static void compile_feature(const P::Feature& pf, const P::InputSpec& input,
                            std::vector<SchemaFeature>& out) {
  const bool column = input.type().shape_size() <= 1;
  auto fill_policies = [&](SchemaFeature& sf) {
    sf.matrix = !column;
    switch (pf.missing_value_policy()) {
      case P::Feature::MISSING_AS_VALUE:
        sf.missing_policy = MissingPolicy::AsValue;
        break;
      case P::Feature::MISSING_AS_INVALID:
        sf.missing_policy = MissingPolicy::AsInvalid;
        break;
      default:
        sf.missing_policy = MissingPolicy::Propagate;
        break;
    }
    sf.missing_replacement =
        scalar_val(pf.missing_replacement_value()).as_double();
    sf.missing_replacement_str = pf.missing_replacement_value().string_value();

    switch (pf.invalid_value_policy()) {
      case P::Feature::INVALID_AS_IS:
        sf.invalid_policy = InvalidPolicy::AsIs;
        break;
      case P::Feature::INVALID_AS_MISSING:
        sf.invalid_policy = InvalidPolicy::AsMissing;
        break;
      case P::Feature::INVALID_AS_VALUE:
        sf.invalid_policy = InvalidPolicy::AsValue;
        break;
      default:
        sf.invalid_policy = InvalidPolicy::ReturnInvalid;
        break;
    }
    sf.invalid_replacement =
        scalar_val(pf.invalid_replacement_value()).as_double();
    sf.invalid_replacement_str = pf.invalid_replacement_value().string_value();

    switch (pf.outlier_value_policy()) {
      case P::Feature::OUTLIER_AS_MISSING:
        sf.outlier_policy = OutlierPolicy::AsMissing;
        break;
      case P::Feature::OUTLIER_AS_EXTREME:
        sf.outlier_policy = OutlierPolicy::AsExtreme;
        break;
      default:
        sf.outlier_policy = OutlierPolicy::AsIs;
        break;
    }

    if (pf.has_domain()) sf.domain = build_domain(pf.domain());
  };

  if (pf.naming_case() == P::Feature::kRange) {
    const auto& r = pf.range();
    int col_idx = pf.index();
    for (int i = r.start(); i < r.end(); ++i, ++col_idx) {
      SchemaFeature sf;
      sf.name = expand_range_name(r, i);
      sf.source = input.name();
      sf.col = col_idx;
      fill_policies(sf);
      out.push_back(std::move(sf));
    }
  } else {
    SchemaFeature sf;
    sf.name = column ? input.name() : pf.name();
    sf.source = input.name();
    sf.col = column ? 0 : pf.index();
    fill_policies(sf);
    out.push_back(std::move(sf));
  }
}

static std::unique_ptr<ModelSchemaNode> build_schema_node(
    const P::OMLEModel& proto) {
  auto node = std::make_unique<ModelSchemaNode>();
  // Named for diagnostics: this node is synthesised by the loader rather than
  // read from the model, and an unnamed node is indistinguishable from a
  // converter bug when it shows up in a trace or an error.
  node->node_name = "input_features";
  for (const auto& input : proto.inputs())
    for (const auto& pf : input.features())
      compile_feature(pf, input, node->features);

  node->prepare();
  return node;
}

// ---------------------------------------------------------------------------
// Main build entry
// ---------------------------------------------------------------------------

static omle::rt::DataType convert_dtype_gl(P::DataType dt) {
  switch (dt) {
    case P::BOOL:
      return omle::rt::DataType::Bool;
    case P::INT8:
      return omle::rt::DataType::Int8;
    case P::INT16:
      return omle::rt::DataType::Int16;
    case P::INT32:
      return omle::rt::DataType::Int32;
    case P::INT64:
      return omle::rt::DataType::Int64;
    case P::UINT8:
      return omle::rt::DataType::UInt8;
    case P::UINT16:
      return omle::rt::DataType::UInt16;
    case P::UINT32:
      return omle::rt::DataType::UInt32;
    case P::UINT64:
      return omle::rt::DataType::UInt64;
    case P::FLOAT16:
      return omle::rt::DataType::Float16;
    case P::FLOAT32:
      return omle::rt::DataType::Float32;
    case P::FLOAT64:
      return omle::rt::DataType::Float64;
    case P::STRING:
      return omle::rt::DataType::String;
    case P::BYTES:
      return omle::rt::DataType::Bytes;
    case P::DATE:
      return omle::rt::DataType::Date;
    case P::TIME:
      return omle::rt::DataType::Time;
    case P::TIMESTAMP:
      return omle::rt::DataType::Timestamp;
    default:
      return omle::rt::DataType::Unknown;
  }
}

static omle::rt::OutputRole convert_role_gl(P::OutputRole r) {
  switch (r) {
    case P::PREDICTION:
      return omle::rt::OutputRole::Prediction;
    case P::PROBABILITY:
      return omle::rt::OutputRole::Probability;
    case P::SCORE:
      return omle::rt::OutputRole::Score;
    case P::CONFIDENCE:
      return omle::rt::OutputRole::Confidence;
    case P::STANDARD_ERROR:
      return omle::rt::OutputRole::StandardError;
    case P::STANDARD_DEVIATION:
      return omle::rt::OutputRole::StandardDev;
    case P::RESIDUAL:
      return omle::rt::OutputRole::Residual;
    case P::TRANSFORMED_VALUE:
      return omle::rt::OutputRole::TransformedValue;
    case P::ENTITY_ID:
      return omle::rt::OutputRole::EntityId;
    case P::AFFINITY:
      return omle::rt::OutputRole::Affinity;
    case P::CONTRIBUTION:
      return omle::rt::OutputRole::Contribution;
    case P::INTERMEDIATE:
      return omle::rt::OutputRole::Intermediate;
    default:
      return omle::rt::OutputRole::Unspecified;
  }
}

// -----------------------------------------------------------------------
// Tensor entry helpers for verification and warmup
// -----------------------------------------------------------------------

// id → (effective_name, Tensor) built from proto.tensor_entries().
using TensorEntryMap =
    std::unordered_map<std::string, std::pair<std::string, Tensor>>;

static TensorEntryMap build_tensor_entry_map(const P::OMLEModel& proto) {
  TensorEntryMap m;
  for (const auto& entry : proto.tensor_entries()) {
    std::string name;
    Tensor t;
    if (entry.has_dense()) {
      const P::Tensor& dt = entry.dense();
      name = dt.name();
      int rows = 1, cols = 1;
      const auto& shape = dt.type().shape();
      if (shape.size() == 1) {
        cols = static_cast<int>(shape[0]);
      } else if (shape.size() >= 2) {
        rows = static_cast<int>(shape[shape.size() - 2]);
        cols = static_cast<int>(shape[shape.size() - 1]);
      }
      if (dt.type().dtype() == P::STRING && dt.has_string_data()) {
        // 1-D string tensors represent column vectors: shape=[N] → N rows × 1
        // col.
        if (shape.size() == 1) {
          rows = cols;
          cols = 1;
        }
        std::vector<std::string> sv(dt.string_data().values().begin(),
                                    dt.string_data().values().end());
        t = Tensor::strings(rows, cols, std::move(sv));
        apply_null_strings(dt.string_data(), t);
      } else if (tensor_is_f64(dt)) {
        // Keep float64 entries in float64. These tensors are fed to the graph
        // as inputs by run_verification and run_warmup, and run_graph's
        // per-name branch already preserves a Float64 input end to end — so
        // narrowing here was the only thing standing between a recorded
        // float64 value and the operators.
        //
        // It is the same failure the constant store guards against above, and
        // it is not academic: a recorded fare of 26.55 becomes 26.549999237 in
        // float32, which after a StandardScaler lands the row on the far side
        // of a tree split and moves the predicted probability from 0.014964 to
        // 0.009269. Verification then rejects a model whose expected outputs
        // were correct, and only for those rows that sit near a threshold —
        // which is why it looked like it depended on the sample.
        std::vector<double> d64;
        extract_doubles(dt, d64);
        t = Tensor::from_doubles(rows, cols, std::move(d64));
      } else {
        std::vector<float> data;
        extract_floats(dt, data);
        t = Tensor::from_floats(rows, cols, std::move(data));
      }
    } else if (entry.has_sparse()) {
      const auto& sp = entry.sparse();
      name = sp.name();
      const auto& shape = sp.type().shape();
      int rows = shape.size() >= 1 ? static_cast<int>(shape[0]) : 0;
      int cols = shape.size() >= 2 ? static_cast<int>(shape[1]) : 0;
      double fill = sp.has_default_value()
                        ? scalar_val(sp.default_value()).as_double()
                        : 0.0;
      std::vector<float> values;
      std::vector<int32_t> indices;
      std::vector<int32_t> indptr;
      if (sp.has_csr()) {
        extract_csr_floats(sp.csr(), values);
        for (int64_t v : sp.csr().indices())
          indices.push_back(static_cast<int32_t>(v));
        for (int64_t v : sp.csr().indptr())
          indptr.push_back(static_cast<int32_t>(v));
      } else {
        indptr.resize(rows + 1, 0);
      }
      // Sparse float64 entries stay float32: extract_csr_floats has no float64
      // counterpart, and sparse_csr would need the values as raw bytes of the
      // declared dtype. Left as it was rather than half-converted, because no
      // converter emits a sparse verification input today — if one starts to,
      // this is the branch that needs the same treatment as the dense one.
      t = Tensor::sparse_csr_f32(rows, cols, std::move(values),
                                 std::move(indices), std::move(indptr),
                                 static_cast<float>(fill));
    } else {
      continue;
    }
    m[entry.id()] = {std::move(name), std::move(t)};
  }
  return m;
}

static std::unordered_map<std::string, Tensor> resolve_refs(
    const TensorEntryMap& entries,
    const google::protobuf::RepeatedPtrField<P::TensorRef>& refs) {
  std::unordered_map<std::string, Tensor> result;
  for (const auto& ref : refs) {
    auto it = entries.find(ref.id());
    if (it == entries.end())
      throw std::runtime_error("omle: TensorRef id '" + ref.id() +
                               "' not found in tensor_entries");
    result[it->second.first] = it->second.second;
  }
  return result;
}

// Returns true when at least one verification case ran and every compared
// output matched. That return value is load-bearing: a model that reproduces
// its producer's recorded outputs has demonstrated this build executes it
// correctly, which is better evidence than any version string, so the caller
// uses it to decide whether a schema-version mismatch is worth mentioning.
static bool run_verification(const P::OMLEModel& proto,
                             const TensorEntryMap& entries, ModelBase& exec) {
  if (!proto.has_verification()) return false;
  const auto& verif = proto.verification();
  if (verif.cases_size() == 0) return false;

  double atol = 1e-6, rtol = 1e-5;
  if (verif.has_tolerance()) {
    if (verif.tolerance().has_atol())
      atol = scalar_val(verif.tolerance().atol()).as_double();
    if (verif.tolerance().has_rtol())
      rtol = scalar_val(verif.tolerance().rtol()).as_double();
  }

  for (int ci = 0; ci < verif.cases_size(); ++ci) {
    const auto& vc = verif.cases(ci);
    auto inputs = resolve_refs(entries, vc.inputs());
    auto expected = resolve_refs(entries, vc.expected_outputs());
    auto actual = exec.predict_named_serial(inputs);

    for (const auto& [name, exp_t] : expected) {
      // Skip verification of string outputs — numeric comparison is not
      // applicable.
      if (exp_t.is_string()) continue;

      auto ait = actual.find(name);
      if (ait == actual.end())
        throw std::runtime_error("verification case " + std::to_string(ci) +
                                 ": output '" + name + "' was not produced");

      const Tensor& act = ait->second;
      if (act.is_string())
        throw std::runtime_error("verification case " + std::to_string(ci) +
                                 ": expected numeric output '" + name + "'");
      if (act.numel() != exp_t.numel())
        throw std::runtime_error(
            "verification case " + std::to_string(ci) + ": output '" + name +
            "' shape mismatch: got " + std::to_string(act.n_rows) + "x" +
            std::to_string(act.n_cols) + " expected " +
            std::to_string(exp_t.n_rows) + "x" + std::to_string(exp_t.n_cols));

      for (std::size_t i = 0; i < act.numel(); ++i) {
        // Narrowing to float32 could turn a finite double into infinity.
        const double a = act.get(i / act.n_cols, i % act.n_cols);
        const double e = exp_t.get(i / exp_t.n_cols, i % exp_t.n_cols);
        if (a == e || (std::isnan(a) && std::isnan(e))) continue;
        const double diff = std::fabs(a - e);
        const double tol = atol + rtol * std::fabs(e);
        if (!std::isfinite(a) || !std::isfinite(e) || !(diff <= tol))
          throw std::runtime_error(
              "verification case " + std::to_string(ci) + ": output '" + name +
              "' mismatch at element " + std::to_string(i) + ": actual=" +
              std::to_string(a) + " expected=" + std::to_string(e) + " (diff=" +
              std::to_string(diff) + " tol=" + std::to_string(tol) + ")");
      }
    }
  }
  return true;
}

static void run_warmup(const P::OMLEModel& proto, const TensorEntryMap& entries,
                       ModelBase& exec) {
  if (!proto.has_warmup()) return;
  for (const auto& wc : proto.warmup().cases()) {
    auto inputs = resolve_refs(entries, wc.inputs());
    int repeat = std::max(1, wc.repeat());
    for (int i = 0; i < repeat; ++i) exec.predict_named_serial(inputs);
  }
}

LoadedModel build_from_proto(const P::OMLEModel& proto) {
  // The model's functions, for their calls to be inlined (g_functions).
  std::unordered_map<std::string, InlineFunction> functions;
  for (const auto& df : proto.functions())
    if (const et::Node* body = parsed_of(&df)) {
      InlineFunction fn{{}, body};
      for (const auto& p : df.parameters()) fn.params.push_back(p.name());
      functions[df.name()] = std::move(fn);
    }
  struct FunctionsScope {
    const std::unordered_map<std::string, InlineFunction>* previous =
        g_functions;
    explicit FunctionsScope(
        const std::unordered_map<std::string, InlineFunction>* f) {
      g_functions = f;
    }
    ~FunctionsScope() { g_functions = previous; }
  } functions_scope(functions.empty() ? nullptr : &functions);
  register_builtin_operators();

  // Build constant store from tensor_entries.
  // raw is keyed by TensorEntry.id (used during loading to resolve TensorRef).
  // cstore is keyed by the tensor's effective name (used at runtime by graph
  // nodes).
  ConstantStore cstore;
  ConstantMap raw;
  for (const auto& c : proto.tensor_entries()) {
    if (c.has_dense()) {
      const P::Tensor& t = c.dense();
      if (c.id().empty()) continue;
      raw[c.id()] = &t;
      int64_t rows = 1, cols = 1;
      const auto& shape = t.type().shape();
      if (shape.size() >= 1) cols = shape[shape.size() - 1];
      if (shape.size() >= 2) rows = shape[shape.size() - 2];
      if (shape.size() == 1) {
        rows = 1;
        cols = shape[0];
      }
      std::shared_ptr<Tensor> rt;
      if (t.type().dtype() == P::STRING && t.has_string_data()) {
        std::vector<std::string> sv(t.string_data().values().begin(),
                                    t.string_data().values().end());
        rt = std::make_shared<Tensor>(Tensor::strings(
            static_cast<int>(rows), static_cast<int>(cols), std::move(sv)));
        apply_null_strings(t.string_data(), *rt);
      } else {
        std::vector<float> data;
        extract_floats(t, data);
        rt = std::make_shared<Tensor>(Tensor::from_floats(
            static_cast<int>(rows), static_cast<int>(cols), std::move(data)));
      }
      const std::string& ckey = t.name().empty() ? c.id() : t.name();
      cstore[ckey] = rt;

      // The same full-precision twin convert_attributes() stores for the
      // constants it materializes. Without it, a float64 parameter that reaches
      // the graph through tensor_entries rather than through an inline
      // attribute has no undegraded copy, and resolve_t64() in
      // operator_registry.cpp quietly falls back to the float32 narrowing —
      // the kernels that ask for the twin are exactly the ones for which that
      // rounding is what they were trying to avoid.
      if (keeps_full_precision(t)) {
        std::vector<double> d64;
        extract_doubles(t, d64);
        cstore[ckey + kF64Suffix] = std::make_shared<Tensor>(
            Tensor::from_doubles(static_cast<int>(rows), static_cast<int>(cols),
                                 std::move(d64)));
      }
    } else if (c.has_sparse()) {
      const P::SparseTensor& sp = c.sparse();
      if (c.id().empty()) continue;
      const auto& shape = sp.type().shape();
      int rows = shape.size() >= 1 ? static_cast<int>(shape[0]) : 0;
      int cols = shape.size() >= 2 ? static_cast<int>(shape[1]) : 0;
      float fill =
          sp.has_default_value()
              ? static_cast<float>(scalar_val(sp.default_value()).as_double())
              : 0.0f;
      std::vector<float> values;
      std::vector<int32_t> indices;
      std::vector<int32_t> indptr;
      if (sp.has_csr()) {
        const auto& csr = sp.csr();
        extract_csr_floats(csr, values);
        indices.reserve(csr.indices_size());
        for (int64_t v : csr.indices())
          indices.push_back(static_cast<int32_t>(v));
        indptr.reserve(csr.indptr_size());
        for (int64_t v : csr.indptr())
          indptr.push_back(static_cast<int32_t>(v));
      } else {
        indptr.resize(rows + 1, 0);
      }
      auto rt = std::make_shared<Tensor>(Tensor::sparse_csr_f32(
          rows, cols, std::move(values), std::move(indices), std::move(indptr),
          static_cast<float>(fill)));
      const std::string& ckey = sp.name().empty() ? c.id() : sp.name();
      cstore[ckey] = rt;
    }
  }

  auto exec = std::make_unique<GraphExecutor>();
  exec->constants = std::move(cstore);

  // Populate input names, and the width each computes at, from declared inputs.
  for (const auto& inp : proto.inputs()) {
    exec->input_names.push_back(inp.name());
    int width = 0;
    if (inp.has_type()) {
      switch (inp.type().dtype()) {
        case P::FLOAT32:
          width = 32;
          break;
        case P::FLOAT64:
        case P::INT8:
        case P::INT16:
        case P::INT32:
        case P::INT64:
        case P::UINT8:
        case P::UINT16:
        case P::UINT32:
        case P::UINT64:
        case P::BOOL:
          width = 64;
          break;
        default:
          break;
      }
    }
    exec->input_width.push_back(width);
    const auto dt =
        inp.has_type() ? inp.type().dtype() : P::DATA_TYPE_UNSPECIFIED;
    exec->input_kind.push_back(dt == P::DATE        ? 'D'
                               : dt == P::TIMESTAMP ? 'T'
                                                    : 0);
  }

  // Field references become references to values Field nodes extract. The
  // nodes are copied only when the model has one.
  google::protobuf::RepeatedPtrField<P::Node> resolved_nodes;
  const bool any_field =
      std::any_of(proto.nodes().begin(), proto.nodes().end(),
                  [](const P::Node& n) { return has_field_ref(n); });
  if (any_field) {
    resolved_nodes = proto.nodes();
    carry_parsed(proto.nodes(), resolved_nodes);
    FieldScope scope;
    for (const auto& in : proto.inputs())
      scope[in.name()] = input_field_value(in);
    resolve_fields(&resolved_nodes, std::move(scope), "graph");
  }
  const auto& graph_nodes = any_field ? resolved_nodes : proto.nodes();

  // Every reference resolves in its scope: the model's inputs and earlier
  // nodes' outputs (a feature name is not a value), and inside a composite
  // its own inputs and nodes. Composites stay scoped nodes: inlining their
  // children would let a private intermediate overwrite an enclosing value.
  {
    Names visible(exec->input_names.begin(), exec->input_names.end());
    for (const auto& node : graph_nodes) {
      validate_node_scope(node, visible, "graph");
      for (const auto& out : node.outputs()) visible.insert(out.name());
    }
    for (const auto& out : proto.outputs())
      if (!visible.count(out.name()))
        throw std::runtime_error("graph: unknown output '" + out.name() + "'");
  }

  // Compile user-defined functions declared in the model.
  for (const auto& df : proto.functions()) {
    UserFunction uf;
    for (const auto& param : df.parameters()) uf.params.push_back(param.name());
    const et::Node* body = parsed_of(&df);
    uf.body = body ? convert_expression(*body)
                   : make_literal(ScalarVal::from_double(0.0));
    exec->user_functions[df.name()] = std::move(uf);
  }

  // The inputs' features (InputSpec.features), if any, are applied first.
  bool any_features = false;
  for (const auto& input : proto.inputs())
    any_features = any_features || input.features_size() > 0;
  if (any_features) {
    exec->nodes.push_back(build_schema_node(proto));
  }

  for (const auto& node : graph_nodes)
    exec->nodes.push_back(convert_node_impl(node, exec->constants, raw));

  // Populate output specs.
  for (const auto& out : proto.outputs()) {
    OutputSpec spec;
    spec.name = out.name();
    // cols = product of trailing dims (skip leading N dim)
    spec.cols = 1;
    for (int d = 1; d < out.type().shape_size(); ++d)
      spec.cols *= static_cast<int>(out.type().shape(d));
    if (spec.cols == 0) spec.cols = 1;
    exec->output_specs.push_back(spec);
    exec->total_output_cols += spec.cols;
  }
  if (exec->total_output_cols == 0) exec->total_output_cols = 1;

  // Build LoadedModel
  LoadedModel result;
  result.executor = std::move(exec);

  for (const auto& inp : proto.inputs()) {
    omle::rt::InputSpec info;
    info.name = inp.name();
    info.dtype = convert_dtype_gl(inp.type().dtype());
    for (int64_t d : inp.type().shape()) info.shape.push_back(d);
    if (inp.type().shape_size() >= 2 && inp.features_size() > 0) {
      auto names = input_field_value(inp).names;
      bool any = false;
      for (const auto& n : names) any = any || !n.empty();
      if (any) info.feature_names = std::move(names);
    }
    result.inputs.push_back(std::move(info));
  }
  for (const auto& out : proto.outputs()) {
    omle::rt::OutputSpec info;
    info.name = out.name();
    info.dtype = convert_dtype_gl(out.type().dtype());
    for (int64_t d : out.type().shape()) info.shape.push_back(d);
    info.role = convert_role_gl(out.role());
    result.outputs.push_back(std::move(info));
  }

  return result;
}

// ── Schema version ─────────────────────────────────────────────────────────
//
// The OMLE schema version this build reads: the one omle.proto states in its
// header, which CMake reads into omle_format_version.h. The omle package's
// FORMAT_VERSION is checked against the same line by that repository's tests.
//
// The rule omle.proto states. A model of this MAJOR is read when it declares
// this build's MINOR or an older one back to the oldest the format reads
// (0.8, which stores expressions as text: an older document's expressions are
// trees, in the same fields; omle's OLDEST_FORMAT_VERSION), an older
// MINOR with the meaning it gave. A newer
// MINOR may use fields this build cannot see: a warning unless verification
// cases settle the question. An older MINOR than that, or another MAJOR, is
// refused before it is used, since decoding it against these field numbers
// can put values in the wrong fields without an error.
constexpr int kFormatMajor = OMLE_FORMAT_VERSION_MAJOR;
constexpr int kFormatMinor = OMLE_FORMAT_VERSION_MINOR;
constexpr int kOldestFormatMajor = 0;
constexpr int kOldestFormatMinor = 8;
static_assert(kOldestFormatMajor == kFormatMajor &&
                  kOldestFormatMinor <= kFormatMinor,
              "the oldest readable format is of this MAJOR and not newer");

// Strict MAJOR[.MINOR[.PATCH]] parse. Returns false on anything else, so a
// malformed version is refused rather than coerced to 0.0.0.
static bool parse_format_version(const std::string& v, int out[3]) {
  out[0] = out[1] = out[2] = 0;
  int part = 0;
  bool digits_in_part = false;
  for (const char c : v) {
    if (c == '.') {
      if (!digits_in_part || part == 2) return false;
      ++part;
      digits_in_part = false;
      continue;
    }
    if (c < '0' || c > '9') return false;
    out[part] = out[part] * 10 + (c - '0');
    digits_in_part = true;
  }
  return digits_in_part;
}

// Supported: this MINOR or an older readable one. Newer: a newer MINOR of
// this MAJOR. Unreadable: older than the oldest readable MINOR, or another
// MAJOR.
enum class FormatStatus { Absent, Supported, Newer, Unreadable, Malformed };

static std::string supported_format_string() {
  return std::to_string(kOldestFormatMajor) + "." +
         std::to_string(kOldestFormatMinor) + " through " +
         std::to_string(kFormatMajor) + "." + std::to_string(kFormatMinor) +
         ".x";
}

static FormatStatus format_status(const P::OMLEModel& proto,
                                  std::string* declared) {
  declared->clear();
  if (!proto.has_metadata()) return FormatStatus::Absent;
  const std::string& v = proto.metadata().format_version();
  if (v.empty()) return FormatStatus::Absent;
  *declared = v;

  int n[3];
  if (!parse_format_version(v, n)) return FormatStatus::Malformed;
  if (n[0] != kFormatMajor || n[1] < kOldestFormatMinor)
    return FormatStatus::Unreadable;
  return n[1] <= kFormatMinor ? FormatStatus::Supported : FormatStatus::Newer;
}

// Format 0.8 stores expressions as text (Attribute.expr, DefineFunction.body):
// each is parsed into a tree, kept in parsed by the object it belongs to. A
// text that does not parse refuses the model (validation rule 12.12).
void parse_expression_texts(P::OMLEModel& proto, ParsedExpressions& parsed) {
  et::FunctionScope scope;
  scope.namespaces.clear();
  for (const auto& imp : proto.function_imports())
    scope.namespaces.push_back(imp.namespace_());
  if (scope.namespaces.empty()) scope.namespaces.push_back("omle.functions");
  for (const auto& fn : proto.functions()) scope.local.insert(fn.name());
  auto parse = [&](const std::string& text, const std::string& where) {
    try {
      return et::parse(text, scope);
    } catch (const et::SyntaxError& e) {
      throw std::runtime_error("omle: " + where + ": " + e.what() +
                               " (rule 12.12)");
    }
  };
  std::function<void(const google::protobuf::RepeatedPtrField<P::Node>&)>
      nodes = [&](const google::protobuf::RepeatedPtrField<P::Node>& ns) {
        for (const auto& node : ns) {
          for (const auto& a : node.attributes())
            if (a.value_case() == P::Attribute::kExpr)
              parsed[&a] =
                  parse(a.expr(), "node '" + node.name() + "' attribute '" +
                                      a.name() + "'");
          if (node.has_composite()) nodes(node.composite().nodes());
        }
      };
  nodes(proto.nodes());
  for (const auto& fn : proto.functions())
    if (!fn.body().empty())
      parsed[&fn] = parse(fn.body(), "function '" + fn.name() + "' body");
}

// Makes parsed the load's trees (g_parsed) while in scope.
struct ParsedScope {
  ParsedExpressions* previous;
  explicit ParsedScope(ParsedExpressions* p) : previous(g_parsed) {
    g_parsed = p;
  }
  ~ParsedScope() { g_parsed = previous; }
};

}  // anonymous namespace

LoadedModel build_graph_executor(const void* data, std::size_t size,
                                 const LoadOptions& opts) {
  P::OMLEModel proto;
  if (!proto.ParseFromArray(data, static_cast<int>(size)))
    throw std::runtime_error("omle: failed to parse protobuf model");
  ParsedExpressions parsed;
  parse_expression_texts(proto, parsed);
  const ParsedScope parsed_scope(&parsed);

  std::string declared_version;
  const FormatStatus fstatus = format_status(proto, &declared_version);
  // An older MINOR than the oldest readable one, or another MAJOR, may number
  // its fields differently: nothing in it can be trusted, verification cases
  // included, so it is refused here.
  if (fstatus == FormatStatus::Unreadable)
    throw std::runtime_error(
        "omle: model declares schema version " + declared_version +
        " and this runtime reads " + supported_format_string() +
        "; that version may number or store its fields differently (before "
        "0.8, expressions were trees). Re-export the model with a current "
        "omle-convert");
  // A newer MINOR is consulted only if verification cannot settle the
  // question; see the decision below.

  LoadedModel result = build_from_proto(proto);

  // Resolve n_threads: 0 = auto, 1 = single-threaded (no pool created).
  int nt = opts.n_threads;
  if (nt == 0) nt = static_cast<int>(std::thread::hardware_concurrency());
  nt = std::max(1, nt);

  if (nt > 1) {
    auto* exec = static_cast<GraphExecutor*>(result.executor.get());
    exec->thread_pool = std::make_unique<ThreadPool>(nt);
    exec->min_parallel_rows = std::max(1, opts.min_parallel_rows);
    // Propagate the pool to nodes that support intra-call tree parallelism.
    for (auto& node : exec->nodes)
      node->set_thread_pool(exec->thread_pool.get());
  }

  TensorEntryMap tensor_map = build_tensor_entry_map(proto);

  // Evidence before declaration.
  //
  // A model carrying verification cases states what its producer computed for
  // recorded inputs. Reproducing those outputs is a demonstration that this
  // build executes this model correctly — strictly stronger than comparing a
  // version string, which only says which schema the producer targeted. So a
  // model that verifies loads silently, whatever version it declares.
  //
  // Without that evidence there is nothing to fall back on but the version, and
  // a mismatch becomes an advisory rather than a refusal: protobuf drops
  // unknown fields silently, so a newer schema can change what an existing node
  // means and the only symptom is different numbers. The caller is told; it is
  // not stopped.
  bool verified = false;
  if (opts.run_verification) {
    try {
      verified = run_verification(proto, tensor_map, *result.executor);
    } catch (const std::exception& e) {
      // A mismatch here, on a model from an unsupported schema, is very likely
      // that schema difference rather than a corrupt file. Say so: it is the
      // difference between a five-minute fix and an afternoon.
      if (fstatus == FormatStatus::Newer || fstatus == FormatStatus::Malformed)
        throw std::runtime_error(
            std::string(e.what()) + " — the model declares schema version " +
            declared_version + " and this runtime reads " +
            supported_format_string() +
            ", which is the likely cause; re-export the model or upgrade "
            "omle-runtime");
      throw;
    }
  }

  if (!verified) {
    if (fstatus == FormatStatus::Newer)
      result.warnings.push_back(
          "model declares schema version " + declared_version +
          " and this runtime reads " + supported_format_string() +
          "; it carries no verification cases that would confirm this build "
          "executes it correctly, so results may differ from the producer's");
    else if (fstatus == FormatStatus::Malformed)
      result.warnings.push_back(
          "model declares schema version '" + declared_version +
          "', which is not a MAJOR.MINOR.PATCH version, and carries no "
          "verification cases; results may differ from the producer's");
  }

  if (opts.run_warmup) run_warmup(proto, tensor_map, *result.executor);

  return result;
}

}  // namespace omle::rt::impl
