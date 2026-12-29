#include "operator_node.h"

#include "../operator_registry.h"

namespace omle::rt::impl {

// Operators used to be narrowed to float32 before dispatch unless they were
// known to handle float64, because reading a Float64 tensor through the
// float32 accessors (at(), row(), f32_ptr()) reinterprets double storage as
// float -- silent garbage, since the dtype assert in f32_ptr() compiles out of
// a release build.
//
// Every registered operator now reads its inputs through the dtype-generic
// get(), so there is nothing left to narrow and the shim is gone. What guards
// a newly added operator is the assert inside f32_ptr() itself: a debug build
// aborts by name the first time one reinterprets a float64 tensor, which is
// how the operators below were found in the first place.
omle::rt::Status OperatorNode::execute(ValueStore& vs, int n_rows) const {
  const OperatorFn* fn = OperatorRegistry::instance().find(domain, op);
  if (!fn)
    return {omle::rt::ErrorCode::UnknownOperator,
            "unknown operator: " + domain + "/" + op};
  if (const_width == 0) return (*fn)(vs, n_rows, in_names, out_names, attrs);
  // Each floating-point constant sets the precision of the arithmetic it
  // takes part in, so a dense float input of the other width is converted
  // first. The converted copy goes under a name of its own: other readers of
  // the value keep the original.
  const auto want = const_width == 64 ? omle::rt::DataType::Float64
                                      : omle::rt::DataType::Float32;
  std::vector<std::string> names = in_names;
  for (auto& name : names) {
    if (!vs.has(name)) continue;
    const Tensor& t = vs.get(name);
    if (t.is_sparse() || t.is_string() || t.dtype == want ||
        (t.dtype != omle::rt::DataType::Float32 &&
         t.dtype != omle::rt::DataType::Float64))
      continue;
    std::string as = name + (const_width == 64 ? "\001as_f64" : "\001as_f32");
    if (!vs.has(as))
      vs.put(as, const_width == 64 ? t.to_float64() : t.to_float32());
    name = std::move(as);
  }
  return (*fn)(vs, n_rows, names, out_names, attrs);
}

}  // namespace omle::rt::impl
