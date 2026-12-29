#ifndef OMLE_NODES_OPERATOR_NODE_H_
#define OMLE_NODES_OPERATOR_NODE_H_

#include <string>

#include "../ast_types.h"
#include "../graph_node.h"

namespace omle::rt::impl {

// Dispatches to a registered operator function by (domain, op).
class OperatorNode final : public GraphNode {
 public:
  std::string domain;
  std::string op;
  AttributeMap attrs;
  // The precision the node's floating-point constants set (format 0.6.2):
  // 64 when any is FLOAT64, 32 when all are FLOAT32, 0 when it has none.
  // Its float inputs are widened or narrowed to it before it runs.
  int const_width = 0;

  omle::rt::Status execute(ValueStore& vs, int n_rows) const override;
};

}  // namespace omle::rt::impl

#endif  // OMLE_NODES_OPERATOR_NODE_H_
