#ifndef OMLE_GRAPH_EXECUTOR_H_
#define OMLE_GRAPH_EXECUTOR_H_

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "expression_eval.h"
#include "graph_node.h"
#include "model_base.h"
#include "runtime_tensor.h"
#include "thread_pool.h"

namespace omle::rt::impl {

struct OutputSpec {
  std::string name;
  int cols = 1;
};

class GraphExecutor final : public ModelBase {
 public:
  std::vector<std::string> input_names;
  // The width each input computes at, from its declared dtype: 64 for FLOAT64
  // and for integer and boolean inputs (exact up to 2^53), 32 for FLOAT32, 0
  // when the model declares no numeric type (the caller's width is kept). The
  // spec makes precision a property of the model: supplied data is converted
  // to the declared type, so a float32 array cannot drop a float64 model to
  // float32 arithmetic.
  std::vector<int> input_width;
  // 'D' for a DATE input, 'T' for a TIMESTAMP one, 0 otherwise: their values
  // arrive as numbers (days, milliseconds), which the date functions read.
  std::vector<char> input_kind;
  std::vector<OutputSpec> output_specs;
  int total_output_cols = 0;
  std::vector<std::unique_ptr<GraphNode>> nodes;
  ConstantStore constants;
  UserFunctionMap user_functions;
  std::unique_ptr<ThreadPool> thread_pool;
  int min_parallel_rows = 64;

  int num_inputs() const override {
    return static_cast<int>(input_names.size());
  }
  int num_outputs() const override { return total_output_cols; }

  // Named path (single-threaded for now).
  std::unordered_map<std::string, omle::rt::Tensor> predict_named(
      const std::unordered_map<std::string, omle::rt::Tensor>& inputs,
      const std::vector<std::string>& output_filter = {}) const override;

  std::unordered_map<std::string, omle::rt::Tensor> predict_named_rows(
      const std::unordered_map<std::string, omle::rt::Tensor>& inputs,
      const std::vector<std::string>& output_filter,
      std::vector<RowErrorReport>& row_errors) const override;

  std::unordered_map<std::string, omle::rt::Tensor> predict_named_serial(
      const std::unordered_map<std::string, omle::rt::Tensor>& inputs,
      const std::vector<std::string>& output_filter = {}) const override;

  // Low-level flat float32 path (uses thread pool).
  void predict(const float* features, int n_samples,
               float* output) const override;
  void predict_serial(const float* features, int n_samples,
                      float* output) const override;

 private:
  bool declared_f64(int f) const;
  bool wants_f64(int f, const omle::rt::Tensor& src) const;
  static omle::rt::Tensor as_width(const omle::rt::Tensor& src, bool f64);

  // predict_named with row errors collected (and their outputs nulled) into
  // row_errors, or thrown (the first row in error) when it is null.
  std::unordered_map<std::string, omle::rt::Tensor> predict_impl(
      const std::unordered_map<std::string, omle::rt::Tensor>& inputs,
      const std::vector<std::string>& output_filter,
      std::vector<RowErrorReport>* row_errors) const;

  void predict_chunk(const float* features, float* output, int row_start,
                     int row_end) const;

  void run_graph(
      const std::unordered_map<std::string, omle::rt::Tensor>& inputs,
      int row_start, int row_end,
      std::unordered_map<std::string, omle::rt::Tensor>& outputs,
      const std::vector<std::string>& output_filter = {},
      std::vector<RowErrorReport>* row_errors = nullptr) const;
};

}  // namespace omle::rt::impl

#endif  // OMLE_GRAPH_EXECUTOR_H_
