#include "ohe_node.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace omle::rt::impl {

omle::rt::Status OHENode::execute(ValueStore& vs, int n_rows) const {
  if (out_names.empty()) return {};

  const int needed = n_rows * total_output_cols;
  const int nf = static_cast<int>(cat_maps.size());

  // Thread-local output buffer — zeroed each call, reused across calls.
  // We write directly here and expose a zero-copy view to the ValueStore,
  // avoiding the alloc+memcpy of an intermediate owned result tensor.
  thread_local std::vector<float> tl_scratch;
  if (static_cast<int>(tl_scratch.size()) < needed)
    tl_scratch.assign(needed, 0.0f);
  else
    std::memset(tl_scratch.data(), 0,
                static_cast<std::size_t>(needed) * sizeof(float));

  // Logical column f is column c of one input. Inputs need not agree on
  // dtype: a ColumnTransformer can one-hot a string column and an integer
  // column in the same node, so each column is read by its own tensor's type.
  struct Col {
    const Tensor* t;
    int c;
  };
  std::vector<Col> cols;
  cols.reserve(nf);
  for (const auto& name : in_names) {
    const Tensor& t = vs.get(name);
    for (int c = 0; c < t.n_cols && static_cast<int>(cols.size()) < nf; ++c)
      cols.push_back({&t, c});
  }
  if (static_cast<int>(cols.size()) < nf)
    return {omle::rt::ErrorCode::InvalidArgument,
            "OneHotEncoder '" + node_name + "': its inputs hold " +
                std::to_string(cols.size()) +
                " logical columns, its categories describe " +
                std::to_string(nf)};

  for (int r = 0; r < n_rows; ++r) {
    float* row =
        tl_scratch.data() + static_cast<std::size_t>(r) * total_output_cols;
    int out_off = 0;
    for (int f = 0; f < nf; ++f) {
      const Tensor& t = *cols[f].t;
      const int c = cols[f].c;
      if (t.is_string()) {
        // A null matches only a null category (null_cat), never "".
        if (t.str_is_null(r, c)) {
          if (null_cat[f] >= 0) row[out_off + null_cat[f]] = 1.0f;
        } else if (auto it = cat_maps[f].find(t.str_at(r, c));
                   it != cat_maps[f].end()) {
          row[out_off + it->second] = 1.0f;
        }
      } else {
        // Numeric input: the value is an ordinal index within this column's
        // categories; NaN (missing) matches none.
        const double v = t.get(r, c);
        if (v >= 0 && v < feat_widths[f])
          row[out_off + static_cast<int>(v)] = 1.0f;
      }
      out_off += feat_widths[f];
    }
  }

  Tensor result(n_rows, total_output_cols);
  std::memcpy(result.f32_ptr(), tl_scratch.data(),
              static_cast<std::size_t>(needed) * sizeof(float));
  vs.put(out_names[0], std::move(result));
  return {};
}

}  // namespace omle::rt::impl
