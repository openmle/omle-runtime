// The OMLE regular-expression dialect (the omle spec's docs/README.md,
// Regular Expressions), matched over Unicode code points.
//
// std::regex would do for neither: it matches bytes, and its classes are the
// C locale's. This is a backtracking matcher for exactly the dialect: leftmost
// match, the first alternative and the greediest (or, lazily, the least)
// repetition first, as Java, Python, ECMAScript and RE2 choose.
#ifndef OMLE_REGEX_DIALECT_H_
#define OMLE_REGEX_DIALECT_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "omle/status.h"

namespace omle::rt::impl::regex {

struct Node;

// A match: [start, end) in code points, and each group's span (-1, -1 when
// the group took no part), group 0 the whole match.
struct Match {
  std::vector<std::pair<long, long>> groups;
  long start() const { return groups[0].first; }
  long end() const { return groups[0].second; }
};

class Regex {
 public:
  // Parse a pattern; an error names what is outside the dialect.
  static omle::rt::StatusOr<Regex> compile(const std::string& pattern);

  size_t group_count() const { return groups_; }

  // The leftmost match in text starting at from or later; false if none.
  bool search(const std::vector<uint32_t>& text, size_t from, Match& m) const;

 private:
  std::shared_ptr<const Node> root_;
  size_t groups_ = 0;
  bool icase_ = false, unicode_ = false;
};

}  // namespace omle::rt::impl::regex

#endif  // OMLE_REGEX_DIALECT_H_
