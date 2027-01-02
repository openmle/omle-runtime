#include "regex_dialect.h"

#include <functional>

#include "unicode_text.h"

namespace omle::rt::impl::regex {

namespace {

using unicode::code_points;

enum class Kind {
  Char,      // one code point
  Any,       // . : anything but line feed
  Class,     // [...] or \d \w \s and their complements
  Start,     // ^
  End,       // $ : the end, or just before a final line feed
  WordB,     // \b
  NotWordB,  // \B
  Group,     // (...) capturing (index >= 1) or (?:...) (index 0)
  Alt,       // a|b
  Seq,       // ab
  Repeat,    // x{min,max}, greedy or lazy
};

// A class item: a range of code points, or one of \d \w \s (negated or not).
struct ClassItem {
  uint32_t lo = 0, hi = 0;
  char shorthand = 0;  // 'd', 'w', 's', 'D', 'W', 'S', or 0 for a range
};

}  // namespace

struct Node {
  Kind kind = Kind::Seq;
  uint32_t cp = 0;
  bool negate = false;
  std::vector<ClassItem> items;
  std::vector<std::shared_ptr<const Node>> kids;
  size_t index = 0;
  size_t min = 0, max = 0;  // max == npos: unbounded
  bool lazy = false;
};

namespace {

constexpr size_t kNoMax = static_cast<size_t>(-1);
using NodeP = std::shared_ptr<Node>;
using Status = omle::rt::Status;

bool is_meta(uint32_t c) {
  switch (c) {
    case '\\':
    case '.':
    case '^':
    case '$':
    case '|':
    case '?':
    case '*':
    case '+':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
      return true;
    default:
      return false;
  }
}

uint32_t control(uint32_t c) {
  switch (c) {
    case 't':
      return '\t';
    case 'n':
      return '\n';
    case 'r':
      return '\r';
    case 'f':
      return '\f';
    default:
      return 0;
  }
}

// A recursive-descent parser for the dialect; the same grammar as omle's
// _regex.py, which validates models.
class Parser {
 public:
  explicit Parser(const std::vector<uint32_t>& p) : p_(p) {}

  omle::rt::StatusOr<NodeP> parse() {
    NodeP n = alternation();
    if (!error_.empty()) return fail();
    if (i_ < p_.size()) {
      error_ = "a ) that closes no group";
      return fail();
    }
    return n;
  }
  size_t groups() const { return groups_; }

 private:
  Status fail() const {
    return Status(omle::rt::ErrorCode::InvalidArgument,
                  "omle: regular expression: " + error_ + " at position " +
                      std::to_string(i_));
  }
  bool at_end() const { return i_ >= p_.size(); }
  uint32_t peek(size_t k = 0) const {
    return i_ + k < p_.size() ? p_[i_ + k] : 0xFFFFFFFFu;
  }
  bool err(const std::string& why) {
    if (error_.empty()) error_ = why;
    return false;
  }

  NodeP alternation() {
    auto alt = std::make_shared<Node>();
    alt->kind = Kind::Alt;
    alt->kids.push_back(sequence());
    while (error_.empty() && peek() == '|') {
      ++i_;
      alt->kids.push_back(sequence());
    }
    return alt->kids.size() == 1 ? std::const_pointer_cast<Node>(alt->kids[0])
                                 : alt;
  }

  NodeP sequence() {
    auto seq = std::make_shared<Node>();
    seq->kind = Kind::Seq;
    while (error_.empty() && !at_end() && peek() != '|' && peek() != ')') {
      bool repeatable = true;
      NodeP atom = this->atom(repeatable);
      if (!error_.empty()) break;
      NodeP rep = quantified(atom, repeatable);
      if (!error_.empty()) break;
      seq->kids.push_back(rep);
    }
    return seq;
  }

  NodeP quantified(NodeP atom, bool repeatable) {
    size_t lo, hi;
    const uint32_t c = peek();
    if (c == '*' || c == '+' || c == '?') {
      ++i_;
      lo = c == '+' ? 1 : 0;
      hi = c == '?' ? 1 : kNoMax;
    } else if (c == '{') {
      const size_t at = i_;
      ++i_;
      if (!number(lo)) {
        i_ = at;
        err("a { that is not a repetition");
        return atom;
      }
      hi = lo;
      if (peek() == ',') {
        ++i_;
        hi = peek() == '}' ? kNoMax : 0;
        if (hi == 0 && !number(hi)) {
          i_ = at;
          err("a { that is not a repetition");
          return atom;
        }
      }
      if (peek() != '}') {
        i_ = at;
        err("a { that is not a repetition");
        return atom;
      }
      ++i_;
      if (hi < lo) {
        err("a repetition with its bounds reversed");
        return atom;
      }
    } else {
      return atom;
    }
    if (!repeatable) {
      err("a repetition of nothing that can repeat");
      return atom;
    }
    auto rep = std::make_shared<Node>();
    rep->kind = Kind::Repeat;
    rep->min = lo;
    rep->max = hi;
    rep->kids.push_back(atom);
    if (peek() == '?') {
      ++i_;
      rep->lazy = true;
    } else if (peek() == '+') {
      err("a possessive quantifier");
    }
    const uint32_t n = peek();
    if (n == '*' || n == '+' || n == '?' || n == '{')
      err("a repetition of a repetition");
    return rep;
  }

  bool number(size_t& out) {
    size_t v = 0, digits = 0;
    while (peek() >= '0' && peek() <= '9') {
      v = v * 10 + (peek() - '0');
      ++i_;
      ++digits;
    }
    out = v;
    return digits > 0;
  }

  NodeP atom(bool& repeatable) {
    auto n = std::make_shared<Node>();
    const uint32_t c = peek();
    if (c == '(') {
      ++i_;
      n->kind = Kind::Group;
      if (peek() == '?') {
        if (peek(1) != ':') {
          err("a lookaround, named group or inline flag");
          return n;
        }
        i_ += 2;
      } else {
        n->index = ++groups_;
      }
      n->kids.push_back(alternation());
      if (peek() != ')') {
        err("a group that is not closed");
        return n;
      }
      ++i_;
      return n;
    }
    if (c == '[') return klass();
    if (c == '^' || c == '$') {
      ++i_;
      n->kind = c == '^' ? Kind::Start : Kind::End;
      repeatable = false;
      return n;
    }
    if (c == '.') {
      ++i_;
      n->kind = Kind::Any;
      return n;
    }
    if (c == '\\') return escape(repeatable);
    if (c == '*' || c == '+' || c == '?') {
      err("a repetition with nothing before it");
      return n;
    }
    if (c == ']' || c == '}' || c == '{') {
      err("an unescaped bracket");
      return n;
    }
    ++i_;
    n->kind = Kind::Char;
    n->cp = c;
    return n;
  }

  NodeP escape(bool& repeatable) {
    auto n = std::make_shared<Node>();
    ++i_;
    if (at_end()) {
      err("a pattern that ends in a lone \\");
      return n;
    }
    const uint32_t c = p_[i_++];
    if (c == 'b' || c == 'B') {
      n->kind = c == 'b' ? Kind::WordB : Kind::NotWordB;
      repeatable = false;
      return n;
    }
    if (c == 'd' || c == 'w' || c == 's' || c == 'D' || c == 'W' || c == 'S') {
      n->kind = Kind::Class;
      n->items.push_back({0, 0, static_cast<char>(c)});
      return n;
    }
    if (uint32_t k = control(c)) {
      n->kind = Kind::Char;
      n->cp = k;
      return n;
    }
    if (is_meta(c) || c == '/') {
      n->kind = Kind::Char;
      n->cp = c;
      return n;
    }
    err("an escape that is not in the dialect");
    return n;
  }

  // One class member; a shorthand sets sh instead of returning a code point.
  bool class_char(uint32_t& cp, char& sh) {
    sh = 0;
    if (peek() != '\\') {
      cp = p_[i_++];
      return true;
    }
    ++i_;
    if (at_end()) return err("a pattern that ends in a lone \\");
    const uint32_t c = p_[i_++];
    if (c == 'd' || c == 'w' || c == 's' || c == 'D' || c == 'W' || c == 'S') {
      sh = static_cast<char>(c);
      return true;
    }
    if (uint32_t k = control(c)) {
      cp = k;
      return true;
    }
    if (is_meta(c) || c == '/' || c == '-') {
      cp = c;
      return true;
    }
    return err("an escape that is not in the dialect");
  }

  NodeP klass() {
    auto n = std::make_shared<Node>();
    n->kind = Kind::Class;
    ++i_;  // [
    if (peek() == '^') {
      ++i_;
      n->negate = true;
    }
    bool first = true;
    while (true) {
      if (at_end()) {
        err("a class that is not closed");
        return n;
      }
      const uint32_t c = peek();
      if (c == ']') {
        if (n->items.empty()) err("an empty class");
        ++i_;
        return n;
      }
      if (c == '[') {
        err("a [ inside a class");
        return n;
      }
      if (c == '&' && peek(1) == '&') {
        err("&& inside a class");
        return n;
      }
      if (c == '-' && !first && peek(1) != ']') {
        err("a - that is neither first, last, nor a range");
        return n;
      }
      uint32_t lo = 0;
      char sh = 0;
      if (!class_char(lo, sh)) return n;
      if (sh) {
        n->items.push_back({0, 0, sh});
      } else if (peek() == '-' && peek(1) != ']' && i_ + 1 < p_.size()) {
        ++i_;
        if (peek() == '[') {
          err("a [ inside a class");
          return n;
        }
        uint32_t hi = 0;
        char sh2 = 0;
        if (!class_char(hi, sh2)) return n;
        if (sh2) {
          err("a range with a class escape at an end");
          return n;
        }
        if (hi < lo) {
          err("a range with its ends reversed");
          return n;
        }
        n->items.push_back({lo, hi, 0});
      } else {
        n->items.push_back({lo, lo, 0});
      }
      first = false;
    }
  }

  const std::vector<uint32_t>& p_;
  size_t i_ = 0, groups_ = 0;
  std::string error_;
};

// ── Matching ──────────────────────────────────────────────────────────────
//
// Continuation-passing backtracking: each node matches at pos and calls k
// with where it ended, trying its choices in the dialect's order until k
// accepts. Recursion goes one call deep per code point matched, so a text of
// many thousand code points needs that much stack.

struct Matcher {
  const std::vector<uint32_t>& t;
  bool icase, uni;
  std::vector<std::pair<long, long>>& g;

  bool word(uint32_t c) const {
    if (uni) return unicode::is_word(c);
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
  }
  bool digit(uint32_t c) const {
    if (uni)
      return c != unicode::kInvalid &&
             unicode::in_ranges(unicode::kDigitRanges, c);
    return c >= '0' && c <= '9';
  }
  bool space(uint32_t c) const {
    if (uni)
      return c != unicode::kInvalid &&
             unicode::in_ranges(unicode::kSpaceRanges, c);
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == 0x0B;
  }
  bool shorthand(char sh, uint32_t c) const {
    switch (sh) {
      case 'd':
        return digit(c);
      case 'D':
        return !digit(c);
      case 'w':
        return word(c);
      case 'W':
        return !word(c);
      case 's':
        return space(c);
      case 'S':
        return !space(c);
      default:
        return false;
    }
  }
  bool in_class(const Node& n, uint32_t c) const {
    auto has = [&](uint32_t x) {
      for (const auto& it : n.items)
        if (it.shorthand ? shorthand(it.shorthand, x)
                         : (x >= it.lo && x <= it.hi))
          return true;
      return false;
    };
    bool hit = has(c);
    if (!hit && icase) {
      // Case-insensitively: c, or any code point folding as c does. The
      // class's ranges are checked against c's folding and its case variants.
      const uint32_t f = unicode::fold(c);
      hit = has(f);
      // A range's members are scanned for one folding as c does; a range of
      // more than 4096 code points is taken as holding c's other cases when
      // it holds c's folding (checked above) -- wide ranges are not case
      // ranges.
      if (!hit)
        for (const auto& it : n.items)
          if (!it.shorthand && it.hi - it.lo < 4096)
            for (uint32_t x = it.lo; x <= it.hi && !hit; ++x)
              if (unicode::fold(x) == f) hit = true;
    }
    return hit != n.negate;
  }
  bool same(uint32_t a, uint32_t b) const {
    return a == b || (icase && unicode::fold(a) == unicode::fold(b));
  }

  using K = std::function<bool(size_t)>;

  bool m(const Node& n, size_t pos, const K& k) {
    switch (n.kind) {
      case Kind::Char:
        return pos < t.size() && same(t[pos], n.cp) && k(pos + 1);
      case Kind::Any:
        return pos < t.size() && t[pos] != '\n' && k(pos + 1);
      case Kind::Class:
        return pos < t.size() && in_class(n, t[pos]) && k(pos + 1);
      case Kind::Start:
        return pos == 0 && k(pos);
      case Kind::End:
        return (pos == t.size() || (pos + 1 == t.size() && t[pos] == '\n')) &&
               k(pos);
      case Kind::WordB:
      case Kind::NotWordB: {
        const bool a = pos > 0 && word(t[pos - 1]);
        const bool b = pos < t.size() && word(t[pos]);
        return ((a != b) == (n.kind == Kind::WordB)) && k(pos);
      }
      case Kind::Seq:
        return seq(n, 0, pos, k);
      case Kind::Alt:
        for (const auto& kid : n.kids)
          if (m(*kid, pos, k)) return true;
        return false;
      case Kind::Group: {
        if (n.index == 0) return m(*n.kids[0], pos, k);
        const auto saved = g[n.index];
        if (m(*n.kids[0], pos, [&](size_t e) {
              const auto inner = g[n.index];
              g[n.index] = {static_cast<long>(pos), static_cast<long>(e)};
              if (k(e)) return true;
              g[n.index] = inner;
              return false;
            }))
          return true;
        g[n.index] = saved;
        return false;
      }
      case Kind::Repeat:
        return rep(n, 0, pos, k);
    }
    return false;
  }

  bool seq(const Node& n, size_t i, size_t pos, const K& k) {
    if (i == n.kids.size()) return k(pos);
    return m(*n.kids[i], pos, [&](size_t e) { return seq(n, i + 1, e, k); });
  }

  // count repetitions done; an iteration that matched nothing ends them.
  bool rep(const Node& n, size_t count, size_t pos, const K& k) {
    const bool more = n.max == kNoMax || count < n.max;
    auto again = [&]() {
      return more && m(*n.kids[0], pos, [&](size_t e) {
               if (e == pos && count >= n.min) return false;  // no progress
               return rep(n, count + 1, e, k);
             });
    };
    if (count < n.min) return again();
    if (n.lazy) return k(pos) || again();
    return again() || k(pos);
  }
};

}  // namespace

omle::rt::StatusOr<Regex> Regex::compile(const std::string& pattern) {
  std::vector<uint32_t> cps = code_points(pattern);
  Regex re;
  // A leading (?i), (?u), (?iu) or (?ui).
  static const std::vector<std::pair<std::string, std::pair<bool, bool>>>
      kFlags = {{"(?iu)", {true, true}},
                {"(?ui)", {true, true}},
                {"(?i)", {true, false}},
                {"(?u)", {false, true}}};
  for (const auto& [prefix, flags] : kFlags)
    if (pattern.compare(0, prefix.size(), prefix) == 0) {
      re.icase_ = flags.first;
      re.unicode_ = flags.second;
      cps.erase(cps.begin(), cps.begin() + static_cast<long>(prefix.size()));
      break;
    }
  Parser p(cps);
  auto root = p.parse();
  if (!root.ok()) return root.status();
  re.root_ = std::move(root).value();
  re.groups_ = p.groups();
  return re;
}

bool Regex::search(const std::vector<uint32_t>& text, size_t from,
                   Match& out) const {
  std::vector<std::pair<long, long>> g(groups_ + 1, {-1, -1});
  Matcher mt{text, icase_, unicode_, g};
  for (size_t s = from; s <= text.size(); ++s) {
    std::fill(g.begin(), g.end(), std::pair<long, long>{-1, -1});
    size_t end = 0;
    if (mt.m(*root_, s, [&](size_t e) {
          end = e;
          return true;
        })) {
      g[0] = {static_cast<long>(s), static_cast<long>(end)};
      out.groups = g;
      return true;
    }
  }
  return false;
}

}  // namespace omle::rt::impl::regex
