#include "datetime_fns.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "unicode_text.h"

namespace omle::rt::impl::dt {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int64_t kMsPerDay = 86400000;

int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

bool is_null(double x) { return std::isnan(x); }

// 1 (Monday) to 7 (Sunday); 1970-01-01 was a Thursday.
int iso_weekday(int64_t z) {
  return static_cast<int>(((z + 3) % 7 + 7) % 7) + 1;
}

bool is_digit(uint32_t c) { return c >= '0' && c <= '9'; }

// n to max ASCII digits at s[i], greedily; -1 when fewer than n.
int64_t digits(const std::vector<uint32_t>& s, size_t& i, int n, int max) {
  int64_t v = 0;
  int k = 0;
  while (k < max && i < s.size() && is_digit(s[i])) {
    v = v * 10 + (s[i] - '0');
    ++i;
    ++k;
  }
  return k < n ? -1 : v;
}

// An offset written +HH:MM (colon) or +HHMM at s[i]; 'Z' is 0.
bool offset_at(const std::vector<uint32_t>& s, size_t& i, bool colon,
               std::optional<int>& out) {
  if (i < s.size() && s[i] == 'Z') {
    ++i;
    out = 0;
    return true;
  }
  if (i >= s.size() || (s[i] != '+' && s[i] != '-')) return false;
  const int sign = s[i] == '-' ? -1 : 1;
  ++i;
  const int64_t h = digits(s, i, 2, 2);
  if (h < 0) return false;
  if (colon) {
    if (i >= s.size() || s[i] != ':') return false;
    ++i;
  }
  const int64_t m = digits(s, i, 2, 2);
  if (m < 0 || m > 59 || h * 60 + m > 18 * 60) return false;
  out = sign * static_cast<int>(h * 60 + m);
  return true;
}

struct Fields {
  int64_t year = 1970;
  int month = 1, day = 1, hour = 0, minute = 0, second = 0, ms = 0;
};

bool finish(const Fields& f, int64_t& day, int64_t& ms) {
  if (f.month < 1 || f.month > 12 || f.day < 1 ||
      f.day > days_in_month(f.year, f.month) || f.hour > 23 || f.minute > 59 ||
      f.second > 59)
    return false;
  day = days_from_civil(f.year, f.month, f.day);
  ms = ((f.hour * 60 + f.minute) * 60 + f.second) * 1000LL + f.ms;
  return true;
}

// A fraction of n digits at s[i], as milliseconds, past them truncated.
bool fraction(const std::vector<uint32_t>& s, size_t& i, int n, int max,
              int& ms) {
  const size_t b = i;
  if (digits(s, i, n, max) < 0) return false;
  ms = 0;
  for (size_t k = 0; k < 3; ++k)
    ms = ms * 10 + (b + k < i ? static_cast<int>(s[b + k] - '0') : 0);
  return true;
}

// The ISO forms (the spec's README, Dates and Times), the code points up to
// U+0020 around the string left out. For a timestamp: yyyy[-M[-d]], then
// optionally (T| ) H[:m[:s[.f{0,9}]]], and after the seconds alone an offset,
// with code points up to U+0020 before it or not: Z, UTC, +H[H][[:]MM]. For a
// date: yyyy[-M[-d]], and after a whole yyyy-M-d a space or T and anything.
bool parse_iso(const std::vector<uint32_t>& all, bool date_only, int64_t& day,
               int64_t& ms, std::optional<int>& offset) {
  size_t b = 0, e = all.size();
  while (b < e && all[b] <= 0x20) ++b;
  while (e > b && all[e - 1] <= 0x20) --e;
  const std::vector<uint32_t> s(all.begin() + b, all.begin() + e);
  size_t i = 0;
  Fields f;
  const int64_t y = digits(s, i, 4, 4);
  if (y < 0 || (i < s.size() && is_digit(s[i]))) return false;
  f.year = y;
  bool whole_date = false;
  if (i < s.size() && s[i] == '-') {
    ++i;
    const int64_t m = digits(s, i, 1, 2);
    if (m < 0) return false;
    f.month = static_cast<int>(m);
    if (i < s.size() && s[i] == '-') {
      ++i;
      const int64_t d = digits(s, i, 1, 2);
      if (d < 0) return false;
      f.day = static_cast<int>(d);
      whole_date = true;
    }
  }
  if (date_only) {
    // After a whole date, a space or T, and what follows is not read.
    if (i < s.size() && !(whole_date && (s[i] == ' ' || s[i] == 'T')))
      return false;
    return finish(f, day, ms);
  }
  if (i < s.size() && (s[i] == 'T' || s[i] == ' ')) {
    ++i;
    const int64_t h = digits(s, i, 1, 2);
    if (h < 0) return false;
    f.hour = static_cast<int>(h);
    if (i < s.size() && s[i] == ':') {
      ++i;
      const int64_t mi = digits(s, i, 1, 2);
      if (mi < 0) return false;
      f.minute = static_cast<int>(mi);
      if (i < s.size() && s[i] == ':') {
        ++i;
        const int64_t se = digits(s, i, 1, 2);
        if (se < 0) return false;
        f.second = static_cast<int>(se);
        if (i < s.size() && s[i] == '.') {
          ++i;
          if (!fraction(s, i, 0, 9, f.ms)) return false;
        }
        // An offset, after the seconds alone.
        while (i < s.size() && s[i] <= 0x20) ++i;
        if (i < s.size()) {
          if (s[i] == 'Z') {
            ++i;
            offset = 0;
          } else if (s.size() - i == 3 && s[i] == 'U' && s[i + 1] == 'T' &&
                     s[i + 2] == 'C') {
            i += 3;
            offset = 0;
          } else if (s[i] == '+' || s[i] == '-') {
            const int sign = s[i] == '-' ? -1 : 1;
            ++i;
            const size_t hb = i;
            const int64_t oh = digits(s, i, 1, 2);
            if (oh < 0) return false;
            int64_t om = 0;
            if (i < s.size() && s[i] == ':') {
              ++i;
              om = digits(s, i, 2, 2);
            } else if (i < s.size() && i - hb == 2) {
              om = digits(s, i, 2, 2);
            }
            if (om < 0 || om > 59 || oh * 60 + om > 18 * 60) return false;
            offset = sign * static_cast<int>(oh * 60 + om);
          }
        }
      }
    }
  }
  return i == s.size() && finish(f, day, ms);
}

}  // namespace

int64_t days_from_civil(int64_t y, int m, int d) {
  y -= m <= 2;
  const int64_t era = floor_div(y, 400);
  const int64_t yoe = y - era * 400;
  const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + doe - 719468;
}

void civil_from_days(int64_t z, int64_t& y, int& m, int& d) {
  z += 719468;
  const int64_t era = floor_div(z, 146097);
  const int64_t doe = z - era * 146097;
  const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const int64_t mp = (5 * doy + 2) / 153;
  d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
  m = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
  y = yoe + era * 400 + (m <= 2);
}

int days_in_month(int64_t y, int m) {
  static const int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  return m == 2 && leap ? 29 : kDays[m - 1];
}

std::optional<int> zone_offset_minutes(const std::string& zone) {
  if (zone == "UTC") return 0;
  if (zone.size() != 6 || (zone[0] != '+' && zone[0] != '-') || zone[3] != ':')
    return std::nullopt;
  for (int k : {1, 2, 4, 5})
    if (zone[k] < '0' || zone[k] > '9') return std::nullopt;
  const int h = (zone[1] - '0') * 10 + (zone[2] - '0');
  const int m = (zone[4] - '0') * 10 + (zone[5] - '0');
  if (m > 59 || h * 60 + m > 18 * 60) return std::nullopt;
  return (zone[0] == '-' ? -1 : 1) * (h * 60 + m);
}

omle::rt::StatusOr<DatePattern> DatePattern::compile(
    const std::string& pattern) {
  DatePattern p;
  const auto bad = [&](const std::string& why) {
    return omle::rt::Status(
        omle::rt::ErrorCode::InvalidArgument,
        "omle: date pattern '" + pattern + "': " + why + " (rule 12.10)");
  };
  if (pattern.empty()) {
    p.iso_ = true;
    return p;
  }
  const auto s = unicode::code_points(pattern);
  size_t i = 0;
  while (i < s.size()) {
    const uint32_t c = s[i];
    Token t;
    if (c == '\'') {
      if (i + 1 < s.size() && s[i + 1] == '\'') {
        t.text.push_back('\'');
        i += 2;
      } else {
        ++i;
        for (;;) {
          if (i >= s.size()) return bad("a quote is not closed");
          if (s[i] == '\'') {
            if (i + 1 < s.size() && s[i + 1] == '\'') {
              t.text.push_back('\'');
              i += 2;
              continue;
            }
            ++i;
            break;
          }
          t.text.push_back(s[i++]);
        }
      }
    } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
      int n = 1;
      while (i + n < s.size() && s[i + n] == c) ++n;
      const char l = static_cast<char>(c);
      const bool ok =
          (l == 'y' && (n == 2 || n == 4)) ||
          ((l == 'M' || l == 'd' || l == 'H' || l == 'm' || l == 's') &&
           n <= 2) ||
          (l == 'S' && n <= 9) || (l == 'X' && (n == 2 || n == 3));
      if (!ok) return bad(std::string(n, l) + " is not in the dialect");
      t.letter = l;
      t.count = n;
      i += n;
    } else {
      t.text.push_back(c);
      ++i;
    }
    p.tokens_.push_back(std::move(t));
  }
  return p;
}

bool DatePattern::parse(const std::string& str, bool date_only, int64_t& day,
                        int64_t& ms, std::optional<int>& offset) const {
  const auto s = unicode::code_points(str);
  offset.reset();
  if (iso_) return parse_iso(s, date_only, day, ms, offset);
  Fields f;
  size_t i = 0;
  for (const auto& t : tokens_) {
    if (!t.letter) {
      for (uint32_t c : t.text)
        if (i >= s.size() || s[i++] != c) return false;
      continue;
    }
    if (t.letter == 'S') {
      if (!fraction(s, i, 1, t.count, f.ms)) return false;  // 1 to n digits
      continue;
    }
    if (t.letter == 'X') {
      if (!offset_at(s, i, t.count == 3, offset)) return false;
      continue;
    }
    const int n = t.letter == 'y' ? t.count : t.count == 2 ? 2 : 1;
    const int max = t.letter == 'y' ? t.count : 2;
    const int64_t v = digits(s, i, n, max);
    if (v < 0) return false;
    switch (t.letter) {
      case 'y':
        f.year = t.count == 2 ? 2000 + v : v;
        break;
      case 'M':
        f.month = static_cast<int>(v);
        break;
      case 'd':
        f.day = static_cast<int>(v);
        break;
      case 'H':
        f.hour = static_cast<int>(v);
        break;
      case 'm':
        f.minute = static_cast<int>(v);
        break;
      default:
        f.second = static_cast<int>(v);
        break;
    }
  }
  return i == s.size() && finish(f, day, ms);
}

namespace {
void local(char kind, double x, int offset_min, int64_t& z, double& ms);
std::string pad(int64_t v, int width) {
  std::string s = std::to_string(v < 0 ? -v : v);
  if (static_cast<int>(s.size()) < width) s.insert(0, width - s.size(), '0');
  return v < 0 ? "-" + s : s;
}
}  // namespace

std::string DatePattern::format(char kind, double x, int offset_min) const {
  int64_t z;
  double ms_of_day;
  local(kind, x, offset_min, z, ms_of_day);
  int64_t y;
  int m, d;
  civil_from_days(z, y, m, d);
  const int64_t ms = static_cast<int64_t>(std::floor(ms_of_day));
  const int64_t hh = ms / 3600000, mi = ms / 60000 % 60, ss = ms / 1000 % 60,
                frac = ms % 1000;
  std::string out;
  for (const auto& t : tokens_) {
    if (!t.letter) {
      out += unicode::to_utf8(t.text);
      continue;
    }
    const bool two = t.count == 2;
    switch (t.letter) {
      case 'y':
        out += t.count == 2 ? pad(((y % 100) + 100) % 100, 2) : pad(y, 4);
        break;
      case 'M': out += pad(m, two ? 2 : 1); break;
      case 'd': out += pad(d, two ? 2 : 1); break;
      case 'H': out += pad(hh, two ? 2 : 1); break;
      case 'm': out += pad(mi, two ? 2 : 1); break;
      case 's': out += pad(ss, two ? 2 : 1); break;
      case 'S': {  // the fraction's first digits, zeros past milliseconds
        std::string f = pad(frac, 3) + std::string(9, '0');
        out += f.substr(0, t.count);
        break;
      }
      default: {  // X: Z, or +HH:MM (XXX) / +HHMM (XX)
        if (offset_min == 0) {
          out += 'Z';
        } else {
          const int a = offset_min < 0 ? -offset_min : offset_min;
          out += offset_min < 0 ? '-' : '+';
          out += pad(a / 60, 2) + (t.count == 3 ? ":" : "") + pad(a % 60, 2);
        }
      }
    }
  }
  return out;
}

namespace {

// A date's or a timestamp's local day and milliseconds into it.
void local(char kind, double x, int offset_min, int64_t& z, double& ms) {
  if (kind == 'D') {
    z = static_cast<int64_t>(std::floor(x));
    ms = 0;
    return;
  }
  const double l = x + offset_min * 60000.0;
  z = static_cast<int64_t>(std::floor(l / kMsPerDay));
  ms = l - static_cast<double>(z) * kMsPerDay;
}

}  // namespace

double part(const std::string& fn, char kind, double x, int offset_min) {
  if (is_null(x)) return kNaN;
  int64_t z;
  double ms;
  local(kind, x, offset_min, z, ms);
  int64_t y;
  int m, d;
  civil_from_days(z, y, m, d);
  if (fn == "year") return static_cast<double>(y);
  if (fn == "quarter") return (m - 1) / 3 + 1;
  if (fn == "month") return m;
  if (fn == "day") return d;
  if (fn == "day_of_week") return iso_weekday(z);
  if (fn == "day_of_year")
    return static_cast<double>(z - days_from_civil(y, 1, 1) + 1);
  if (fn == "week_of_year") {
    const int64_t thursday = z - (iso_weekday(z) - 1) + 3;
    int64_t ty;
    int tm, td;
    civil_from_days(thursday, ty, tm, td);
    return static_cast<double>((thursday - days_from_civil(ty, 1, 1)) / 7 + 1);
  }
  if (fn == "hour") return std::floor(ms / 3600000.0);
  if (fn == "minute") return std::fmod(std::floor(ms / 60000.0), 60.0);
  return std::fmod(std::floor(ms / 1000.0), 60.0);  // second
}

double add_months(double x, double months) {
  if (is_null(x) || is_null(months)) return kNaN;
  int64_t y;
  int m, d;
  civil_from_days(static_cast<int64_t>(std::floor(x)), y, m, d);
  const int64_t total =
      y * 12 + (m - 1) + static_cast<int64_t>(std::trunc(months));
  const int64_t ny = floor_div(total, 12);
  const int nm = static_cast<int>(total - ny * 12) + 1;
  return static_cast<double>(
      days_from_civil(ny, nm, std::min(d, days_in_month(ny, nm))));
}

double last_day(double x) {
  if (is_null(x)) return kNaN;
  int64_t y;
  int m, d;
  civil_from_days(static_cast<int64_t>(std::floor(x)), y, m, d);
  return static_cast<double>(days_from_civil(y, m, days_in_month(y, m)));
}

double make_date(double y, double m, double d) {
  if (is_null(y) || is_null(m) || is_null(d)) return kNaN;
  const int64_t yy = static_cast<int64_t>(std::trunc(y));
  const double mm = std::trunc(m), dd = std::trunc(d);
  if (mm < 1 || mm > 12) return kNaN;
  if (dd < 1 || dd > days_in_month(yy, static_cast<int>(mm))) return kNaN;
  return static_cast<double>(
      days_from_civil(yy, static_cast<int>(mm), static_cast<int>(dd)));
}

double months_between(char ek, double end, char sk, double start,
                      int offset_min) {
  if (is_null(end) || is_null(start)) return kNaN;
  int64_t z1, z2, y1, y2;
  double ms1, ms2;
  int m1, d1, m2, d2;
  local(ek, end, offset_min, z1, ms1);
  local(sk, start, offset_min, z2, ms2);
  civil_from_days(z1, y1, m1, d1);
  civil_from_days(z2, y2, m2, d2);
  const double months = static_cast<double>((y1 * 12 + m1) - (y2 * 12 + m2));
  if (d1 == d2 || (d1 == days_in_month(y1, m1) && d2 == days_in_month(y2, m2)))
    return months;
  const double seconds = (d1 - d2) * 86400.0 + (ms1 - ms2) / 1000.0;
  return months + seconds / (31 * 86400.0);
}

double date_trunc(char kind, double x, const std::string& unit,
                  int offset_min) {
  if (is_null(x)) return kNaN;
  int64_t z;
  double ms;
  local(kind, x, offset_min, z, ms);
  int64_t y;
  int m, d;
  civil_from_days(z, y, m, d);
  int64_t day = z;
  if (unit == "year")
    day = days_from_civil(y, 1, 1);
  else if (unit == "quarter")
    day = days_from_civil(y, (m - 1) / 3 * 3 + 1, 1);
  else if (unit == "month")
    day = days_from_civil(y, m, 1);
  else if (unit == "week")
    day = z - (iso_weekday(z) - 1);
  if (kind == 'D') return static_cast<double>(day);
  double local_ms = static_cast<double>(day) * kMsPerDay;
  if (unit == "hour")
    local_ms += std::floor(ms / 3600000.0) * 3600000.0;
  else if (unit == "minute")
    local_ms += std::floor(ms / 60000.0) * 60000.0;
  else if (unit == "second")
    local_ms += std::floor(ms / 1000.0) * 1000.0;
  return local_ms - offset_min * 60000.0;
}

double to_date(double ts, int offset_min) {
  if (is_null(ts)) return kNaN;
  return std::floor((ts + offset_min * 60000.0) / kMsPerDay);
}

double to_timestamp(double date, int offset_min) {
  if (is_null(date)) return kNaN;
  return std::floor(date) * kMsPerDay - offset_min * 60000.0;
}

double from_unix_seconds(double x) {
  if (is_null(x)) return kNaN;
  // x * 1000 rounded down to a millisecond; a product a rounding error below
  // a whole millisecond (1.001 * 1000 = 1000.9999999999999) is that one.
  const double r = x * 1000.0;
  const double n = std::nearbyint(r);
  return std::fabs(r - n) <= 1e-9 * std::max(1.0, std::fabs(r)) ? n
                                                                : std::floor(r);
}

}  // namespace omle::rt::impl::dt
