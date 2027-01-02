// omle.functions' date and time functions (the spec's docs/README.md, "Dates
// and Times"): a DATE is days since 1970-01-01, a TIMESTAMP milliseconds since
// 1970-01-01T00:00:00Z, both as doubles, NaN the null. The calendar is the
// proleptic Gregorian one, without leap seconds. omle.js's
// src/engine/datetime.ts computes the same, function for function.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "omle/status.h"

namespace omle::rt::impl::dt {

// Days from 1970-01-01 to y-m-d, and back (Howard Hinnant's algorithms).
int64_t days_from_civil(int64_t y, int m, int d);
void civil_from_days(int64_t z, int64_t& y, int& m, int& d);
int days_in_month(int64_t y, int m);

// A zone argument's offset from UTC in minutes: "UTC", or "+HH:MM" / "-HH:MM"
// up to 18:00 (rule 12.10).
std::optional<int> zone_offset_minutes(const std::string& zone);

// A date pattern in the dialect, compiled once (rule 12.10); empty: the ISO
// form.
class DatePattern {
 public:
  static omle::rt::StatusOr<DatePattern> compile(const std::string& pattern);
  // Parses s (UTF-8): false when it does not match or gives no day and time
  // that exist. date_only: parse_date's ISO form, not parse_timestamp's (they
  // differ only without a pattern). day: days since the epoch; ms:
  // milliseconds into the day as written; offset_min: the offset the text
  // gave, if it gave one.
  bool parse(const std::string& s, bool date_only, int64_t& day, int64_t& ms,
             std::optional<int>& offset_min) const;

  // x (a date, kind 'D', or a timestamp, 'T') written by the pattern, in a
  // zone offset_min minutes from UTC (format_date). Not for the empty (ISO)
  // pattern.
  std::string format(char kind, double x, int offset_min) const;
  bool empty() const { return iso_; }

  struct Token {
    char letter = 0;  // 0: text
    int count = 0;
    std::vector<uint32_t> text;
  };

 private:
  bool iso_ = false;
  std::vector<Token> tokens_;
};

// The calendar parts of a date (kind 'D', x days) or a timestamp (kind 'T',
// x milliseconds read at offset_min). NaN for a null x.
double part(const std::string& fn, char kind, double x, int offset_min);

double add_months(double x, double months);
double last_day(double x);
double make_date(double y, double m, double d);
double months_between(char end_kind, double end, char start_kind, double start,
                      int offset_min);
// unit is one of the spec's (rule 12.10).
double date_trunc(char kind, double x, const std::string& unit, int offset_min);
double to_date(double ts, int offset_min);
double to_timestamp(double date, int offset_min);
double from_unix_seconds(double x);

}  // namespace omle::rt::impl::dt
