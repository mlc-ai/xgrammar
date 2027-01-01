/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/regex_converter.h
 * \brief Convert a regex string to EBNF grammar string.
 */

#ifndef XGRAMMAR_REGEX_CONVERTER_H_
#define XGRAMMAR_REGEX_CONVERTER_H_

#include <string>

namespace xgrammar {

/*!
 * \brief Convert a regex string to EBNF grammar string.
 * \param ignore_lookahead If true, `(?=...)` / `(?!...)` are ignored with a warning (an
 * over-approximation of the pattern). If false, they raise an error.
 */
std::string RegexToEBNF(
    const std::string& regex, bool with_rule_name = true, bool ignore_lookahead = false
);

}  // namespace xgrammar

#endif  // XGRAMMAR_REGEX_CONVERTER_H_
