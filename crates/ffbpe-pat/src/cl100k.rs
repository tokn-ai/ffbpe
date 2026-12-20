use super::{
  Pattern,
  common::{
    CharClass, case_insensitive_contraction_end, char_at, char_class, is_letter, is_mark, is_other,
    scan_letters, scan_limited_numbers, scan_while, scan_whitespace_with_newlines,
  },
};

pub(super) const PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";
pub(super) const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(super) const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(super) const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
// Ling and Ring spell the contraction and whitespace branches differently
// from Qwen2 but use the same boundaries, including single numbers.
pub(super) const LING_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
// MiniCPM5 isolates numbers before applying its word regex. A run of spaces
// before a number therefore reaches the end of the current fragment.
pub(super) const MINICPM5_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?![^\s\p{N}])|\s+";

pub(super) fn pretoken_end(text: &str, start: usize) -> usize {
  scan(Pattern::Cl100k, text, start)
}

pub(super) fn llama3_end(text: &str, start: usize) -> usize {
  scan(Pattern::Llama3, text, start)
}

pub(super) fn qwen2_end(text: &str, start: usize) -> usize {
  scan(Pattern::Qwen2, text, start)
}

pub(super) fn qwen35_end(text: &str, start: usize) -> usize {
  scan(Pattern::Qwen35, text, start)
}

pub(super) fn minicpm5_end(text: &str, start: usize) -> usize {
  scan(Pattern::MiniCpm5, text, start)
}

// Specialize each entry point so the common paths pay no per-character
// dispatch for the other patterns' number, mark, and whitespace rules.
#[inline(always)]
fn scan(pattern: Pattern, text: &str, start: usize) -> usize {
  let marks = pattern == Pattern::Qwen35;
  if text.as_bytes()[start].is_ascii_alphabetic() {
    return word_end(text, start + 1, marks);
  }
  if let Some(end) = case_insensitive_contraction_end(text, start) {
    return end;
  }
  let first = char_at(text, start);
  let first_end = start + first.len_utf8();
  let class = char_class(first);
  match class {
    CharClass::Letter => return word_end(text, first_end, marks),
    CharClass::Other if marks && is_mark(first) => return word_end(text, first_end, marks),
    CharClass::Number if matches!(pattern, Pattern::Qwen2 | Pattern::Qwen35) => return first_end,
    CharClass::Number => return scan_limited_numbers(text, start),
    _ => {}
  }
  // The optional prefix is one non-letter/number scalar, except CR/LF.
  if !matches!(first, '\r' | '\n') && first_end < text.len() {
    let next = char_at(text, first_end);
    if is_letter(next) || (marks && is_mark(next)) {
      return word_end(text, first_end + next.len_utf8(), marks);
    }
    if first == ' ' && is_other(next) {
      return punctuation_end(text, first_end + next.len_utf8(), marks);
    }
  }
  if class == CharClass::Other {
    return punctuation_end(text, first_end, marks);
  }
  if pattern == Pattern::MiniCpm5 {
    return super::common::scan_whitespace_before_number(text, start);
  }
  scan_whitespace_with_newlines(text, start, pattern == Pattern::Cl100k)
}

#[inline]
fn word_end(text: &str, start: usize, marks: bool) -> usize {
  let mut end = scan_letters(text, start);
  while marks && end < text.len() && !text.as_bytes()[end].is_ascii() {
    let ch = char_at(text, end);
    if !is_mark(ch) {
      break;
    }
    end = scan_letters(text, end + ch.len_utf8());
  }
  end
}

#[inline]
fn punctuation_end(text: &str, start: usize, marks: bool) -> usize {
  let end = scan_while(text, start, |ch| is_other(ch) && !(marks && is_mark(ch)));
  scan_while(text, end, |ch| matches!(ch, '\r' | '\n'))
}

#[cfg(test)]
mod tests {
  use super::Pattern;

  fn check(pattern: Pattern, text: &str, expected: &[&str]) {
    assert_eq!(
      pattern.split(text).collect::<Vec<_>>(),
      expected,
      "{pattern:?}"
    );
  }

  #[test]
  fn minicpm5_isolates_numbers_before_whitespace_matching() {
    check(Pattern::MiniCpm5, "a  1234", &["a", "  ", "123", "4"]);
    check(Pattern::Llama3, "a  1234", &["a", " ", " ", "123", "4"]);
  }

  #[test]
  fn llama_and_qwen_split_trailing_spaces_after_a_newline() {
    let text = "a \r\n \t";
    check(Pattern::Cl100k, text, &["a", " \r\n \t"]);
    for pattern in [Pattern::Llama3, Pattern::Qwen2, Pattern::Qwen35] {
      check(pattern, text, &["a", " \r\n", " \t"]);
    }
  }

  #[test]
  fn qwen_splits_each_unicode_number() {
    let text = "1２²Ⅻ";
    check(Pattern::Llama3, text, &["1２²", "Ⅻ"]);
    for pattern in [Pattern::Qwen2, Pattern::Qwen35] {
      check(pattern, text, &["1", "２", "²", "Ⅻ"]);
    }
  }

  #[test]
  fn qwen35_treats_marks_as_word_members_and_excludes_them_from_punctuation() {
    let text = "e\u{301}x!!\u{301}?";
    check(Pattern::Qwen2, text, &["e", "\u{301}x", "!!\u{301}?"]);
    check(Pattern::Qwen35, text, &["e\u{301}x", "!!", "\u{301}", "?"]);
    check(
      Pattern::Qwen35,
      "!\u{301}a \u{301}",
      &["!\u{301}a", " \u{301}"],
    );
  }
}
