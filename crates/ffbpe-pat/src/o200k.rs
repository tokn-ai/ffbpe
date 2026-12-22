use super::{
  Pattern, ascii,
  common::{
    CaseClass, ClassTable, case_insensitive_contraction_end, char_at, is_han, is_letter, is_mark,
    is_number, is_other, is_whitespace, next_boundary, right_group_end, scan_limited_numbers,
    scan_while, scan_whitespace_with_newlines,
  },
};

// The case-state scan is adapted from GigaToken's o200k_family.rs.
// See LICENSE-GIGATOKEN and README.md for attribution.

struct WordEnd {
  end: usize,
  branch_one: bool,
}

pub(super) const PATTERN: &str = concat!(
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
  "|",
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
  "|",
  r"\p{N}{1,3}",
  "|",
  r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
  "|",
  r"\s*[\r\n]+",
  "|",
  r"\s+(?!\S)",
  "|",
  r"\s+",
);

macro_rules! tekken_pattern {
  ($number:literal) => {
    concat!(
      r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
      r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
      $number,
      r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )
  };
}

pub(super) const TEKKEN_PATTERN: &str = tekken_pattern!(r"\p{N}");
// Mistral Large 4 and NemoChonk use Tekken v15's right-aligned triples.
pub(super) const TEKKEN_V15_PATTERN: &str =
  tekken_pattern!(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}");

pub(super) const KIMI_K2_PATTERN: &str = concat!(
  r"[\p{Han}]+|",
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
  r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

pub(super) fn pretoken_end(text: &str, start: usize) -> usize {
  scan(Pattern::O200k, text, start)
}

pub(super) fn tekken_end(text: &str, start: usize) -> usize {
  scan(Pattern::Tekken, text, start)
}

pub(super) fn tekken_v15_end(text: &str, start: usize) -> usize {
  scan(Pattern::TekkenV15, text, start)
}

pub(super) fn kimi_k2_end(text: &str, start: usize) -> usize {
  scan(Pattern::KimiK2, text, start)
}

#[inline(always)]
fn scan(pattern: Pattern, text: &str, start: usize) -> usize {
  let kimi = pattern == Pattern::KimiK2;
  let first = char_at(text, start);
  // Han takes priority only at the start of a match. A Han number or
  // symbol can still continue an earlier numeric or punctuation match.
  if kimi && is_han(first) {
    return scan_while(text, start + first.len_utf8(), is_han);
  }
  let word = if kimi {
    word_end::<true>(text, start, first)
  } else {
    word_end::<false>(text, start, first)
  };
  if let Some(end) = word {
    return if matches!(pattern, Pattern::Tekken | Pattern::TekkenV15) {
      end
    } else {
      with_optional_contraction(text, end)
    };
  }

  if is_number(first) {
    return match pattern {
      Pattern::Tekken => start + first.len_utf8(),
      Pattern::TekkenV15 => right_group_end(text, start, is_number),
      _ => scan_limited_numbers(text, start),
    };
  }
  if let Some(end) = punctuation_end(text, start, !kimi) {
    return end;
  }
  if is_whitespace(first) {
    return scan_whitespace_with_newlines(text, start, false);
  }
  next_boundary(text, start)
}

fn word_end<const KIMI: bool>(text: &str, start: usize, first: char) -> Option<usize> {
  if !matches!(first, '\r' | '\n') && !is_letter(first) && !is_number(first) {
    let word_start = start + first.len_utf8();
    // Marks can be the optional prefix OR a word member. Branch one without
    // a prefix wins over branch two with one: "\u{301}ABC" -> mark | ABC.
    let prefix_is_mark = is_mark(first);
    if let Some(word) = scan_case_word::<KIMI>(text, word_start)
      && (word.branch_one || !prefix_is_mark)
    {
      return Some(word.end);
    }
    return prefix_is_mark.then_some(word_start);
  }
  scan_case_word::<KIMI>(text, start).map(|word| word.end)
}

fn scan_case_word<const KIMI: bool>(text: &str, start: usize) -> Option<WordEnd> {
  let bytes = text.as_bytes();
  let mut classes = None;
  let mut pos = start;
  let mut lower_phase = false;
  let mut last_shared_end = None;
  while pos < bytes.len() {
    let byte = bytes[pos];
    if byte.is_ascii_lowercase() {
      lower_phase = true;
      pos = ascii::scan_lowercase(bytes, pos + 1);
    } else if byte.is_ascii_uppercase() {
      if lower_phase {
        break;
      }
      pos = ascii::scan_uppercase(bytes, pos + 1);
    } else if byte.is_ascii() {
      break;
    } else {
      let classes = *classes.get_or_insert_with(ClassTable::get);
      let (class, width) = classes.case_class_at::<KIMI>(text, pos);
      match class {
        CaseClass::Upper if lower_phase => break,
        CaseClass::Upper => {}
        CaseClass::Lower => lower_phase = true,
        CaseClass::Shared => {
          if !lower_phase {
            last_shared_end = Some(pos + width);
          }
        }
        CaseClass::Other => break,
      }
      pos += width;
    }
  }
  if pos == start {
    return None;
  }
  // Before a strict lowercase letter, branch one can give its final shared
  // scalar back to the required lower/shared group. Remember that boundary
  // during the forward scan instead of searching backwards and rescanning.
  Some(WordEnd {
    end: if lower_phase {
      pos
    } else {
      last_shared_end.unwrap_or(pos)
    },
    branch_one: lower_phase || last_shared_end.is_some(),
  })
}

fn with_optional_contraction(text: &str, end: usize) -> usize {
  if end < text.len() {
    case_insensitive_contraction_end(text, end).unwrap_or(end)
  } else {
    end
  }
}

fn punctuation_end(text: &str, start: usize, slash_tail: bool) -> Option<usize> {
  let word_start = if text.as_bytes()[start] == b' ' {
    start + 1
  } else {
    start
  };
  if word_start >= text.len() || !is_other(char_at(text, word_start)) {
    return None;
  }
  let punctuation_end = scan_while(text, word_start, is_other);
  Some(scan_while(text, punctuation_end, |ch| {
    matches!(ch, '\r' | '\n') || (slash_tail && ch == '/')
  }))
}
