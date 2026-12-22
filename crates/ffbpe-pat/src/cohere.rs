use super::{
  common::{char_at, is_decimal, is_number, is_whitespace, right_group_end, scan_while},
  o200k,
};

// Command A+ and North Mini Code isolate decimal triplets from the right
// with \d{1,3}(?=(?:\d{3})*\b), then apply o200k to each resulting piece.
// https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/blob/5fb6fde5fd12ff89356aae552e11883bc49f069b/tokenizer.json
// In the fused expression, an isolated run stops the ordinary number
// alternative and acts like end of input for the whitespace lookahead.
pub(super) const PATTERN: &str = concat!(
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
  r"\d{1,3}(?=(?:\d{3})*+(?![\p{Alphabetic}\p{M}\p{Nd}\p{Pc}²³¹¼½¾]))|",
  r"(?:(?!\d++(?![\p{Alphabetic}\p{M}\p{Nd}\p{Pc}²³¹¼½¾]))\p{N}){1,3}|",
  r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|",
  r"\s+(?:(?!\S)|(?=\d++(?![\p{Alphabetic}\p{M}\p{Nd}\p{Pc}²³¹¼½¾])))|\s+",
);

// Hugging Face Tokenizers uses Oniguruma's word boundary. Its word class
// excludes the two join controls and includes six Latin-1 numeric symbols
// that differ from regex-syntax's Unicode word class.
fn is_word(ch: char) -> bool {
  match ch {
    '\u{200c}' | '\u{200d}' => false,
    '²' | '³' | '¹' | '¼' | '½' | '¾' => true,
    _ => regex_syntax::is_word_character(ch),
  }
}

fn isolated_decimal_run(text: &str, start: usize) -> bool {
  let end = scan_while(text, start, is_decimal);
  end > start && (end == text.len() || !is_word(char_at(text, end)))
}

fn number_end(text: &str, start: usize) -> usize {
  let mut end = start;
  let mut previous_decimal = text[..start].chars().next_back().is_some_and(is_decimal);
  for ch in text[start..].chars().take(3) {
    if !is_number(ch) {
      break;
    }
    // Only inspect the full run at its beginning. After the first isolated
    // group, the remaining decimals are always a multiple of three.
    let decimal = is_decimal(ch);
    if decimal && !previous_decimal && isolated_decimal_run(text, end) {
      if end > start {
        break;
      }
      return right_group_end(text, start, is_decimal);
    }
    previous_decimal = decimal;
    end += ch.len_utf8();
  }
  end
}

pub(super) fn pretoken_end(text: &str, start: usize) -> usize {
  let first = char_at(text, start);
  if is_number(first) {
    return number_end(text, start);
  }

  let end = o200k::pretoken_end(text, start);
  // Before an isolated run, keep the final whitespace scalar with the
  // preceding spaces. The newline alternative still takes priority.
  if end < text.len()
    && is_whitespace(first)
    && !matches!(text.as_bytes()[end - 1], b'\r' | b'\n')
    && text[..end].chars().next_back().is_some_and(is_whitespace)
  {
    let last = char_at(text, end);
    let after = end + last.len_utf8();
    if is_whitespace(last) && isolated_decimal_run(text, after) {
      return after;
    }
  }
  end
}

#[cfg(test)]
mod tests {
  use fancy_regex::Regex;

  use super::*;
  use crate::Pattern;

  #[test]
  fn matches_two_isolated_splits() {
    let triplets =
      Regex::new(r"\d{1,3}(?=(?:\d{3})*(?![\p{Alphabetic}\p{M}\p{Nd}\p{Pc}²³¹¼½¾]))").unwrap();
    let words = Regex::new(o200k::PATTERN).unwrap();
    let fused = Regex::new(PATTERN).unwrap();
    let check = |text: &str| {
      let mut expected = Vec::new();
      let mut start = 0;
      for found in triplets.find_iter(text) {
        let found = found.unwrap();
        for part in [&text[start..found.start()], found.as_str()] {
          expected.extend(words.find_iter(part).map(|m| m.unwrap().as_str()));
        }
        start = found.end();
      }
      expected.extend(words.find_iter(&text[start..]).map(|m| m.unwrap().as_str()));
      let actual = Pattern::CommandAPlus.split(text).collect::<Vec<_>>();
      assert_eq!(actual, expected, "scanner on {text:?}");
      let matches = fused
        .find_iter(text)
        .map(|m| m.unwrap().as_str())
        .collect::<Vec<_>>();
      assert_eq!(matches, expected, "fused PAT on {text:?}");
    };
    for text in [
      "",
      "It's1234567890!  12345A 1234_a",
      "a \t1234\t\t45678.  １２３４!!",
      "A\r\n \t ١٢٣٤\n 1234一",
      " 12345①123²1234a  Ⅻ123Ⅻ  ①2345",
      " ABC 12345 ! 12345 \u{301} 12345",
    ] {
      check(text);
    }
    for len in 1..=12 {
      for suffix in ["", "a", "_", "²", "①", "Ⅻ", "Ⓐ", "\u{301}", "\u{200d}", "!"] {
        check(&format!("x  \r\n \u{2003}{}{suffix}", "４".repeat(len)));
        check(&format!("①{}①4567{suffix}", "1".repeat(len)));
      }
    }
  }

  #[test]
  fn respects_oniguruma_boundaries_and_whitespace() {
    for (text, expected) in [
      ("x   1234", vec!["x", "   ", "1", "234"]),
      ("x   1234a", vec!["x", "  ", " ", "123", "4", "a"]),
      ("x\n  1234", vec!["x", "\n", "  ", "1", "234"]),
      ("1①1234", vec!["1", "①", "1", "234"]),
      ("1①1234a", vec!["1", "①12", "34", "a"]),
      ("1234²", vec!["123", "4²"]),
      ("1234\u{200d}", vec!["1", "234", "\u{200d}"]),
    ] {
      assert_eq!(
        Pattern::CommandAPlus.split(text).collect::<Vec<_>>(),
        expected
      );
    }
  }
}
