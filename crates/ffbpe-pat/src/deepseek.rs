use super::{
  ascii,
  common::{
    char_at, is_decimal, is_letter, is_mark, is_number, is_punctuation_or_symbol, is_whitespace,
    right_group_end, scan_limited_numbers, scan_while,
  },
};

// DeepSeek and ERNIE share the Han/kana and final isolated splits. Their
// number rules differ. Confine the final split to each number, Han/kana or
// remaining span. The negative lookaheads preserve *unmatched* runs, leaving
// their last character for a word prefix when possible. A number or Han/kana
// boundary acts like end of input for the whitespace lookahead.
macro_rules! isolated_pattern {
  ($numbers:literal) => {
    concat!(
      $numbers, "|",
      r"[\p{C}&&[一-龥\u3040-\u30ff]]?[\p{L}\p{M}&&[一-龥\u3040-\u30ff]]+|",
      r"[\p{P}\p{S}&&[一-龥\u3040-\u30ff]]+|",
      r"[\p{C}&&[一-龥\u3040-\u30ff]]+(?![\p{L}\p{M}&&[一-龥\u3040-\u30ff]])|",
      r"[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e][A-Za-z]+|",
      r"[^\r\n\p{L}\p{P}\p{S}\p{N}一-龥\u3040-\u30ff]?[\p{L}\p{M}&&[^一-龥\u3040-\u30ff]]+|",
      r" ?[\p{P}\p{S}&&[^一-龥\u3040-\u30ff]]+[\r\n]*|",
      r"\s*[\r\n]+|\s+(?![^\s\p{N}一-龥\u3040-\u30ff])|\s+|",
      r"[^\s\p{N}\p{L}\p{M}\p{P}\p{S}一-龥\u3040-\u30ff]+(?![\p{L}\p{M}&&[^一-龥\u3040-\u30ff]])",
    )
  };
}

// https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/tokenizer.json
pub(super) const PATTERN: &str = isolated_pattern!(r"\p{N}{1,3}");

// https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/tokenizer.json
// Digits(false) isolates all numbers. Only decimal digits undergo the
// right-aligned 510-digit split followed by right-aligned triples. Since 510
// is divisible by 3, only the first triple can be short. Check its alignment
// once at the start of each decimal run and keep intervening Nl/No runs whole.
pub(super) const ERNIE55_PATTERN: &str = isolated_pattern!(
  r"(?<!\p{Nd})\p{Nd}{1,2}(?=(?:\p{Nd}{3})+(?!\p{Nd}))|\p{Nd}{1,3}|[\p{Nl}\p{No}]+"
);

fn is_han_kana(ch: char) -> bool {
  // These are literal ranges in the tokenizer, not Unicode script classes.
  matches!(ch, '一'..='龥' | '\u{3040}'..='\u{30ff}')
}

fn is_word(ch: char) -> bool {
  is_letter(ch) || is_mark(ch)
}

pub(super) fn pretoken_end(text: &str, start: usize) -> usize {
  let first = char_at(text, start);
  if is_number(first) {
    return scan_limited_numbers(text, start);
  }
  non_number_end(text, start, first)
}

pub(super) fn ernie55_end(text: &str, start: usize) -> usize {
  let first = char_at(text, start);
  if !is_number(first) {
    return non_number_end(text, start, first);
  }
  if is_decimal(first) {
    return right_group_end(text, start, is_decimal);
  }
  scan_while(text, start + first.len_utf8(), |ch| {
    is_number(ch) && !is_decimal(ch)
  })
}

fn non_number_end(text: &str, start: usize, first: char) -> usize {
  let after = start + first.len_utf8();
  if first.is_ascii() && !matches!(first, '\r' | '\n') {
    let end = ascii::scan_letters(text.as_bytes(), after);
    if end > after || first.is_ascii_alphabetic() {
      // The punctuation-prefixed rule is strictly ASCII. Ordinary words may
      // continue into non-Han/kana letters and marks after the ASCII run.
      if first.is_ascii_punctuation() || end == text.len() || text.as_bytes()[end].is_ascii() {
        return end;
      }
      return scan_while(text, end, |ch| !is_han_kana(ch) && is_word(ch));
    }
  }

  let han_kana = is_han_kana(first);
  let punctuation = is_punctuation_or_symbol(first);
  if !punctuation && !matches!(first, '\r' | '\n') {
    // A mark may itself belong to the word or serve as its optional prefix.
    let end = scan_while(text, after, |ch| is_han_kana(ch) == han_kana && is_word(ch));
    if end > after || is_word(first) {
      return end;
    }
  }

  if punctuation || first == ' ' {
    let end = scan_while(text, after, |ch| {
      is_han_kana(ch) == han_kana && is_punctuation_or_symbol(ch)
    });
    if punctuation || end > after {
      // A kana punctuation mark is isolated from any following CR/LF.
      return if han_kana {
        end
      } else {
        scan_while(text, end, |ch| matches!(ch, '\r' | '\n'))
      };
    }
  }

  gap_end(text, start, han_kana, is_whitespace(first))
}

// The last split preserves unmatched runs (e.g. control characters) as well
// as whitespace. Both can leave a final scalar for the following token.
fn gap_end(text: &str, start: usize, han_kana: bool, whitespace: bool) -> usize {
  let mut end = start;
  let mut last = start;
  let mut newline_end = None;
  for (offset, ch) in text[start..].char_indices() {
    if is_number(ch) || is_han_kana(ch) != han_kana {
      break;
    }
    if is_whitespace(ch) != whitespace || is_word(ch) || is_punctuation_or_symbol(ch) {
      if last > start && (whitespace || is_word(ch)) {
        end = last;
      }
      break;
    }
    last = start + offset;
    end = last + ch.len_utf8();
    if matches!(ch, '\r' | '\n') {
      newline_end = Some(end);
    }
  }
  newline_end.unwrap_or(end)
}

#[cfg(test)]
mod tests {
  use fancy_regex::Regex;

  use super::*;

  fn isolate<'a>(parts: Vec<&'a str>, regex: &Regex) -> Vec<&'a str> {
    let mut out = Vec::new();
    for part in parts {
      let mut start = 0;
      for found in regex.find_iter(part) {
        let found = found.unwrap();
        if found.start() > start {
          out.push(&part[start..found.start()]);
        }
        out.push(found.as_str());
        start = found.end();
      }
      if start < part.len() {
        out.push(&part[start..]);
      }
    }
    out
  }

  const HAN_KANA: &str = r"[一-龥\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+";
  const FINAL_SPLIT: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
  );

  fn assert_splits(text: &str, stages: &[Regex], fused: &Regex, scan: fn(&str, usize) -> usize) {
    let expected = stages.iter().fold(vec![text], isolate);
    let mut actual = Vec::new();
    let mut start = 0;
    while start < text.len() {
      let end = scan(text, start);
      assert!(end > start);
      actual.push(&text[start..end]);
      start = end;
    }
    assert_eq!(actual, expected, "scanner on {text:?}");
    let matches = fused
      .find_iter(text)
      .map(|m| m.unwrap().as_str())
      .collect::<Vec<_>>();
    assert_eq!(matches, expected, "PAT on {text:?}");
  }

  #[test]
  fn ernie_matches_digits_and_five_isolated_splits() {
    let stages = [
      r"\p{N}+", // Digits(individual_digits=false)
      r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}",
      // Oniguruma reads {3}+ as a repetition of triples. In fancy-regex
      // the same syntax makes the fixed-width quantifier possessive.
      r"\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z)",
      r"\A\p{Nd}{3}|\G\p{Nd}{3}",
      HAN_KANA,
      FINAL_SPLIT,
    ]
    .map(|pat| Regex::new(pat).unwrap());
    let fused = Regex::new(ERNIE55_PATTERN).unwrap();
    let check = |text: &str| assert_splits(text, &stages, &fused, ernie55_end);
    for text in [
      "",
      "1234567 01020304/１２３４５",
      " alphabetΔeta cafe\u{301} #alphabetΔeta asciiかな\r\nword",
      "a½①²ⅢⅣ12３۴〇②00001ⅢⅣb",
      "  ②②②②  \t0012345中\u{3040}かな・カナ\r\n",
      "\0\0\u{200d}a\x0012345\0\u{200d}\u{200d}👩‍💻\u{e000}\u{e000}",
      " \n  \u{2003}１２\u{301}#ABCδ字\u{3099}\u{3097}𠀀",
    ] {
      check(text);
    }
    for n in [509, 510, 511, 512, 513, 1019, 1020, 1021] {
      let digits = "1１٣𝟘".chars().cycle().take(n).collect::<String>();
      check(&format!("a²{digits}Ⅳ{digits}中"));
    }
  }

  #[test]
  fn matches_three_isolated_splits_including_unmatched_spans() {
    let stages = [r"\p{N}{1,3}", HAN_KANA, FINAL_SPLIT].map(|pat| Regex::new(pat).unwrap());
    let fused = Regex::new(PATTERN).unwrap();
    let check = |text: &str| assert_splits(text, &stages, &fused, pretoken_end);
    for text in [
      "",
      "_parseHTTPΔ \t#Word变量12345かな・カナ\r\n",
      " alphabetΔeta cafe\u{301} #alphabetΔeta asciiかな\r\nword",
      "  ①②③Ⅳ   一二三  １２３４\r\n \t中文",
      "a龥龦𠀀中\u{301}b\u{3099}・゛゜\n゠!!\r\n",
      "\u{3040}\u{3097}\u{3098}字\u{3097}\u{3098}\u{3099}x",
      "\0\0\u{200d}a\0\t\u{200d}\u{200d}👩‍💻\u{e000}\u{e000}",
    ] {
      check(text);
    }

    // Cross all boundaries of the two preliminary splits and final classes.
    let alphabet = [
      ' ', '\n', '\0', 'a', '1', '!', '一', '・', '\u{301}', '\u{3040}',
    ];
    for a in alphabet {
      for b in alphabet {
        for c in alphabet {
          check(&String::from_iter([a, b, c]));
        }
      }
    }
  }
}
