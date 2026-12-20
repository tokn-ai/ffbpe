//! Explicitly opted-in model estimates. Keep them out of Pattern::ALL and
//! Pattern::recognize, which are reserved for verified split rules.

use std::sync::LazyLock;

use super::{O200K_PATTERN, PatternMapping};

pub(super) struct Rule {
  pub names: &'static [&'static str],
  family: &'static str,
  regex: fn() -> &'static str,
}

impl Rule {
  pub fn mapping(&self) -> PatternMapping {
    PatternMapping {
      family: self.family,
      regex: (self.regex)(),
      experimental: true,
    }
  }
}

pub(super) const RULES: &[Rule] = &[
  // https://github.com/openai/tiktoken/issues/608 compares counts only
  // for the original GPT-6 series. Later releases are extrapolations.
  Rule {
    names: &[
      "gpt-6-astra",
      "gpt-6-sol",
      "gpt-6-luna",
      "gpt-6.1-sol",
      "gpt-6.1-terra",
      "gpt-6.2-astra",
      "gpt-6.2-sol",
      "gpt-6.3-astra",
    ],
    family: "o200k",
    regex: || O200K_PATTERN,
  },
  // These versions share the character grouping step. Their normalization,
  // message handling, markers and vocabularies differ outside this stage.
  Rule {
    names: &[
      "claude-runs",
      "claude-3-opus-20240229",
      "claude-3-sonnet-20240229",
      "claude-3-haiku-20240307",
      "claude-3-5-sonnet-20240620",
      "claude-3-5-sonnet-20241022",
      "claude-3-5-haiku-20241022",
      "claude-3-7-sonnet-20250219",
      "claude-opus-4-20250514",
      "claude-sonnet-4-20250514",
      "claude-opus-4-1-20250805",
      "claude-haiku-4-5",
      "claude-sonnet-4-5",
      "claude-opus-4-5",
      "claude-sonnet-4-6",
      "claude-opus-4-6",
      "claude-opus-4-7",
      "claude-opus-4-8",
      "claude-opus-5",
      "claude-sonnet-5",
      "claude-opus-5-5",
      "claude-sonnet-5-5",
      "claude-haiku-5-5",
      "claude-fable-5",
      "claude-fable-5-1",
      "claude-fable-5-2",
      "claude-mythos-5",
      "claude-mythos-5-1",
      "claude-mythos-5-2",
    ],
    family: "claude-runs",
    regex: || &CLAUDE_RUNS,
  },
];

// Lossless approximation of ctok's _runs on the supplied text, before
// word/case markers and minimum-cost segmentation. No turn recognition,
// normalization or message framing. The measured ranges and exceptions are
// adapted from ctok (MIT, see LICENSE-CTOK).
// https://github.com/sanderland/ctok/blob/07b303129759284e2cc13369453b69aeb569a278/ctok/normalize.py
static CLAUDE_RUNS: LazyLock<String> = LazyLock::new(|| {
  let space = r"[\p{Z}\t\n\r\x0b\x0c]";
  let digit = r"[0-9\u0660-\u0669\u06f0-\u06f9]";
  let punct = r"[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e—»«•°„–−£§€…√→（№†└│།·─═█]";
  let ideographs = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7a3々〆〱-〵〻〼]";
  let symbols = r"[\u16ee-\u16f0\u2160-\u2188\u24b6-\u24e9\ua6e6-\ua6ef]";
  let astral = r"[\x{10000}-\x{10ffff}]";
  let word = format!(r"[[\p{{L}}[\p{{M}}&&\p{{Alphabetic}}]{symbols}]--[{ideographs}{astral}]]");

  // At the start of a word, unattached marks form a separate run. These
  // are BMP Alphabetic marks with nonzero canonical combining class
  // (Unicode 15.1), excluding U+0711 and U+0730..U+073F.
  let unattached = concat!(
    "[",
    r"\u0345\u0363-\u036f\u05b0-\u05bd\u05bf\u05c1-\u05c2\u05c4-\u05c5",
    r"\u05c7\u0610-\u061a\u064b-\u0657\u0659-\u065f\u0670\u06d6-\u06dc",
    r"\u06e1-\u06e4\u06e7-\u06e8\u06ed\u0816-\u0817\u081b-\u0823\u0825-\u0827",
    r"\u0829-\u082c\u08d4-\u08df\u08e3-\u08e9\u08f0-\u08ff\u0c55-\u0c56\u0e38-\u0e3a",
    r"\u0eb8-\u0eb9\u0f71-\u0f72\u0f74\u0f7a-\u0f7d\u0f80\u0f82-\u0f83",
    r"\u108d\u18a9\u1a17-\u1a18\u1abf-\u1ac0\u1acc-\u1ace\u1dd3-\u1df4",
    r"\u2de0-\u2dff\ua674-\ua67b\ua69e-\ua69f\uaab0\uaab2-\uaab4\uaab7-\uaab8",
    r"\uaabe\ufb1e",
    "]",
  );

  // Residual runs divide into symbols, numbers and everything else.
  // A variation selector stays with a preceding residual run of any kind.
  let selector = r"[\ufe00-\ufe0f]";
  let other_number = format!(r"[[\p{{Nd}}\p{{No}}]--[{digit}{astral}]]");
  let other_punct = format!(
    r"[[\p{{P}}\p{{S}}\p{{Cf}}\p{{Cn}}\p{{M}}]--[{punct}{word}{astral}{selector}\ud7a4-\ud7af[\u3001-\u303f&&[\p{{P}}\p{{M}}〄〒〓〠〶〷〾〿]]]]"
  );
  let remaining = format!(r"[^{word}{digit}{space}{punct}{other_number}{other_punct}]");
  format!(
    r"{space}+|{digit}+|{punct}+|{unattached}+|{word}+|{other_number}[{other_number}{selector}]*|{other_punct}[{other_punct}{selector}]*|{remaining}+"
  )
});

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{CLAUDE_LEGACY_PATTERN, Pattern};
  use fancy_regex::Regex;

  #[test]
  fn estimates_are_disjoint_from_verified_names() {
    let mut names = std::collections::HashSet::new();
    for (name, mapping) in PatternMapping::iter(true) {
      assert!(names.insert(name.to_ascii_lowercase()), "{name}");
      assert_eq!(
        PatternMapping::lookup(&name.to_ascii_uppercase(), true),
        Some(mapping)
      );
      let strict = PatternMapping::lookup(name, false);
      if mapping.experimental {
        assert_eq!(strict, None);
        assert_eq!(Pattern::from_name(name), None);
      } else {
        assert_eq!(strict, Some(mapping));
      }
      assert_eq!(
        PatternMapping::lookup(mapping.family, true).unwrap().regex,
        mapping.regex
      );
    }
    assert!(PatternMapping::iter(false).all(|(_, m)| !m.experimental));
    assert_eq!(
      PatternMapping::lookup("gpt-6.3-astra", true).unwrap().regex,
      O200K_PATTERN
    );
    for name in [
      "claude",
      "gpt-6.9-astra",
      "claude-opus-5-6",
      "other/gpt-6.3-astra",
    ] {
      assert_eq!(PatternMapping::lookup(name, true), None);
    }
    assert_eq!(
      Pattern::recognize(CLAUDE_LEGACY_PATTERN),
      Some(Pattern::Gpt2)
    );
    assert_eq!(Pattern::from_name("claude-legacy"), Some(Pattern::Gpt2));
    assert_eq!(Pattern::recognize(&CLAUDE_RUNS), None);
  }

  #[test]
  fn experimental_runs_preserve_every_byte() {
    let re = Regex::new(&CLAUDE_RUNS).unwrap();
    for (text, expected) in [
      ("", vec![]),
      (
        "It's中文abc1234",
        vec!["It", "'", "s", "中文", "abc", "1234"],
      ),
      ("a<=3  \nΣ", vec!["a", "<=", "3", "  \n", "Σ"]),
      ("あ한글。字？✨️3", vec!["あ", "한글。字", "？✨️", "3"]),
      ("1١۲３①️②🦀а", vec!["1١۲", "３①️②", "🦀", "а"]),
      ("بِ \u{650}ب", vec!["بِ", " ", "\u{650}", "ب"]),
      ("a\u{301}b\0\r", vec!["a", "\u{301}", "b", "\0", "\r"]),
      ("a\u{fe0f}？", vec!["a", "\u{fe0f}", "？"]),
    ] {
      let pieces: Vec<_> = re.find_iter(text).map(|m| m.unwrap().as_str()).collect();
      assert_eq!(pieces, expected);
      assert_eq!(pieces.concat(), text);
    }
    let scalars: String = (0..=char::MAX as u32).filter_map(char::from_u32).collect();
    let mut end = 0;
    for m in re.find_iter(&scalars) {
      let m = m.unwrap();
      assert_eq!(m.start(), end);
      assert!(m.end() > end);
      end = m.end();
    }
    assert_eq!(end, scalars.len());
  }
}
