//! Zero-copy scanners for common tokenizer PAT expressions.
//!
//! This crate specializes a fixed set of well-known pretokenizer patterns. It
//! does not compile arbitrary regular expressions; callers should retain their
//! regex fallback for patterns that [`Pattern::recognize`] does not identify.

mod ascii;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2;
mod cl100k;
mod cohere;
mod common;
mod deepseek;
mod experimental;
mod gpt2;
mod names;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod neon;
mod o200k;
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
mod simd;

use std::{iter::FusedIterator, ops::Range};

pub use names::PatternMapping;

/// Original GPT-2 pretokenizer pattern.
pub const GPT2_PATTERN: &str = gpt2::PATTERN;
/// Legacy spelling of the GPT-2 pattern with equivalent matching semantics.
pub const GPT2_LEGACY_PATTERN: &str = gpt2::LEGACY_PATTERN;
/// Original pre-Claude-3 expression, applied after NFKC normalization.
pub const CLAUDE_LEGACY_PATTERN: &str = gpt2::CLAUDE_LEGACY_PATTERN;
/// Canonical tiktoken GPT-2/r50k/p50k pretokenizer pattern.
pub const R50K_PATTERN: &str = gpt2::R50K_PATTERN;
/// Canonical tiktoken cl100k pretokenizer pattern.
pub const CL100K_PATTERN: &str = cl100k::PATTERN;
/// Canonical tiktoken o200k pretokenizer pattern.
pub const O200K_PATTERN: &str = o200k::PATTERN;
/// Meta Llama 3 and GLM-5.
pub const LLAMA3_PATTERN: &str = cl100k::LLAMA3_PATTERN;
/// Qwen2 through Qwen3, with individual numbers.
pub const QWEN2_PATTERN: &str = cl100k::QWEN2_PATTERN;
/// Qwen3.5 through Qwen4, with combining marks in words.
pub const QWEN35_PATTERN: &str = cl100k::QWEN35_PATTERN;
/// InclusionAI Ling and Ring.
pub const LING_PATTERN: &str = cl100k::LING_PATTERN;
/// MiniCPM5's number split followed by its word split.
pub const MINICPM5_PATTERN: &str = cl100k::MINICPM5_PATTERN;
/// Mistral Tekken and Nemotron 3.
pub const TEKKEN_PATTERN: &str = o200k::TEKKEN_PATTERN;
/// Mistral Large 4 and NemoChonk, with right-aligned groups of numbers.
pub const TEKKEN_V15_PATTERN: &str = o200k::TEKKEN_V15_PATTERN;
/// Moonshot Kimi K2 and K3, with a leading Han alternative.
pub const KIMI_K2_PATTERN: &str = o200k::KIMI_K2_PATTERN;
/// Fused equivalent of DeepSeek V3's three isolated splits.
pub const DEEPSEEK_V3_PATTERN: &str = deepseek::PATTERN;
/// Baidu ERNIE 5.5's ordered number, script and word splits.
pub const ERNIE55_PATTERN: &str = deepseek::ERNIE55_PATTERN;
/// Cohere Command A+ and North Mini Code.
pub const COMMAND_A_PLUS_PATTERN: &str = cohere::PATTERN;
/// Literal space merged with the previous span, applied after normalization.
pub const SPACE_SUFFIX_PATTERN: &str = r"[^ ]+ ?| ";

/// A supported tokenizer pretokenization pattern family.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum Pattern {
  Gpt2,
  R50k,
  Cl100k,
  O200k,
  Llama3,
  Qwen2,
  Qwen35,
  Tekken,
  KimiK2,
  DeepSeekV3,
  TekkenV15,
  CommandAPlus,
  Ernie55,
  MiniCpm5,
  Ling,
  SpaceSuffix,
}

impl Pattern {
  /// All currently supported canonical pattern families.
  pub const ALL: [Self; 16] = [
    Self::Gpt2,
    Self::R50k,
    Self::Cl100k,
    Self::O200k,
    Self::Llama3,
    Self::Qwen2,
    Self::Qwen35,
    Self::Tekken,
    Self::KimiK2,
    Self::DeepSeekV3,
    Self::TekkenV15,
    Self::CommandAPlus,
    Self::Ernie55,
    Self::MiniCpm5,
    Self::Ling,
    Self::SpaceSuffix,
  ];

  /// Identify an exact known PAT expression.
  pub fn recognize(regex: &str) -> Option<Self> {
    match regex {
      gpt2::PATTERN | gpt2::LEGACY_PATTERN | CLAUDE_LEGACY_PATTERN => Some(Self::Gpt2),
      gpt2::R50K_PATTERN => Some(Self::R50k),
      cl100k::PATTERN => Some(Self::Cl100k),
      o200k::PATTERN => Some(Self::O200k),
      LLAMA3_PATTERN => Some(Self::Llama3),
      QWEN2_PATTERN => Some(Self::Qwen2),
      QWEN35_PATTERN => Some(Self::Qwen35),
      TEKKEN_PATTERN => Some(Self::Tekken),
      KIMI_K2_PATTERN => Some(Self::KimiK2),
      DEEPSEEK_V3_PATTERN => Some(Self::DeepSeekV3),
      TEKKEN_V15_PATTERN => Some(Self::TekkenV15),
      COMMAND_A_PLUS_PATTERN => Some(Self::CommandAPlus),
      ERNIE55_PATTERN => Some(Self::Ernie55),
      MINICPM5_PATTERN => Some(Self::MiniCpm5),
      LING_PATTERN => Some(Self::Ling),
      SPACE_SUFFIX_PATTERN => Some(Self::SpaceSuffix),
      _ => None,
    }
  }

  /// Return the canonical regex spelling for this pattern family.
  pub const fn regex(self) -> &'static str {
    match self {
      Self::Gpt2 => GPT2_PATTERN,
      Self::R50k => R50K_PATTERN,
      Self::Cl100k => CL100K_PATTERN,
      Self::O200k => O200K_PATTERN,
      Self::Llama3 => LLAMA3_PATTERN,
      Self::Qwen2 => QWEN2_PATTERN,
      Self::Qwen35 => QWEN35_PATTERN,
      Self::Tekken => TEKKEN_PATTERN,
      Self::KimiK2 => KIMI_K2_PATTERN,
      Self::DeepSeekV3 => DEEPSEEK_V3_PATTERN,
      Self::TekkenV15 => TEKKEN_V15_PATTERN,
      Self::CommandAPlus => COMMAND_A_PLUS_PATTERN,
      Self::Ernie55 => ERNIE55_PATTERN,
      Self::MiniCpm5 => MINICPM5_PATTERN,
      Self::Ling => LING_PATTERN,
      Self::SpaceSuffix => SPACE_SUFFIX_PATTERN,
    }
  }

  /// Iterate over the byte ranges of pretokens in `text`.
  pub fn offsets(self, text: &str) -> Offsets<'_> {
    Offsets {
      pattern: self,
      text,
      start: 0,
      #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
      simd: simd::BoundaryState::for_text(text.as_bytes(), self.simd_scheme()),
    }
  }

  /// Iterate over borrowed pretokens in `text`.
  pub fn split(self, text: &str) -> Split<'_> {
    Split {
      text,
      offsets: self.offsets(text),
    }
  }

  /// Visit pretokens using SIMD boundary batches when the input is eligible.
  ///
  /// The caller observes the same ordered, fallible callback contract as
  /// [`Self::split`]. Inputs that cannot use SIMD retain scalar scanning.
  #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
  #[doc(hidden)]
  pub fn try_for_each_simd<'a, E>(
    self,
    text: &'a str,
    emit: &mut impl FnMut(&'a str) -> Result<(), E>,
  ) -> Result<(), E> {
    let bytes = text.as_bytes();
    let mut simd = simd::BoundaryState::for_text(bytes, self.simd_scheme());
    if !simd.is_enabled() {
      let mut start = 0;
      while start < text.len() {
        let end = self.pretoken_end(text, start);
        debug_assert!(end > start);
        debug_assert!(text.is_char_boundary(end));
        emit(&text[start..end])?;
        start = end;
      }
      return Ok(());
    }

    let mut ends = [0; simd::MAX_TRUSTED_ENDS];
    let mut start = 0;
    while start < text.len() {
      let end_count = simd.fill_trusted_ends(bytes, start, &mut ends);
      if end_count == 0 {
        let end = self.pretoken_end(text, start);
        debug_assert!(end > start);
        debug_assert!(text.is_char_boundary(end));
        emit(&text[start..end])?;
        start = end;
        continue;
      }

      for end in ends[..end_count].iter().copied() {
        debug_assert!(end > start);
        debug_assert!(text.is_char_boundary(end));
        emit(&text[start..end])?;
        start = end;
      }
    }
    Ok(())
  }

  #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
  fn simd_scheme(self) -> Option<simd::SimdScheme> {
    use simd::SimdScheme;
    match self {
      Self::Gpt2 | Self::R50k => Some(SimdScheme::Gpt2),
      Self::Cl100k | Self::Llama3 => Some(SimdScheme::Cl100k),
      Self::Qwen2 | Self::Qwen35 | Self::Ling => Some(SimdScheme::Qwen),
      Self::O200k => Some(SimdScheme::O200k),
      Self::Tekken => Some(SimdScheme::Tekken),
      Self::KimiK2 => Some(SimdScheme::KimiK2),
      Self::DeepSeekV3
      | Self::TekkenV15
      | Self::CommandAPlus
      | Self::Ernie55
      | Self::MiniCpm5
      | Self::SpaceSuffix => None,
    }
  }

  fn pretoken_end(self, text: &str, start: usize) -> usize {
    match self {
      Self::Gpt2 | Self::R50k => gpt2::pretoken_end(text, start),
      Self::Cl100k => cl100k::pretoken_end(text, start),
      Self::O200k => o200k::pretoken_end(text, start),
      Self::Llama3 => cl100k::llama3_end(text, start),
      Self::Qwen2 | Self::Ling => cl100k::qwen2_end(text, start),
      Self::Qwen35 => cl100k::qwen35_end(text, start),
      Self::Tekken => o200k::tekken_end(text, start),
      Self::KimiK2 => o200k::kimi_k2_end(text, start),
      Self::DeepSeekV3 => deepseek::pretoken_end(text, start),
      Self::TekkenV15 => o200k::tekken_v15_end(text, start),
      Self::CommandAPlus => cohere::pretoken_end(text, start),
      Self::Ernie55 => deepseek::ernie55_end(text, start),
      Self::MiniCpm5 => cl100k::minicpm5_end(text, start),
      Self::SpaceSuffix => text[start..]
        .find(' ')
        .map_or(text.len(), |i| start + i + 1),
    }
  }
}

/// Byte ranges produced by a known [`Pattern`].
#[derive(Clone, Debug)]
pub struct Offsets<'a> {
  pattern: Pattern,
  text: &'a str,
  start: usize,
  #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
  simd: simd::BoundaryState,
}

impl Iterator for Offsets<'_> {
  type Item = Range<usize>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.start == self.text.len() {
      return None;
    }
    let start = self.start;
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    let end = if self.simd.is_enabled() {
      self
        .simd
        .next_end(self.text.as_bytes(), start)
        .unwrap_or_else(|| self.pattern.pretoken_end(self.text, start))
    } else {
      self.pattern.pretoken_end(self.text, start)
    };
    #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    let end = self.pattern.pretoken_end(self.text, start);
    debug_assert!(end > start);
    debug_assert!(self.text.is_char_boundary(end));
    self.start = end;
    Some(start..end)
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let remaining = self.text.len() - self.start;
    (usize::from(remaining > 0), Some(remaining))
  }
}

impl FusedIterator for Offsets<'_> {}

/// Borrowed pretokens produced by a known [`Pattern`].
#[derive(Clone, Debug)]
pub struct Split<'a> {
  text: &'a str,
  offsets: Offsets<'a>,
}

impl<'a> Iterator for Split<'a> {
  type Item = &'a str;

  fn next(&mut self) -> Option<Self::Item> {
    self.offsets.next().map(|range| &self.text[range])
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    self.offsets.size_hint()
  }
}

impl FusedIterator for Split<'_> {}

#[cfg(test)]
mod tests {
  use fancy_regex::Regex;

  use super::*;

  fn assert_regex_parity(pattern: Pattern, text: &str) {
    assert_regex_string_parity(pattern, pattern.regex(), text);
  }

  fn assert_regex_string_parity(pattern: Pattern, regex: &str, text: &str) {
    let regex = Regex::new(regex).unwrap();
    assert_compiled_regex_parity(pattern, &regex, text);
  }

  fn assert_compiled_regex_parity(pattern: Pattern, regex: &Regex, text: &str) {
    let expected = regex
      .find_iter(text)
      .map(|found| found.unwrap().as_str())
      .collect::<Vec<_>>();
    let actual = pattern.split(text).collect::<Vec<_>>();
    assert_eq!(actual, expected, "pattern={pattern:?}, text={text:?}");

    let offsets = pattern.offsets(text).collect::<Vec<_>>();
    assert_eq!(
      offsets
        .iter()
        .map(|range| &text[range.clone()])
        .collect::<Vec<_>>(),
      actual,
    );
  }

  #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
  #[test]
  fn simd_callback_matches_regex_and_stops_at_each_error() {
    let texts = [
      "Hello, world! It's 2026. ".repeat(16),
      "你好，世界！Now是2024年。 ".repeat(16),
      "parseHTTPResponse camelCase can'ts !\r\n// \t".repeat(16),
      format!("{}'ll {}", "a".repeat(59), "!word ".repeat(32)),
      format!("{}你好{}", "a".repeat(64), "?B ".repeat(32)),
      "a!b?c,d.e/f ".repeat(64),
      format!("start\n{}\nword 1234567", " ".repeat(100)),
      format!("start\r\n{}", " ".repeat(100)),
      "camelCase x'll'd 123456 ?\n//test  ".repeat(12),
    ];
    for pattern in Pattern::ALL {
      let regex = Regex::new(pattern.regex()).unwrap();
      for text in &texts {
        let expected = regex
          .find_iter(text)
          .map(|found| found.unwrap().as_str())
          .collect::<Vec<_>>();
        let mut actual = Vec::new();
        pattern
          .try_for_each_simd(text, &mut |token| {
            actual.push(token);
            Ok::<_, usize>(())
          })
          .unwrap();
        assert_eq!(actual, expected, "pattern={pattern:?}, text={text:?}");

        for stop_at in 1..=expected.len() {
          let mut actual = Vec::new();
          let result = pattern.try_for_each_simd(text, &mut |token| {
            actual.push(token);
            if actual.len() == stop_at {
              Err(stop_at)
            } else {
              Ok(())
            }
          });
          assert_eq!(result, Err(stop_at));
          assert_eq!(actual.len(), stop_at);
          assert_eq!(&actual[..actual.len() - 1], &expected[..stop_at - 1]);
          assert_eq!(actual.last(), expected.get(stop_at - 1));
        }
      }
    }
  }

  #[test]
  fn recognizes_only_exact_supported_patterns() {
    let mut seen = std::collections::HashSet::new();
    for pattern in Pattern::ALL {
      assert_eq!(Pattern::recognize(pattern.regex()), Some(pattern));
      for name in pattern.names() {
        assert!(
          seen.insert(name.to_ascii_lowercase()),
          "duplicate alias: {name}"
        );
        assert_eq!(Pattern::from_name(name), Some(pattern), "{name}");
      }
    }
    assert_eq!(Pattern::recognize(GPT2_LEGACY_PATTERN), Some(Pattern::Gpt2),);
    assert_eq!(Pattern::recognize(r"\p{L}+"), None);
    assert_eq!(Pattern::recognize("qwen3"), None);
  }

  #[test]
  fn model_aliases_select_boundaries_without_guessing_by_prefix() {
    for (name, expected) in [
      ("GPT-5", Pattern::O200k),
      ("gpt-oss-120b", Pattern::O200k),
      ("o200k_harmony", Pattern::O200k),
      ("text-embedding-3-large", Pattern::Cl100k),
      ("Llama-3.1", Pattern::Llama3),
      ("llama-4", Pattern::O200k),
      ("GLM-5", Pattern::Llama3),
      ("zai-org/GLM-5.3-Flash", Pattern::Llama3),
      ("xai-org/grok-2", Pattern::Qwen2),
      ("Qwen/Qwen4-35B-A3B", Pattern::Qwen35),
      ("deepseek-v4.1-flash-1214", Pattern::DeepSeekV3),
      ("tencent/Hy4", Pattern::DeepSeekV3),
      ("Step-5-Preview", Pattern::DeepSeekV3),
      ("kimi-k3.1-pro", Pattern::KimiK2),
      ("gpt-5.6-sol", Pattern::O200k),
      ("MiniMax-M3.1-Flash", Pattern::O200k),
      ("mistral-large-4", Pattern::TekkenV15),
      ("north-mini-code-1.0", Pattern::CommandAPlus),
      ("ernie-5.5-flash-preview", Pattern::Ernie55),
      ("nemotron-3.5-bolt-e2b", Pattern::SpaceSuffix),
      ("nemotron-3.5-bolt-74b-a9b", Pattern::Tekken),
      ("Qwen3", Pattern::Qwen2),
      ("Qwen3.5", Pattern::Qwen35),
      ("Mistral-Small-4", Pattern::Tekken),
      ("Kimi-K2.5", Pattern::KimiK2),
      ("DeepSeek-R1", Pattern::DeepSeekV3),
      ("DeepSeek-R1-Distill-Qwen-7B", Pattern::Qwen2),
      ("DeepSeek-R1-Distill-Llama-8B", Pattern::Llama3),
    ] {
      assert_eq!(Pattern::from_name(name), Some(expected));
    }
    for unknown in [
      "",
      "gpt-5-unknown",
      "qwen3.99",
      "qwen4-max",
      "glm-5.4",
      "grok-4.7",
      "gpt-6.3-astra",
      "nemotron-3.5",
      "other/Qwen4-35B-A3B",
      "deepseek-r1-distill",
      "claude",
      "gemini",
    ] {
      assert_eq!(Pattern::from_name(unknown), None);
    }
  }

  #[test]
  fn tekken_v15_groups_unicode_numbers_from_the_right() {
    let text = "It's1２Ⅲ④5６7x";
    assert_eq!(
      Pattern::TekkenV15.split(text).collect::<Vec<_>>(),
      ["It", "'s", "1", "２Ⅲ④", "5６7", "x"]
    );
    assert_regex_parity(Pattern::TekkenV15, text);
    let long = "123".repeat(50_000);
    assert_eq!(Pattern::TekkenV15.split(&long).count(), 50_000);
  }

  #[test]
  fn space_suffix_merges_only_the_first_literal_space() {
    assert_eq!(
      Pattern::SpaceSuffix
        .split(" a  b\tc\nd ")
        .collect::<Vec<_>>(),
      [" ", "a ", " ", "b\tc\nd "]
    );
    assert_eq!(
      Pattern::SpaceSuffix.split("a▁b").collect::<Vec<_>>(),
      ["a▁b"]
    );
  }

  #[test]
  fn case_sensitive_families_differ_on_han_contractions_and_slashes() {
    let text = "It's123中a!\n//";
    for (pattern, expected) in [
      (Pattern::O200k, vec!["It's", "123", "中a", "!\n//"]),
      (
        Pattern::Tekken,
        vec!["It", "'s", "1", "2", "3", "中a", "!\n//"],
      ),
      (Pattern::KimiK2, vec!["It's", "123", "中", "a", "!\n", "//"]),
    ] {
      assert_eq!(pattern.split(text).collect::<Vec<_>>(), expected);
    }
  }

  #[test]
  fn matches_regex_on_edge_cases() {
    for text in [
      "",
      "Hello, world! It's 2024.",
      "'s'd'm't'll've're",
      "'S'LL'Ve'RE'ſ",
      "a  b   c    ",
      "a\t b\r\nc\u{A0}\u{2003}d",
      "你好，世界！Now是2024年。",
      "한글かなカナ mixed العربية १२३",
      "e\u{301} café 👩‍💻🏳️‍🌈",
      "lower UPPER TitleCase HTTPServer ABC中文def",
      "a1 12 123 1234 １２３４",
      "a\r\nb\n\nc\r\r\nd trailing \t  ",
      "²¼ⅠⅫ⑴",
      "<|endoftext|>before<|endoftext|>after",
      " punctuation...?!—–_+=/\\\"'s ",
      " \n \t",
      "a\r\n \u{2003}",
      "A中文B A中文Bc a中文B \u{301}ABC \u{301}ABCdef",
      "\u{301}\u{301}A \u{301}A\u{301}B \u{301}A\u{301}b",
      "x'ſtail 'ſtail 'Lſ 'VÉ 'REmainder",
      "...\r\n//word",
      "hello中文World 〇七1〇2々字⺀a 〆\u{302A}𠀀かなカナ",
      "a \r\n \t 123中文12345!!𠀀・字",
    ] {
      for pattern in Pattern::ALL {
        assert_regex_parity(pattern, text);
      }
      assert_regex_string_parity(Pattern::Gpt2, GPT2_LEGACY_PATTERN, text);
    }
  }

  #[test]
  fn matches_regex_on_short_class_combinations() {
    // Exercise branch priority and optional-prefix backtracking, especially
    // marks (both word and punctuation members) and trailing whitespace.
    const ALPHABET: &[char] = &[
      'A', 'a', '中', '\u{301}', '1', ' ', '\t', '\n', '\r', '\u{2003}', '\'', '/',
    ];
    for pattern in Pattern::ALL {
      let regex = Regex::new(pattern.regex()).unwrap();
      for length in 1..=4 {
        for mut value in 0..ALPHABET.len().pow(length) {
          let mut text = String::new();
          for _ in 0..length {
            text.push(ALPHABET[value % ALPHABET.len()]);
            value /= ALPHABET.len();
          }
          assert_compiled_regex_parity(pattern, &regex, &text);
        }
      }
    }
  }

  #[test]
  fn matches_regex_at_ascii_run_boundaries() {
    for pattern in Pattern::ALL {
      let regex = Regex::new(pattern.regex()).unwrap();
      for length in 0..=33 {
        for word in ["a", "Z", "aZ"] {
          for suffix in ["!", "é", "中", "\u{301}", "👩", "\n ", "'ſtail"] {
            let text = format!(" {}{suffix}ASCII", word.repeat(length));
            for end in text
              .char_indices()
              .map(|(index, _)| index)
              .chain([text.len()])
            {
              assert_compiled_regex_parity(pattern, &regex, &text[..end]);
            }
          }
        }
      }
    }
  }

  #[test]
  fn matches_regex_at_dense_unicode_threshold() {
    for pattern in Pattern::ALL {
      let regex = Regex::new(pattern.regex()).unwrap();
      for scalar in ["é", "中", "𐐷"] {
        for length in 1..=8 {
          for suffix in ["!", "0", " ASCII", "\u{301}", "👩"] {
            let text = format!(" {}{suffix}", scalar.repeat(length));
            assert_compiled_regex_parity(pattern, &regex, &text);
          }
        }
      }
    }
  }

  #[test]
  fn matches_regex_on_deterministic_unicode_mix() {
    const ALPHABET: &[char] = &[
      'a', 'Z', '0', '9', '\'', ' ', '\t', '\n', '\r', ',', '—', '你', '界', '한', '글', 'か',
      'ナ', 'é', '\u{301}', '\u{A0}', '\u{2003}', '²', 'Ⅻ', '👩', '\u{200D}', '💻',
    ];
    let mut state = 0x4d59_5df4_d0f3_3173_u64;
    let mut text = String::new();
    for _ in 0..20_000 {
      state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
      text.push(ALPHABET[(state as usize) % ALPHABET.len()]);
    }
    for pattern in Pattern::ALL {
      assert_regex_parity(pattern, &text);
    }
  }

  #[test]
  fn matches_regex_on_random_unicode_scalars() {
    let mut state = 0xa076_1d64_78bd_642f_u64;
    let mut text = String::new();
    let mut count = 0;
    while count < 50_000 {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      let value = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) % 0x11_0000) as u32;
      if let Some(ch) = char::from_u32(value) {
        text.push(ch);
        count += 1;
      }
    }
    for pattern in Pattern::ALL {
      assert_regex_parity(pattern, &text);
    }
  }
}
