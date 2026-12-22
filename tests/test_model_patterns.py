"""Compare split boundaries with the original stages in the model guide.

These definitions use Hugging Face Tokenizers with the original Oniguruma
syntax for word boundaries and quantifiers. ByteLevel remapping comes later.
"""

from collections import Counter
from pathlib import Path
from unicodedata import normalize

import pytest
from tokenizers import Regex, Tokenizer, models, pre_tokenizers as pt

from ffbpe import BpeEncoder, BpeTrainer, PreTokenizer, list_patterns, pat_str


def isolated(expression: str) -> pt.Split:
  return pt.Split(Regex(expression, syntax="oniguruma"), behavior="isolated")


def reference_words(pre_tokenizer: pt.PreTokenizer, text: str) -> Counter[str]:
  # Tokenizers 1.0 exposes tokens after the model. A character BPE with no
  # merges marks the last character of each pretoken without changing it.
  suffix = "</w>"
  tokens = (char + end for char in sorted(set(text)) for end in ("", suffix))
  vocab = {token: i for i, token in enumerate(tokens)}
  tokenizer = Tokenizer(models.BPE(vocab, [], end_of_word_suffix=suffix))
  tokenizer.pre_tokenizer = pre_tokenizer
  words = []
  start = 0
  for end, token in enumerate(tokenizer.compile().tokenize(text), 1):
    assert token[0] == text[end - 1]
    if token.endswith(suffix):
      words.append(text[start:end])
      start = end
  assert start == len(text)
  return Counter(words)


# DeepSeek V4.1 Flash and ERNIE 5.5 Flash Preview share the final two stages.
HAN_KANA = "[一-龥\u3040-\u309f\u30a0-\u30ff]+"
WORDS = (
  r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"""
  r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
COMMAND_WORDS = (
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
  r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
  r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
MINICPM_WORDS = (
  r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+|"
  r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


@pytest.mark.parametrize("name, stages", [
  ("deepseek-v4.1-flash-1214", [
    isolated(r"\p{N}{1,3}"), isolated(HAN_KANA), isolated(WORDS),
  ]),
  ("ernie-5.5-flash-preview", [
    pt.Digits(individual_digits=False),
    isolated(r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}"),
    isolated(r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)"),
    isolated(r"\A\p{Nd}{3}|\G\p{Nd}{3}"),
    isolated(HAN_KANA),
    isolated(WORDS),
  ]),
  ("command-a-plus", [
    isolated(r"\d{1,3}(?=(?:\d{3})*\b)"), isolated(COMMAND_WORDS),
  ]),
  ("minicpm5", [isolated(r"\p{N}{1,3}"), isolated(MINICPM_WORDS)]),
  ("gemma-4", [pt.Split(" ", behavior="merged_with_previous")]),
])
def test_model_split_stages(name: str, stages: list[pt.PreTokenizer]) -> None:
  reference = pt.Sequence(stages)
  tokenizer = PreTokenizer([], pat_str=pat_str(name))
  for text in [
    "", "a</w>🦀\x00x",
    "It's123中a!\n//e\u0301x  漢かな・カナ\r\n",
    "a  1234  1234a  1234_ \t  1234!  \t０００１２",
    "1234²  1234① 1234Ⅳ  1234Ⓐ  1234\u200d 1234\u0301",
    "龥龦𠀀字\u3099#ABC\u2003１２٣٤५☃️",
    "a▁b  c\t d \n  e ",
    "foo " + "1２٣" * 170 + "4一",
  ]:
    expected = reference_words(reference, text)
    assert tokenizer.get_words(text) == expected, (name, text)


def test_named_patterns_control_pretokenization() -> None:
  llama = PreTokenizer([], pat_str=pat_str("glm-5.3"))
  qwen = PreTokenizer([], pat_str=pat_str("qwen4"))

  assert llama.get_words("v1234") == {"v": 1, "123": 1, "4": 1}
  assert qwen.get_words("v1234") == {"v": 1, "1": 1, "2": 1, "3": 1, "4": 1}
  assert pat_str("gpt-5.6-sol") == pat_str("o200k_base")
  assert pat_str("grok-2") == pat_str("qwen2")
  for name in ["unknown-model", "qwen4-max", "grok-4.7", "glm-5.4"]:
    with pytest.raises(ValueError, match="Unknown pretokenizer pattern"):
      pat_str(name)


def test_pattern_names_are_discoverable() -> None:
  patterns = list_patterns()
  assert patterns["Qwen/Qwen4-35B-A3B"] == "qwen3.5"
  assert patterns["mistral-large-4"] == "tekken-v15"
  for name, family in patterns.items():
    assert patterns[family] == family
    assert pat_str(name) == pat_str(family)


def test_legacy_claude_uses_gpt2_after_caller_normalization() -> None:
  # Anthropic's original spelling in anthropic-tokenizer-typescript/claude.json.
  reference = isolated(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
  pre = PreTokenizer([], pat_str=pat_str("claude-legacy"))
  assert pat_str("claude-2.1") == pat_str("gpt2")
  assert pre.get_words("Ａ") == {"Ａ": 1}
  for text in ["It’s ﬁne. ①", "I'm 中文123", "  １２  \n  "]:
    text = normalize("NFKC", text)
    assert pre.get_words(text) == reference_words(reference, text)


def test_estimates_require_per_call_opt_in() -> None:
  verified = list_patterns()
  all_names = list_patterns(experimental=True)
  assert verified.items() <= all_names.items()
  assert all_names["claude-opus-5-5"] == "claude-runs"
  assert all_names["gpt-6.3-astra"] == "o200k"
  for name in all_names.keys() - verified.keys():
    with pytest.raises(ValueError, match="experimental"):
      pat_str(name)
    assert pat_str(name.upper(), experimental=True) == pat_str(all_names[name], experimental=True)
  assert pat_str("gpt-6.3-astra", experimental=True) == pat_str("o200k")
  for name in ["claude", "claude-opus-9", "gpt-6.4-astra", "grok-4.7"]:
    with pytest.raises(ValueError, match="Unknown pretokenizer pattern"):
      pat_str(name, experimental=True)
  with pytest.raises(TypeError):
    pat_str("claude-opus-5-5", True)
  assert list_patterns() == verified


def test_claude_runs_keep_input_and_skip_message_processing() -> None:
  pattern = pat_str("claude-opus-5-5", experimental=True)
  assert pattern == pat_str("claude-fable-5-2", experimental=True)
  pre = PreTokenizer([], pat_str=pattern)
  assert pre.get_words("It’s中文abc1234   ") == {
    "It": 1, "’": 1, "s": 1, "中文": 1, "abc": 1, "1234": 1, "   ": 1,
  }
  assert pre.get_words("a\u0301b") == {"a": 1, "\u0301": 1, "b": 1}


@pytest.mark.parametrize("name, expected", [
  ("grok-2", ["1", "2", "3", "4", "a"]),
  ("glm-5.3", ["123", "4", "a"]),
  ("command-a-plus", ["123", "4", "a"]),
  ("mistral-large-4", ["1", "234", "a"]),
  ("ernie-5.5-flash-preview", ["1", "234", "a"]),
  ("gemma-4", ["1234a"]),
])
def test_numeric_groups_before_letters(name: str, expected: list[str]) -> None:
  assert PreTokenizer([], pat_str=pat_str(name)).get_words("1234a") == dict.fromkeys(expected, 1)


def test_saved_pattern_persists_number_boundaries(tmp_path: Path) -> None:
  trainer = BpeTrainer([], unit="byte")
  trainer.add_words({"12": 3})
  trainer.train(vocab_size=257)
  model = trainer.validate_model()
  assert len(model.encoder(pat_str=pat_str("llama3")).encode("12")) == 1
  model.save_pretrained(tmp_path, pat_str=pat_str("qwen3"))
  encoder = BpeEncoder.from_pretrained(tmp_path)
  assert encoder.encode("12") == encoder.encode("1") + encoder.encode("2")
