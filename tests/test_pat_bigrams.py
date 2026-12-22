import json
from collections import Counter
from pathlib import Path

import pytest

from ffbpe import BpeEncoder, BpeTrainer, PreTokenizer, list_patterns, pat_str


@pytest.mark.parametrize("name", sorted(set(list_patterns(experimental=True).values())))
def test_auto_chunks_preserve_pretokens_and_ids(tmp_path: Path, name: str) -> None:
  pattern = pat_str(name, experimental=True)
  text = "你\n好 a \nb!\n/c\r\nd\n  !\u2003 e\n😺\nかな 123456789０１２３a 中한東京 <tag>末"
  path = tmp_path / "multilingual.txt"
  path.write_text(text, encoding="utf-8")
  # The encoder uses the first special as its EOT. Keep that one absent
  # so both file APIs must find safe ordinary PAT boundaries.
  special = ["<|endoftext|>", "<tag>"]
  pre = PreTokenizer(special, pat_str=pattern)
  chunks = pre.find_chunk_boundaries(path, chunk_size=1)
  if name != "claude-runs":
    assert len(chunks) > 1
  assert sum(size for _, size in chunks) == len(text.encode())
  assert pre.get_words_from_file(path, chunk_size=1) == pre.get_words(text)

  counter = pre.bigram_counter()
  counter.add_text(text)
  expected = counter.select(top_k=100, min_freq=1)
  selected = pre.select_unicode_bigrams_from_file(path, chunk_size=1, top_k=100, min_freq=1)
  assert selected.bigrams == expected.bigrams
  assert selected.cutoff_freq == expected.cutoff_freq

  shaped = pre.with_unicode_bigrams([])
  words = shaped.get_words(text)
  assert shaped.get_words_from_file(path, chunk_size=2) == words
  trainer = BpeTrainer(special, unit="unicode")
  trainer.add_words(words)
  trainer.train(vocab_size=400)
  encoder = trainer.validate_model().encoder(pat_str=pattern, unicode_bigrams=[])
  ids = encoder.encode(text)
  assert encoder.decode(ids) == text
  for count in [2, 7, 1024]:
    assert encoder.encode_file(path, count).tolist() == ids


@pytest.mark.parametrize("unit", ["byte", "unicode"])
def test_gemma_can_merge_across_newlines(tmp_path: Path, unit: str) -> None:
  text = "你\n好"
  path = tmp_path / "line.txt"
  path.write_text(text, encoding="utf-8")
  pattern = pat_str("gemma-4")
  pre = PreTokenizer([], pat_str=pattern)
  assert pre.get_words_from_file(path, chunk_size=3) == {text: 1}
  assert pre.get_words_from_file(path, chunk_size=3, boundary="line") == {"你\n": 1, "好": 1}
  trainer = BpeTrainer([], unit=unit)
  trainer.add_words({text: 5})
  trainer.train(vocab_size=300)
  encoder = trainer.validate_model().encoder(pat_str=pattern)
  assert len(encoder.encode(text)) == 1
  assert encoder.encode_file(path, 2).tolist() == encoder.encode(text)


@pytest.mark.parametrize("name", ["gemma-4", "mistral-large-4", "ernie-5.5-flash-preview"])
def test_auto_preserves_long_runs_and_special_tokens(tmp_path: Path, name: str) -> None:
  pattern = pat_str(name)
  path = tmp_path / "long.txt"
  text = "1" * 9001 + "<|endoftext|>1234567<has space>\n漢字"
  path.write_text(text, encoding="utf-8")
  for specials in [[], ["<has space>"], ["<|endoftext|>123", "<|endoftext|>"]]:
    pre = PreTokenizer(specials, eot_token="<|endoftext|>", pat_str=pattern)
    assert pre.get_words_from_file(path, chunk_size=5) == pre.get_words(text)


def test_auto_respects_custom_regex_context_and_eot(tmp_path: Path) -> None:
  marker = "<eot>"
  # Put the marker across the end of the first search window and in the tail.
  text = "a" * 4096 + marker + "b b\nb" + marker + "c"
  path = tmp_path / "anchored.txt"
  path.write_text(text, encoding="utf-8")
  pre = PreTokenizer([marker], eot_token=marker, pat_str=r"(?s)\A.*\z")
  assert pre.find_chunk_boundaries(path, chunk_size=1) == [(0, 4096), (4096, 10), (4106, 6)]
  assert pre.get_words_from_file(path, chunk_size=1) == pre.get_words(text)
  ordinary = PreTokenizer([], eot_token=marker, pat_str=r"(?s)\A.*\z")
  assert ordinary.find_chunk_boundaries(path, chunk_size=1) == [(0, len(text))]
  assert PreTokenizer([""]).find_chunk_boundaries(path, chunk_size=1) == [(0, len(text))]


@pytest.mark.parametrize("name", ["kimi-k2", "deepseek-v3", "ernie-5.5-flash-preview", "qwen4"])
def test_bigram_budget_only_counts_pairs_inside_pat(tmp_path: Path, name: str) -> None:
  records = ["中한"] * 9 + ["東京"] * 3 + ["中国"] * 3 + ["한글"] * 2
  text = "<end>".join(records)
  path = tmp_path / "records.txt"
  path.write_text(text, encoding="utf-8")
  pre = PreTokenizer(["<end>"], pat_str=pat_str(name))
  # Previously frozen pairs must not influence a new selection pass.
  shaped = pre.with_unicode_bigrams([])
  counter = shaped.bigram_counter()
  counter.add_source(iter(records), max_records=2)
  expected = Counter({word: freq for word, freq in pre.get_words(text).items() if len(word) == 2})
  assert dict(counter.items()) == expected
  for selection in [
    counter.select(top_k=1, min_freq=1),
    shaped.select_unicode_bigrams_from_file(path, chunk_size=3, top_k=1, min_freq=1),
  ]:
    if name == "qwen4":
      assert selection.bigrams == ["中한"]
      assert (selection.cutoff_freq, selection.max_excluded_freq) == (9, 3)
    else:
      assert selection.bigrams == ["中国", "東京"]
      assert (selection.cutoff_freq, selection.max_excluded_freq) == (3, 2)


@pytest.mark.parametrize("last", ["\U0002ebf0", "\U00031350", "\U000323b0", "\U0002f800"])
def test_cjk_supplementary_blocks_use_same_ranges_in_both_passes(last: str) -> None:
  text = "中" + last
  pre = PreTokenizer([], pat_str=pat_str("gemma-4"))
  counter = pre.bigram_counter()
  counter.add_text(text)
  assert dict(counter.items()) == {text: 1}
  assert pre.with_unicode_bigrams([]).get_words(text) == {"中": 1, last: 1}
  assert pre.with_unicode_bigrams([text]).get_words(text) == {text: 1}


def test_saved_model_restores_original_cjk_ranges(tmp_path: Path) -> None:
  text = "中\U00031350"
  pattern = pat_str("kimi-k2")
  trainer = BpeTrainer([], unit="unicode")
  trainer.add_words({text: 5})
  trainer.train(vocab_size=270)
  model = trainer.validate_model()
  model.save_pretrained(tmp_path, pat_str=pattern, unicode_bigrams=[])
  path = tmp_path / "ffbpe.json"
  config = json.loads(path.read_text(encoding="utf-8"))
  current = model.encoder(pat_str=pattern, unicode_bigrams=[]).encode(text)
  original = model.encoder().encode_word(text)
  assert len(current) == 2 and len(original) == 1
  assert config.pop("unicode_bigram_ranges") == 2
  assert BpeEncoder.from_pretrained(tmp_path).encode(text) == current
  path.write_text(json.dumps(config), encoding="utf-8")
  assert BpeEncoder.from_pretrained(tmp_path).encode(text) == original
  for version in [0, 3, True, "2", None]:
    config["unicode_bigram_ranges"] = version
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="unicode_bigram_ranges"):
      BpeEncoder.from_pretrained(tmp_path)
