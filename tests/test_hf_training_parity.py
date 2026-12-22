import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from ffbpe_hf_training import train_byte_level

from ffbpe import BpeTrainer


ROOT = Path(__file__).resolve().parents[1]


def _bytes_to_unicode() -> dict[int, str]:
  bs = (
    list(range(ord("!"), ord("~") + 1))
    + list(range(ord("¡"), ord("¬") + 1))
    + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return dict(zip(bs, map(chr, cs)))


def _to_byte_level_token(token: bytes) -> str:
  byte_encoder = _bytes_to_unicode()
  return "".join(byte_encoder[b] for b in token)


def _train_hf_from_words(words: list[tuple[str, int]], vocab_size: int) -> dict[str, int]:
  source = (word for word, freq in words for _ in range(freq))
  return train_byte_level(source, vocab_size, ["<|endoftext|>"])


def _train_ours_from_words(
  words: list[tuple[str, int]],
  vocab_size: int,
  parallel_merge_min_occurs_in: int | None = None,
) -> dict[str, int]:
  trainer = BpeTrainer(
    ["<|endoftext|>"],
    unit="byte",
    initial_alphabet="byte_level",
    parallel_merge_min_occurs_in=parallel_merge_min_occurs_in,
  )
  trainer.add_words(words)
  trainer.train(vocab_size)
  return {
    _to_byte_level_token(token): rank
    for token, rank in trainer.vocab.items()
  }


def test_hf_source_error_propagates_across_batches() -> None:
  def source() -> Iterator[str]:
    for _ in range(1100):
      yield "abc"
    raise ValueError("broken source")

  with pytest.raises(ValueError, match="broken source"):
    train_byte_level(source(), 258, [])


def test_bpe_training_tie_break_matches_hugging_face_byte_level() -> None:
  """Equal-frequency pairs should resolve to the same first merge as HF BPE."""
  words = [("ab", 1), ("cd", 1)]

  ours_vocab = _train_ours_from_words(words, 258)
  hf_vocab = _train_hf_from_words(words, 258)

  assert ours_vocab["ab"] == hf_vocab["ab"] == 257
  assert "cd" not in ours_vocab
  assert "cd" not in hf_vocab


def test_hf_raw_training_splits_before_mapping_utf8_bytes() -> None:
  # GPT-2 keeps the leading space on the next word, with no synthetic prefix.
  words = [("Hi", 2), (" 中文", 2), ("!", 2), ("\n", 2)]
  raw = train_byte_level(["Hi 中文!\n<|endoftext|>Hi 中文!\n"], 300, ["<|endoftext|>"])
  assert raw == _train_ours_from_words(words, 300)


def test_bpe_training_forced_parallel_merge_matches_default() -> None:
  words = [("ababc", 5), ("ababcbabc", 30), ("abcbabcab", 200)]

  default_vocab = _train_ours_from_words(words, 259)
  forced_parallel_vocab = _train_ours_from_words(words, 259, parallel_merge_min_occurs_in=1)

  assert forced_parallel_vocab == default_vocab
  assert forced_parallel_vocab["ab"] == 257
  assert forced_parallel_vocab["abc"] == 258


def test_bpe_training_learned_tokens_match_hugging_face_on_5m_fixture() -> None:
  words = json.loads((ROOT / "fixtures" / "_words.tinystories_sample_5M.json").read_text())
  words = list(words.items())

  ours_vocab = _train_ours_from_words(words, 2000)
  hf_vocab = _train_hf_from_words(words, 2000)

  assert ours_vocab == hf_vocab
  assert ours_vocab["he"] == hf_vocab["he"] == 257
  assert ours_vocab["Ġthe"] == hf_vocab["Ġthe"] == 263


@pytest.mark.parametrize("mode", ["words", "text"])
def test_hf_training_report(tmp_path: Path, mode: str) -> None:
  source = tmp_path / mode
  report = tmp_path / "report.json"
  if mode == "words":
    source.write_text(json.dumps({"alpha": 3, " beta": 2}), encoding="utf-8")
  else:
    source.write_text("alpha beta<|endoftext|>alpha beta", encoding="utf-8")
  subprocess.run([
    sys.executable, str(ROOT / "benchmarks" / "compare_hf_training.py"),
    f"--{mode}", str(source), "--dataset-name", "small", "--vocab-size", "260",
    "--repeats", "2", "--json", str(report), "--quiet",
  ], check=True)
  result = json.loads(report.read_text(encoding="utf-8"))
  assert result["same_vocab"]
  assert result["metadata"]["packages"]["ffbpe-hf-training"]["trainer"] == "tk-train"
  assert [row["vocab_size"] for row in result["benchmarks"]] == [260, 260]
