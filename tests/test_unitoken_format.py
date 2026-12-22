from pathlib import Path

import pytest

from ffbpe import BpeEncoder, BpeTrainer, PreTokenizer, pat_str


@pytest.mark.parametrize("unit", ["byte", "unicode"])
@pytest.mark.parametrize("pattern_name", ["qwen4", "gemma-4"])
def test_unitoken_model_preserves_unicode_whitespace(
  tmp_path: Path, unit: str, pattern_name: str,
) -> None:
  pattern = pat_str(pattern_name)
  text = "你\u00a0好 a\u2003b"
  trainer = BpeTrainer([], unit=unit)
  trainer.add_words(PreTokenizer([], pat_str=pattern).get_words(text))
  trainer.train(vocab_size=300)
  model = trainer.validate_model()
  expected = model.encoder(pat_str=pattern).encode(text)

  model.save_pretrained(tmp_path, pat_str=pattern, format="unitoken")
  restored = BpeEncoder.from_pretrained(tmp_path)

  assert restored.encode(text) == expected
  assert restored.decode(expected) == text
