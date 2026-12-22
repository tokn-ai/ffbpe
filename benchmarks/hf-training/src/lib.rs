//! Development-only Python bindings for Hugging Face's standalone BPE trainer.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyIterator;
use tk_encode::SplitDelimiterBehavior::{Isolated, Removed};
use tk_encode::models::bpe::Vocab;
use tk_encode::normalizers::ByteLevel;
use tk_encode::pipeline::{Normalize, PreTokenize, PreTokenizer, PreTokenizerScratch};
use tk_encode::pre_tokenizers::{Sequence, Split, SplitPattern};
use tk_encode::vocab::AddedToken;
use tk_train::{BpeTrainer, Trainer};

// Reserving a special token's rank does not exclude its text from trainer.feed.
// Split around document boundaries before the GPT-2 split and byte mapping.
fn pre_tokenizer(special_tokens: &[String]) -> tk_encode::Result<Sequence> {
  let mut stages = Vec::new();
  for token in special_tokens {
    stages.push(PreTokenizer::Split(Split::new(
      token.as_str(),
      Removed,
      false,
    )?));
  }
  let gpt2 = SplitPattern::Regex(bitcannon::regexes::GPT2.into());
  stages.push(PreTokenizer::Split(Split::new(gpt2, Isolated, false)?));
  Ok(Sequence::new(stages))
}

fn byte_level_words(split: &Sequence, text: &str) -> tk_encode::Result<Vec<String>> {
  if text.len() > u32::MAX as usize {
    return Err("input exceeds the Tokenizers span limit".into());
  }
  let mut spans = Vec::new();
  split.pre_tokenize(text, &mut PreTokenizerScratch::default(), &mut spans)?;
  spans
    .into_iter()
    .map(|span| {
      ByteLevel
        .normalize(&text[span.range()])
        .map(|word| word.into_owned())
    })
    .collect()
}

// Trainer::feed pulls from Rayon workers. Batch small strings under the GIL
// while allowing large raw-text chunks to pass through one at a time.
fn next_batch(iterator: &Bound<'_, PyIterator>) -> PyResult<Vec<String>> {
  let mut batch = Vec::new();
  let mut bytes = 0;
  for item in iterator.into_iter().take(1024) {
    let text = item?.extract::<String>()?;
    bytes += text.len();
    batch.push(text);
    if bytes >= 1024 * 1024 {
      break;
    }
  }
  Ok(batch)
}

fn training_error(error: tk_encode::Error) -> PyErr {
  PyRuntimeError::new_err(error.to_string())
}

/// Stream independent strings through the GPT-2 splitter and train a byte-level vocabulary.
#[pyfunction]
fn train_byte_level(
  py: Python<'_>,
  source: &Bound<'_, PyAny>,
  vocab_size: usize,
  special_tokens: Vec<String>,
) -> PyResult<Vocab> {
  let iterator = source.try_iter()?.unbind();
  let split = pre_tokenizer(&special_tokens).map_err(training_error)?;
  // GPT-2 assigns the 68 non-printable bytes to U+0100..U+0143.
  let alphabet = ('!'..='~')
    .chain('¡'..='¬')
    .chain('®'..='ÿ')
    .chain('Ā'..='Ń');
  let mut trainer = BpeTrainer::builder()
    .vocab_size(vocab_size)
    .initial_alphabet(alphabet.collect())
    .special_tokens(
      special_tokens
        .into_iter()
        .map(|s| AddedToken::from(s, true))
        .collect(),
    )
    .show_progress(false)
    .build();
  py.detach(|| {
    let mut error = None;
    let batches = std::iter::from_fn(
      || match Python::attach(|py| next_batch(iterator.bind(py))) {
        Ok(batch) => (!batch.is_empty()).then_some(batch),
        Err(err) => {
          error = Some(err);
          None
        }
      },
    );
    trainer
      .feed(batches.flatten(), |text| byte_level_words(&split, text))
      .map_err(training_error)?;
    if let Some(err) = error {
      return Err(err);
    }
    let (vocab, _, _) = trainer.train_vocab().map_err(training_error)?;
    Ok(vocab)
  })
}

#[pymodule]
fn ffbpe_hf_training(module: &Bound<'_, PyModule>) -> PyResult<()> {
  module.add_function(wrap_pyfunction!(train_byte_level, module)?)
}
