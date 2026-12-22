# Pretokenizer and counters

## Select a model pattern

Use `ffbpe.pat_str(name)` to look up the regex for a pretokenization pattern
or model name. The lookup ignores ASCII case and raises `ValueError` for
unknown names. You can still pass a custom regex directly to `PreTokenizer`.

```python
from ffbpe import PreTokenizer, list_patterns, pat_str

names = list_patterns()
assert names["Qwen/Qwen4-35B-A3B"] == "qwen3.5"
pattern = pat_str("glm-5.3")
pre = PreTokenizer([], pat_str=pattern)
assert pre.get_words("v1234") == {"v": 1, "123": 1, "4": 1}
```

The keys of `list_patterns()` are accepted names. Values identify the shared
split rule. For example, Qwen 4 uses the `qwen3.5` rule, GLM-5.3 uses
`llama3` and Grok 2 uses `qwen2`. GPT-2 remains the default. See the
[pattern guide](https://github.com/tokn-ai/ffbpe/blob/master/crates/ffbpe-pat/README.md#choosing-a-pattern)
for model aliases and examples of how the boundaries differ.

Use the same pattern when counting words and encoding. To persist it with
a trained model, use `model.save_pretrained(directory, pat_str=pattern)`.
Model-specific normalization, special tokens, vocabulary and merge ranks
are separate from the pattern.

For Gemma 4, the split stage acts on text whose literal spaces have already
been replaced by `▁`. Pass normalized input to reproduce those boundaries.

### Chunking UTF-8 files

With `boundary="auto"`, file counting and encoding prefer a configured
end-of-text special token. Otherwise built-in PATs use safe breaks. For
example, Gemma can span a newline and can restart after a literal space.
The other built-in patterns can attach a space to the following word.

`chunk_size` is a hint. A long unbroken span or a custom regex with no safe
document marker can require one chunk for the entire file. This can increase
memory use and reduce parallelism. For independent records, use a source
iterator to make the record boundaries explicit.

Explicit `line` and `utf8` modes can divide a PAT word or special token.
Use `eot` only when each occurrence of the configured marker starts a new
document.

The training CLI writes automatic word inventories to
`_words.<family>.auto.json` and keeps explicit boundary modes in separate
files. It ignores older caches that could contain cuts inside a PAT word.

### Verified and experimental names

The legacy Claude rule accepts `claude-legacy` after you normalize the
text with NFKC. Current Claude and GPT-6 names need an explicit opt-in on
each lookup. Other unknown versions still raise `ValueError`.

```python
from ffbpe import PreTokenizer, list_patterns, pat_str

verified = list_patterns()
all_names = list_patterns(experimental=True)
estimates = all_names.keys() - verified.keys()
assert "gpt-6.3-astra" in estimates
assert pat_str("gpt-6.3-astra", experimental=True) == pat_str("o200k")
regex = pat_str("claude-opus-5-5", experimental=True)
assert PreTokenizer([], pat_str=regex).get_words("中文abc1234") == {
  "中文": 1, "abc": 1, "1234": 1,
}
```

The GPT-6 mapping assumes o200k boundaries. The Claude estimate groups
characters using the class rules of a community reconstruction and preserves
the input bytes. Both are intended for local pretokenization experiments.
They cannot establish provider token IDs or request counts. Saving a model
with `pat_str=regex` stores the chosen expression, so loading it requires
no further name lookup.

## Pretokenizer

::: ffbpe.pretokenizer.PreTokenizer

## Unicode bigram counter

::: ffbpe._lib.BigramCounter

## Unicode bigram selection

::: ffbpe._lib.UnicodeBigramSelection

## Word counter

::: ffbpe._lib.WordCounter
