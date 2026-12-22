# @tokn-ai/ffbpe

FFBPE's Rust tokenizer and trainer for JavaScript, compiled to WebAssembly.

The API follows the Python package's in-memory classes. Filesystem operations
are asynchronous and use separate Node and browser adapters.

## Node

```ts
import { BpeEncoder, FFBPE } from "@tokn-ai/ffbpe"

await FFBPE.init()

const encoder = await BpeEncoder.fromPretrained("./my-tokenizer")
const ids = encoder.encode("hello world")
console.log(encoder.decode(ids))
```

Node resolves a string passed to `fromPretrained` as a directory containing
`ffbpe.json`, `vocab.json`, and `merges.txt`. File methods such as
`getWordsFromFile`, `BpeEncoder.load`, `encodeFile`, and `WordCounter.save`
accept filesystem paths or `file:` URLs. `BpeModel.savePretrained` writes a
model directory.

`fromPretrained` restores the original Unicode bigram ranges for older
models. When loading vocabulary and merge files directly with `load` or
`fromSerialized`, pass `unicode_bigram_ranges: 1` alongside the retained
bigrams for models trained before CJK Extensions H, I and J were included.
New models use range version 2.

## Browser

```ts
import { BpeEncoder, FFBPE, patStr } from "@tokn-ai/ffbpe/browser"

await FFBPE.init()

const encoder = await BpeEncoder.fromPretrained(
  new URL("./models/my-tokenizer/", location.href),
)
const ids = encoder.encode("你好, tokenizer!")
```

Browsers fetch pretrained files relative to the supplied URL. File methods
accept a `File` or `Blob`; they never receive local path strings. Browser model
saving returns an in-memory file set:

```ts
const files = model.toPretrainedFiles()
```

You can also load files selected by the user without uploading them:

```ts
const encoder = await BpeEncoder.load(vocabFile, mergesFile)
const ids = await encoder.encodeFile(textFile)
```

Load a ranked `.tiktoken` asset directly when building custom preset tooling:

```ts
const encoder = BpeEncoder.fromTiktoken(modelText, [
  { text: "<|endoftext|>", id: 100_257 },
], { pat_str: patStr("cl100k_base") })
```

For named, verified common encodings, prefer `@tokn-ai/ffbpe-presets`.

The browser adapter currently reads each `File`/`Blob` into memory. Native
Python file chunking and segment offsets are intentionally not simulated in
the first WASM package.

## Select a pretokenization pattern

After initialization, `patStr` returns a regex for a known pattern or model
name. It throws for unknown names. You can also supply a custom regex string
directly in `pat_str`. The pattern controls where text splits before BPE.
Vocabulary, merges, and special tokens are configured separately.

```ts
import { FFBPE, PreTokenizer, listPatterns, patStr } from "@tokn-ai/ffbpe"

await FFBPE.init()
const families = listPatterns()
console.log(families["Qwen/Qwen4-35B-A3B"]) // "qwen3.5"
const tokenizer = new PreTokenizer([], { pat_str: patStr("qwen4") })
tokenizer.split("v1234").map(span => span.text) // ["v", "1", "2", "3", "4"]
```

Use `listPatterns()` to see all supported names, including `glm-5.3`,
`kimi-k3.1-pro`, `grok-2` and `mistral-large-4`. Apply any normalization
before splitting. See the [model guide](https://github.com/tokn-ai/ffbpe/blob/master/crates/ffbpe-pat/README.md#choosing-a-pattern).

By default, lookup and listing include verified rules only. The legacy
`claude-legacy` rule expects NFKC-normalized text. Opt in separately on
each call to try estimated boundaries for current Claude or GPT-6 models.

```ts
const options = { experimental: true }
const names = listPatterns(options)
console.log(names["gpt-6.3-astra"]) // "o200k"
const pat_str = patStr("claude-sonnet-5-5", options)
new PreTokenizer([], { pat_str }).split("中文abc1234").map(s => s.text)
// ["中文", "abc", "1234"]
```

The Claude rule only models the initial character grouping stage. GPT-6
uses o200k as an estimate. Provider token counts and IDs may differ.

## Train and encode

```ts
import { FFBPE, trainBpe } from "@tokn-ai/ffbpe"

await FFBPE.init()

const model = trainBpe(
  ["hello world", "hello tokenizer"],
  {
    vocab_size: 280,
    special_tokens: ["<|endoftext|>"],
  },
)

const ids = model.encode("hello world")
if (model.decode(ids) !== "hello world") throw new Error("round trip failed")
```

Pure tokenizer operations are synchronous after `FFBPE.init()`. Operations
which read or write files return promises.

The initial package includes `PreTokenizer`, `BigramCounter`, `WordCounter`,
`BpeTrainer`, `BpeModel`, `BpeEncoder`, and `trainBpe`. Python APIs tied to
NumPy or native streaming iterators are not exposed in the browser package.
`PreTokenizer.split` returns ordered logical pretokens with UTF-8 byte offsets,
and `BpeEncoder.tokenBytes` returns the exact bytes for one vocabulary id. These
low-level methods support companion tooling such as `@tokn-ai/ffbpe-inspect`.

## Build from source

Publishing requires Rust, the `wasm32-unknown-unknown` target, `wasm-pack`, and
pnpm:

```sh
rustup target add wasm32-unknown-unknown
pnpm install
pnpm build
pnpm test
```
