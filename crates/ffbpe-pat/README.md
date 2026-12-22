# ffbpe-pat

`ffbpe-pat` splits text into borrowed strings or UTF-8 byte ranges before
byte-pair encoding (BPE). Each pattern (PAT) defines where BPE merges must stop.

```rust
use ffbpe_pat::Pattern;

let pattern = Pattern::from_name("Qwen/Qwen4-35B-A3B").unwrap();
assert_eq!(pattern.split("v1234").collect::<Vec<_>>(), ["v", "1", "2", "3", "4"]);
assert_eq!(Pattern::recognize(pattern.regex()), Some(pattern));
```

Use `Pattern::offsets` for byte ranges. `Pattern::from_name` matches a whole
name ignoring ASCII case. `Pattern::recognize` matches exact regex strings.
Both return `None` on unknown input. The parent FFBPE library handles custom
regexes with `fancy-regex`.

## Choosing a pattern

Reviewed on 2026-12-20. Look up a model by its exact name. The shared
rule identifies the split boundaries, so a new release can reuse a rule
named after an earlier model. For example, Qwen 4 and Qwen 3.5 publish the
same expression. The links below point to tokenizer definitions and model
mappings. See [all accepted names](src/names.rs) or iterate over
`Pattern::ALL` and call `names()` on each entry.

| Model family | Verified public definition | Example lookup | Shared rule |
| --- | --- | --- | --- |
| Anthropic (legacy) | [Claude 1 and 2 split rule](https://github.com/anthropics/anthropic-tokenizer-typescript/blob/main/claude.json#L3) after [NFKC normalization](https://github.com/anthropics/anthropic-tokenizer-typescript/blob/main/index.ts#L7) | `claude-legacy` | `gpt2` |
| Alibaba Qwen | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenization_qwen4.py#L32-L40), [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/tokenization_qwen4.py) | `qwen4` | `qwen3.5` |
| Z.ai GLM | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/tokenizer.json), [Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json) | `glm-5.3` | `llama3` |
| xAI Grok | [Grok 2](https://huggingface.co/xai-org/grok-2/blob/2c63599274607683299b279cc172b1ca3c02e7ee/tokenizer.tok.json) via [V1](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/tokenizer/tiktoken_tokenizer.py) | `grok-2` | `qwen2` |
| DeepSeek | [V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json) | `deepseek-v4.1-flash-1214` | `deepseek-v3` |
| Moonshot Kimi | [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/tokenization_kimi.py) | `kimi-k3.1-pro` | `kimi-k2` |
| MiniMax | [M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/tokenizer.json) | `minimax-m3.1-flash` | `o200k` |
| Mistral | [Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/6c0166e17ab8a3d504ff1553804abec9fb0993dc/tekken.json) | `mistral-large-4` | `tekken-v15` |
| Mistral NemoChonk | [Flash Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/tekken.json), [Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/tekken.json) | `nemochonk-flash-422b-a24b-preview` | `tekken-v15` |
| Devstral | [Devstral 2](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512/blob/9e1ea36ef022e0eeee598f0edbd27a54b8e09334/tekken.json) | `devstral-2` | `tekken` |
| Cohere Command | [Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/blob/5fb6fde5fd12ff89356aae552e11883bc49f069b/tokenizer.json) | `command-a-plus` | `command-a-plus` |
| Cohere North | [North Mini Code 1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/d11e61a842617a22dc328552fa5bb86231ee4f37/tokenizer.json) | `north-mini-code-1.0` | `command-a-plus` |
| Baidu ERNIE | [5.5 Flash Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/tokenizer.json) | `ernie-5.5-flash-preview` | `ernie-5.5-flash-preview` |
| Tencent Hunyuan | [Hy4](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/tokenizer.json) | `hy4` | `deepseek-v3` |
| StepFun | [Step 5 Preview](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/tokenizer.json) | `step-5-preview` | `deepseek-v3` |
| Xiaomi MiMo | [V2.6 Pro RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8/tokenizer.json), [Flash RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/tokenizer.json) | `mimo-v2.6-pro-rl` | `qwen2` |
| Ant Ling | [Ling 3.2 Flash](https://huggingface.co/inclusionAI/Ling-3.2-flash/blob/e3042e5f03c61d012b1574a0956bb03b16f464fc/tokenizer.json) | `ling-3.2-flash` | `ling-3.2-flash` |
| Ant Ring | [Ring 2.6 1T](https://huggingface.co/inclusionAI/Ring-2.6-1T/blob/2314abdf9e380b7fa7b4b79369ceb5f69cc46b32/tokenizer.json) | `ring-2.6-1t` | `ling-3.2-flash` |
| OpenBMB | [MiniCPM5 15B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/tokenizer.json), [1B](https://huggingface.co/openbmb/MiniCPM5-1B/blob/ac83f813ba7da263c51a9f3ec37c2072597e54af/tokenizer.json) | `minicpm5` | `minicpm5` |
| Prime Intellect | [INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/tokenizer.json) | `intellect-4` | `deepseek-v3` |
| OpenAI GPT | [GPT-5.6 Sol, Terra and Luna](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.6) via [tiktoken’s GPT-5 prefix mapping](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py) | `gpt-5.6-sol` | `o200k` |
| OpenAI GPT-OSS | [GPT-OSS 120B](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/tokenizer.json) | `gpt-oss-120b` | `o200k` |
| Meta Llama | [Llama 4](https://github.com/meta-llama/llama-models/blob/main/models/llama4/tokenizer.py) | `llama-4` | `o200k` |
| Google Gemma | [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/tokenizer.json) | `gemma-4` | `space-suffix` |
| NVIDIA Nemotron | [3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/tokenizer.json) | `nemotron-3.5-lightning` | `tekken` |
| NVIDIA Nemotron | [3.5 Bolt E2B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/blob/a72c56a64fbff24246ca8ffb44e7e445c1d08631/tokenizer.json) | `nemotron-3.5-bolt-e2b` | `space-suffix` |
| IBM Granite | [Switch 4.2 Preview](https://huggingface.co/ibm-granite/granite-switch-4.2-preview/blob/068cfa9418cde56989a0a02192d1d8e5c87255a1/tokenizer.json) | `granite-switch-4.2-preview` | `gpt2` |
| IBM Granite | [4.1 8B](https://huggingface.co/ibm-granite/granite-4.1-8b/blob/1504002f650e656a0a3789d99574df12e3e94ed0/tokenizer.json) | `granite-4.1-8b` | `llama3` |
| Microsoft Phi | [Phi-4 Reasoning Plus](https://huggingface.co/microsoft/Phi-4-reasoning-plus/blob/69baf8528e1bcf05f475034d9e5dd32875ed125f/tokenizer.json) | `phi-4-reasoning-plus` | `llama3` |
| AI2 OLMo | [OLMo 3.1 32B Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct/blob/ac0587e4a7744a551c059d8cd17ba220bc940dae/tokenizer.json) | `olmo-3.1-32b-instruct` | `llama3` |
| LiquidAI | [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/tokenizer.json) | `lfm3-1.7b` | `llama3` |
| Hugging Face | [SmolLM3 3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/tokenizer.json) | `smollm3-3b` | `llama3` |
| Essential AI | [Rnj 1.5 Instruct](https://huggingface.co/EssentialAI/rnj-1.5-instruct/blob/126e2fbce5670bbca6a0212a5c293b2e2a397bdf/tokenizer.json) | `rnj-1.5-instruct` | `llama3` |
| Sarvam | [Sarvam 105B 1711](https://huggingface.co/sarvamai/sarvam-105b-1711/blob/347e8a900eca18d93fe7f55cde76254254681e41/tokenizer.json) | `sarvam-105b-1711` | `space-suffix` |
| Zyphra | [ZAYA1.5 8B Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/blob/78515d407392a24f39c3791254ec3e149de85153/tokenizer.json) | `zaya1.5-8b-diffusion` | `space-suffix` |

### Split rules and normalization

A PAT acts on the string supplied to the scanner. Reproducing a model's
token IDs also requires its normalization, vocabulary, merges, special
tokens and input formatting. In particular, the `space-suffix` models
replace spaces with `▁` **before** the literal-space split. On normalized
`hello▁world` the split returns one piece. On raw `hello world` it returns
`hello ` and `world`. FFBPE never silently rewrites the input.

| Rule | Important boundaries |
| --- | --- |
| [`gpt2`](https://github.com/openai/gpt-2/blob/master/src/encoder.py) / [`r50k`](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) | GPT-2 is the default. r50k and p50k share its boundaries. |
| [`cl100k`](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py) | GPT-4 and embedding models. Groups up to three numbers and keeps a final whitespace run together. |
| [`o200k`](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) | Splits lowercase-to-uppercase transitions and attaches contractions. Harmony shares the pattern with different special tokens. |
| [`llama3`](https://github.com/meta-llama/llama-models/blob/main/models/llama3/tokenizer.py) | Groups up to three numbers from the left and splits trailing spaces after the final newline. |
| [`qwen2`](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer.json) / `ling-3.2-flash` | Both split individual numbers. Ling and Ring publish a different spelling of the regex. |
| [`qwen3.5`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/tokenizer.json) | Keeps combining marks in words and splits each number. |
| [`tekken`](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/51330c9da67945183568346369a07be224e5e1b0/tekken.json) / `tekken-v15` | Both separate contractions. Large 3 splits each number. Large 4 groups from the right, so `1234` yields `1`, `234`. |
| `kimi-k2` | Prioritizes runs of Han characters. Punctuation can absorb newlines but stops before a following slash. |
| `deepseek-v3` | Isolates groups of up to three numbers from the left, then specific Han/kana ranges, then words, punctuation and whitespace. |
| `command-a-plus` | Isolates decimal triples from the right at word boundaries, then applies o200k. `1234a` yields `123`, `4`, `a`. |
| `ernie-5.5-flash-preview` | Groups decimal digits from the right. Other numeric symbols stay in runs. Han/kana and word splits follow. |
| `minicpm5` | Isolates numbers before matching words, so spaces immediately before numbers stay together. |
| `space-suffix` | Attaches one literal space to the preceding piece. Applies after the space replacement described above. |

For multi-stage tokenizers, `regex()` returns a single equivalent expression
for FFBPE. Applying only the last stage would lose boundaries. DeepSeek R1
distillations use the [Llama](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/blob/main/tokenizer.json)
or [Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/blob/main/tokenizer.json)
pattern of the underlying model.

### Experimental model mappings

Verified lookups exclude model estimates. Opt in per call to experiment
with the boundaries below. An unknown version still fails. Use
`PatternMapping::iter(true)` to list both groups with their status or
`ffbpe patterns --experimental` from the CLI.

```rust
use ffbpe_pat::{Pattern, PatternMapping};

assert!(PatternMapping::lookup("gpt-6.3-astra", false).is_none());
let estimate = PatternMapping::lookup("gpt-6.3-astra", true).unwrap();
assert!(estimate.experimental);
assert_eq!(Pattern::recognize(estimate.regex), Some(Pattern::O200k));
let runs = PatternMapping::lookup("claude-opus-5-5", true).unwrap();
assert_eq!(runs.family, "claude-runs");
assert_eq!(Pattern::recognize(runs.regex), None); // Use the regex fallback.
```

**GPT-6.** The [public tiktoken mapping](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py)
stops at GPT-5.x. A [comparison of 31 inputs](https://github.com/openai/tiktoken/issues/608)
found matching counts on the original GPT-6 Astra, Sol and Luna and several
GPT-5 models. Counts cannot establish split boundaries. Reusing `o200k`
for [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra)
extrapolates beyond that comparison. For request counts use
[OpenAI's counting endpoint](https://developers.openai.com/api/docs/guides/token-counting).

**Claude 3 and later.** The experimental `claude-runs` regex groups
adjacent characters by class. For example, `It's中文abc1234` yields
`It`, `'`, `s`, `中文`, `abc` and `1234`. These are intermediate
spans that constrain FFBPE merges. The rule follows the
[character grouping step in ctok](https://github.com/sanderland/ctok/blob/07b303129759284e2cc13369453b69aeb569a278/ctok/normalize.py)
([MIT license](LICENSE-CTOK)). [ai-tokenizer](https://github.com/coder/ai-tokenizer/blob/6dec6199e91498937753508c6bc46599a22a6824/src/encoding/claude_v5.ts)
also derives from ctok. Both projects reconstruct behavior from counts.
FFBPE preserves input bytes and omits normalization, case and word markers,
message framing and minimum-cost vocabulary segmentation. Unicode versions
can affect character classification. The model-specific differences beyond
the grouping step are outside this PAT. For Claude 5.5, Fable 5.2 and other
current models, use [Anthropic's counting API](https://platform.claude.com/docs/en/build-with-claude/token-counting)
for a request estimate.

The [legacy Claude package](https://github.com/anthropics/anthropic-tokenizer-typescript)
predates Claude 3. Its verified PAT requires the caller to normalize the input
with NFKC. The bare name `claude` is ambiguous and stays unsupported.

### Releases without a local mapping

Unknown versions return `None`. API availability alone does not establish
which split rules a model uses.

| Release reviewed | Status |
| --- | --- |
| [Qwen4-Max](https://qwen.ai/blog?id=qwen4-max) | The open 35B model has a reference tokenizer. The hosted Max model's split rules remain unverified. |
| [GLM-5.4](https://docs.bigmodel.cn/cn/update/new-releases) | The latest public GLM tokenizer verified here is 5.3 and 5.3 Flash. |
| [Grok 4.7](https://docs.grok.com/developers/models/grok-4.7) | The [tokenization API](https://docs.grok.com/developers/rest-api-reference/inference/other) returns token IDs and bytes. A standalone 4.x PAT remains unverified. |
| [Gemini 4](https://aistudio.google.com/docs/models) | Google's [local tokenizer loader](https://github.com/googleapis/python-genai/blob/main/google/genai/_local_tokenizer_loader.py) covers selected earlier models. A standalone rule for Gemini 4 remains unverified. |
| [Doubao Seed 2.2 Turbo and Seed Evolving](https://console.volcengine.com/ark/region%3Acn-beijing/docs/model-release-announcement) | The [Ark tokenization API](https://docs.volcengine.com/docs/ark/tokenization-api?lang=zh) documents token IDs. The local PAT for these releases remains unverified. |
| [Amazon Nova 2](https://docs.aws.amazon.com/nova/latest/nova2-userguide/what-is-nova-2.html) | Bedrock provides [CountTokens](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CountTokens.html) for supported models. A local pattern remains unverified. |
| [Apple Foundation Models](https://developer.apple.com/documentation/foundationmodels/managing-the-context-window) | The framework offers `tokenCount(for:)`. A count alone cannot establish pretoken boundaries. |
| [AI21 Jamba2 Mini](https://huggingface.co/ai21labs/AI21-Jamba2-Mini/blob/24cbbd23e3df170f254aa601d907cdf416ffd344/tokenizer.json) | The public configuration sets the pretokenizer to null. |
| [LongCat Flash Lite](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/b62b68827ead0b7fef3ba98b57f18484acaaec06/tokenizer.json) and [Trinity Large Thinking](https://huggingface.co/arcee-ai/Trinity-Large-Thinking/blob/6d0ca02131d134c9a94d8964ed57b6d088e9e655/tokenizer.json) | Additional ordered script splits are required. These models remain unsupported. |

## Scanning strategy

ASCII letter runs use portable SWAR (eight bytes at a time using integer
arithmetic) in a small inline wrapper. Only non-ASCII continuations enter the
out-of-line Unicode scanner, keeping its decoder and class-table state out of
ASCII call sites. o200k resolves the class-table handle once per non-ASCII word
and decodes case runs directly from the UTF-8 byte cursor while tracking
upper/shared and lower/shared phases in one forward scan. It remembers the
last shared-character boundary needed by the regex's greedy alternatives.
Whitespace runs are scanned once. Contraction matching dispatches directly on
ASCII bytes and retains Unicode case folding.

The public iterators still yield borrowed strings or byte ranges in order. The
internal UTF-8 decoder and class-table lookup use unchecked indexing to remove
redundant bounds checks. Their cursors originate from `str` and stay on character
boundaries. The decoder is tested against every Unicode scalar. The portable
scanner requires no padding or architecture-specific instructions.
Unicode properties come from `regex-syntax`, so they
match the reference regex engine's Unicode version.

## Optional SIMD

The non-default `simd` feature enables boundary-mask backends for each
supported architecture:

- AArch64 uses its baseline NEON instruction set.
- x86_64 selects AVX2 once at iterator construction when the CPU supports it.

```bash
cargo bench -p ffbpe-pat --features simd --bench scan -- specialized
```

Ten rules can use SIMD when the first 64-byte window is ASCII.
DeepSeek, Tekken v15, Command A+, ERNIE, MiniCPM5 and the literal-space
rule use scalar scanners. GPT-2 and r50k share a boundary calculation.
Llama 3, Qwen and Ling reuse cl100k's masks with family-specific
number grouping. Earlier Tekken and Kimi reuse o200k's uppercase and slash masks
with their own rules for contractions, numbers and punctuation. When a
whitespace run crosses a window, the scanner defers any boundary that could
change if another newline follows.

The implementation is intentionally conservative. Short inputs and inputs whose
first window contains non-ASCII use the scalar scanner for their full lifetime.
Later Unicode-containing windows temporarily return to the scalar scanner. The
feature has no effect outside AArch64 and x86_64, and disabling it removes all
SIMD code. The AArch64 targets supported by this workspace include NEON as a
baseline feature. AVX2 is not part of the x86_64 baseline, so its classifier is
never called without a successful runtime feature check.

The SWAR arithmetic, byte-dispatch strategy, and o200k phase approach are
adapted from [GigaToken](https://github.com/marcelroed/gigatoken) at commit
`fac0114b37120ec8a76362e9ee8e1c742aaafaef`, especially
[`fast/mod.rs`](https://github.com/marcelroed/gigatoken/blob/fac0114b37120ec8a76362e9ee8e1c742aaafaef/src/pretokenize/fast/mod.rs),
[`fast/cl100k.rs`](https://github.com/marcelroed/gigatoken/blob/fac0114b37120ec8a76362e9ee8e1c742aaafaef/src/pretokenize/fast/cl100k.rs), and
[`fast/o200k_family.rs`](https://github.com/marcelroed/gigatoken/blob/fac0114b37120ec8a76362e9ee8e1c742aaafaef/src/pretokenize/fast/o200k_family.rs), plus its
[`unicode.rs`](https://github.com/marcelroed/gigatoken/blob/fac0114b37120ec8a76362e9ee8e1c742aaafaef/src/pretokenize/unicode.rs) table-access strategy.
Its copyright and MIT license are retained in [LICENSE-GIGATOKEN](LICENSE-GIGATOKEN).

GigaToken's SIMD mask construction and boundary algebra informed the optional
GPT-2/r50k/cl100k/o200k backends. Its buffered span emission remains a separate
optimization candidate. A packed Unicode table was benchmarked but not adopted:
halving the table size did not offset the added nibble decoding cost. Dual-cursor
counting and BPE caches do not directly accelerate this crate's ordered streaming
iterator.

## Validation

```bash
cargo test -p ffbpe-pat
cargo test -p ffbpe-pat --features simd
cargo bench -p ffbpe-pat --bench scan -- specialized
```

Tests compare complete token streams and offsets against `fancy-regex`,
including exhaustive short class combinations, ASCII block boundaries and
tails, Unicode mixtures, marks, contractions, and trailing whitespace. The
benchmark consumes actual tokens and their byte lengths, covering English,
Chinese, mixed scripts, long ASCII runs, code, and case transitions.

From the FFBPE workspace root with the Python extension installed, run
`python -m pytest tests/test_model_patterns.py` to compare word counts
with Hugging Face Tokenizers offline. These tests run the original stages
in order, including the decimal and script splits that FFBPE combines into
a single expression.
