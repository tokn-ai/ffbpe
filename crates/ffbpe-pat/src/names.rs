use super::{Pattern, experimental};

/// A resolved split rule. Experimental aliases may reuse a verified scanner
/// or supply an expression that the caller runs through its regex fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatternMapping {
  pub family: &'static str,
  pub regex: &'static str,
  pub experimental: bool,
}

impl From<Pattern> for PatternMapping {
  fn from(pattern: Pattern) -> Self {
    Self {
      family: pattern.name(),
      regex: pattern.regex(),
      experimental: false,
    }
  }
}

impl PatternMapping {
  /// Resolve an exact name. An experimental name must be explicitly enabled.
  pub fn lookup(name: &str, include_experimental: bool) -> Option<Self> {
    if let Some(pattern) = Pattern::from_name(name) {
      return Some(pattern.into());
    }
    if !include_experimental {
      return None;
    }
    experimental::RULES.iter().find_map(|rule| {
      rule
        .names
        .iter()
        .any(|alias| alias.eq_ignore_ascii_case(name))
        .then(|| rule.mapping())
    })
  }

  /// Enumerate accepted names together with their verification status.
  pub fn iter(include_experimental: bool) -> impl Iterator<Item = (&'static str, Self)> {
    let verified = Pattern::ALL.into_iter().flat_map(|pattern| {
      pattern
        .names()
        .iter()
        .map(move |&alias| (alias, pattern.into()))
    });
    let extra = experimental::RULES
      .iter()
      .filter(move |_| include_experimental)
      .flat_map(|rule| {
        let mapping = rule.mapping();
        rule.names.iter().map(move |&alias| (alias, mapping))
      });
    verified.chain(extra)
  }
}

impl Pattern {
  /// Look up a PAT family or a verified model alias. No prefix guessing.
  ///
  /// This selects only pretoken boundaries. Model normalization, special
  /// tokens, vocabulary and merge rules remain the caller's responsibility.
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|pattern| {
      pattern
        .names()
        .iter()
        .any(|alias| alias.eq_ignore_ascii_case(name))
    })
  }

  /// Canonical family name, independent of any one model alias.
  pub const fn name(self) -> &'static str {
    self.names()[0]
  }

  /// Accepted names, starting with the canonical family name.
  pub const fn names(self) -> &'static [&'static str] {
    match self {
      Self::Gpt2 => &[
        "gpt2",
        "gpt-2",
        "claude-legacy",
        "claude-1",
        "claude-2",
        "claude-2.0",
        "claude-2.1",
        "granite-switch-4.2-preview",
        "ibm-granite/granite-switch-4.2-preview",
      ],
      Self::R50k => &["r50k", "r50k_base", "p50k_base", "p50k_edit"],
      Self::Cl100k => &[
        "cl100k",
        "cl100k_base",
        "gpt-3.5-turbo",
        "gpt-4",
        "text-embedding-ada-002",
        "text-embedding-3-small",
        "text-embedding-3-large",
      ],
      Self::O200k => &[
        "o200k",
        "o200k_base",
        "o200k_harmony",
        "gpt-oss-20b",
        "gpt-oss-120b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.3-codex",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
        "gpt-5.6",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "o1",
        "o1-mini",
        "o3",
        "o3-mini",
        "o4-mini",
        "llama4",
        "llama-4",
        "llama-4-maverick",
        "llama-4-scout",
        "minimax-m2.5",
        "minimax-m2.7",
        "minimax-m3",
        "minimax-m3.1-flash",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "phi-4-mini-instruct",
      ],
      Self::Llama3 => &[
        "llama3",
        "llama-3",
        "llama-3.1",
        "llama-3.2",
        "llama-3.3",
        "glm-4.5",
        "glm-4.5-air",
        "glm-4.6",
        "glm-4.6v",
        "glm-4.6v-flash",
        "glm-4.7",
        "glm-4.7-flash",
        "glm-5",
        "glm-5.1",
        "glm-5.2",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-5.3-bf16",
        "glm-5.3-flash-bf16",
        "zai-org/GLM-5.3",
        "zai-org/GLM-5.3-Flash",
        "phi-4",
        "phi-4-reasoning-plus",
        "microsoft/Phi-4-reasoning-plus",
        "olmo-3",
        "olmo-3.1-32b-instruct",
        "allenai/Olmo-3.1-32B-Instruct",
        "deepseek-r1-distill-llama-8b",
        "deepseek-r1-distill-llama-70b",
        "granite-4.0-h-small",
        "granite-4.1-8b",
        "ibm-granite/granite-4.1-8b",
        "lfm2.5-1.2b-instruct",
        "lfm3-1.7b",
        "LiquidAI/LFM3-1.7B",
        "smollm3-3b",
        "HuggingFaceTB/SmolLM3-3B",
        "rnj-1.5-instruct",
        "EssentialAI/rnj-1.5-instruct",
      ],
      Self::Qwen2 => &[
        "qwen2",
        "qwen2.5",
        "qwen3",
        "qwen3-coder",
        "qwen3-next",
        "qwen3-coder-next",
        "Qwen/Qwen3-Coder-Next",
        "qwen3-embedding-8b",
        "hunyuan-a13b-instruct",
        "grok-2",
        "grok2",
        "xai-org/grok-2",
        "deepseek-r1-distill-qwen-1.5b",
        "deepseek-r1-distill-qwen-7b",
        "deepseek-r1-distill-qwen-14b",
        "deepseek-r1-distill-qwen-32b",
        "deepseek-r1-0528-qwen3-8b",
        "minicpm-v-4_5",
        "mimo-v2.5",
        "mimo-v2.5-pro",
        "mimo-v2.6-pro-rl",
        "mimo-v2.6-flash-rl",
        "XiaomiMiMo/MiMo-V2.6-Pro-RL",
        "XiaomiMiMo/MiMo-V2.6-Flash-RL",
      ],
      Self::Qwen35 => &[
        "qwen3.5",
        "qwen3.6",
        "qwen3.8",
        "qwen3.8-27b",
        "qwen3.8-2.4t-a95b",
        "qwen3.8-flash-next",
        "qwen3.8-flash-next-fp8",
        "qwen4",
        "qwen-4",
        "qwen4-35b-a3b",
        "qwen4-35b-a3b-fp8",
        "Qwen/Qwen4-35B-A3B",
        "Qwen/Qwen4-35B-A3B-FP8",
        "nvidia/Qwen4-35B-A3B-NVFP4",
      ],
      Self::Tekken => &[
        "tekken",
        "mistral-small-3.2",
        "mistral-large-3",
        "mistral-small-4",
        "mistral-medium-3.5",
        "mistral-medium-3.5-128b",
        "devstral-2",
        "devstral-2-123b-instruct-2512",
        "nemotron-3",
        "nemotron-3.5-lightning",
        "nemotron-3.5-decision",
        "nemotron-3.5-bolt-74b-a9b",
        "nemotron-3.5-super-vl",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
      ],
      Self::KimiK2 => &[
        "kimi-k2",
        "kimi-k2.5",
        "kimi-k2.6",
        "kimi-k2.7-code",
        "kimi-k3",
        "kimi-k3.1-pro",
        "moonshotai/Kimi-K3",
        "moonshotai/Kimi-K3.1-Pro",
      ],
      Self::DeepSeekV3 => &[
        "deepseek-v3",
        "deepseek-v3.1",
        "deepseek-v3.2",
        "deepseek-r1",
        "deepseek-v4",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "deepseek-v4-pro-0813",
        "deepseek-v4-flash-0731",
        "deepseek-v4-flash-vision-exp",
        "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-1017",
        "deepseek-v4.1-flash-1214",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "hy3",
        "hy4",
        "hy4-flash",
        "hy4-preview",
        "hy4-base",
        "hy4-flash-base",
        "tencent/Hy4",
        "tencent/Hy4-flash",
        "step-3.7-flash",
        "step-5-preview",
        "stepfun-ai/Step-5-Preview",
        "intellect-4",
        "PrimeIntellect/INTELLECT-4",
      ],
      Self::TekkenV15 => &[
        "tekken-v15",
        "mistral-large-4",
        "mistral-large-4-1t-a52b",
        "mistral-large-4-1t-a52b-nvfp4",
        "mistralai/Mistral-Large-4-1T-A52B",
        "mistralai/Mistral-Large-4-1T-A52B-NVFP4",
        "nemochonk-nano-95b-a7b-preview",
        "nemochonk-flash-422b-a24b-preview",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "mistralai/NemoChonk-Flash-422B-A24B-Preview",
      ],
      Self::CommandAPlus => &[
        "command-a-plus",
        "command-a-plus-05-2026",
        "command-a-plus-05-2026-bf16",
        "command-a-plus-05-2026-fp8",
        "command-a-plus-05-2026-w4a4",
        "north-mini-code-1.0",
        "north-mini-code-1.0-fp8",
        "CohereLabs/command-a-plus-05-2026-bf16",
        "CohereLabs/North-Mini-Code-1.0",
      ],
      Self::Ernie55 => &["ernie-5.5-flash-preview", "baidu/ERNIE-5.5-Flash-Preview"],
      Self::MiniCpm5 => &[
        "minicpm5",
        "minicpm5-1b",
        "minicpm5-15b-a2.5b",
        "openbmb/MiniCPM5-1B",
        "openbmb/MiniCPM5-15B-A2.5B",
      ],
      Self::Ling => &[
        "ling-3.2-flash",
        "inclusionAI/Ling-3.2-flash",
        "ring-2.6-1t",
        "inclusionAI/Ring-2.6-1T",
      ],
      Self::SpaceSuffix => &[
        "space-suffix",
        "gemma-4",
        "gemma4",
        "gemma-4-e2b-it",
        "gemma-4-e4b-it",
        "gemma-4-12b-it",
        "gemma-4-26b-a4b-it",
        "gemma-4-31b-it",
        "google/gemma-4-12B-it",
        "google/gemma-4-26B-A4B-it",
        "google/gemma-4-31B-it",
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B-it",
        "nemotron-3.5-bolt-e2b",
        "nemotron-3.5-bolt-e4b",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        "sarvam-105b-1711",
        "sarvamai/sarvam-105b-1711",
        "zaya1.5-8b-diffusion",
        "Zyphra/ZAYA1.5-8B-Diffusion",
      ],
    }
  }
}
