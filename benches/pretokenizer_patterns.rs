use ffbpe::pretokenizer::KnownPattern;

pub const UNKNOWN_PAT_STR: &str =
  r"\p{L}+|\p{N}{1,4}|[^\s\p{L}\p{N}]+|\s+";

pub fn patterns() -> impl Iterator<Item = (&'static str, &'static str)> {
  KnownPattern::ALL.into_iter()
    .map(|pattern| (pattern.name(), pattern.regex()))
    .chain([("unknown", UNKNOWN_PAT_STR)])
}

pub const DATASETS: [(&str, &str); 2] = [
  ("english", "fixtures/tinystories_sample_5M.txt"),
  (
    "chinese",
    "fixtures/TinyStories_all_data_zh_1M-sample.txt",
  ),
];
