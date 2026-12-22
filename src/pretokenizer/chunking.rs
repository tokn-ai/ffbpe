//! File offsets for independent pretokenization. An offset on a UTF-8 boundary
//! alone can still break a word, a lookahead, or a special token.

use std::{fs::File, io::{Read, Seek, SeekFrom}, path::Path};

use memchr::{memchr, memchr2_iter, memmem};

use super::{BoundaryMode, ChunkHint, ChunkOptions, KnownPattern, PreTokenizer, special_token_pattern};
use crate::MyResult;

const WINDOW: usize = 4096;

/// Low-level helper without a PAT. Prefer PreTokenizer::find_chunk_boundaries
/// for independent tokenization of the resulting chunks.
#[hotpath::measure]
pub fn _find_chunk_boundaries<P: AsRef<Path>>(
  path: P, desired_num_chunks: usize, split_special_token: &str,
) -> MyResult<Vec<u64>> {
  _find_chunk_boundaries_with_options(path, ChunkOptions::count(desired_num_chunks), split_special_token)
}

/// With no tokenizer, auto retains the legacy EOT, line, then UTF-8 policy.
pub fn _find_chunk_boundaries_with_options<P: AsRef<Path>>(
  path: P, options: ChunkOptions, split_special_token: &str,
) -> MyResult<Vec<u64>> {
  find_offsets(path.as_ref(), options, split_special_token, None)
}

pub(super) fn find_offsets(
  path: &Path, options: ChunkOptions, marker: &str, tokenizer: Option<&PreTokenizer>,
) -> MyResult<Vec<u64>> {
  let mut file = File::open(path)?;
  let size = file.metadata()?.len();
  let count = (options.chunk_count(size) as u64).min(size);
  if count <= 1 {
    return Ok(vec![0, size]);
  }
  let stride = match options.hint {
    ChunkHint::Count(_) => size / count,
    ChunkHint::Size(bytes) => bytes,
  };

  let auto = options.boundary == BoundaryMode::Auto;
  if auto && let Some(pre) = tokenizer {
    // Rust callers can override the literal special-token regex. Its new
    // lookaround and overlap behavior cannot be inferred from the originals.
    if pre.special_tokens.iter().any(String::is_empty)
      || pre.re_special_tokens.as_str() != special_token_pattern(&pre.special_tokens)
    {
      return Ok(vec![0, size]);
    }
  }

  let align_marker = match options.boundary {
    BoundaryMode::Eot => true,
    BoundaryMode::Auto => tokenizer.is_none_or(|pre| safe_marker(pre, marker)),
    BoundaryMode::Line | BoundaryMode::Utf8 => false,
  };
  if align_marker && !marker.is_empty() {
    let finder = memmem::Finder::new(marker);
    let cuts = aligned_offsets(&mut file, size, count, stride, marker.len() - 1, |buf, range| {
      finder.find(&buf[range.start..]).map(|i| range.start + i).filter(|&i| i < range.end)
    })?;
    if !auto || cuts.len() > 2 {
      return Ok(cuts);
    }
  }

  if auto && let Some(pre) = tokenizer {
    let Some(pattern) = KnownPattern::recognize(pre.re_pat.as_str()) else {
      // A custom regex can depend on arbitrary context, including file anchors.
      return Ok(vec![0, size]);
    };
    let allow_space = !pre.special_tokens.iter().any(|s| s.contains(' '));
    let allow_lf = !pre.special_tokens.iter().any(|s| s.contains('\n'));
    if pattern == KnownPattern::SpaceSuffix {
      if !allow_space {
        return Ok(vec![0, size]);
      }
      // Gemma attaches a literal space to the preceding span. All other
      // whitespace, including line breaks, can occur inside the span.
      return aligned_offsets(&mut file, size, count, stride, 0, |buf, range| {
        memchr(b' ', &buf[range.start - 1..range.end - 1]).map(|i| range.start + i)
      });
    }
    // The other verified PATs can attach a space to the following word.
    // Whitespace runs and punctuation suffixes like "!\n/" must stay intact.
    return aligned_offsets(&mut file, size, count, stride, 4, |buf, range| {
      for pos in memchr2_iter(b' ', b'\n', &buf[range.clone()]).map(|i| range.start + i) {
        if buf[pos] == b' ' && allow_space && non_whitespace_before(buf, pos) {
          return Some(pos);
        }
        if buf[pos] == b'\n' && allow_lf && non_whitespace_before(buf, pos)
          && let Some(next) = first_char(&buf[pos + 1..])
          && next != '/' && !next.is_whitespace()
        {
          return Some(pos + 1);
        }
      }
      None
    });
  }

  let mut cuts = vec![0];
  for index in 1..count {
    let target = index * stride;
    let cut = match options.boundary {
      BoundaryMode::Auto | BoundaryMode::Line => _align_line_boundary(&mut file, target, size, WINDOW)?,
      BoundaryMode::Utf8 => _align_utf8_boundary(&mut file, target, size)?,
      BoundaryMode::Eot => break,
    };
    cuts.push(cut);
  }
  cuts.push(size);
  cuts.sort_unstable();
  cuts.dedup();
  Ok(cuts)
}

fn safe_marker(pre: &PreTokenizer, marker: &str) -> bool {
  // A marker embedded in a longer special, or overlapping an earlier match
  // (including itself), may start inside the token chosen by the regex.
  pre.special_tokens.iter().any(|s| s == marker)
    && !pre.special_tokens.iter().any(|s| {
      s.char_indices().skip(1).any(|(i, _)| s[i..].starts_with(marker) || marker.starts_with(&s[i..]))
    })
}

fn first_char(bytes: &[u8]) -> Option<char> {
  let width = match *bytes.first()? {
    0..=0x7f => 1,
    0xc2..=0xdf => 2,
    0xe0..=0xef => 3,
    0xf0..=0xf4 => 4,
    _ => return None,
  };
  std::str::from_utf8(bytes.get(..width)?).ok()?.chars().next()
}

fn non_whitespace_before(bytes: &[u8], pos: usize) -> bool {
  let prev = &bytes[pos.saturating_sub(4)..pos];
  let Some(i) = prev.iter().rposition(|b| b & 0xc0 != 0x80) else { return false };
  first_char(&prev[i..]).is_some_and(|ch| !ch.is_whitespace())
}

/// Search forward from each hint with one scalar of left context and the
/// requested lookahead. Skip hints already covered by a long unsplittable run.
fn aligned_offsets(
  file: &mut File, size: u64, count: u64, stride: u64, lookahead: usize,
  find: impl Fn(&[u8], std::ops::Range<usize>) -> Option<usize>,
) -> MyResult<Vec<u64>> {
  let mut cuts = vec![0];
  let mut buffer = vec![0; 4 + WINDOW + lookahead];
  let mut target = stride;
  let mut index = 1;
  while target < size && index < count {
    let start = target.saturating_sub(4);
    let len = (size - start).min(buffer.len() as u64) as usize;
    file.seek(SeekFrom::Start(start))?;
    file.read_exact(&mut buffer[..len])?;
    let end = target.saturating_add(WINDOW as u64).min(size);
    while target < end && index < count {
      let range = (target - start) as usize..(end - start) as usize;
      let Some(pos) = find(&buffer[..len], range) else {
        target = end;
        break;
      };
      let cut = start + pos as u64;
      cuts.push(cut);
      index = cut / stride + 1;
      target = index.saturating_mul(stride);
    }
  }
  cuts.push(size);
  Ok(cuts)
}

fn _align_line_boundary(file: &mut File, boundary: u64, file_size: u64, window_size: usize) -> MyResult<u64> {
  if boundary == 0 || boundary >= file_size {
    return Ok(boundary);
  }
  file.seek(SeekFrom::Start(boundary - 1))?;
  let mut previous = [0; 1];
  file.read_exact(&mut previous)?;
  if previous[0] == b'\n' {
    return Ok(boundary);
  }
  let mut buffer = vec![0; window_size];
  let bytes_read = file.read(&mut buffer)?;
  if let Some(pos) = memchr(b'\n', &buffer[..bytes_read]) {
    return Ok((boundary + pos as u64 + 1).min(file_size));
  }
  _align_utf8_boundary(file, boundary, file_size)
}

fn _align_utf8_boundary(file: &mut File, mut boundary: u64, file_size: u64) -> MyResult<u64> {
  if boundary == 0 || boundary >= file_size {
    return Ok(boundary);
  }
  let mut buffer = [0; 4];
  file.seek(SeekFrom::Start(boundary))?;
  let bytes_read = file.read(&mut buffer)?;
  for byte in buffer.iter().take(bytes_read) {
    if byte & 0b1100_0000 != 0b1000_0000 {
      return Ok(boundary);
    }
    boundary += 1;
  }
  Ok(boundary.min(file_size))
}
