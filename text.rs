// SPDX-License-Identifier: MIT
// A per-frontend tokenizer. The C++ caller pins the exact tokenizer bytes.
// No Rust allocation crosses the caller's allocator or outlives this handle.
use std::{panic::catch_unwind, ptr, slice, str};
use tokenizers::{utils::parallelism, Tokenizer};

const VOCAB: usize = 131072;
const ADDED: usize = 1000;

pub struct Text {
    tokenizer: Tokenizer,
    pieces: Vec<Vec<u8>>,
}

impl Text {
    fn new(blob: &[u8]) -> Option<Self> {
        parallelism::set_parallelism(false);
        let tokenizer = Tokenizer::from_bytes(blob).ok()?;
        let extra = tokenizer.get_added_tokens_decoder();
        if tokenizer.get_vocab_size(true) != VOCAB || extra.len() != ADDED {
            return None;
        }
        // ByteLevel maps the bytes outside the three printable ranges,
        // in order, to code points starting at U+0100. A single token can
        // end inside a UTF-8 character. Let FLM join the original bytes.
        let mut bytes = [None; 512];
        let mut next = 256;
        for b in 0..=255u8 {
            let code = match b {
                33..=126 | 161..=172 | 174..=255 => b as usize,
                _ => {
                    next += 1;
                    next - 1
                }
            };
            bytes[code] = Some(b);
        }
        let mut pieces = Vec::with_capacity(VOCAB);
        for id in 0..VOCAB as u32 {
            let piece = if (id as usize) < ADDED {
                extra.get(&id)?.content.as_bytes().to_vec()
            } else {
                tokenizer
                    .id_to_token(id)?
                    .chars()
                    .map(|c| bytes.get(c as usize).copied().flatten())
                    .collect::<Option<Vec<u8>>>()?
            };
            if piece.is_empty() {
                return None;
            }
            pieces.push(piece);
        }
        Some(Self { tokenizer, pieces })
    }
}

// Only private calls from the provider. All buffers must cover the given
// lengths. The handle is destroyed after the last callback on this frontend.
#[no_mangle]
pub unsafe extern "C" fn nemotron_text_new(blob: *const u8, len: usize) -> *mut Text {
    if blob.is_null() || len != 17077484 {
        return ptr::null_mut();
    }
    catch_unwind(|| Text::new(slice::from_raw_parts(blob, len)))
        .ok()
        .flatten()
        .map_or(ptr::null_mut(), |v| Box::into_raw(Box::new(v)))
}

#[no_mangle]
pub unsafe extern "C" fn nemotron_text_free(handle: *mut Text) {
    if !handle.is_null() {
        let _ = catch_unwind(|| drop(Box::from_raw(handle)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn nemotron_text_encode(
    handle: *const Text,
    data: *const u8,
    len: usize,
    out: *mut i32,
    capacity: usize,
) -> isize {
    if handle.is_null() || data.is_null() || out.is_null() || len > 1048576 {
        return -1;
    }
    catch_unwind(|| {
        let input = str::from_utf8(slice::from_raw_parts(data, len)).ok()?;
        let encoding = (*handle).tokenizer.encode(input, false).ok()?;
        let ids = encoding.get_ids();
        if ids.len() > capacity || ids.iter().any(|&v| v as usize >= VOCAB) {
            return None;
        }
        ptr::copy_nonoverlapping(ids.as_ptr().cast::<i32>(), out, ids.len());
        Some(ids.len() as isize)
    })
    .ok()
    .flatten()
    .unwrap_or(-1)
}

// The immutable returned span belongs to the tokenizer instance.
#[no_mangle]
pub unsafe extern "C" fn nemotron_text_piece(
    handle: *const Text,
    id: u32,
    length: *mut usize,
) -> *const u8 {
    if handle.is_null() || length.is_null() {
        return ptr::null();
    }
    match (&(*handle).pieces).get(id as usize) {
        Some(piece) => {
            *length = piece.len();
            piece.as_ptr()
        }
        None => ptr::null(),
    }
}
