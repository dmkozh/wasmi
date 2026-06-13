use alloc::{vec, vec::Vec};

/// Size in bytes of the pages used for dirty-region tracking.
///
/// Note: this is unrelated to the 64KiB Wasm page size; it is chosen to match
/// typical OS page granularity, giving fine-grained zeroing on buffer reuse.
const DIRTY_PAGE_SIZE: usize = 4096;
const DIRTY_PAGE_SHIFT: usize = 12;

/// Buffers at least this large participate in the reuse pool. For smaller
/// buffers a fresh zeroed allocation is cheap enough that tracking dirty
/// pages is not worth the bookkeeping.
const POOL_MIN_LEN: usize = 128 * 1024;

/// Maximum number of buffers retained per thread in the reuse pool.
const POOL_MAX_ENTRIES: usize = 8;

#[cfg(feature = "std")]
std::thread_local! {
    /// Per-thread pool of retired byte buffers, kept together with their
    /// dirty-page masks so that reuse only needs to zero the pages that were
    /// actually written by the previous user.
    static BUFFER_POOL: core::cell::RefCell<Vec<PooledBuffer>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

struct PooledBuffer {
    bytes: Vec<u8>,
    dirty_mask: Vec<u64>,
}

/// Returns the number of `u64` words needed for a dirty mask covering `len` bytes.
fn dirty_mask_words(len: usize) -> usize {
    // Number of pages, rounded up, then number of u64 words, rounded up.
    let pages = (len + DIRTY_PAGE_SIZE - 1) >> DIRTY_PAGE_SHIFT;
    (pages + 63) / 64
}

/// A byte buffer backing a Wasm linear memory.
///
/// The buffer's observable semantics are those of a plain zero-initialized
/// `Vec<u8>` that is zero-extended on `grow`. Internally, large buffers are
/// recycled through a per-thread pool together with a page-granular dirty
/// mask: every write to the buffer must be reported via one of the
/// `mark_dirty_*` methods (the interpreter and the embedder-facing memory
/// APIs do this), and on reuse only the dirty pages are zeroed. This avoids
/// re-zeroing entire large linear memories (typically ~1MiB for Rust-compiled
/// contracts, of which only a few pages are ever touched) on every module
/// instantiation.
#[derive(Debug)]
pub struct ByteBuffer {
    bytes: Vec<u8>,
    /// Bitmask with one bit per [`DIRTY_PAGE_SIZE`] page of `bytes`, set if
    /// the page may contain non-zero data. Writes outside the executor must
    /// conservatively over-approximate (e.g. mark everything) if the precise
    /// range is unknown.
    dirty_mask: Vec<u64>,
}

impl ByteBuffer {
    /// Creates a new zeroed byte buffer with the given initial length.
    pub fn new(initial_len: usize) -> Self {
        #[cfg(feature = "std")]
        if initial_len >= POOL_MIN_LEN {
            let pooled = BUFFER_POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                let pos = pool.iter().position(|entry| entry.bytes.len() == initial_len);
                pos.map(|pos| pool.swap_remove(pos))
            });
            if let Some(mut pooled) = pooled {
                Self::zero_dirty_pages(&mut pooled.bytes, &mut pooled.dirty_mask);
                debug_assert!(pooled.bytes.iter().all(|b| *b == 0));
                return Self {
                    bytes: pooled.bytes,
                    dirty_mask: pooled.dirty_mask,
                };
            }
        }
        Self {
            bytes: vec![0x00_u8; initial_len],
            dirty_mask: vec![0u64; dirty_mask_words(initial_len)],
        }
    }

    /// Zeroes all pages of `bytes` whose bit is set in `dirty_mask` and
    /// clears the mask.
    fn zero_dirty_pages(bytes: &mut [u8], dirty_mask: &mut [u64]) {
        let len = bytes.len();
        for (word_idx, word) in dirty_mask.iter_mut().enumerate() {
            let mut w = *word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let page = (word_idx << 6) | bit;
                let start = page << DIRTY_PAGE_SHIFT;
                if start >= len {
                    break;
                }
                let end = core::cmp::min(start + DIRTY_PAGE_SIZE, len);
                bytes[start..end].fill(0);
            }
            *word = 0;
        }
    }

    /// Marks the byte range `[start, start + len)` as dirty.
    ///
    /// Out-of-bounds parts of the range are ignored (an out-of-bounds write
    /// traps without writing, so it cannot dirty anything).
    #[inline]
    pub fn mark_dirty_range(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = start >> DIRTY_PAGE_SHIFT;
        let last = (start.saturating_add(len - 1)) >> DIRTY_PAGE_SHIFT;
        for page in first..=last {
            let word_idx = page >> 6;
            if let Some(word) = self.dirty_mask.get_mut(word_idx) {
                *word |= 1u64 << (page & 63);
            } else {
                break;
            }
        }
    }

    /// Marks the whole buffer as dirty.
    ///
    /// Used by APIs handing out unrestricted mutable access to the buffer,
    /// where the written range is unknown.
    #[inline]
    pub fn mark_all_dirty(&mut self) {
        self.dirty_mask.fill(u64::MAX);
    }

    /// Returns the dirty-page mask for direct manipulation by the interpreter
    /// core (which caches a pointer to it alongside the data pointer).
    pub(crate) fn dirty_mask_mut(&mut self) -> &mut [u64] {
        &mut self.dirty_mask[..]
    }

    /// Returns both the data bytes and the dirty-page mask.
    ///
    /// Used by the interpreter core, which writes through the data slice and
    /// marks the affected pages in the mask itself, per executed operation.
    pub(crate) fn data_and_dirty_mut(&mut self) -> (&mut [u8], &mut [u64]) {
        (&mut self.bytes[..], &mut self.dirty_mask[..])
    }

    /// Grows the byte buffer to the given `new_size`.
    ///
    /// # Panics
    ///
    /// If the current size of the [`ByteBuffer`] is larger than `new_size`.
    pub fn grow(&mut self, new_size: usize) {
        assert!(new_size >= self.len());
        self.bytes.resize(new_size, 0x00_u8);
        // Newly appended bytes are zeroed, so they start out clean; the
        // existing mask contents stay valid. Note the previous last page may
        // have been partial: its dirty bit (if any) keeps covering the bytes
        // newly exposed within that page, which is conservative and correct.
        self.dirty_mask.resize(dirty_mask_words(new_size), 0u64);
    }

    /// Returns the length of the byte buffer in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns a shared slice to the bytes underlying to the byte buffer.
    pub fn data(&self) -> &[u8] {
        &self.bytes[..]
    }

    /// Returns an exclusive slice to the bytes underlying to the byte buffer.
    ///
    /// # Note
    ///
    /// This does NOT mark anything dirty by itself; callers that write
    /// through the returned slice are responsible for calling
    /// [`ByteBuffer::mark_dirty_range`] or [`ByteBuffer::mark_all_dirty`]
    /// accordingly. (All in-crate callers do; the embedder-facing
    /// `Memory::data_mut` conservatively marks everything.)
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[..]
    }
}

impl Drop for ByteBuffer {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        if self.bytes.len() >= POOL_MIN_LEN {
            let bytes = core::mem::take(&mut self.bytes);
            let dirty_mask = core::mem::take(&mut self.dirty_mask);
            BUFFER_POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.len() < POOL_MAX_ENTRIES {
                    pool.push(PooledBuffer { bytes, dirty_mask });
                }
            });
        }
    }
}
