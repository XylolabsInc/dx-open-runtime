//! Read-only mappings over immutable sources.

use crate::Reader;
use crate::reader::{BLOCK, padded, verify_block};
#[cfg(target_os = "linux")]
use crate::schema::Policy;
#[cfg(not(target_os = "linux"))]
use crate::schema::Unsupported;
use crate::schema::{Limit, Result, check};
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
use std::fs::File;
use std::io;
use std::ops::{Deref, Range};
use std::ptr::{self, NonNull};

/// A read-only, verified view of a row's unpadded bytes. It owns its mapping and
/// can outlive the reader. Dropping the last owner releases the mapping.
pub struct MappedBytes {
    mapping: Option<Mapping>,
    range: Range<usize>,
}

impl MappedBytes {
    pub fn as_slice(&self) -> &[u8] {
        self.mapping
            .as_ref()
            .map_or(&[], |map| &map.bytes()[self.range.clone()])
    }
}

impl AsRef<[u8]> for MappedBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Deref for MappedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

struct Mapping {
    pointer: NonNull<u8>,
    len: usize,
}

// SAFETY: The region is read-only and its backing file is immutable for the
// mapping's lifetime. Any thread may destroy this uniquely owned mapping.
unsafe impl Send for Mapping {}

// SAFETY: A shared reference can only read immutable bytes. Borrowing the region
// prevents Drop while those bytes can be read.
unsafe impl Sync for Mapping {}

impl Mapping {
    fn bytes(&self) -> &[u8] {
        // SAFETY: The pointer and length describe a live read-only mapping
        // within immutable file contents. Length is at most isize::MAX.
        unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: This object uniquely owns the complete mapped region.
        let _ = unsafe { munmap(self.pointer.as_ptr().cast(), self.len) };
    }
}

impl Reader {
    /// Map a half-open byte range and check every intersecting XyloQ block.
    /// Linux backing files must have write, grow and shrink seals.
    pub fn map_range(&self, name: &str, range: Range<u64>) -> Result<MappedBytes> {
        // SAFETY: map_verified checks the permanent kernel seals before mapping.
        unsafe { self.map_verified(name, range, true) }
    }

    /// Map and verify a range from an externally managed immutable file.
    ///
    /// # Safety
    ///
    /// The caller must ensure the selected backing inode remains immutable
    /// from this call until the returned mapping is dropped. Its contents and
    /// size must be stable, including against writes by other descriptors or
    /// processes. This applies to the external part inode for a detached row.
    /// An atomic replacement that leaves the mapped inode intact is permitted.
    pub unsafe fn map_immutable_range(&self, name: &str, range: Range<u64>) -> Result<MappedBytes> {
        // SAFETY: The caller guarantees stability of the selected backing inode.
        unsafe { self.map_verified(name, range, false) }
    }

    /// If seals are not required, the caller must keep the selected inode immutable.
    unsafe fn map_verified(
        &self,
        name: &str,
        range: Range<u64>,
        require_seals: bool,
    ) -> Result<MappedBytes> {
        let row = self.range_row(name, &range)?;
        if range.is_empty() {
            return Ok(MappedBytes {
                mapping: None,
                range: 0..0,
            });
        }
        let (file, row_offset, expected_len) = self.mapping_file(row)?;
        if require_seals {
            check_seals(&file)?;
        }
        // On the safe path the inode may have changed before the seals were set.
        check(
            file.metadata()?.len() == expected_len,
            "mapped file length changed",
        )?;
        let first = range.start / BLOCK;
        let block_start = first * BLOCK;
        let block_end = (range.end.div_ceil(BLOCK) * BLOCK).min(padded(row.len));
        let start = row_offset + block_start;
        let end = row_offset + block_end;
        check(end <= expected_len, "mapped range extent")?;
        let page_size = rustix::param::page_size() as u64;
        let page_start = start - start % page_size;
        let len = usize::try_from(end - page_start)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Limit("mapped range size"))?;
        // SAFETY: The selected inode is immutable and the checked range is
        // within its extent. This read-only mapping has a page-aligned offset,
        // and does not request a fixed virtual address.
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::PRIVATE,
                &file,
                page_start,
            )
        }
        .map_err(io::Error::from)?;
        let Some(pointer) = NonNull::new(ptr.cast()) else {
            // SAFETY: On this path the kernel returned a mapping at address zero.
            let _ = unsafe { munmap(ptr, len) };
            return Err(Limit("mapped null address"));
        };
        let mapping = Mapping { pointer, len };
        let first_byte = (start - page_start) as usize;
        for (relative, block) in mapping.bytes()[first_byte..]
            .chunks(BLOCK as usize)
            .enumerate()
        {
            let index = first as usize + relative;
            let raw = (row.len - index as u64 * BLOCK).min(BLOCK) as usize;
            let (data, pad) = block.split_at(raw);
            verify_block(row, index, data, pad)?;
        }
        let lo = (row_offset + range.start - page_start) as usize;
        let hi = (row_offset + range.end - page_start) as usize;
        Ok(MappedBytes {
            mapping: Some(mapping),
            range: lo..hi,
        })
    }
}

#[cfg(target_os = "linux")]
fn check_seals(file: &File) -> Result<()> {
    use rustix::fs::{SealFlags, fcntl_get_seals};
    let required = SealFlags::WRITE | SealFlags::SHRINK | SealFlags::GROW;
    let seals = match fcntl_get_seals(file) {
        Ok(seals) => seals,
        Err(rustix::io::Errno::INVAL | rustix::io::Errno::OPNOTSUPP) => {
            return Err(Policy("mapping requires a sealed file"));
        }
        Err(error) => return Err(io::Error::from(error).into()),
    };
    if seals.contains(required) {
        Ok(())
    } else {
        Err(Policy("mapping requires write, grow and shrink seals"))
    }
}

#[cfg(not(target_os = "linux"))]
fn check_seals(_: &File) -> Result<()> {
    Err(Unsupported("kernel-sealed mapping".into()))
}
