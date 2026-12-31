//! C ABI for the safe XyloQ reader.
use std::cell::RefCell;
use std::ffi::{CString, OsStr, c_char};
use std::os::unix::ffi::OsStrExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::{ptr, slice, str};
use xyloq::{Error, OpenOptions, Reader, TrustPolicy};

const OK: i32 = 0;
const NOT_FOUND: i32 = 1;
const ARGUMENT: i32 = 7;
const INTERNAL: i32 = 8;

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

pub struct Handle {
    reader: Reader,
    program_names: Vec<String>,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Bytes {
    data: *const u8,
    length: usize,
}

impl From<&str> for Bytes {
    fn from(s: &str) -> Self {
        Self {
            data: s.as_ptr(),
            length: s.len(),
        }
    }
}

#[repr(C)]
pub struct Options {
    metadata_budget: u64,
    public_keys: *const [u8; 32],
    public_key_count: usize,
    expected_root: *const [u8; 32],
    flags: u32,
}

#[repr(C)]
pub struct Row {
    offset: u64,
    length: u64,
    shape: [u32; 8],
    part: u16,
    dtype: u8,
    rank: u8,
}

#[repr(C)]
pub struct Program {
    name: Bytes,
    function: Bytes,
    backend: Bytes,
    schedule: Bytes,
    version: u32,
    devices: u32,
}

struct Failure(i32, String);
type Result<T> = std::result::Result<T, Failure>;

impl From<xyloq::Error> for Failure {
    fn from(e: xyloq::Error) -> Self {
        let code = match e {
            Error::Invalid(_) => 2,
            Error::Unsupported(_) => 3,
            Error::Policy(_) => 4,
            Error::Limit(_) => 5,
            Error::Io(_) => 6,
        };
        Self(code, e.to_string())
    }
}

fn required(present: bool, field: &str) -> Result<()> {
    if present {
        Ok(())
    } else {
        Err(Failure(ARGUMENT, field.into()))
    }
}

fn publish(result: Result<()>) -> i32 {
    let (code, message) = match result {
        Ok(()) => (OK, String::new()),
        Err(Failure(code, message)) => (code, message),
    };
    LAST.with(|last| {
        *last.borrow_mut() = CString::new(message.replace('\0', "?")).unwrap_or_default()
    });
    code
}

fn boundary(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => publish(result),
        Err(_) => publish(Err(Failure(INTERNAL, "panic at the C ABI".into()))),
    }
}

/// The caller supplies a live, non-mutated input allocation as declared in the header.
unsafe fn input<'a, T>(data: *const T, size: usize) -> Result<&'a [T]> {
    if size == 0 {
        return Ok(&[]);
    }
    required(
        !data.is_null() && data.is_aligned() && size <= isize::MAX as usize / size_of::<T>(),
        "invalid input slice",
    )?;
    // SAFETY: The C contract requires that this checked extent be initialized and readable.
    Ok(unsafe { slice::from_raw_parts(data, size) })
}

/// The caller keeps the handle live for the operation.
unsafe fn handle<'a>(ptr: *const Handle) -> Result<&'a Handle> {
    required(!ptr.is_null() && ptr.is_aligned(), "invalid handle")?;
    // SAFETY: The caller passes a live handle allocated by xyloq_open.
    Ok(unsafe { &*ptr })
}

unsafe fn name<'a>(value: Bytes) -> Result<&'a str> {
    // SAFETY: A row-name slice obeys the same validity contract as any input slice.
    let bytes = unsafe { input(value.data, value.length)? };
    str::from_utf8(bytes).map_err(|_| Failure(ARGUMENT, "row name must be UTF-8".into()))
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_open(
    path: Bytes,
    options: *const Options,
    out: *mut *mut Handle,
) -> i32 {
    boundary(|| {
        required(
            !out.is_null() && out.is_aligned(),
            "invalid output handle pointer",
        )?;
        // SAFETY: A valid output pointer refers to writable handle storage.
        unsafe {
            out.write(ptr::null_mut());
        }
        // SAFETY: The caller supplies a readable path slice and valid optional options.
        let bytes = unsafe { input(path.data, path.length)? };
        required(
            !bytes.is_empty() && !bytes.contains(&0),
            "invalid file path",
        )?;
        let path = Path::new(OsStr::from_bytes(bytes));
        let mut config = OpenOptions::default();
        if !options.is_null() {
            required(options.is_aligned(), "misaligned open options")?;
            // SAFETY: The caller supplies a readable Options record for a non-null pointer.
            let options = unsafe { &*options };
            required(options.flags & !1 == 0, "unknown open flag")?;
            if options.metadata_budget != 0 {
                config.metadata_budget = usize::try_from(options.metadata_budget)
                    .map_err(|_| Failure(ARGUMENT, "metadata budget width".into()))?;
            }
            // SAFETY: Buffers referenced by options obey the input slice contract.
            let keys = unsafe { input(options.public_keys, options.public_key_count)? };
            required(
                options.expected_root.is_null() || options.expected_root.is_aligned(),
                "misaligned root",
            )?;
            // SAFETY: A non-null root points to an initialized digest.
            let root = unsafe { options.expected_root.as_ref().copied() };
            config.trust = TrustPolicy {
                expected_root: root,
                require_signature: options.flags & 1 != 0,
                public_keys: keys.to_vec(),
            };
        }
        let reader = Reader::open_with(path, &config)?;
        let program_names = reader.programs().map(|p| p.name.to_owned()).collect();
        let handle = Box::into_raw(Box::new(Handle {
            reader,
            program_names,
        }));
        // SAFETY: The validated out pointer has not changed during this call.
        unsafe {
            out.write(handle);
        }
        Ok(())
    })
}

/// # Safety
/// The non-null handle must be live and have no outstanding borrows or operations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_close(ptr: *mut Handle) {
    if !ptr.is_null() {
        // SAFETY: The C contract requires exactly the pointer returned by open, closed once.
        drop(unsafe { Box::from_raw(ptr) });
    }
}

/// # Safety
/// The handle must be live for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_verify(ptr: *const Handle) -> i32 {
    boundary(|| {
        // SAFETY: The caller keeps the handle live.
        Ok(unsafe { handle(ptr)? }.reader.verify()?)
    })
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_find_row(ptr: *const Handle, row: Bytes, out: *mut Row) -> i32 {
    boundary(|| {
        required(!out.is_null() && out.is_aligned(), "invalid row output")?;
        // SAFETY: The handle and name remain valid for this call.
        let (model, key) = unsafe { (handle(ptr)?, name(row)?) };
        let found = model
            .reader
            .row(key)
            .ok_or_else(|| Failure(NOT_FOUND, "unknown row".into()))?;
        let mut shape = [0; 8];
        let rank = found.shape().len();
        for (slot, size) in shape.iter_mut().zip(found.shape()) {
            *slot = size;
        }
        let dtype = xyloq::TYPES
            .iter()
            .position(|&t| t == found.dtype)
            .expect("validated row type");
        // SAFETY: The caller owns the aligned writable output.
        unsafe {
            out.write(Row {
                offset: found.offset,
                length: found.len,
                shape,
                part: found.part as u16,
                dtype: dtype as u8,
                rank: rank as u8,
            });
        }
        Ok(())
    })
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_read_range(
    ptr: *const Handle,
    row: Bytes,
    offset: u64,
    output: *mut u8,
    length: usize,
) -> i32 {
    boundary(|| {
        // SAFETY: The handle and row name remain live, separate from output.
        let (model, key) = unsafe { (handle(ptr)?, name(row)?) };
        if length == 0 {
            return Ok(model.reader.read_range(key, offset, &mut [])?);
        }
        required(
            !output.is_null() && length <= isize::MAX as usize,
            "invalid range output",
        )?;
        // SAFETY: The header requires a distinct writable output allocation. Read::copy_range
        // uses Write, so it writes using pointer copies without reading uninitialized output.
        let dest = Output {
            pointer: output,
            remaining: length,
        };
        let end = offset
            .checked_add(length as u64)
            .ok_or(Error::Invalid("row range"))?;
        Ok(model.reader.copy_range(key, offset..end, dest)?)
    })
}

struct Output {
    pointer: *mut u8,
    remaining: usize,
}

impl std::io::Write for Output {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = bytes.len().min(self.remaining);
        if n != 0 {
            // SAFETY: The caller's buffer is disjoint from Rust's verified block buffer.
            // We write at most the remaining extent and never read the C allocation.
            self.pointer = unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), self.pointer, n);
                self.pointer.add(n)
            };
            self.remaining -= n;
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// # Safety
/// Pointers must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_program_count(ptr: *const Handle, out: *mut usize) -> i32 {
    boundary(|| {
        required(
            !out.is_null() && out.is_aligned(),
            "invalid program count output",
        )?;
        // SAFETY: The caller keeps the handle live and supplies valid output storage.
        unsafe {
            out.write(handle(ptr)?.program_names.len());
        }
        Ok(())
    })
}

/// # Safety
/// Pointers must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_program_at(
    ptr: *const Handle,
    index: usize,
    out: *mut Program,
) -> i32 {
    boundary(|| {
        required(!out.is_null() && out.is_aligned(), "invalid program output")?;
        // SAFETY: The caller keeps the handle live while using borrowed fields.
        let model = unsafe { handle(ptr)? };
        let key = model
            .program_names
            .get(index)
            .ok_or_else(|| Failure(NOT_FOUND, "unknown program index".into()))?;
        let p = model.reader.program(key).expect("listed program");
        // SAFETY: The caller owns the aligned writable output.
        unsafe {
            out.write(Program {
                name: p.name.into(),
                function: p.function.into(),
                backend: p.backend.into(),
                schedule: p.schedule.into(),
                version: p.version,
                devices: p.devices,
            });
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn xyloq_last_error() -> *const c_char {
    LAST.with(|message| message.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn xyloq_abi_version() -> u32 {
    1
}

#[repr(C)]
pub struct Placement {
    slot: u32,
    address: u64,
}

#[repr(C)]
pub struct Placements {
    data: *const Placement,
    count: usize,
}

#[repr(C)]
pub struct Buffer {
    data: *mut u8,
    length: usize,
}

#[repr(C)]
pub struct StateBinding {
    name: Bytes,
    initializer: Bytes,
    position: usize,
    slot: u32,
    maximum_bytes: u64,
    initial: [u32; 8],
    maximum: [u32; 8],
    rank: u8,
    dtype: u8,
}

unsafe fn map_range(
    ptr: *const Handle,
    row: Bytes,
    offset: u64,
    length: u64,
    out: *mut *mut xyloq::MappedBytes,
    immutable: bool,
) -> i32 {
    boundary(|| {
        required(!out.is_null() && out.is_aligned(), "invalid mapping output")?;
        // SAFETY: The caller supplies writable mapping handle storage.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: The caller keeps both input objects live for the operation.
        let (model, key) = unsafe { (handle(ptr)?, name(row)?) };
        let end = offset
            .checked_add(length)
            .ok_or(Error::Invalid("row range"))?;
        let reader = &model.reader;
        let view = if immutable {
            // SAFETY: xyloq_map_immutable_range requires the caller to keep the inode immutable.
            unsafe { reader.map_immutable_range(key, offset..end) }?
        } else {
            reader.map_range(key, offset..end)?
        };
        // SAFETY: The aligned output pointer is still exclusively writable.
        unsafe { out.write(Box::into_raw(Box::new(view))) };
        Ok(())
    })
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_map_range(
    ptr: *const Handle,
    row: Bytes,
    offset: u64,
    length: u64,
    out: *mut *mut xyloq::MappedBytes,
) -> i32 {
    // SAFETY: The pointer contract applies, and the Rust reader enforces file seals.
    unsafe { map_range(ptr, row, offset, length, out, false) }
}

/// # Safety
/// The pointer contracts and backing-inode immutability contract in xyloq.h apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_map_immutable_range(
    ptr: *const Handle,
    row: Bytes,
    offset: u64,
    length: u64,
    out: *mut *mut xyloq::MappedBytes,
) -> i32 {
    // SAFETY: The caller supplies valid pointers and guarantees immutability.
    unsafe { map_range(ptr, row, offset, length, out, true) }
}

/// # Safety
/// The caller keeps the mapping live while using the returned bytes and supplies
/// a valid, independent output pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_mapping_bytes(
    ptr: *const xyloq::MappedBytes,
    out: *mut Bytes,
) -> i32 {
    boundary(|| {
        required(!ptr.is_null() && ptr.is_aligned(), "invalid mapping")?;
        required(!out.is_null() && out.is_aligned(), "invalid bytes output")?;
        // SAFETY: The mapping is live and the output is exclusively writable.
        unsafe {
            let bytes = (*ptr).as_slice();
            out.write(Bytes {
                data: bytes.as_ptr(),
                length: bytes.len(),
            });
        }
        Ok(())
    })
}

/// # Safety
/// Close a live mapping once, after all calls and borrowed bytes finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_unmap(ptr: *mut xyloq::MappedBytes) {
    if !ptr.is_null() {
        // SAFETY: A non-null mapping came from Box::into_raw and has no active borrows.
        drop(unsafe { Box::from_raw(ptr) });
    }
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h. Output is
/// initialized and disjoint from all input pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_relocate_into(
    ptr: *const Handle,
    program: Bytes,
    variant: u32,
    image: u32,
    placed: Placements,
    output: Buffer,
) -> i32 {
    boundary(|| {
        // SAFETY: These inputs obey the lifetime, size and alignment contracts in the header.
        let (model, key, entries) = unsafe {
            (
                handle(ptr)?,
                name(program)?,
                input(placed.data, placed.count)?,
            )
        };
        required(
            entries.windows(2).all(|pair| pair[0].slot < pair[1].slot),
            "unsorted placement slots",
        )?;
        let bytes = if output.length == 0 {
            &mut []
        } else {
            required(
                !output.data.is_null() && output.length <= isize::MAX as usize,
                "invalid image buffer",
            )?;
            // SAFETY: The initialized, writable C buffer is disjoint from the handle and inputs.
            unsafe { slice::from_raw_parts_mut(output.data, output.length) }
        };
        let placement = |slot| {
            entries
                .binary_search_by_key(&slot, |p| p.slot)
                .ok()
                .map(|i| entries[i].address)
        };
        Ok(model
            .reader
            .relocate_into(key, variant, image, placement, bytes)?)
    })
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_state_binding_count(
    ptr: *const Handle,
    entry: Bytes,
    direction: u32,
    out: *mut usize,
) -> i32 {
    boundary(|| {
        required(direction <= 1, "invalid state direction")?;
        required(
            !out.is_null() && out.is_aligned(),
            "invalid state count output",
        )?;
        // SAFETY: The C caller keeps the handle and entry identifier live.
        let (model, key) = unsafe { (handle(ptr)?, name(entry)?) };
        let entry = model
            .reader
            .entry(key)
            .ok_or_else(|| Failure(NOT_FOUND, "unknown entry".into()))?;
        let count = if direction == 0 {
            entry.state_reads().len()
        } else {
            entry.state_writes().len()
        };
        // SAFETY: The caller supplies an exclusively writable output.
        unsafe { out.write(count) };
        Ok(())
    })
}

/// # Safety
/// Pointers and lengths must satisfy the contracts in xyloq.h. Strings in output
/// borrow the reader and must be released before closing it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xyloq_state_binding_at(
    ptr: *const Handle,
    entry: Bytes,
    program: Bytes,
    variant: u32,
    direction: u32,
    index: usize,
    out: *mut StateBinding,
) -> i32 {
    boundary(|| {
        required(direction <= 1, "invalid state direction")?;
        required(
            !out.is_null() && out.is_aligned(),
            "invalid state binding output",
        )?;
        // SAFETY: The C caller keeps the reader and input identifiers live for this call.
        let (model, entry, program) = unsafe { (handle(ptr)?, name(entry)?, name(program)?) };
        let entry = if program.is_empty() {
            model
                .reader
                .entry(entry)
                .ok_or_else(|| Failure(NOT_FOUND, "unknown entry".into()))?
        } else {
            model.reader.bind_entry(entry, program, variant)?
        };
        let binding = if direction == 0 {
            entry.state_reads().nth(index)
        } else {
            entry.state_writes().nth(index)
        }
        .ok_or_else(|| Failure(NOT_FOUND, "unknown state index".into()))?;
        let mut initial = [0; 8];
        let mut maximum = [0; 8];
        for (i, axis) in binding.shape().enumerate() {
            initial[i] = match axis {
                xyloq::StateAxis::Fixed(n) => n,
                xyloq::StateAxis::Bounded { initial, .. } => initial,
            };
            maximum[i] = axis.maximum();
        }
        let dtype = xyloq::TYPES
            .iter()
            .position(|&t| t == binding.dtype)
            .expect("validated state type");
        // SAFETY: The C caller supplies aligned writable output and keeps the reader alive.
        unsafe {
            out.write(StateBinding {
                name: binding.name.into(),
                initializer: binding.initializer.unwrap_or_default().into(),
                position: binding.position,
                slot: binding.slot.unwrap_or(u32::MAX),
                maximum_bytes: binding.maximum_bytes(),
                initial,
                maximum,
                rank: binding.shape().len() as u8,
                dtype: dtype as u8,
            });
        }
        Ok(())
    })
}
