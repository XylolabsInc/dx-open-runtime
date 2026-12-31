//! Open and write XyloQ 1.0 model files. All offsets are in bytes.
#![deny(unsafe_code, unsafe_op_in_unsafe_fn)]

pub mod dispatch;
mod graph;
#[allow(unsafe_code)]
mod mapping;
mod programs;
mod reader;
mod schema;
mod writer;

pub use ed25519_dalek::SigningKey;
pub use graph::{Entry, StateAxis, StateBinding};
pub use mapping::MappedBytes;
pub use reader::{DEFAULT_BUDGET, OpenOptions, Program, Reader, Row, TrustPolicy};
pub use schema::{Error, Result, TYPES, Type, Value};
pub use writer::{RowSpec, Writer, pack_text};

/// Parse a human-authored manifest and its embedded row data.
pub fn parse_text(input: &[u8]) -> Result<Value> {
    schema::text_document(input)
}
