use serde_json::json;
use std::cmp::Ordering;
use std::env;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use xyloq::{DEFAULT_BUDGET, Error, OpenOptions, Reader, Result, Value};

const HELP: &str = "XyloQ 1.0

xyloq info FILE
xyloq verify FILE [--request JSON]
xyloq extract FILE ROW OUTPUT [OFFSET [LENGTH]]
xyloq diff FILE FILE
xyloq pack TEXT OUTPUT

Reader options may follow the command: --budget BYTES, --trust-key FILE (repeatable), --signed-only, --root HEX.
Extraction uses byte offsets. Specify - for OUTPUT to write to stdout.
";

fn bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(limit.saturating_add(1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(Error::Limit("input file size"));
    }
    Ok(bytes)
}

fn parse_number<T: std::str::FromStr>(v: &str) -> Result<T> {
    v.parse().map_err(|_| Error::Invalid("command-line number"))
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(output, "{byte:02x}").expect("write to string");
    }
    output
}

fn root_option(value: &str) -> Result<[u8; 32]> {
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Invalid("root needs 64 hex digits"));
    }
    let mut digest = [0; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[2 * i..2 * i + 2], 16).expect("hex digits");
    }
    Ok(digest)
}

fn report(reader: &Reader) {
    println!(
        "{}",
        json!({
            "root": hex(&reader.root()),
            "subject": reader.subject(),
            "signer": reader.signer().map(|s| hex(&s)),
            "minor": reader.minor(),
            "rows": reader.rows().len(),
            "programs": reader.programs().len(),
            "file_bytes": reader.file_bytes(),
            "external_parts": reader.external_parts(),
            "manifest_bytes": reader.manifest_bytes(),
            "index_bytes": reader.index_bytes(),
            "dispatch_bytes": reader.dispatch_bytes(),
            "open_ns": reader.open_time().as_nanos() as u64
        })
    );
}

fn diff(a: &Reader, b: &Reader) -> bool {
    let mut equal = a.root() == b.root();
    if !equal {
        println!("root {} {}", hex(&a.root()), hex(&b.root()));
    }
    for (key, left) in a.manifest().as_object().expect("validated manifest") {
        if key != "index" && Some(left) != b.manifest().get(key) {
            println!("manifest {key}");
            equal = false;
        }
    }
    let mut left = a.rows().peekable();
    let mut right = b.rows().peekable();
    loop {
        match (left.peek(), right.peek()) {
            (Some(x), Some(y)) if x.name == y.name => {
                if x.dtype != y.dtype
                    || x.len != y.len
                    || x.part != y.part
                    || x.offset != y.offset
                    || !x.shape().eq(y.shape())
                    || x.block_hashes() != y.block_hashes()
                {
                    println!("changed {}", x.name);
                    equal = false;
                }
                left.next();
                right.next();
            }
            (Some(x), Some(y)) if x.name.cmp(y.name) == Ordering::Less => {
                println!("removed {}", x.name);
                left.next();
                equal = false;
            }
            (_, Some(y)) => {
                println!("added {}", y.name);
                right.next();
                equal = false;
            }
            (Some(x), None) => {
                println!("removed {}", x.name);
                left.next();
                equal = false;
            }
            (None, None) => return equal,
        }
    }
}

fn run(command: &str, mut args: impl Iterator<Item = String>) -> Result<bool> {
    let mut options = OpenOptions::default();
    let mut request: Option<Value> = None;
    let mut paths = Vec::new();
    let mut options_done = false;
    while let Some(arg) = args.next() {
        let mut next = || args.next().ok_or(Error::Invalid("missing option value"));
        if options_done {
            paths.push(arg);
            continue;
        }
        match arg.as_str() {
            "--budget" => options.metadata_budget = parse_number(&next()?)?,
            "--trust-key" => options.trust.public_keys.push(
                bounded(&PathBuf::from(next()?), 32)?
                    .try_into()
                    .map_err(|_| Error::Policy("public key length"))?,
            ),
            "--signed-only" => options.trust.require_signature = true,
            "--root" => options.trust.expected_root = Some(root_option(&next()?)?),
            "--request" if command == "verify" => {
                request = Some(xyloq::parse_text(next()?.as_bytes())?);
            }
            "--" => options_done = true,
            _ if arg.starts_with("--") => return Err(Error::Invalid("unknown option")),
            _ => paths.push(arg),
        }
    }
    let open = |path: &str| Reader::open_with(path, &options);
    match (command, &paths[..]) {
        ("info", [path]) => report(&open(path)?),
        ("verify", [path]) => {
            let reader = open(path)?;
            reader.verify()?;
            if let Some(req) = &request {
                reader.check_request(req)?;
            }
            report(&reader);
        }
        ("extract", [path, row, dest, range @ ..]) if range.len() <= 2 => {
            let reader = open(path)?;
            let size = reader.row(row).ok_or(Error::Invalid("missing row"))?.len;
            let offset = range.first().map_or(Ok(0), |s| parse_number::<u64>(s))?;
            let end = range.get(1).map_or(Ok(size), |s| {
                offset
                    .checked_add(parse_number(s)?)
                    .ok_or(Error::Invalid("range overflow"))
            })?;
            if offset > end || end > size {
                return Err(Error::Invalid("row range"));
            }
            if dest == "-" {
                reader.copy_range(row, offset..end, io::stdout().lock())?;
            } else {
                let output = File::create_new(dest)?;
                if let Err(e) = reader.copy_range(row, offset..end, output) {
                    let _ = std::fs::remove_file(dest);
                    return Err(e);
                }
            }
        }
        ("diff", [a, b]) => return Ok(diff(&open(a)?, &open(b)?)),
        ("pack", [text, dest]) => {
            let input = bounded(Path::new(text), DEFAULT_BUDGET.min(options.metadata_budget))?;
            let doc = xyloq::parse_text(&input)?;
            drop(input);
            report(&xyloq::pack_text(dest, doc, options.metadata_budget)?);
        }
        _ => return Err(Error::Invalid("command arguments, see xyloq --help")),
    }
    Ok(true)
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(command) = args.next() else {
        eprint!("{HELP}");
        return ExitCode::from(2);
    };
    if command == "--version" || command == "-V" {
        println!("xyloq {} (XyloQ 1.0)", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if command == "--help" || command == "-h" || command == "help" {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    match run(&command, args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("xyloq: {error}");
            ExitCode::FAILURE
        }
    }
}
