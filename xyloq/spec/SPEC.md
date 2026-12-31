# XyloQ 1.0

A `.xyloq` file describes one inference graph. Its entries are callable without a target. Each attached program implements one function of that graph. Only the caller can authorize a backend. A file cannot load a plugin, run a script, choose a path or grant permission to run instructions.

This specification defines the bytes and the checks. All fields shown are required, records are closed, lists are ordered, dictionaries are unordered and may be empty unless stated. Reject failed checks, including in unused functions and optional programs. Distinguish malformed data, unsupported feature, policy refusal, I/O failure and exhausted resources.

## 1. Open

Integers are little-endian and unsigned unless explicitly signed. Lengths and offsets count bytes. A(n) rounds up to a multiple of 4096. H is SHA-256, encoded in JSON as 64 lowercase hex digits, in binary as 32 raw bytes. All arithmetic on file extents must fit u64. Require a regular file or an equivalent immutable, length-checked byte source. Check lengths before allocation. Check every count against the remaining bytes and the caller's budget before reserving storage or expanding references. A resource limit is local to a reader. It does not change the grammar. Apply it to actual work, including repeated uses of shared schedules. Never allocate the maximum size of a declared model, slot, state or iteration space to open a file.

| Offset | Size | Field |
|--:|--:|---|
|0|8|Magic, hex `58594c4f510d0a1a`|
|8|2|Major 1|
|10|2|Minor 0. Later minors use these same rules and feature checks|
|12|1|Hash algorithm 1, SHA-256|
|13|1|Signature algorithm 0 for unsigned or 1 for Ed25519|
|14|2|Flags zero|
|16|8|Manifest length M, positive|
|24|8|Exact primary file length|
|32|2|Root length D, 32|
|34|2|Signer id length K, 0 or 32|
|36|4|Signature length S, 0 or 64|

The fixed header F is those 40 bytes. Read D root bytes R, K signer id bytes Iₖ, S signature bytes and M manifest bytes J, in order. The start of J is H₀ = 40+D+K+S. Require (K,S) = (0,0) for unsigned or (32,64) for signed. Check magic first, then major, algorithm numbers, flags and lengths, in that order. Wrong magic, flags or lengths are malformed. An unknown major, hash or signature algorithm is unsupported, even if a later field is unfamiliar. Algorithm 1 gives 32-byte SHA-256 hashes for subjects, ids, block hashes and definition digests.

Require R = H(ASCII `XyloQ/root/1` || one zero byte || F || Iₖ || J). A signed file needs an externally trusted Ed25519 public key with H(raw public key) = Iₖ. Use an established library to verify pure Ed25519 over ASCII `XyloQ/sign/1` || one zero byte || R. Verify strictly. Require canonical encodings of the public key and the signature's first point, both nonidentity members of the prime-order subgroup. Reject small-order points and any scalar outside [0,L) where L is the Ed25519 subgroup order. A missing or untrusted key, invalid encoding or failed signature is a policy refusal even when the file root is pinned. An unsigned root establishes authenticity only if independently pinned. The caller may require a signature.

J is canonical UTF-8 JSON. Re-encode it and compare bytes. Every object, including `extra` and `needs`, uses keys of 1 to 511 bytes in 0x20 through 0x7E. Measure and sort the decoded key bytes after JSON unescaping. Use increasing ASCII order, shorter prefix first. Space, quote and backslash are allowed. Reject duplicate keys, whitespace between tokens, normalization during encoding, BOM, unpaired surrogates and U+0000 through U+001F in strings. U+007F is allowed in values. Only quote and backslash are escaped with one preceding backslash. Numbers are shortest decimal integers within ±9007199254740991 without plus, negative zero, decimal point or exponent. Booleans are distinct. Limit nesting to 48 containers including the root.

An id matches `[A-Za-z][A-Za-z0-9_.-]{0,254}` in full. A row name is `scope:id` or just `id` in the default scope. Both components are ids. Use the complete name everywhere, including `$scope:id` in functions. Different scopes can reuse local names. Compare names literally with no implicit lookup.

A qualified name is `namespace/id`. The registered namespace ids are `xyloq`, `std`, `text`, `data`, `example`, `mock`, `app`, `test` and `research` as listed in [registry.json](registry.json). A writer can instead use an id spelling an owned Internet domain in reverse label order. The entire namespace must still start with an ASCII letter and fit 255 bytes. Use at least two dot-separated labels of 1 to 63 lowercase ASCII letters, digits or hyphens, with no leading or trailing hyphens. Writers must control the domain. Readers check the syntax offline. Names confer no trust. A version is an integer 1 through 2147483647.

After checking the envelope and canonical JSON, validate both feature dictionaries and negotiate requirements before checking the closed field set or interpreting any other field. This lets a required future feature introduce a new field. A supported manifest has exactly seven fields.

* `requires` and `optional` are disjoint dictionaries from qualified name to `[version,since]` where since is a nonempty string giving the producer's minimum reader release or "unknown". The supported features are `xyloq/core`, `xyloq/dispatch` and `xyloq/state-bounds`, each v1 since 1.0. Only core is implicit. It can also appear explicitly in either dictionary with the same rules as any other feature. Check both dictionaries for valid syntax and conflicts first. An unknown or mismatched requirement stops before interpreting index counts, reading any index bytes or opening parts or devices. Report name, requested version, since and local support if known. Ignore unsupported optional features, including known names with unsupported versions.
* `index` is `[N,L,P,digest,T]`. N rows and L block hashes are u32 counts with L ≥ N. P is the external part count, 0 through min(N,65535). T is the total name length in bytes, N through 511N. Digest is H(I) below.
* `graph`, `assets` and `programs` follow below. `extra` is an object of inert metadata.

## 2. Binary index and verified reads

At H₀+M read I, exactly 64N + T + D·L bytes with D from the prelude. It holds N fixed records, the concatenated ASCII row names with no separators or padding and L raw hashes. Require H(I) before trusting a row. Set B = A(H₀+M+len(I)). All bytes between the end of I and B are zero. Inline payload starts at B.

| Row offset | Bytes | Field |
|--:|--:|---|
|0|8|Start in the name bytes, first start zero|
|8|1|Type code|
|9|1|Rank 0 through 8|
|10|2|Part number 0 through P, 0 inline|
|12|32|Eight u32 dimensions, unused trailing fields zero|
|44|8|Offset in the part payload|
|52|8|Unpadded length n, 1 through 2^40|
|60|4|First hash number, zero based|

End each name at the next start, or T for the last row. Require a valid nonempty row name, strictly greater in ASCII order than the preceding name. No NUL or unused bytes.

Type code is the zero-based position in `[blob,bool,u8,i8,i16,u16,i32,i64,f16,bf16,f32,f64,u32,u64]`. A blob is opaque, rank zero. All other rows are immutable tensors. Require positive dimensions ≤2147483647 and length exactly element size times their product. Rank zero has one element. Dense row-major, last axis fastest. Bool is one byte 0 or 1. Integers use the stated bit width with signed two's complement for i types. Floats are IEEE binary16, binary32, binary64 or bfloat16 (upper 16 bits of binary32). All multibyte elements are little endian. Floating data must be finite.

Walk rows in order. For each part separately start at zero and require each offset to equal the running total, then advance by A(n). Every declared external part occurs. Final totals give exact payload lengths. Require exact primary length B plus inline total. Across all parts together, first hash is the running count starting at zero, advancing by ceil(n/1048576) per row. End exactly at L. Split each padded row separately into consecutive 1048576-byte blocks, last possibly shorter. Store H(block) in order. Require all A(n)−n trailing bytes zero.

For each record r let Aᵣ be the u16 byte length of its full name followed by that name, and Hᵣ its sequence of raw hashes. Slice ends below are exclusive. External part j has no header. Its basename is the lowercase hex of H over the concatenation of `Aᵣ || r[8:10] || r[12:60] || Hᵣ` for rows in j in directory order, followed by `.xqp`. Resolve only that computed basename in the directory of the supplied primary path, before resolving the primary's final link. Accept symbolic links to regular files and through parent directories. The file supplies no path. Keep all length, digest and padding checks. A caller can instead supply equivalent immutable byte sources.

**Open** checks the prelude, manifest, index, gap, sizes, references and all static constraints, including every schedule in part zero. Open never requires external parts. **Verify** additionally streams every part, checking lengths, hashes, padding, typed values and patch templates. A missing part fails verification. Group expected fields by image row and block, checking all of them during the same pass. A partial read verifies every block it consumes before use, including padding and typed values. Retain verified immutable bytes or recheck on reread. Neither operation runs a graph or starts a device.

## 3. Functions

`graph` contains exactly `sets`, `functions`, `entries`, `states`, `resources`, all dictionaries. Function keys are ids or qualified names. `sets` maps each qualified function key to its individual version. Require exactly those keys, even for unused definitions. An unqualified function may share a core operation name and is invoked with `call`. Core 1 supplies the unqualified operations independently of sets. Every extension call must resolve to a function in this file.

A function has exactly these fields.

* `in` lists `[id,dtype]` parameters, distinct by id. Dtypes use the tensor names in §2 excluding blob.
* `body` lists `[[result ids],op,[operand references],attributes]` nodes in execution order. Attributes are a list. Each result is a fresh local id. A reference is a parameter, earlier result, or `$` followed by a tensor row id. Repeated references share the same value.
* `out` is a nonempty list of references. Infer dtypes for all nodes and results, including unused functions. No cyclic calls. Maximum path length 32 functions including both ends. Parameters and body can be empty.

A qualified op calls the corresponding function with empty attributes. A call, if arm or loop body can name any function key. Qualified functions cannot directly read rows. They may compose other functions, including a loop body. All calls expand to core operations in the same acyclic graph. A storage decoder is simply a function called on raw tensors before use.

For a qualified leaf (no call, if, loop or qualified node) dispatch by the triple (qualified name, function version, H(canonical JSON of that function)). Every nonliteral value comes through its arguments. Use a matching implementation only inside its supported domain and under the caller's numerical rule. Execute the local definition on a miss. For a composite execute the body, recognizing its leaves, or match its complete dependency closure as in §7. A program can instead bind the entire subject. Hashing the caller alone would omit the meaning of its helpers.

`resources` maps ids to `[qualified format,version,tensor row id]`. They are required immutable inputs. The graph consumes the row directly. Require matching type and identity when substituting a cached value. `states` maps ids to `[dtype,shape,init]`. A state has rank 0 through 8. Literal extents are integers 0 through 2147483647. A state dimension is literal unless the file requires `xyloq/state-bounds` v1. With that feature a state dimension can be `[initial,maximum]`, with 0 ≤ initial < maximum ≤ 2147483647. The first value is both the reset extent and the minimum on every write. A pair is allowed only on a state axis, with the feature in requires. An optional declaration alone is insufficient. Init is null for all zero bits or a matching tensor row id of the initial shape. A session owns these initial values and their replacements.

`entries` is a nonempty id dictionary. Each entry has `fn` (function key), `in`, `out`, `bounds`, `read`, `write`. Either port list may be empty if the resulting signature matches. Unused bounds, states and resources are allowed. The two port lists contain `[id,dtype,shape,unit]` with unique names within each list. Unit is a nonempty string matched exactly, e.g. "token", "sample@24000Hz" or "1" for dimensionless. Application names are independent of function locals. Use separate entries for omitted arguments. Bounds maps symbol ids to inclusive `[min,max]` with 0 ≤ min ≤ max ≤ 2147483647. Each shape is a list of up to eight dimensions, literal or a symbol in bounds. Dimensions and bounds are integers 0 through 2147483647. Require maximum byte sizes ≤2^40. A symbol has one value throughout a call. Bind actual inputs before work and check outputs before publication. Output-only symbols bind on return. Zero dimensions denote empty arrays.

Append states in read order to entry inputs and in write order to entry outputs. Both state lists contain distinct state ids within each list. Require resulting dtype lists to equal the function signature. Check actual shapes at the call boundary. A written state must preserve type, rank and literal axes. Each bounded axis can grow or shrink independently within its inclusive range. Check the actual proposed shape even during preview. A growth beyond the maximum fails the whole call before any update. Open checks the declaration and initializer, without predicting future shapes. Apply the maximum byte count to the largest possible state and local allocation limits to actual values. Publish results together only on success. A session holds state by state id. An entry's group is the union of its read and write lists. A reset names one or more entries and restores the union of their groups once, including states shared with other entries. Other states remain untouched. A session can own just the groups of selected entries, or every state. A call or reset requires ownership of its whole group. A full reset initializes all owned states. A fork owns an independent snapshot, including validity. Serialize writers to a session.

Preview must keep the previous snapshot. For an ordinary call, failure or cancellation discards staged writes. If an in-place update may already have changed storage, restore a saved snapshot or mark the affected entry's whole group invalid. Refuse any call touching an invalid state until that state has been reset or restored. Disjoint groups remain usable. See §10.2.

## 4. Core 1

Check operator, arity, attributes, references and dtypes at open. Check ranks, shape relations, indices and value conditions when operands are available, before allocating the result. Limit every intermediate to rank eight, dimensions through 2147483647 and 2^40 bytes as in §3. Check the actual result shape and dtype first, including a retained prefix axis, the summed axis of cat, the index shape of along, and one byte per comparison element. Check against local work, memory and time budgets before each step, including calls and loop iterations. Stop with the function, node and reason on failure. A valid graph can fail for a particular input.

The following table gives the entire set. Attributes are empty unless shown. Results have the first operand dtype and there is one result unless specified. N means a non-bool numeric dtype, F any float, I any integer, T any dtype. Repeated letters in a row require equal dtypes. Elementwise operations broadcast on trailing axes, inserting leading ones, with each axis equal or one. Broadcasting 1 with 0 gives 0. Axis a is an integer −8 through 7. Count negative axes from the right, using output rank for insertion. Require the axis to exist at execution.

| Operation | Operands | Attributes | Result and rule |
|---|---|---|---|
|lit|none|[dtype,integer]|Scalar converted by cast from i64|
|cast|T|[dtype]|Convert each element|
|add, sub, mul, min, max|N,N| |Elementwise arithmetic, minimum or maximum|
|div|F,F| |Division|
|floor_div, mod|I,I| |Floor quotient or remainder with divisor's sign|
|eq|T,T| |Elementwise equality, bool|
|lt|N,N| |Less than, bool|
|and, or|bool,bool| |Logical operations|
|select|bool,T,T| |Elementwise. Broadcast all three operands. Choose second on true, else third, result T|
|exp, log, sin, cos, tanh, erf, sqrt, round|F| |Elementwise natural exponential, natural logarithm, radian functions, hyperbolic tangent, error function, square root or nearest integer with ties to even|
|sum, largest, prefix|N|[a]|Sum or maximum removes axis, inclusive prefix sum retains it|
|prefix|N|[a,mode]|Inclusive scan, mode `add`, `min` or `max`|
|scatter|N,i64,N|[a,mode]|Update a copy of the first operand, same modes as prefix|
|nonzero|bool|[capacity]|Return i64 coordinates and a scalar i64 count|
|bit_and, bit_or, bit_xor, shl, shr|U,U| |Elementwise unsigned bit operations. U is u32 or u64. Check each shift count against the width before broadcasting, including an empty result. A count must be less than the width. Shift in zeros and discard bits beyond the width|
|order|N|[a]|i64 indices along axis in stable descending value order, lower index first on ties|
|dim|T|[a]|i64 scalar length|
|range|i64| |For nonnegative scalar n return i64 vector 0 through n−1|
|expand, squeeze|T|[a]|Insert or remove one singleton axis|
|swap|T|[a,b]|Exchange two axes, equal axes leave the value unchanged|
|reshape|T followed by 0 to 8 i64| |New shape from scalars, identical linear order and count. Infer at most one −1 by exact division by a positive product|
|cat|one or more T|[a]|Concatenate along axis, all other axes equal|
|take|T,i64|[a]|Replace axis by entire index shape. Each index selects one slice|
|along|T,i64|[a]|Same ranks, other axes equal, select one index per result coordinate, result has index shape|
|bits|u8,i64|[width,signed]|i64 result shaped like bit offsets. Read 1 to 32 bits from flattened bytes at each offset, low bit first. Bit k is `(byte[k // 8] >> (k % 8)) & 1`. The first extracted bit becomes result bit zero. Boolean signed selects two's complement sign extension|
|call|function arguments|[function key]|Return called results in order|
|if|bool then arguments|[true key,false key]|Call only selected function on scalar predicate, both signatures identical|
|loop|i64 then one or more carries|[body key,cap]|Return final carries then i64 iteration count|

Indices and bit offsets are nonnegative and must fit, including the full field. For `scatter`, indices and updates have identical shapes and the same rank as the destination. Only axis a may differ in length from the destination. Visit updates in row-major order. Replace coordinate a by the index at that position and combine the current destination value with the update. Repeated indices accumulate in that order. Reject any out-of-range index.

For `nonzero` capacity is an integer from 0 through 2147483647. Enumerate true elements in row-major order. Return an array [capacity,rank] containing the first capacity coordinates with trailing unused rows filled with −1. Return the total number of true elements even when truncated. A scalar has zero coordinate columns.

A loop count must be a scalar in [0,cap], cap an integer 0 through 2147483647. For each visit from zero call the body with scalar i64 index then carries. It returns replacements of the same dtypes then a scalar bool. A false value stops after that update. Count completed visits, so stopping on the first returns 1. Zero visits return the original carries and 0. Carry shapes may change within value limits. Reject a count above cap before work and never shorten it silently.

Integer arithmetic wraps modulo 2^width. Signed minimum divided by −1 gives the signed minimum with remainder zero. Check every divisor before broadcasting, including when the result is empty. Cast to bool tests nonzero. Cast from bool uses 0 or 1. Cast to integer rounds to nearest with ties to even and then clamps. Cast to float rounds the exact value once, preserving signed zeros and subnormals. No implicit promotion.

Round basic floating operations and sqrt to nearest with ties to even after each operation. Other transcendental functions allow 4 ulp error. Reject invalid domains and nonfinite intermediates or results. Zero signs compare equal. For two zeros min takes a negative sign if either sign is negative, max only if both are negative. Sqrt preserves −0. Rounding a negative value to zero produces −0.

For `sum` and `largest` combine adjacent pairs (0,1), (2,3) and so on, passing an odd final value unchanged. Repeat on the shorter sequence until one remains. Reject floating overflow at any level. Integer sums wrap after each addition. A singleton preserves its bits. When the reduced axis has length zero, sum gives positive zero and largest fails even if another axis is empty. Prefix starts with the first element unchanged and combines each following element with the preceding result in order. `[a]` means addition. An empty prefix is empty.

Bit equality requires fixing any remaining freedom such as the math library or using a graph without it. For numerical substitution compare all returned tensors and state, identical names, shapes, dtypes and discrete values, finite floats with |candidate − reference| ≤ atol + rtol × |reference| at every element, under explicit caller tolerances.

## 5. Assets and programs

`assets` maps ids to `[qualified format,version,blob row id]`. Standard ids are `tokenizer`, `template`, `generation`, `licence` and `source`. Unknown or unsupported assets are ignored. They never affect graph results or authorize execution. Standard formats v1 are `text/utf8` (literal text), `data/json` (UTF-8 JSON), `xyloq/bytes` (JSON with a vocabulary list in byte order, ids 0 to 255), `xyloq/chat` (UTF-8 with one literal {message} placeholder for a single user turn) and `xyloq/generation` (JSON with integer max_tokens, integer stop id list and boolean greedy). Applications validate their chosen format before use. Other formats can preserve exact source bytes. If bytes determine a model result use a tensor and a function, optionally indexed in resources.

For a tensor row r define its contribution as `Aᵣ || r[8:10] || r[12:44] || r[52:60] || Hᵣ`, using §2. The whole-model identity remains H of canonical graph JSON followed by all tensor contributions in directory order. The caller can pin this identity independently of programs.

Compute each program's subject separately. Start at its function key F. Include its complete definition, follow every call and qualified operation, both arms of each if and every loop body, recursively. Include every tensor named by a $ reference in any operand or result of these functions, including unused nodes and untaken branches. Visit each function and row once. Let C be the dictionary of included functions keyed by their full names and V the restriction of `sets` to those keys. The subject is H of canonical JSON `[F,C,V]` followed by the included tensor contributions in directory order, without a separator. Additional entries, states, resources, unrelated functions and other tensors have no effect. Check entry state capacities separately at admission. A program subject identifies the computation. Authenticate the actual program bytes through the file root.

`programs` maps ids to records with exactly six fields. Require `xyloq/dispatch` v1 in `requires` if any are present. Every program uses the same binary schedule in §10.

* `fn` names an existing function. `subject` must equal the hex subject. A mismatch fails Open.
* `schedule` names a blob in part zero. Check its complete contents at Open even if the caller will run only the portable graph.
* `target` is `[qualified backend,version,device count]`. Count is 1 through 65536. `needs` is a backend-defined object. Its entire meaning must be understood and validated by the chosen backend before admission.
* `promise` is null, the string `exact` or `["measured",kind,input digest,reference digest,count,x,y]`. Both digests are hex. Count is the positive number of cases. The input digest identifies a replay corpus including initial state and the reference digest its portable outputs and final state. For kind `lm`, x is mean KL(reference || candidate) in billionths of a nat over next-token distributions, y the top-1 agreement in billionths, at most 1000000000. For kind `values`, x and y are largest and mean absolute element error in billionths across all outputs and updates, y ≤ x. Metrics are nonnegative integers. Round errors up and agreement down. Exact promises bit equality for every admitted input and state. The caller chooses portable only, exact only, or exact and measured under explicit limits. The last is an ordinary policy. A declaration alone proves neither accuracy nor trust.

A null promise permits only a measurement run explicitly authorized by the caller. It gives no numerical guarantee. A measured promise requires caller limits on the specified metrics and an acceptable corpus. A structural probe alone cannot authorize execution.

Before any device effect require external trust and a matching backend, topology, capabilities, shape variant, bound typed port sizes and layouts, budgets per domain, validated image and relocation values. Check the actual host function argument types and results too. An unavailable program is skipped. If a caller requires it, fail with the missing constraint instead. Preserve the portable path for every function. A device fault is observable and aborts the transaction.

## 6. Text and worked offsets

The authoring form for unsigned 1.0 replaces `index` by `rows`. Use UTF-8 JSON with optional whitespace and any object order. Retain §1 value restrictions for the manifest. Each row name maps to `[type,shape,part,value]`. Give literal dimensions and [] for blobs. For ordinary rows value is lowercase hex, two characters per unpadded byte in file order. For a schedule use the object in §10.1 with exact decimal integers in the ranges of its binary fields, including all signed and unsigned 64-bit values. Use a lossless integer parser. Never pass those values through a floating-point number.

Sort the rows, build their offsets and hashes, and write the canonical envelope. No text field can supply a path or override a computed offset. Preserve all bytes on a round trip, including parts. Refuse to discard signatures or downgrade later minors.

For [exact.xyloq](examples/exact.xyloq), H₀ = 72, M = 2386. Five records, 53 name bytes and five hashes give 533 index bytes. The first 2991 bytes hold metadata. Require 1105 zero bytes before B = 4096. The 24-byte image starts at B. The last row is an eight-byte weight followed by 4088 zero bytes in [20480,24576). See [exact.json](examples/exact.json).

For range access pin one revision across reads, require exact offsets and lengths and verify all intersecting blocks. A pipe reader can spool bytes until a needed row arrives. To replace a program, keep weights in immutable external parts, write new parts first, then atomically replace the verified primary. Keep prior parts while readers use them. The name of an unchanged part survives renumbering and changes to rows in other parts.

## 7. Standard library

[registry.json](registry.json) supplies all current definitions and their SHA-256 digests. Put each `definition` under its qualified key, its `version` under the same key in `sets`, and any `helpers` under their own qualified keys with their own versions. The helpers `std/fft_stage` and `std/gated_delta_visit` use version 1. The functions `std/fft` and `std/gated_delta` that call them use version 2. A user's unqualified names remain available. For example use `"std/silu":2` while `"std/matmul":1` remains valid. The digest covers the exact canonical definition. A change gets a new version of that function. `previous` preserves prior definitions and digests. A different definition or unknown version still runs its supplied body. For an optimized composite match all transitive definitions, versions and any captures, or bind the complete subject. No registry lookup is needed to run a file.

The following domains describe the optimized calls. Arithmetic operands are f32 unless indicated. Index tensors are i64 and masks bool. Leading batch axes broadcast unless explicitly shared. The actual core bodies determine all results, including intermediate rounding. Expand the body if the local implementation does not support the shape or cannot meet the caller's accuracy requirement.

| Name after std/ | Inputs and result |
|---|---|
| matmul | [...,M,K] and [...,K,N] give [...,M,N]. Insert two axes, multiply and sum K |
| conv | Depthwise temporal cross-correlation. [...,T,C], taps [F,C], bias [C] give [...,T−F+1,C] |
| conv2d | NCHW data, [O,C,R,S] filters, [O] bias and row [H,R] and column [W,S] sample indices give [N,O,H,W]. Indices express dilation, replication and stride. Split channels for groups |
| attention | Q [...,M,D], K [...,N,D], V [...,N,E], visible mask broadcast to [...,M,N], scalar scale. Normalize only visible scaled dot products. Each query needs a visible key. Return [...,M,E] |
| rotary | Input with even last width 2D, angles broadcast to the first D components in radians. Rotate matching components in the two halves |
| rms, layer_norm | Last-axis scale, scalar epsilon inside the square root. Layer norm also takes bias before epsilon in the argument list and subtracts the mean before computing the second moment |
| softmax | Subtract last-axis maximum before exponentiation |
| sigmoid, silu, gelu, swiglu | Logistic, input times logistic, erf form, or SiLU(gate) times up. Version 2 of the three logistic functions uses t = exp(min(x,0−x)) and (t if x < 0 else 1)/(1+t) |
| topk | Return values and indices along the last axis. Scalar k from 0 through the width. Preserve index order for ties |
| scan | Inclusive sum on axis 0. Use loop with a body function for a general recurrence |
| mel | Real and imaginary spectra and a frequency-by-band matrix. Project squared magnitudes into band powers |
| delta | q,k [...,K], v [...,V], h [...,K,V], decay and beta [...]. Form D = decay × h, then H = D + outer(k, beta × (v − kD)). Return qH and H |
| ssm | State h [...,D,N], x [...,D]. With broadcast coefficients form H = a × h + x[...,None] × b. Return sum over N of H × c plus d × x, then H |
| moe | Rows [T,D], expert indices and weights [T,K], matrices [E,D,O]. Gather the K matrices per token, multiply by its row and sum weighted results in rank order |
| keyed | Broadcast u32 key and counter. Mix counter + 2654435769 × key by xor with its own right shift by 16, multiply by 2246822507, xor right 13, multiply by 3266489909, xor right 16, all u32. Deterministic sampling only |
| complex_mul, conjugate | Real and imaginary components in the last axis of length two. Product of two pairs or conjugate of one |
| fft | [2^s,2] pairs, i64 scalar stages s in [0,30], bool inverse. Radix two, forward negative angles, inverse positive and divided by 2^s |
| grouped_conv | Input [N,G×I,T], filters [G,O,I,K], bias [G,O], i64 samples [P,K]. Sum over K then I for each group, giving [N,G×O,P] |
| transpose_conv | Input [N,G×I,P], same filters, bias and indices, scalar i64 length T. Sum over I and scatter-add contributions to [N,G×O,T] before bias |
| gated_delta | q, k and decay [T,H,K], v and gate [T,H,V], beta and validity mask [T,H], initial state [H,K,V]. Normalize each q and k with a length floor of 2^−40. Scale state rows by decay, apply the delta update with logistic beta and multiply each result by SiLU(gate). Inactive heads keep state and emit zeros. Return [T,H,V] and final state |

A call to an unrecognized composite can still use recognized leaves. In [depth.xyloq](examples/depth.xyloq) the new operation `research/depth` v27 carries a bounded loop whose body calls `std/delta` twice. The optimizer has no entry for the enclosing operation.

## 8. Numerical promises and state

In [exact.xyloq](examples/exact.xyloq) the decoder takes signed four-bit fields at offsets 4j, low nibble first. Read 16 codes and reshape to [2,8]. Input A is i16 [B,8], B from 1 through 4. Start an i64 [B,2] accumulator at zero. In order j = 0 through 7, multiply widened A[:,j] by each signed W[:,j], add in i64 and clamp each sum to [−524288,524287] **after each addition**. Return the final sums as i32. This defines a signed 20-bit saturating MAC. The width is an example. No chip behavior is implicit. Run a four-row variant on a short tail by zero filling unused input rows and discarding the corresponding output rows only when the implementation guarantees row independence.

In [measured.xyloq](examples/measured.xyloq) the graph retains f32 weights. The mock rounds weights to hundredths, computes a projection and transfers it for host SiLU. The comparison in [measurement.json](examples/measurement.json) uses four cases, with one to four rows. For a reproducible corpus digest, in case order concatenate every tensor's canonical `[dtype,shape,byte count]`, one LF byte and its unpadded bytes. Use signature order including state. Hash inputs and reference outputs separately with H. For non-language outputs pool all compared elements when averaging. Evaluate a measured proposal against the plain definition before recording it. On language tasks fix the evaluation positions and vocabulary in the corpus, normalize logits with softmax, compare in natural logs and use the first maximum on a tie. The digest identifies the corpus. Retain it and the measurement method with the producer's evidence.

The example caller admits exact programs and measured value errors up to 50000000 maximum and 20000000 mean in the stored units. An exact-only caller skips the measured implementation. An application may require different limits or minimum evidence. No file selects the policy. When state participates, compare all committed values. On speculation fork the session, run tentative steps and commit only an accepted prefix by replay or by selecting the matching snapshot. On device errors discard tentative writes even if some transfers finished.

## 9. Scope and integration

A portable reader can stop at verified graph execution. Dispatch additionally needs a separately versioned backend contract and external authorization. The example backends are CPU tests. Never infer a target ABI from a file suffix or from a familiar-looking blob.

The 1.0 core deliberately leaves out executable plugins, arbitrary memory addresses, general file compression, training and optimizer state, automatic batching and residency policies, sampling services, device startup sequences and thermal policy. Represent a packed number with raw bytes, scales and a decoder. Supply randomness explicitly. Model-specific state belongs in functions. External launch and cooling decisions stay with the runtime. Optional annotations cannot add a required semantic. A future feature that changes interpretation must declare a requirement or use a new major version if the prelude or mandatory checks change.

## 10. Dispatch feature version 1

### 10.1 Encoding

One schedule fills one blob exactly. Use packed little-endian fields, without padding. A name is a u32 byte count then that many ASCII bytes. A list `[X]` is a u32 count then that many X records. Numbers without an explicit type below are u32. All references are zero-based indices. Only parent and table have an absent sentinel, 4294967295. Check counts against the remaining bytes before allocation, including the minimum size of a record. Reject truncation, unknown engines and trailing bytes.

```text
schedule = [slot] [patch] [table] [variant]
slot     = space:u8 device:u16 domain:u16 offset:u64 length:u64 row:name
patch    = image at:u64 word:u8 relative:u8 dst:u8 width:u8 src:u8 shift:u8
           source delta:i64 expected:u64
table    = [binding]
binding  = key [column]
column   = slot row:name offset:u64
variant  = key inputs:[u32] outputs:[u32] [step]
step     = engine reads:[u32] writes:[u32] after:[u32] detail
detail   = device table [member]     (engine 0)
         =                           (engine 1, no bytes)
         = function:name             (engine 2)
         = mode dtype:name           (engine 3)
member   = instance parent [phase]
phase    = tag:u16 image entry:u64
```

In text the schedule is an object with `slots`, `patches`, `tables`, `variants`. Use arrays with no counts, names as strings and records as positional arrays. A table is its list of bindings. A step has five elements. Its detail is `[device,table,members]`, null, a function string or `[mode,dtype]` respectively. A slot is `[space,device,domain,offset,length,row]` and a variant is `[key,inputs,outputs,steps]`. A text patch groups the field and value before word size and mode, `[image,at,dst,width,src,shift,source,delta,expected,word,relative]`. The other arrays follow binary field order. See [the exact example](examples/exact.json).

### 10.2 Slot use

Space 0 is host memory with device and domain zero. Spaces 1 and 2 are device storage and device-local storage. Device numbers must be below the target count. A domain distinguishes independent address spaces. Length is 1 through 2^40. Require offset + length ≤ 2^64−1. A nonempty row names an immutable initializer, blob or tensor of exactly length bytes. Empty means no initializer.

Each variant binds its own input and output slots in function signature order. Counts must match. Each list is duplicate-free. Port slots have no initializer. An output may name an input slot only when both positions have the same dtype. This declares one in-place update. Read operands see the value before that step's write. Any later read sees the new value. Every output, including an alias, must be written exactly once. Variants may have different port sizes and step counts.

Infer a separate inclusive lifetime for each used slot in each variant. Each read, write, phase image, patch source of that image and selected table column counts as an access at that step. Start at first access and end at last access, counting each input as accessed at step zero and each output at the last step. Both endpoints therefore lie within this variant. Unused initializers reserve no storage. Within a space, device and domain, overlapping lifetimes require disjoint half-open byte ranges [offset,offset+length). A later step may reuse the bytes.

For simultaneous variants compare their entire used byte ranges without comparing step numbers across variants. Reject any cross-variant overlap except identical ranges holding the same immutable initializer row, with neither patching nor rebinding of that storage. Exclusive alternatives may overlap freely. Also check actual placements before execution.

An entry binds the suffixes of the variant's port lists to the entry's read and write states in order (§3). At selection require the entry to call the program function directly. For each such state reserve the maximum dense byte size from its declaration. Use a one-byte reservation for a permanently empty shape. The used extent comes from the session's current shape on input and the proposed, checked new shape on output. Zero used bytes is valid. Unused capacity contains no readable elements. A non-state port uses the extent for its variant and actual call under the target layout.

Preserve state across calls. A backend can append directly to reserved space or overwrite an input bound to an output. Before any destructive write, isolate previews and other forks. After a failed or cancelled update discard partial outputs and either restore all affected state from a saved copy or invalidate the touched entry's state group as in §3. Merely retaining the previous shape cannot undo a write.

### 10.3 Patches

Image is a non-host slot initialized by a blob. Source is a non-host slot on the same device. Every patched image appears in at least one phase. In each variant using it, the source must occur independently as an input, output, step read, step write or phase image. A table column alone cannot establish this.

At is a byte offset in the image. Word is 1, 2, 4 or 8 bytes. Require at divisible by word and at + word ≤ image length. Bits count from zero at the low end of a little-endian word. Require 1 ≤ width ≤ 64, dst + width ≤ 8 × word, src + width ≤ 64, shift ≤ 63, relative in {0,1} and expected < 2^width. Destination bits must be disjoint within each image slot even for sites with different word sizes. Separate slots initialized from the same row have separate private copies.

At Verify or before use, extract width bits at dst from the untouched word and compare with expected. At placement compute D = placed(source) + delta, where delta is a signed two's complement byte displacement, and P = placed(image) + at. Both results must fit u64 even for an absolute site. For relative 0 use V = D. For relative 1 use V = D − P, which must fit signed 64 bits. Require V divisible by 2^shift. This is an alignment check only. Take width bits starting at src from the 64-bit representation of V (two's complement for relative displacement) and insert them at dst, preserving all other bits. Check permitted addresses, range of the assembled fields and any omitted high bits against the target contract before execution. Never modify the verified original.

### 10.4 Variants and steps

A table contains at least one binding. Keys strictly increase, including zero if present. Each binding has the same nonempty ordered list of distinct column slots. A column replaces the initializer of a non-host slot for that launch. Its row has the original type and contains the complete length from its offset, aligned to an element, one byte for blobs. No column of any table may refer to any phase image, even an unpatched one. At launch every column is on the launch device. Require an exact binding key at selection. No implicit default, wraparound or nearest key.

Require at least one variant. Its opaque keys are strictly increasing u32 values including zero and 4294967295 as ordinary choices. Only the backend assigns meaning. Each variant contains at least one launch. Check each step in order. Reads, writes and after are each duplicate-free. After lists only earlier steps. Inputs and initialized slots are ready. A read needs a ready value. A write needs a fresh slot or a declared input-output alias still awaiting its one write. The write makes that result ready. All outputs must be written. A reader can test initializer and input membership directly and track only new writes per variant.

* Engine 0 launches a group. Reads and writes are non-host slots on the launch device. Table is absent or a valid table number. A group has at least one member. Instances are unique within the group and cannot be the absent sentinel. A parent is absent or names an earlier member. Each member has one or more phases with distinct tags. An image is a non-host blob-initialized slot on this device and entry is a byte offset strictly below its length. The target defines tag meanings, required members and phase transitions. Acquire the full group and make outputs visible only on joint completion.
* Engine 1 copies one slot to one equal-length slot.
* Engine 2 calls an existing graph function with host slots only. Read and write counts match the function signature. Check concrete types, layouts and extents before invocation.
* Engine 3 is a collective. Use at least two equal-length non-host reads on distinct devices and one non-host write on each corresponding device in list order. Dtype is a numeric tensor type. Require a whole number of elements. Modes 0, 1 and 2 distribute the elementwise sum, minimum or maximum to every participant with unchanged length. Reduce in read-list order using the adjacent-pair rule in §4. Mode 3 gathers by concatenating the reads in order on each device. Before multiplication check that the number of participants is at most the device count. Check the length product for u64 overflow before comparing it to any output size.

Sequential execution defines visibility. Any overlap must preserve value dependencies, explicit predecessors, storage reuse and group completion. Check keys and lifetimes before staging. On failure drain or invalidate outstanding work and abort the transaction.

For conformance apply one structural request after Verify. Use `{state,dtype,shape}` to check a state replacement or `{reset:[entry ids]}` to check a nonempty list of distinct entries for a reset. A program request `{program,variants,keys,measurement}` selects distinct simultaneous keys, at least one, with exactly one `[table,key]` per used table and a boolean authority to measure a null promise. An optional `entry` field adds that entry's function and state capacity checks for every selected variant. A structural check alone cannot authorize execution. Apply §5 and all relevant entry checks before any real call.
