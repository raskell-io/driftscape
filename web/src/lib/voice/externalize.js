// Moves an ONNX model's weights out of its graph without copying them: each large initializer's raw_data is replaced
// by an external-data reference into the original file's bytes, which onnxruntime-web then reads as a mounted file.
//
// Why: given a whole model, onnxruntime-web copies it into its WebAssembly memory, parses it (copying the weights
// again) and only then hands them to the GPU; WebAssembly memory never shrinks, so the peak stays. With external data
// the WebGPU backend uploads each weight straight from the mounted bytes to a GPU buffer. On an iPhone that difference
// decides whether the page is closed for using too much memory.
//
// Only what's needed of the protobuf wire format: ModelProto.graph (7) → GraphProto.initializer (5) → TensorProto
// raw_data (9), external_data (13: key 1, value 2), data_location (14, EXTERNAL = 1). Everything else is copied as is.
// Weights inside subgraphs or Constant nodes stay where they are.

/** The name the weights are mounted under (externalData's path). */
export const WEIGHTS = "weights.bin";

/**
 * @param {Uint8Array} model the whole .onnx file (offsets are taken relative to it)
 * @param {number} [minBytes] initializers smaller than this stay inline
 * @returns {{ graph: Uint8Array, moved: number }} the rewritten model, and how many bytes now live outside it
 */
export function externalize(model, minBytes = 1024) {
  let moved = 0;
  const graphOf = (bytes) =>
    rewrite(bytes, (field, value) => (field === 5 ? tensor(value) : null));
  const tensor = (bytes) => {
    let raw = null;
    let hasLocation = false;
    for (const f of fields(bytes)) {
      if (f.number === 9 && f.wire === 2) raw = f.value;
      if (f.number === 14 || f.number === 13) hasLocation = true;
    }
    if (!raw || raw.length < minBytes || hasLocation) return null;
    moved += raw.length;
    const kept = [];
    for (const f of fields(bytes)) if (f.number !== 9) kept.push(f.raw);
    const offset = raw.byteOffset - model.byteOffset;
    for (const [key, value] of [["location", WEIGHTS], ["offset", String(offset)], ["length", String(raw.length)]]) {
      kept.push(lengthField(13, concat([lengthField(1, utf8(key)), lengthField(2, utf8(value))])));
    }
    kept.push(concat([varint((14 << 3) | 0), varint(1)]));
    return concat(kept);
  };
  const graph = rewrite(model, (field, value) => (field === 7 ? graphOf(value) : null));
  return { graph, moved };
}

/** Copy a message, replacing length-delimited fields for which `replace` returns new contents. */
function rewrite(bytes, replace) {
  const parts = [];
  for (const f of fields(bytes)) {
    const next = f.wire === 2 ? replace(f.number, f.value) : null;
    parts.push(next ? lengthField(f.number, next) : f.raw);
  }
  return concat(parts);
}

/** The fields of a message: number, wire type, value (for length-delimited fields) and the field's own bytes. */
function* fields(bytes) {
  let at = 0;
  while (at < bytes.length) {
    const start = at;
    let tag;
    [tag, at] = readVarint(bytes, at);
    const number = Number(tag >> 3n);
    const wire = Number(tag & 7n);
    let value = null;
    if (wire === 0) [, at] = readVarint(bytes, at);
    else if (wire === 1) at += 8;
    else if (wire === 5) at += 4;
    else if (wire === 2) {
      let length;
      [length, at] = readVarint(bytes, at);
      value = bytes.subarray(at, at + Number(length));
      at += Number(length);
    } else throw new Error(`unsupported protobuf wire type ${wire}`);
    if (at > bytes.length) throw new Error("truncated protobuf message");
    yield { number, wire, value, raw: bytes.subarray(start, at) };
  }
}

function readVarint(bytes, at) {
  let value = 0n;
  let shift = 0n;
  for (;;) {
    if (at >= bytes.length) throw new Error("truncated varint");
    const b = bytes[at++];
    value |= BigInt(b & 0x7f) << shift;
    if (!(b & 0x80)) return [value, at];
    shift += 7n;
  }
}

function varint(n) {
  const out = [];
  let v = BigInt(n);
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v) b |= 0x80;
    out.push(b);
  } while (v);
  return Uint8Array.from(out);
}

const lengthField = (number, contents) => concat([varint((number << 3) | 2), varint(contents.length), contents]);
const utf8 = (s) => new TextEncoder().encode(s);

function concat(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}
