import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { externalize, WEIGHTS } from "./externalize.js";

// A hand-built ModelProto: ir_version, a graph with a node, a large initializer and a small one.
const enc = (s) => new TextEncoder().encode(s);
const varint = (n) => {
  const out = [];
  do {
    let b = n & 0x7f;
    n = Math.floor(n / 128);
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return out;
};
const field = (number, bytes) => [...varint((number << 3) | 2), ...varint(bytes.length), ...bytes];
const tensor = (name, raw) => [...varint((1 << 3) | 0), raw.length / 4, ...varint((2 << 3) | 0), 1, ...field(8, enc(name)), ...field(9, raw)];

test("large initializers move out of the graph and point at their own bytes", () => {
  const big = Uint8Array.from({ length: 4096 }, (_, i) => i % 251);
  const small = Uint8Array.from([1, 2, 3, 4]);
  const graph = [...field(1, enc("a node")), ...field(5, tensor("big", big)), ...field(5, tensor("small", small))];
  const model = Uint8Array.from([...varint((1 << 3) | 0), 8, ...field(7, graph)]);

  const { graph: out, moved } = externalize(model);
  assert.equal(moved, big.length);
  assert.ok(out.length < model.length - big.length + 100);
  const text = new TextDecoder("latin1").decode(out);
  assert.ok(text.includes("a node") && text.includes("small") && text.includes(WEIGHTS));
  // The reference points at the big tensor's bytes in the original model.
  const offset = Number(/offset\x12[\s\S]?(\d+)/.exec(text)[1]);
  const length = Number(/length\x12[\s\S]?(\d+)/.exec(text)[1]);
  assert.equal(length, big.length);
  assert.deepEqual(model.subarray(offset, offset + length), big);
});

const codec = `${homedir()}/Library/Application Support/Driftscape/models/musicgen-small/onnx/encodec_decode_q4.onnx`;

test("onnxruntime computes the same with the weights outside the graph", { skip: !existsSync(codec) && "no local model" }, async () => {
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  const reference = JSON.parse(readFileSync(new URL("./selfcheck.reference.json", import.meta.url)));
  const frames = reference.codebooks[0].length;
  const codes = () => new ort.Tensor("int64", BigInt64Array.from(reference.codebooks.flat(), BigInt), [1, 1, 4, frames]);
  const bytes = new Uint8Array(readFileSync(codec));
  const decode = async (session) => {
    const out = (await session.run({ audio_codes: codes() })).audio_values.data;
    await session.release();
    return out;
  };
  const plain = await decode(await ort.InferenceSession.create(bytes));
  const { graph } = externalize(bytes);
  const moved = await decode(await ort.InferenceSession.create(graph, { externalData: [{ path: WEIGHTS, data: bytes }] }));
  assert.equal(moved.length, plain.length);
  assert.ok(moved.every((x, i) => x === plain[i]), "bit-identical audio");
});
