import { beamSearch, encode } from "./beam.js";

const $ = id => document.getElementById(id);
let enc, dec;

async function load() {
  const opt = { executionProviders: ["wasm"] };
  [enc, dec] = await Promise.all([ort.InferenceSession.create("encoder_int8.onnx", opt),
                                  ort.InferenceSession.create("decoder_int8.onnx", opt)]);
  $("go").disabled = false; $("go").textContent = "Normalise";
  $("status").textContent = "Model ready.";
}

const i64 = (arr, dims) => new ort.Tensor("int64", BigInt64Array.from(arr.map(BigInt)), dims);

async function normaliseWord(word, k = 8) {
  const ids = encode(word), L = ids.length;
  const mask = new Array(L).fill(1);
  const { hidden } = await enc.run({ input_ids: i64(ids, [1, L]), attention_mask: i64(mask, [1, L]) });
  const D = hidden.dims[2];
  const step = async seqs => {
    const n = seqs.length, T = seqs[0].length;
    const h = new Float32Array(n * L * D);
    for (let b = 0; b < n; b++) h.set(hidden.data, b * L * D);
    const res = await dec.run({
      decoder_input_ids: i64(seqs.flat(), [n, T]),
      encoder_hidden_states: new ort.Tensor("float32", h, [n, L, D]),
      encoder_attention_mask: i64(Array(n * L).fill(1), [n, L]),
    });
    const V = res.logp.dims[1], d = res.logp.data;
    return Array.from({ length: n }, (_, b) => Array.from(d.subarray(b * V, (b + 1) * V)));
  };
  return beamSearch(step, k);
}

async function run() {
  const lex = new Set($("lex").value.split(/[\n,]/).map(w => w.trim().toLowerCase()).filter(Boolean));
  const words = $("words").value.toLowerCase().split(/\s+/).filter(Boolean).slice(0, 20);
  const body = $("out").querySelector("tbody"); body.innerHTML = ""; $("out").hidden = false;
  $("go").disabled = true;
  for (const [i, w] of words.entries()) {
    $("status").textContent = `Working… ${i + 1}/${words.length}`;
    const cands = [...new Set(await normaliseWord(w))];
    const hit = cands.find(c => lex.has(c));
    const tr = document.createElement("tr");
    const cells = [w, hit || cands[0] || w, null, cands.slice(0, 5).join(", ")];
    cells.forEach((c, j) => {
      const td = document.createElement("td");
      if (j === 2) td.innerHTML = hit ? '<span class="tag">your list</span>' : '<span class="tag guess">model guess</span>';
      else td.textContent = c;
      if (j === 1) td.className = "out";
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  $("status").textContent = "Done."; $("go").disabled = false;
}

$("go").addEventListener("click", run);
load().catch(e => { $("status").textContent = "Could not load the model: " + e.message; });
