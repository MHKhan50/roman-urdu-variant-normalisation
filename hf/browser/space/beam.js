// Beam search, mirrored line by line from hf/browser/beam.py (tested against it).
export const PAD = 0, EOS = 1, OFFSET = 3;

export function encode(word) {
  return [...new TextEncoder().encode(word)].map(b => b + OFFSET).concat([EOS]);
}

export function decode(seq) {
  return new TextDecoder().decode(new Uint8Array(seq.filter(t => t >= OFFSET).map(t => t - OFFSET)));
}

export async function beamSearch(step, k = 8, maxLen = 40) {
  let alive = [[[PAD], 0.0]];
  let done = [];
  for (let i = 0; i < maxLen; i++) {
    const logp = await step(alive.map(a => a[0]));
    let cand = [];
    alive.forEach(([seq, sc], b) => {
      const lp = logp[b];
      const top = [...lp.keys()].sort((x, y) => lp[y] - lp[x] || x - y).slice(0, 2 * k);
      for (const t of top) cand.push([sc + lp[t], seq.concat([t])]);
    });
    cand = cand.map((c, i) => [c, i]).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map(x => x[0]);
    const nxt = [];
    for (let rank = 0; rank < Math.min(cand.length, 2 * k); rank++) {
      const [sc, seq] = cand[rank];
      if (seq[seq.length - 1] === EOS) {
        if (rank < k) done.push([sc / (seq.length - 1), seq]);
      } else {
        nxt.push([seq, sc]);
      }
      if (nxt.length === k) break;
    }
    done = done.map((d, i) => [d, i]).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map(x => x[0]).slice(0, k);
    alive = nxt;
    if (!alive.length) break;
    const bestAlive = alive[0][1] / (alive[0][0].length - 1);
    if (done.length >= k && bestAlive <= done[done.length - 1][0]) break;
  }
  if (done.length < k) {
    done = done.concat(alive.slice(0, k - done.length).map(([seq, sc]) => [sc / (seq.length - 1), seq]));
    done = done.map((d, i) => [d, i]).sort((a, b) => b[0][0] - a[0][0] || a[1] - b[1]).map(x => x[0]);
  }
  return done.map(([, seq]) => decode(seq.slice(1)));
}
