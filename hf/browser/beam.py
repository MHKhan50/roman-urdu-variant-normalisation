"""Beam search shared by the ONNX check (Python) and mirrored line by line in space/beam.js."""
import math

PAD, EOS, OFFSET = 0, 1, 3


def encode(word):
    return [b + OFFSET for b in word.encode("utf-8")] + [EOS]


def decode(seq):
    return bytes(t - OFFSET for t in seq if t >= OFFSET).decode("utf-8", errors="ignore")


def beam_search(step, k=8, max_len=40):
    """step(list of token lists, all the same length) -> list of log-prob lists over the vocabulary.
    Returns up to k finished sequences (without the start token), best first, scored by
    sum of log-probs / generated length (length penalty 1)."""
    alive = [([PAD], 0.0)]
    done = []                                            # (normalised score, seq)
    for _ in range(max_len):
        logp = step([s for s, _ in alive])
        cand = []
        for (seq, sc), lp in zip(alive, logp):
            top = sorted(range(len(lp)), key=lambda t: -lp[t])[:2 * k]
            cand += [(sc + lp[t], seq + [t]) for t in top]
        cand.sort(key=lambda c: -c[0])
        nxt = []
        for rank, (sc, seq) in enumerate(cand[:2 * k]):
            if seq[-1] == EOS:
                if rank < k:
                    done.append((sc / (len(seq) - 1), seq))
            else:
                nxt.append((seq, sc))
            if len(nxt) == k:
                break
        done = sorted(done, key=lambda d: -d[0])[:k]
        alive = nxt
        if not alive:
            break
        best_alive = alive[0][1] / (len(alive[0][0]) - 1)
        if len(done) >= k and best_alive <= done[-1][0]:
            break
    if len(done) < k:
        done += [(sc / (len(seq) - 1), seq) for seq, sc in alive[:k - len(done)]]
        done.sort(key=lambda d: -d[0])
    return [decode(seq[1:]) for _, seq in done]
