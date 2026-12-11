"""The browser beam search (JS) must return exactly what the Python one returns."""
import json, shutil, subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1] / "hf" / "browser"
sys.path.insert(0, str(ROOT))
from beam import beam_search, decode, encode  # noqa: E402


def fake_step(seqs, V=120):
    out = []
    for s in seqs:
        h = sum((i + 1) * t for i, t in enumerate(s)) * 31 + len(s) * 17
        lp = [-((h + t * 7) % 97) / 10 for t in range(V)]
        lp[1] += 0.9 * len(s) - 3          # end becomes likely after a few tokens
        out.append(lp)
    return out


def test_roundtrip():
    assert decode(encode("khushi")[:-1]) == "khushi"


def test_python_returns_k():
    assert len(beam_search(fake_step, k=8, max_len=12)) == 8


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python(tmp_path):
    js = tmp_path / "run.mjs"
    js.write_text(f"""
import {{ beamSearch }} from '{(ROOT / "space" / "beam.js").as_posix()}';
function fakeStep(seqs, V = 120) {{
  return seqs.map(s => {{
    let h = s.reduce((a, t, i) => a + (i + 1) * t, 0) * 31 + s.length * 17;
    const lp = Array.from({{length: V}}, (_, t) => -((h + t * 7) % 97) / 10);
    lp[1] += 0.9 * s.length - 3;
    return lp;
  }});
}}
const out = [];
for (const [k, m] of [[8, 12], [4, 20], [8, 40]]) out.push(await beamSearch(async s => fakeStep(s), k, m));
console.log(JSON.stringify(out));
""")
    got = json.loads(subprocess.run(["node", str(js)], capture_output=True, text=True, check=True).stdout)
    want = [beam_search(fake_step, k, m) for k, m in [(8, 12), (4, 20), (8, 40)]]
    assert got == want
