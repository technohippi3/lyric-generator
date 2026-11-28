import json, re, wave, struct, math, html

SONG = "/media/t42/codedrive/Songs/That's a Rap"
fa = json.load(open(f"{SONG}/.fa-cache.json"))["timedDoc"]
an = json.load(open("/tmp/tar-analysis.json"))

fa_lines = fa["lines"]
an_lines = an["evidence"]["lines"]
print("fa lines", len(fa_lines), "an lines", len(an_lines))

def norm(t):
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()

# map analyzer line index -> fa line index by order-preserving text match
fa_norms = [norm(l["text"]) for l in fa_lines]
an_norms = [norm(l["text"]) for l in an_lines]
mapping = {}
if len(fa_lines) == len(an_lines) and all(fa_norms[i] == an_norms[i] for i in range(len(fa_norms)) if an_norms[i]):
    mapping = {i: i for i in range(len(an_lines))}
    print("direct index mapping")
else:
    used = {}
    ok = 0
    for ai, t in enumerate(an_norms):
        if not t: continue
        n = used.get(t, 0)
        cands = [fi for fi, ft in enumerate(fa_norms) if ft == t]
        if len(cands) > n:
            mapping[ai] = cands[n]; used[t] = n + 1; ok += 1
    print("text mapping, mapped", ok, "of", len([t for t in an_norms if t]))

# union-find families over end-rhyme pairs
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb

pairs = []
for r in an["evidence"]["rhymes"]:
    if r["scope"] != "end": continue
    la, lb = r["a"]["line"], r["b"]["line"]
    if la not in mapping or lb not in mapping: continue
    if r["classification"] not in ("perfect", "slant"): continue
    key_a = (la, norm(r["a"]["span"]).split()[-1] if r["a"]["span"] else "")
    key_b = (lb, norm(r["b"]["span"]).split()[-1] if r["b"]["span"] else "")
    union(key_a, key_b)
    pairs.append({"la": la, "lb": lb, "width": r["correspondence_width"],
                  "cls": r["classification"], "span_a": r["a"]["span"], "span_b": r["b"]["span"],
                  "ka": key_a, "kb": key_b})

fams = {}
for p in pairs:
    root = find(p["kb"])
    fams.setdefault(root, len(fams))
print("families", len(fams), "pairs", len(pairs))

# events: hit at later line's end-word time
PALETTE = ["#ff3b6b", "#3bd1ff", "#ffd23b", "#7dff5e", "#c93bff", "#ff8a3b", "#3bffcf", "#ff3beo".replace("o","8")]
events = []
score = 0
hits = []
for p in pairs:
    fi = mapping[p["lb"]]
    fl = fa_lines[fi]
    if "words" not in fl or not fl["words"]: continue
    endw = fl["words"][-1]
    t = endw["startMs"] / 1000.0
    fam = fams[find(p["kb"])]
    hits.append({"t": t, "line": fi, "width": p["width"], "cls": p["cls"], "fam": fam, "span": p["span_b"]})
hits.sort(key=lambda h: h["t"])
combo = 0; last_t = -99
for h in hits:
    combo = combo + 1 if h["t"] - last_t < 5.0 else 1
    last_t = h["t"]
    pts = 100 * h["width"] * (2 if h["cls"] == "perfect" else 1)
    if h["width"] >= 3: pts *= 2
    h["combo"] = combo; h["points"] = pts
    score += pts
print("hits", len(hits), "final score", score)

# line timing/structure for renderer
out_lines = []
for fi, fl in enumerate(fa_lines):
    if "words" not in fl or not fl["words"]: continue
    txt = fl["text"]
    is_section = bool(re.match(r"^\s*\[.*\]\s*$", txt))
    # rhyme spans to color: find hits ending on this line; span word count
    spaninfo = []
    for h in hits:
        if h["line"] == fi:
            nw = max(1, len(h["span"].split()))
            spaninfo.append({"nwords": nw, "fam": h["fam"], "t": h["t"]})
    out_lines.append({
        "i": fi, "text": txt, "section": is_section,
        "start": fl["startMs"] / 1000.0, "end": fl["endMs"] / 1000.0,
        "words": [{"t": w["text"], "s": w["startMs"] / 1000.0, "e": w["endMs"] / 1000.0} for w in fl["words"]],
        "spans": spaninfo,
    })

# also color family hits on earlier line (span_a side) — find pairs where line is the a-side
for p in pairs:
    fi = mapping.get(p["la"])
    if fi is None: continue
    fam = fams[find(p["kb"])]
    t = None
    for ol in out_lines:
        if ol["i"] == fi:
            nw = max(1, len(p["span_a"].split()))
            # flash a-side when the b-side hit lands (the satisfying moment)
            hit_t = next((h["t"] for h in hits if h["lb_line" if False else "line"] == mapping[p["lb"]] and h["fam"] == fam), None)
            ol["spans"].append({"nwords": nw, "fam": fam, "t": hit_t or ol["end"]})
            break

last_end = max(l["end"] for l in out_lines)
dur = last_end + 2.5
print("duration", round(dur, 1), "s")

# ---------- synthesize SFX track: pentatonic chimes per family, pitch rises with combo ----------
sr = 44100
n = int(sr * dur)
buf = [0.0] * n
PENTA = [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25]
def chime(t, freq, amp, ds=0.35):
    s = int(t * sr); L = int(ds * sr)
    for i in range(L):
        if s + i >= n: break
        tt = i / sr
        env = math.exp(-tt * 9)
        v = (math.sin(2*math.pi*freq*tt)*0.7 + math.sin(2*math.pi*freq*2*tt)*0.25 + math.sin(2*math.pi*freq*3*tt)*0.08) * env * amp
        buf[s+i] += v
for h in hits:
    base = PENTA[h["fam"] % len(PENTA)]
    freq = base * (1.0 + 0.06 * min(h["combo"], 8))
    amp = 0.5 + 0.1 * min(h["width"], 3)
    chime(h["t"], freq, amp)
    if h["width"] >= 3:
        chime(h["t"] + 0.07, freq * 1.5, 0.4)
peak = max(abs(x) for x in buf) or 1
with wave.open("videos/thats-a-rap-lyricvid/assets/sfx.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, x / peak * 0.85)) * 32767)) for x in buf))
print("sfx written")

data = {"lines": out_lines, "hits": hits, "duration": dur, "score": score,
        "palette": PALETTE}
json.dump(data, open("/tmp/lyricvid-data.json", "w"))
print("data written")
