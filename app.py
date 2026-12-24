import base64
import csv
import json
import sqlite3
import sys
import uuid
from contextlib import closing
from io import BytesIO
from itertools import zip_longest
from pathlib import Path

import numpy as np
import streamlit as st

sys.dont_write_bytecode = True

from tv1 import codec
from tv1.audio_io import read_wav, wav_bytes
from tv1.codec import dpcm, huffman
from tv2 import extract_mfcc, mean_vector
from tv4 import AudioVectorIndex
from tv5 import SimilaritySearch, fit_mfcc_scaler
from ui.analysis import analyze, original

root = Path(__file__).resolve().parent
db = root / "storage" / "uploads.sqlite"
labels = "air_conditioner car_horn children_playing chirping_birds dog_bark drilling engine_idling footsteps gun_shot helicopter jackhammer rain sea_waves siren street_music".split()
names = "Điều hòa|Còi xe|Trẻ em vui chơi|Chim hót|Tiếng chó sủa|Máy khoan|Động cơ|Bước chân|Tiếng súng|Trực thăng|Búa khoan|Mưa rơi|Sóng biển|Còi báo động|Nhạc đường phố".split("|")
order = [4, 11, 12, 1, 3, 7, 9, 2, 0, 5, 8, 6, 10, 13, 14]


def rows(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@st.cache_resource
def library():
    groups = [[] for label in labels]
    for r in rows("dataset/metadata.csv"):
        key = r["path"][:-4]
        i = labels.index(r["label"])
        groups[i].append(dict(id=key, name=names[i], tag=i, source=r["source"], sec=float(r["seconds"])))
    mixed = zip_longest(*(groups[i] for i in order))
    return [clip for batch in mixed for clip in batch if clip]


def sql(query, params=()):
    db.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, name TEXT, tag INTEGER, sec REAL, dph BLOB)")
        conn.execute("CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY REFERENCES clips(id) ON DELETE CASCADE, info TEXT)")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn.execute(query, params).fetchall()


def catalog():
    extra = sql("SELECT id,name,tag,sec FROM clips ORDER BY rowid DESC")
    return [dict(id=k, name=n, tag=t, sec=s, source="Tải lên") for k,n,t,s in extra] + library()


def read_clip(clip):
    if clip["source"] == "Tải lên":
        return sql("SELECT dph FROM clips WHERE id=?", (clip["id"],))[0][0]
    return (root / "compressed" / (clip["id"] + ".dph")).read_bytes()


def upload(req):
    raw = base64.b64decode(req["file"], validate=True)
    if len(raw) > 16000000:
        raise ValueError("Tệp vượt quá 16 MB")
    if raw.startswith(b"DPH1"):
        q = codec.decode(raw)
    else:
        q, _ = read_wav(BytesIO(raw))
    data = codec.encode(q)
    if codec.decode(data) != q:
        raise ValueError("Kiểm tra giải mã thất bại")
    tag = int(req["tag"])
    name = req["name"].strip()[:80]
    if not name or not 0 <= tag < len(labels):
        raise ValueError("Kiểm tra tên và loại âm thanh")
    key = uuid.uuid4().hex
    sql("INSERT INTO clips VALUES(?,?,?,?,?)", (key, name, tag, len(q)/16000, data))
    if not raw.startswith(b"DPH1"):
        sql("INSERT INTO sources VALUES(?,?)", (key, json.dumps(original(BytesIO(raw)))))
    return key


def analyze_clip(clip):
    key = clip["id"]
    if clip["source"] == "Tải lên":
        info = sql("SELECT info FROM sources WHERE id=?", (key,))
        source = json.loads(info[0][0]) if info else None
    else:
        path = root / "dataset" / (key + ".wav")
        source = original(path) if path.exists() else None
    return analyze(codec.decode(read_clip(clip)), source)


@st.cache_resource
def features():
    return {c["id"]: np.load(root / "features/mfcc" / (c["id"] + ".npy")) for c in library()}


@st.cache_data(max_entries=32)
def custom_features(key):
    return extract_mfcc(codec.decode(sql("SELECT dph FROM clips WHERE id=?", (key,))[0][0]))


def search(clips, key, req):
    matrices = features().copy()
    for c in clips:
        if c["source"] == "Tải lên":
            matrices[c["id"]] = custom_features(c["id"])
    query = matrices.pop(key)
    idx = AudioVectorIndex()
    idx.add_batch(list(matrices), np.stack([mean_vector(x) for x in matrices.values()]))
    idx.rebuild()
    engine = SimilaritySearch(idx, matrices.__getitem__, *fit_mfcc_scaler(list(matrices.values())))
    result = engine.search(query, mean_vector(query), top_k=int(req["k"]), top_l=int(req["l"]), method=req["method"])
    return dict(matches=[dict(id=c.audio_id, distance=c.distance) for c in result.candidates],
                ms=result.stats.total_ms, calls=result.stats.dtw_calls)


def sound(clip):
    data = read_clip(clip)
    samples = codec.decode(data)
    first, diffs = dpcm.encode(samples)
    freq, count, payload = huffman.encode(diffs)
    codes = huffman.build_codes(huffman.build_tree(freq))
    top = sorted(freq, key=freq.get, reverse=True)[:8]
    table = [[x, freq[x], format(codes[x][0], "0%db" % codes[x][1])] for x in top]
    restored = dpcm.decode(first, huffman.decode(freq, count, payload))
    return dict(id=clip["id"], wav=base64.b64encode(wav_bytes(samples)).decode(),
                dph=base64.b64encode(data).decode(), n=len(samples), size=len(data),
                mode=data[5], first=first, diffs=list(diffs[:10]), symbols=len(freq), bits=count,
                table=table, exact=restored==samples)


@st.cache_data
def report():
    r = rows("results/compression.csv")
    return dict(raw=sum(int(x["mode0_bytes"]) for x in r), size=sum(int(x["codec_bytes"]) for x in r),
                count=len(r), compressed=sum(int(x["mode"]) for x in r),
                search=rows("results/tv5_search_benchmark.csv"), tree=rows("results/kdtree_benchmark.csv"))


st.set_page_config(page_title="Âm Sắc · Thư viện âm thanh", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>header[data-testid=stHeader],#MainMenu,[data-testid=stToolbar]{display:none}
.stMainBlockContainer{padding:0!important;max-width:none!important}
[data-testid=stVerticalBlock]{gap:0}
[data-testid=stElementContainer]{opacity:1!important}</style>""")
def ui_files(*files):
    return "\n".join((root / "ui" / name).read_text(encoding="utf-8") for name in files)


studio = st.components.v2.component("am_sac", html='<div id="studio"></div>',
    css=ui_files("style.css", "analysis.css"), js=ui_files("studio.js", "analysis.js"))

state = st.session_state
clips = catalog()
if "track" not in state:
    state.track = sound(library()[1])
req = state.pop("request", None)
response = {}
if req:
    try:
        action = req["action"]
        key = req.get("id")
        if action == "upload":
            key = upload(req)
            clips = catalog()
        if action in ("delete", "rename"):
            if action == "delete":
                sql("DELETE FROM clips WHERE id=?", (key,))
                key = library()[1]["id"]
            else:
                name = req["name"].strip()[:80]
                if not name:
                    raise ValueError("Cần nhập tên bản ghi")
                sql("UPDATE clips SET name=? WHERE id=?", (name, key))
            clips = catalog()
        selected = next(c for c in clips if c["id"] == key)
        if key != state.track["id"]:
            state.track = sound(selected)
        if action == "search":
            response = search(clips, key, req)
        if action == "analyze":
            state.track["analysis"] = analyze_clip(selected)
    except Exception as e:
        response = dict(error=str(e) if isinstance(e, ValueError) else "Không đọc được dữ liệu. Kiểm tra tệp WAV PCM hoặc DPH, tối đa 5 giây.")
if not any(c["id"] == state.track["id"] for c in clips):
    state.track = sound(library()[1])


def receive():
    state.request = state.studio["action"]


studio(key="studio", data=dict(clips=clips, track=state.track, names=names, report=report(),
       response=response, token=req.get("token") if req else None), on_action_change=receive)
