"""
Gated GLM-5.3 / GLM-5.3-Flash User-Prefix Marginal Log-Odds Stage
==================================================================
Computes 54 truncated per-token and token-aligned contrast features, fits the
leak-free View2B 3-way calibrator (LogisticRegression + regularized LGBMClassifier
with HistGradientBoosting fallback), ranks test candidates via Stage 2 posterior
priority queues, runs budgeted Kaggle ntl-segrun inference, and applies sparse
prior-adjusted marginal log-odds updates on scored candidates.
"""

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import K, LAB2I, LABELS, softmax


_SEGRUN_EXPECTED_SHA256 = "a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0"
_SEGRUN_PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>"
_SEGRUN_USER_TEMPLATE = "Write a single paragraph of about {n_words} words, with no title or headings."

_GLM_SCALAR_KEYS: Tuple[str, ...] = (
    "lp_mean", "lp_std", "lp_trim10", "lp_p10", "lp_p25", "lp_p50", "lp_p90",
    "ent_mean", "ent_std", "z_mean", "z_std",
    "top1_rate", "top5_rate", "mean_log1p_rank", "early_late_delta",
)

GLM_54_FEATURE_NAMES: List[str] = (
    [f"glm53:{k}" for k in _GLM_SCALAR_KEYS]
    + ["glm53:log1p_n_tok"]
    + [f"flash:{k}" for k in _GLM_SCALAR_KEYS]
    + ["flash:log1p_n_tok"]
    + [
        "diff_tok:mean", "diff_tok:median", "diff_tok:std",
        "diff_tok:p10", "diff_tok:p90", "diff_tok:frac_glm53_gt_flash", "diff_tok:zsum",
    ]
    + [f"diff_scalar:{k}" for k in _GLM_SCALAR_KEYS]
)

_SEGRUN_PAYLOAD: Dict[str, str] = {
    "run_pipeline.py": r'''"""Score texts under a big GLM model that ships as layer-segment GGUFs, with ntl-segrun.

S14 copy (docs/12 §2.15): run_pipeline_s13.py (frozen, the S13 payload) + --shrink-min. Without --shrink-min
it does exactly what run_pipeline_s13.py does.
S13 (docs/12 §2.12): run_pipeline_s12.py + the per-text user-turn prefix of src/segrun/run_pipeline.py
(--prefix with '{user}' and --user-template, functions copied verbatim).

--shrink-min N (S14): the input CSV is in priority order (the caller ranks it). When the projection of the rest
does not fit the budget, instead of stopping, the call keeps only the first m texts (the largest m >= N whose rest
fits, with a 10 % margin) for the remaining segments: the token file is rewritten with those m, and ntl-segrun
reads the first m texts of the state file (it holds the texts in order and may hold more than requested), so the
kept texts get exactly the scores they would have had. It may shrink again after a later segment. Only with one
chunk and without --pack (otherwise it stops as before). If not even N fit, exit code 3 as before.
Segment time model for the projection: t = unit * (phi + (1 - phi) * rows / rows0), phi = --shrink-fixed (share
that does not scale with the rows: loading the weights), unit fitted on the segments done.

Every text goes through segment k before segment k+1 is loaded, so each weight is read once per chunk.
The residual state between segments lives in one file on local disk, rewritten in place.
If the disk cannot hold the state of all texts, the texts are split into chunks (each chunk reads the
model again).

    python run_pipeline.py --bin BIN_DIR --segs 'GLOB' --csv train.csv --out OUT_DIR --tag flash
        [--work /tmp/ntl] [--prefix STR] [--max-text-tokens 320] [--seq-batch 8] [--state-dtype auto]
        [--limit N] [--deadline-s S] [--pack] [--ubatch-div P] [--budget-s S] [--prefetch [--prefetch-after F]]

--pack sorts the texts by token count (longest first) and packs them into padded decodes (see ntl-segrun.cpp);
the scores are put back in the input order. --budget-s is a hard limit for the whole call: every ntl-segrun call
gets the time left as its timeout, and after each segment the time of the rest is projected from the segments
done so far; if it does not fit, the call stops with exit code 3 (BudgetExceeded) and writes nothing.
--prefetch: once ntl-segrun has loaded segment k ("context ready"), a background thread reads segment k+1 once
(to /dev/null), so its pages are in the page cache when it is mapped; during the last segment it reads
--prefetch-after (e.g. the first segment of the next model). The same bytes, only earlier: scores are unchanged.

Writes OUT_DIR/{tag}_scores.npz (per-token logprob/entropy/m2/rank, offsets, ids), {tag}_features.csv
and {tag}_timing.json.
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features  # noqa: E402
import segio  # noqa: E402

CHAT_PREFIX = '[gMASK]<sop><|user|><|assistant|><think></think>'


def seg_index(path):
    m = re.search(r'seg(\d+)-of-(\d+)', os.path.basename(path))
    assert m, path
    return int(m.group(1)), int(m.group(2))


def gguf_kv_u32(path, key):
    """Read one uint32 metadata value from a GGUF header without the gguf package."""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        _ver, _nt, nkv = struct.unpack('<IQQ', f.read(20))

        def rstr():
            (n,) = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf-8', 'replace')

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                it, n = struct.unpack('<IQ', f.read(12))
                if it in sizes:
                    f.seek(sizes[it] * n, 1)
                else:
                    for _ in range(n):
                        skip(it)
            else:
                f.seek(sizes[t], 1)

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack('<I', f.read(4))
            if k == key:
                assert t == 4, (key, t)
                return struct.unpack('<I', f.read(4))[0]
            skip(t)
    return None


class BudgetExceeded(RuntimeError):
    """The time budget (--budget-s) is not enough: stop and let the caller fall back."""


class EarlyFailure(RuntimeError):
    """ntl-segrun failed before writing any output (model load or context reservation, e.g. out of GPU memory)."""


_PREFETCHED = {}


def prefetch(path):
    """Read a file once in a daemon thread (page cache warm-up for the next mmap); each file at most once."""
    path = os.path.realpath(path)
    if path in _PREFETCHED:
        return
    info = _PREFETCHED[path] = {'s': None}

    def read():
        t0 = time.time()
        with open(path, 'rb', buffering=0) as f:
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except (AttributeError, OSError):
                pass
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass
        info['s'] = time.time() - t0
    threading.Thread(target=read, daemon=True).start()


def run(cmd, log, timeout=None, on_ready=None):
    """Run one ntl-segrun call; on_ready() is called when it prints "context ready" (the model is loaded)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    expired = threading.Event()

    def kill():
        expired.set()
        p.kill()
    timer = threading.Timer(timeout, kill) if timeout is not None else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    lines = []
    for line in p.stdout:
        lines.append(line)
        if on_ready is not None and 'context ready' in line:
            on_ready()
            on_ready = None
    p.wait()
    if timer is not None:
        timer.cancel()
    out = ''.join(lines)
    if expired.is_set():
        with open(log, 'a') as lf:
            lf.write('$ ' + ' '.join(cmd) + '\n' + out + '\n[killed: timeout]\n')
        raise BudgetExceeded(f'timeout after {timeout:.0f} s: {" ".join(cmd)}')
    with open(log, 'a') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\n' + out)
    dt = time.time() - t0
    if p.returncode != 0:
        print('\n'.join(out.splitlines()[-40:]), flush=True)
        err = EarlyFailure if 'context ready' not in out else RuntimeError
        raise err(f'failed ({p.returncode}): {" ".join(cmd)}')
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--segs', required=True, help='glob of the segment files')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--text-col', default='text')
    ap.add_argument('--id-col', default='id')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--work', default='/tmp/ntl')
    ap.add_argument('--prefix', default=CHAT_PREFIX)
    ap.add_argument('--max-text-tokens', type=int, default=320)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--state-dtype', default='auto', help='auto | f32 | f16 | bf16')
    ap.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--disk-frac', type=float, default=0.8, help='share of the free work disk the state may use')
    ap.add_argument('--deadline-s', type=float, default=0, help='stop before starting a chunk after this many seconds')
    ap.add_argument('--pack', action='store_true', help='sort by length and pack padded decodes (ntl-segrun --pack)')
    ap.add_argument('--ubatch-div', type=int, default=1, help='n_ubatch = n_batch / P (pipeline parallel on 2 GPUs)')
    ap.add_argument('--budget-s', type=float, default=0, help='hard time limit of the whole call (0 = none)')
    ap.add_argument('--prefetch', action='store_true', help='read the next segment while the current one computes')
    ap.add_argument('--prefetch-after', default='', help='with --prefetch: file to read during the last segment')
    ap.add_argument('--shrink-min', type=int, default=0,
                    help='S14: on a budget overrun keep the first m >= N texts instead of stopping (0 = stop, as S13)')
    ap.add_argument('--shrink-fixed', type=float, default=0.5,
                    help='share of a segment time that does not scale with the rows (projection when shrinking)')
    ap.add_argument('--user-template', default='Write a single paragraph of about {n_words} words, with no title or headings.',
                    help="with '{user}' in --prefix: the user turn of each text ({n_words} = its word count)")
    a = ap.parse_args()
    try:
        main_run(a)
    except BudgetExceeded as e:
        print(f'[{a.tag}] BUDGET EXCEEDED: {e}', flush=True)
        sys.exit(3)


def user_prefix_tokens(a, segrun, tok_model, texts, tx, tk, log):
    """A prefix with a user turn that depends on the text: --prefix holds '{user}', replaced for each text by
    --user-template formatted with n_words (the text's word count), e.g. prvsiyan's GLM prefix
    '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>'.
    ntl-segrun tokenize takes one prefix for all texts, so the tokens are put together from two calls (exact: the
    special tokens split the string before BPE, so each plain-text piece is tokenized on its own):
      full = tokenize(texts, prefix with an empty user turn) = H + T + text   (H = up to '{user}', T = the rest)
      user = tokenize(user turns, prefix H)                    = H + U_i
    and each text gets H + U_i + T + text, with n_prefix = len(H + U_i + T). Checked on the first 3 texts
    against a tokenization with their whole prefix; if that check fails (a tokenizer where the pieces are not
    independent), the exact fallback tokenizes each group of texts that share the user turn with its whole prefix."""
    users = [a.user_template.format(n_words=len(t.split())) for t in texts]
    try:
        return _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log)
    except AssertionError as e:
        # exact fallback: one tokenize call per distinct user turn (texts with the same word count share it)
        print(f'[{a.tag}] user-turn prefix: piecewise tokens rejected ({e}); tokenizing by groups', flush=True)
    groups = {}
    for i, u in enumerate(users):
        groups.setdefault(u, []).append(i)
    seqs = [None] * len(texts)
    for j, (u, idx) in enumerate(groups.items()):
        gx, gk = tk + f'.g{j}.bin', tk + f'.g{j}_tok.bin'
        segio.write_texts(gx, [texts[i] for i in idx])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', gx, '--out', gk, '--prefix', a.prefix.replace('{user}', u),
             '--max-text-tokens', str(a.max_text_tokens)], log)
        for i, sq in zip(idx, segio.read_tokens(gk)):
            seqs[i] = sq
        os.remove(gx); os.remove(gk)
    print(f'[{a.tag}] user-turn prefix: {len(groups)} groups, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens; e.g. {users[0]!r}', flush=True)
    return seqs


def _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log):
    head = a.prefix.split('{user}')[0]
    run([segrun, 'tokenize', '--model', tok_model, '--texts', tx, '--out', tk, '--prefix', a.prefix.replace('{user}', ''),
         '--max-text-tokens', str(a.max_text_tokens)], log)
    full = segio.read_tokens(tk)
    ux, uk = tk + '.user_texts.bin', tk + '.user_tok.bin'
    segio.write_texts(ux, users)
    run([segrun, 'tokenize', '--model', tok_model, '--texts', ux, '--out', uk, '--prefix', head,
         '--max-text-tokens', '100000'], log)
    user = segio.read_tokens(uk)
    n_h = user[0][1]
    seqs = []
    for (f_ids, f_pre), (u_ids, u_pre) in zip(full, user):
        assert u_pre == n_h and f_pre >= n_h and list(f_ids[:n_h]) == list(u_ids[:n_h]), 'prefix head differs'
        seqs.append((np.concatenate([u_ids, f_ids[n_h:]]).astype('<i4'), len(u_ids) + f_pre - n_h))
    for i in range(min(3, len(texts))):
        one_x, one_k = tk + f'.check{i}.bin', tk + f'.check{i}_tok.bin'
        segio.write_texts(one_x, [texts[i]])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', one_x, '--out', one_k,
             '--prefix', a.prefix.replace('{user}', users[i]), '--max-text-tokens', str(a.max_text_tokens)], log)
        ids, pre = segio.read_tokens(one_k)[0]
        assert pre == seqs[i][1] and list(ids) == list(seqs[i][0]), f'user-prefix tokens differ for text {i}'
    print(f'[{a.tag}] user-turn prefix: head {n_h} tokens, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens (pieces checked on {min(3, len(texts))} texts); e.g. {users[0]!r}', flush=True)
    return seqs


def project_rest(a, seg_t, seg_rows, rows0, rows_kept, rest):
    """Projected time of the `rest` segments (the last counted double, as in the S13 projection) if only the first
    m texts are kept, for every m (array, increasing). Per-segment time t = unit * (phi + (1 - phi) * rows / rows0),
    unit = mean over the segments done (each normalised by the rows it ran with)."""
    phi = a.shrink_fixed
    unit = float(np.mean([t / (phi + (1 - phi) * r / rows0) for t, r in zip(seg_t, seg_rows)]))
    return unit * (phi + (1 - phi) * np.cumsum(rows_kept) / rows0) * (rest + (1 if rest > 0 else 0))


def main_run(a):

    t_start = time.time()

    def left():
        return None if not a.budget_s else a.budget_s - (time.time() - t_start)

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')

    segs = sorted(glob.glob(a.segs), key=lambda p: seg_index(p)[0])
    assert segs, a.segs
    n_seg = seg_index(segs[0])[1]
    assert [seg_index(p)[0] for p in segs] == list(range(n_seg)), segs
    ranges = [(gguf_kv_u32(p, 'ntl.layer_start'), gguf_kv_u32(p, 'ntl.layer_end')) for p in segs]
    print(f'[{a.tag}] {n_seg} segments, layers {ranges}', flush=True)
    for (s0, e0), (s1, _e1) in zip(ranges, ranges[1:]):
        assert e0 == s1, ranges

    df = pd.read_csv(a.csv)
    if a.limit > 0:
        df = df.iloc[:a.limit]
    texts = df[a.text_col].astype(str).tolist()
    tx = os.path.join(a.work, f'{a.tag}_texts.bin')
    tk = os.path.join(a.work, f'{a.tag}_tok.bin')
    segio.write_texts(tx, texts)
    if '{user}' in a.prefix:
        seqs = user_prefix_tokens(a, segrun, segs[0], texts, tx, tk, log)
    else:
        run([segrun, 'tokenize', '--model', segs[0], '--texts', tx, '--out', tk, '--prefix', a.prefix,
             '--max-text-tokens', str(a.max_text_tokens)], log)
        seqs = segio.read_tokens(tk)
    n_rows = np.array([len(ids) for ids, _ in seqs])
    # processing order: longest first when packing (similar lengths share a decode, little padding)
    order = np.argsort(-n_rows, kind='stable') if a.pack else np.arange(len(seqs))
    print(f'[{a.tag}] {len(seqs)} texts, {n_rows.sum()} rows, max {n_rows.max()}, prefix {seqs[0][1]}', flush=True)

    # state width: glm5-next hc*n_embd, glm-dsa n_embd (read from the first segment's metadata)
    n_embd = gguf_kv_u32(segs[0], 'glm5-next.embedding_length')
    if n_embd is not None:
        width = gguf_kv_u32(segs[0], 'glm5-next.hyper_connection.count') * n_embd
    else:
        width = gguf_kv_u32(segs[0], 'glm-dsa.embedding_length')
    free = shutil.disk_usage(a.work).free
    if a.state_dtype == 'auto':
        # exact f32 if the whole state fits in one chunk, else bf16 (half the disk, no overflow risk)
        a.state_dtype = 'f32' if n_rows.sum() * width * 4 <= free * a.disk_frac else 'bf16'
        print(f'[{a.tag}] state dtype auto -> {a.state_dtype}', flush=True)
    el = 2 if a.state_dtype in ('f16', 'bf16') else 4
    max_rows = int(free * a.disk_frac / (width * el))
    chunks, cur, cur_rows = [], [], 0
    for i in order:
        r = n_rows[i]
        if cur and cur_rows + r > max_rows:
            chunks.append(cur)
            cur, cur_rows = [], 0
        cur.append(i)
        cur_rows += r
    chunks.append(cur)
    print(f'[{a.tag}] state width {width}, {el} B/value, {free/2**30:.1f} GiB free on {a.work} -> '
          f'{len(chunks)} chunk(s)', flush=True)

    multi_gpu = False
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        multi_gpu = out.count('GPU ') > 1
    except FileNotFoundError:
        pass

    timing = {'tag': a.tag, 'n_texts': len(seqs), 'n_rows': int(n_rows.sum()), 'chunks': [], 'segments': segs,
              'ranges': ranges, 'seq_batch': a.seq_batch, 'state_dtype': a.state_dtype, 'prefix': a.prefix,
              'pack': a.pack, 'ubatch_div': a.ubatch_div, 'budget_s': a.budget_s}
    all_scores = [None] * len(seqs)
    st = os.path.join(a.work, f'{a.tag}_state.bin')
    done = 0
    can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack
    if can_shrink:
        timing['shrinks'] = []
    for ci, idx in enumerate(chunks):
        if a.deadline_s and time.time() - t_start > a.deadline_s:
            print(f'[{a.tag}] deadline reached before chunk {ci}, stopping', flush=True)
            break
        ctk = os.path.join(a.work, f'{a.tag}_tok_c{ci}.bin')
        segio.write_tokens(ctk, [seqs[i] for i in idx])
        sc = os.path.join(a.work, f'{a.tag}_scores_c{ci}.bin')
        seg_t = []
        rows0 = int(n_rows[idx].sum())
        seg_rows = []   # rows of the chunk when each segment ran (they drop after a shrink)
        for k, p in enumerate(segs):
            while True:
                cmd = [segrun, 'run', '--model', p, '--tokens', ctk, '--threads', str(a.threads),
                       '--seq-batch', str(a.seq_batch), '--state-dtype', a.state_dtype]
                if multi_gpu:
                    cmd.append('--split-mid')
                if a.pack:
                    cmd.append('--pack')
                if a.ubatch_div > 1:
                    cmd += ['--ubatch-div', str(a.ubatch_div)]
                if k > 0:
                    cmd += ['--state-in', st]
                cmd += ['--out', sc if k == n_seg - 1 else st]
                if left() is not None and left() <= 0:
                    raise BudgetExceeded('no time left')
                nxt = (segs[k + 1] if k + 1 < n_seg else segs[0] if ci + 1 < len(chunks) else a.prefetch_after)
                ready = (lambda f=nxt: prefetch(f)) if a.prefetch and nxt else None
                try:
                    dt = run(cmd, log, timeout=left(), on_ready=ready)
                    break
                except EarlyFailure:
                    # nothing written yet (the input state is intact): retry with half the texts per decode
                    if a.seq_batch == 1:
                        raise
                    a.seq_batch //= 2
                    timing['seq_batch_reduced_to'] = a.seq_batch
                    print(f'[{a.tag}] segment {k+1} failed before writing: retrying with seq-batch {a.seq_batch}', flush=True)
            seg_t.append(dt)
            seg_rows.append(int(n_rows[idx].sum()))
            print(f'[{a.tag}] chunk {ci+1}/{len(chunks)} segment {k+1}/{n_seg} {os.path.basename(p)}: {dt:.0f} s '
                  f'(total {time.time()-t_start:.0f} s)', flush=True)
            if a.budget_s:
                # projection: the remaining segments of this chunk at the mean so far (the last one, with the
                # softmax over the vocabulary, counts double), plus the other chunks at this chunk's pace
                rest = n_seg - k - 1
                per = float(np.mean(seg_t))
                proj = per * (rest + (1 if rest > 0 else 0)) + per * n_seg * 1.15 * (len(chunks) - ci - 1)
                if can_shrink:   # one chunk: the same projection, aware of the rows left after a shrink
                    proj_m_all = project_rest(a, seg_t, seg_rows, rows0, n_rows[idx], rest)
                    proj = float(proj_m_all[-1])
                if proj > left():
                    if not can_shrink:
                        raise BudgetExceeded(f'projected {proj:.0f} s for the rest, {left():.0f} s left')
                    m = int((proj_m_all <= 0.9 * left()).sum())   # increasing in m: the count is the largest prefix
                    proj_m = float(proj_m_all[m - 1]) if m else float('inf')
                    if m < a.shrink_min:
                        raise BudgetExceeded(f'projected {proj:.0f} s for the rest, {left():.0f} s left; '
                                             f'not even {a.shrink_min} texts fit')
                    timing['shrinks'].append({'after_segment': k + 1, 'from': len(idx), 'to': m,
                                              'left_s': round(left()), 'proj_all_s': round(proj),
                                              'proj_kept_s': round(proj_m)})
                    print(f'[{a.tag}] SHRINK after segment {k+1}/{n_seg}: {len(idx)} -> {m} texts '
                          f'(rest projected {proj:.0f} s with all, {proj_m:.0f} s with {m}; {left():.0f} s left)',
                          flush=True)
                    idx = idx[:m]
                    segio.write_tokens(ctk, [seqs[i] for i in idx])
        for i, s in zip(idx, segio.read_scores(sc)):
            all_scores[i] = s
        done += len(idx)
        timing['chunks'].append({'n_texts': len(idx), 'seg_seconds': seg_t})
        for f in (ctk, sc, st):
            if os.path.exists(f):
                os.remove(f)

    ok = [i for i, s in enumerate(all_scores) if s is not None]
    off = np.zeros(len(ok) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(all_scores[i]) for i in ok])
    np.savez_compressed(os.path.join(a.out, f'{a.tag}_scores.npz'),
                        ids=df[a.id_col].astype(str).values[ok],
                        scores=np.concatenate([all_scores[i] for i in ok]).astype(np.float32),
                        offsets=off,
                        n_prefix=np.array([seqs[i][1] for i in ok]),
                        tokens=np.concatenate([seqs[i][0][seqs[i][1]:] for i in ok]).astype(np.int32))
    feats = features.text_features([all_scores[i] for i in ok], [texts[i] for i in ok])
    feats.insert(0, a.id_col, df[a.id_col].astype(str).values[ok])
    feats.to_csv(os.path.join(a.out, f'{a.tag}_features.csv'), index=False)
    timing['total_s'] = time.time() - t_start
    if a.prefetch:
        timing['prefetch_s'] = {os.path.basename(k): v['s'] for k, v in _PREFETCHED.items()}
    timing['n_done'] = len(ok)
    with open(os.path.join(a.out, f'{a.tag}_timing.json'), 'w') as f:
        json.dump(timing, f, indent=1)
    print(f'[{a.tag}] done: {len(ok)}/{len(seqs)} texts in {timing["total_s"]:.0f} s', flush=True)


if __name__ == '__main__':
    main()
''',
    "segio.py": r'''"""Read and write the binary files of ntl-segrun (see the header of tools/ntl-segrun/ntl-segrun.cpp)."""
import struct

import numpy as np


def write_texts(path, texts):
    with open(path, 'wb') as f:
        f.write(b'NTLT')
        f.write(struct.pack('<I', len(texts)))
        for t in texts:
            b = t.encode('utf-8')
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def write_tokens(path, seqs):
    """seqs: list of (ids, n_prefix)."""
    with open(path, 'wb') as f:
        f.write(b'NTLK')
        f.write(struct.pack('<I', len(seqs)))
        for ids, n_prefix in seqs:
            ids = np.asarray(ids, dtype='<i4')
            f.write(struct.pack('<II', len(ids), n_prefix))
            f.write(ids.tobytes())


def read_tokens(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLK'
        (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            nt, npre = struct.unpack('<II', f.read(8))
            ids = np.frombuffer(f.read(4 * nt), dtype='<i4')
            out.append((ids, npre))
    return out


def read_scores(path):
    """List of float32 arrays [n_scored, 4]: logprob, entropy, E[logp^2], rank."""
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLP'
        n, nf = struct.unpack('<II', f.read(8))
        for _ in range(n):
            (ns,) = struct.unpack('<I', f.read(4))
            out.append(np.frombuffer(f.read(4 * ns * nf), dtype='<f4').reshape(ns, nf))
    return out


def read_state(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLS'
        dt, w, nt, nr = struct.unpack('<IIIQ', f.read(20))
        dtype = {0: '<f4', 1: '<f2'}.get(dt)
        if dtype is None:  # bf16
            raw = np.frombuffer(f.read(2 * w * nr), dtype='<u2').astype('<u4') << 16
            return raw.view('<f4').reshape(nr, w)
        return np.frombuffer(f.read(np.dtype(dtype).itemsize * w * nr), dtype=dtype).reshape(nr, w).astype('f4')
''',
    "features.py": r'''"""Per-text likelihood features from the per-token scores of ntl-segrun.

Per scored token: lp = log-prob of the true token, H = entropy of the next-token distribution,
m2 = E_p[logp^2] (so Var_p[logp] = m2 - H^2), rank = how many tokens beat the true one (0 = top-1).
"""
import numpy as np
import pandas as pd


def one(s, n_chars):
    lp, h, m2, rank = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64), s[:, 3]
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]) if n else np.zeros(6)
    return {
        'n_tok': n,
        'lp_mean': lp.mean(),
        'lp_std': lp.std(),
        'lp_q05': q[0], 'lp_q10': q[1], 'lp_q25': q[2], 'lp_q50': q[3], 'lp_q75': q[4], 'lp_q90': q[5],
        'lp_min': lp.min(),
        'ent_mean': h.mean(),
        'ent_std': h.std(),
        # Fast-DetectGPT analytic curvature: how far the text's log-likelihood sits above the model's own expectation
        'fdg': (lp + h).sum() / np.sqrt(var.sum()),
        'surprise_mean': (-lp - h).mean(),          # observed surprisal minus expected surprisal
        'z_mean': ((lp + h) / np.sqrt(var)).mean(),
        'logrank_mean': np.log1p(rank).mean(),
        'top1': (rank == 0).mean(),
        'top5': (rank < 5).mean(),
        'top20': (rank < 20).mean(),
        'rank_ge100': (rank >= 100).mean(),
        'lp_mean_first': lp[:half].mean(),
        'lp_mean_second': lp[half:].mean() if n > half else lp.mean(),
        'bpc': -lp.sum() / max(n_chars, 1) / np.log(2),
        'tok_per_char': n / max(n_chars, 1),
    }


def text_features(scores, texts):
    return pd.DataFrame([one(s, len(t)) for s, t in zip(scores, texts)])
''',
}


def _trimmed_mean_10(x: np.ndarray) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    k = int(np.floor(0.10 * n))
    if k <= 0 or 2 * k >= n:
        return float(np.mean(x))
    return float(np.mean(np.sort(x)[k : n - k]))


def _per_model_stats(seg: np.ndarray, max_tokens: int) -> Tuple[np.ndarray, float, np.ndarray]:
    if seg is None or len(seg) == 0:
        return np.zeros(len(_GLM_SCALAR_KEYS), dtype=np.float64), 0.0, np.zeros(0, dtype=np.float64)
    sl = np.asarray(seg[: int(max_tokens)], dtype=np.float64)
    n = len(sl)
    if n == 0:
        return np.zeros(len(_GLM_SCALAR_KEYS), dtype=np.float64), 0.0, np.zeros(0, dtype=np.float64)
    lp = sl[:, 0]
    h = sl[:, 1]
    m2 = sl[:, 2]
    rank = sl[:, 3]
    var = np.maximum(m2 - h * h, 1e-4)
    z = (lp + h) / np.sqrt(var)
    qs = np.quantile(lp, [0.10, 0.25, 0.50, 0.90])
    delta_el = float(np.mean(lp[:64]) - np.mean(lp[64:])) if n > 64 else 0.0
    vals = np.array(
        [
            float(np.mean(lp)),
            float(np.std(lp)),
            _trimmed_mean_10(lp),
            float(qs[0]),
            float(qs[1]),
            float(qs[2]),
            float(qs[3]),
            float(np.mean(h)),
            float(np.std(h)),
            float(np.mean(z)),
            float(np.std(z)),
            float(np.mean(rank == 0.0)),
            float(np.mean(rank < 5.0)),
            float(np.mean(np.log1p(np.maximum(rank, 0.0)))),
            delta_el,
        ],
        dtype=np.float64,
    )
    return vals, float(np.log1p(n)), lp


def extract_glm_54_features(
    glm53_seqs: Any,
    flash_seqs: Any,
    max_tokens: int = 256,
    offsets_glm53: Optional[np.ndarray] = None,
    offsets_flash: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Computes 54 truncated per-token and token-aligned contrast features for GLM-5.3 and Flash.
    Accepts either sequences of per-passage (n_tok, 4) arrays or flat concatenated score matrices
    paired with offsets_glm53 / offsets_flash.
    """
    if offsets_glm53 is not None and offsets_flash is not None:
        n_rows = max(0, len(offsets_glm53) - 1)
    else:
        n_rows = min(len(glm53_seqs), len(flash_seqs))

    out = np.zeros((n_rows, len(GLM_54_FEATURE_NAMES)), dtype=np.float64)
    for r_i in range(n_rows):
        if offsets_glm53 is not None and offsets_flash is not None:
            s53 = glm53_seqs[offsets_glm53[r_i] : offsets_glm53[r_i + 1]]
            sfl = flash_seqs[offsets_flash[r_i] : offsets_flash[r_i + 1]]
        else:
            s53 = glm53_seqs[r_i]
            sfl = flash_seqs[r_i]

        v53, ltok53, lp53 = _per_model_stats(s53, max_tokens=max_tokens)
        vfl, ltokfl, lpfl = _per_model_stats(sfl, max_tokens=max_tokens)
        n_common = min(len(lp53), len(lpfl))
        if n_common > 0:
            d = lpfl[:n_common] - lp53[:n_common]
            dqs = np.quantile(d, [0.10, 0.50, 0.90])
            tok_contrasts = np.array(
                [
                    float(np.mean(d)),
                    float(dqs[1]),
                    float(np.std(d)),
                    float(dqs[0]),
                    float(dqs[2]),
                    float(np.mean(lp53[:n_common] > lpfl[:n_common])),
                    float(np.sum(d) / np.sqrt(max(n_common, 1))),
                ],
                dtype=np.float64,
            )
        else:
            tok_contrasts = np.zeros(7, dtype=np.float64)
        scalar_diffs = vfl - v53
        row_vec = np.concatenate([v53, [ltok53], vfl, [ltokfl], tok_contrasts, scalar_diffs])
        out[r_i] = np.nan_to_num(row_vec, nan=0.0, posinf=0.0, neginf=0.0)

    return out.astype(np.float32), list(GLM_54_FEATURE_NAMES)


def _discover_glm_train_scores(input_dir: Optional[Any] = None) -> Tuple[Path, Path]:
    roots: List[Path] = []
    if input_dir is not None:
        p = Path(input_dir)
        if p.exists():
            roots.append(p)
    for cand in (
        Path("/kaggle/input"),
        Path("local_data/glm_likelihood"),
        Path("local_data"),
    ):
        if cand.exists() and cand not in roots:
            roots.append(cand)

    p53, pfl = None, None
    for root in roots:
        direct_53 = root / "glm53_prefix_scores.npz"
        direct_fl = root / "glm53flash_prefix_scores.npz"
        if direct_53.is_file() and direct_fl.is_file():
            return direct_53, direct_fl
        if p53 is None:
            hits_53 = sorted(root.rglob("glm53_prefix_scores.npz"))
            if hits_53:
                p53 = hits_53[0]
        if pfl is None:
            hits_fl = sorted(root.rglob("glm53flash_prefix_scores.npz"))
            if hits_fl:
                pfl = hits_fl[0]
        if p53 is not None and pfl is not None:
            return p53, pfl

    raise FileNotFoundError(
        "Could not locate glm53_prefix_scores.npz and glm53flash_prefix_scores.npz in input_dir or local_data/glm_likelihood."
    )


def _build_view2b_gbm():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            verbosity=-1,
            n_jobs=2,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=42,
        )


def fit_glm_view2b_calibrator(
    train_path: Any,
    input_dir: Optional[Any] = None,
    max_tokens: int = 256,
) -> Dict[str, Any]:
    """
    Fits the 3-way View2B calibrator (LogisticRegression + regularized LGBM/HistGBM) on
    train.csv user-prefix GLM likelihood features aligned strictly by row id.
    """
    train_p = Path(train_path)
    if not train_p.is_file():
        raise FileNotFoundError(f"train.csv not found for GLM calibration: {train_p}")
    p53, pfl = _discover_glm_train_scores(input_dir)

    df_train = pd.read_csv(train_p)
    with np.load(str(p53), allow_pickle=True) as z53, np.load(str(pfl), allow_pickle=True) as zfl:
        ids_53 = z53["ids"].astype(str)
        ids_fl = zfl["ids"].astype(str)
        sc_53 = z53["scores"]
        sc_fl = zfl["scores"]
        off_53 = z53["offsets"]
        off_fl = zfl["offsets"]

    idx_53_map = {gid: i for i, gid in enumerate(ids_53)}
    idx_fl_map = {gid: i for i, gid in enumerate(ids_fl)}

    seq53_list: List[np.ndarray] = []
    seqfl_list: List[np.ndarray] = []
    y3_list: List[int] = []
    for gid, m_name in zip(df_train["id"].astype(str).values, df_train["model"].astype(str).values):
        i53 = idx_53_map.get(gid)
        ifl = idx_fl_map.get(gid)
        if i53 is None or ifl is None:
            continue
        seq53_list.append(sc_53[off_53[i53] : off_53[i53 + 1]])
        seqfl_list.append(sc_fl[off_fl[ifl] : off_fl[ifl + 1]])
        if m_name == "glm-5.3":
            y3_list.append(0)
        elif m_name == "glm-5.3-flash":
            y3_list.append(1)
        else:
            y3_list.append(2)

    if len(y3_list) < 20:
        raise ValueError(f"Insufficient aligned rows ({len(y3_list)}) between {train_p} and GLM prefix NPZs.")

    X_54, feat_names = extract_glm_54_features(seq53_list, seqfl_list, max_tokens=int(max_tokens))
    X_raw = np.where(np.isfinite(X_54.astype(np.float64)), X_54.astype(np.float64), np.nan)
    with np.errstate(all="ignore"):
        medians = np.nanmedian(X_raw, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_imp = np.where(np.isfinite(X_raw), X_raw, medians[None, :])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    y_3 = np.asarray(y3_list, dtype=int)
    lr_model = LogisticRegression(C=0.05, max_iter=500, random_state=42)
    lr_model.fit(X_scaled, y_3)

    gbm_model = _build_view2b_gbm()
    gbm_model.fit(X_scaled, y_3)

    counts = np.bincount(y_3, minlength=3).astype(np.float64) + 1e-6
    pi_3 = counts / counts.sum()

    return {
        "medians": medians.astype(np.float64),
        "scaler": scaler,
        "lr_model": lr_model,
        "gbm_model": gbm_model,
        "pi_3": pi_3,
        "max_tokens": int(max_tokens),
        "feature_names": feat_names,
        "n_train": int(len(y_3)),
    }


def select_glm_candidates(
    P_after_shield: np.ndarray,
    coverage: float = 0.25,
    queue_policy: str = "glm_plus_fable",
) -> np.ndarray:
    """Ranks rows descending by GLM/Fable posterior mass and slices top coverage fraction."""
    N = len(P_after_shield)
    if N == 0 or float(coverage) <= 0.0:
        return np.zeros(0, dtype=np.int64)
    P = np.asarray(P_after_shield, dtype=np.float64)
    i_53 = LAB2I["glm-5.3"]
    i_fl = LAB2I["glm-5.3-flash"]
    i_fable = LAB2I["claude-fable-5"]

    if queue_policy == "glm_mass":
        prio = P[:, i_53] + P[:, i_fl]
    elif queue_policy == "glm_plus_fable":
        prio = P[:, i_53] + P[:, i_fl] + 0.15 * P[:, i_fable]
    else:
        raise ValueError(f"Unknown GLM queue_policy: {queue_policy}")

    k = min(N, max(1, int(round(float(coverage) * N))))
    order = np.argsort(-prio, kind="stable")[:k]
    return np.asarray(order, dtype=np.int64)


def compute_glm_llr_3(calibrator: Dict[str, Any], X_54: np.ndarray) -> np.ndarray:
    """Computes prior-adjusted sparse (M, 18) 3-way marginal log-likelihood ratios from View2B."""
    M = len(X_54)
    if M == 0:
        return np.zeros((0, K), dtype=np.float64)
    medians = np.asarray(calibrator["medians"], dtype=np.float64)
    X_arr = np.asarray(X_54, dtype=np.float64)
    X_imp = np.where(np.isfinite(X_arr), X_arr, medians[None, :])
    X_s = calibrator["scaler"].transform(X_imp)

    q_lr = calibrator["lr_model"].predict_proba(X_s)
    q_gb = calibrator["gbm_model"].predict_proba(X_s)
    Q3 = np.clip(0.5 * q_lr + 0.5 * q_gb, 1e-6, 1.0)
    Q3 /= np.maximum(Q3.sum(axis=1, keepdims=True), 1e-12)

    pi_3 = np.asarray(calibrator["pi_3"], dtype=np.float64)
    pi_oth = max(float(pi_3[2]), 1e-9)
    pi_53 = max(float(pi_3[0]), 1e-9)
    pi_fl = max(float(pi_3[1]), 1e-9)

    llr_3 = np.zeros((M, K), dtype=np.float64)
    llr_3[:, LAB2I["glm-5.3"]] = np.log(Q3[:, 0] / Q3[:, 2]) - np.log(pi_53 / pi_oth)
    llr_3[:, LAB2I["glm-5.3-flash"]] = np.log(Q3[:, 1] / Q3[:, 2]) - np.log(pi_fl / pi_oth)
    return llr_3


def apply_glm_marginal_odds(
    P_curr: np.ndarray,
    llr_3_full: Optional[np.ndarray],
    scored_mask: Optional[np.ndarray],
    beta: float = 1.00,
) -> np.ndarray:
    """
    Applies sparse 3-way GLM log-likelihood ratios to scored_mask rows only.
    Unscored rows remain bit-exact untouched.
    """
    if (
        llr_3_full is None
        or scored_mask is None
        or len(P_curr) == 0
        or float(beta) <= 0.0
    ):
        return P_curr
    mask = np.asarray(scored_mask, dtype=bool)
    if len(mask) != len(P_curr) or len(llr_3_full) != len(P_curr) or not mask.any():
        return P_curr

    out = P_curr.copy()
    log_p_upd = np.log(np.clip(out[mask].astype(np.float64), 1e-12, 1.0)) + float(beta) * np.asarray(
        llr_3_full[mask], dtype=np.float64
    )
    out[mask] = softmax(log_p_upd, axis=1).astype(out.dtype, copy=False)
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_glm_segrun_assets(input_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Mirror-agnostically discovers ntl-segrun binary and Flash (6) + GLM-5.3 (19) GGUF segments."""
    search_roots: List[Path] = []
    for cand in (Path("/kaggle/input"), Path(input_dir) if input_dir is not None else None):
        if cand is not None and cand.exists() and cand not in search_roots:
            search_roots.append(cand)

    bin_cands: List[Path] = []
    for root in search_roots:
        for hit in sorted(glob.glob(str(root / "**" / "ntl-bin" / "ntl-segrun"), recursive=True)):
            p = Path(hit)
            if p.is_file() and _file_sha256(p) == _SEGRUN_EXPECTED_SHA256 and (p.with_name("lib") / "libcublasLt.so.13").exists():
                bin_cands.append(p)
                break
        if bin_cands:
            break
    if not bin_cands:
        raise FileNotFoundError("Validated ntl-bin/ntl-segrun binary + libcublasLt.so.13 not found.")

    def _collect_segments(pattern: str, expected_n: int, name: str) -> Path:
        seen: Dict[str, Path] = {}
        for root in search_roots:
            for hit in sorted(glob.glob(str(root / "**" / pattern), recursive=True)):
                p = Path(hit)
                seen.setdefault(p.name, p)
        if len(seen) != expected_n:
            raise FileNotFoundError(f"Expected {expected_n} GGUF segments for {name} ({pattern}), found {len(seen)}.")
        seg_dir = Path(f"/kaggle/temp/segs-{name}")
        seg_dir.mkdir(parents=True, exist_ok=True)
        for base_name, src_p in seen.items():
            dst_p = seg_dir / base_name
            if not dst_p.exists():
                dst_p.symlink_to(src_p)
        return seg_dir

    flash_dir = _collect_segments("flash_iq3xxs-seg*-of-06-*.gguf", 6, "flash")
    glm53_dir = _collect_segments("glm53_iq3xxs-seg*-of-19-*.gguf", 19, "glm53")

    bin_dst_dir = Path("/kaggle/temp/score-bin")
    bin_dst_dir.mkdir(parents=True, exist_ok=True)
    bin_dst = bin_dst_dir / "ntl-segrun"
    shutil.copy(bin_cands[0], bin_dst)
    os.chmod(bin_dst, 0o755)
    lib_dir = str(bin_cands[0].with_name("lib"))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    return {
        "bin_dir": bin_dst_dir,
        "flash_dir": flash_dir,
        "glm53_dir": glm53_dir,
        "first_glm53_seg": sorted(glm53_dir.glob("*.gguf"))[0],
        "env": env,
    }


def _materialize_segrun_scripts(script_dir: Path) -> None:
    script_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in _SEGRUN_PAYLOAD.items():
        (script_dir / fname).write_text(content, encoding="utf-8")


def run_glm_segrun_stage(
    P_pre_glm: np.ndarray,
    test_texts: Sequence[str],
    test_ids: Sequence[Any],
    train_path: Any,
    input_dir: Any,
    glm_cfg: Dict[str, Any],
    pipeline_start_time: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Runs candidate selection + View2B calibration + budgeted Kaggle ntl-segrun inference.
    Returns (llr_3_full, scored_mask) or (None, None) when skipped/fallback triggered.
    """
    N_test = len(test_texts)
    if N_test == 0 or P_pre_glm is None or len(P_pre_glm) != N_test:
        return None, None

    max_tokens = int(glm_cfg.get("max_tokens", 256))
    coverage = float(glm_cfg.get("coverage", 0.25))
    queue_policy = str(glm_cfg.get("queue_policy", "glm_plus_fable"))
    seq_batch = int(glm_cfg.get("seq_batch", 8))
    shrink_min = int(glm_cfg.get("shrink_min", 100))
    shrink_fixed = float(glm_cfg.get("shrink_fixed", 0.5))
    total_budget_s = float(glm_cfg.get("total_kaggle_budget_s", 29400))
    skip_on_small_test = bool(glm_cfg.get("skip_on_small_test", True))

    if N_test <= 10 and skip_on_small_test:
        try:
            assets = _discover_glm_segrun_assets(input_dir)
            print(
                f"[GLM Stage] Verified assets: bin={assets['bin_dir']}, "
                f"flash={len(list(assets['flash_dir'].glob('*.gguf')))} segs, "
                f"glm53={len(list(assets['glm53_dir'].glob('*.gguf')))} segs"
            )
        except Exception as e:
            print(f"[GLM Stage] Note during small-N asset dry-run check: {e}")
        try:
            fit_glm_view2b_calibrator(train_path, input_dir=input_dir, max_tokens=max_tokens)
        except Exception as e:
            print(f"[GLM Stage] Note during small-N calibrator dry-run check: {e}")
        print(f"[GLM Stage] Small test set (N={N_test}); verified assets & calibrator, skipping 395GB segment streaming.")
        return None, None

    elapsed = (time.time() - float(pipeline_start_time)) if pipeline_start_time is not None else 0.0
    rem_s = max(0.0, total_budget_s - elapsed)
    if rem_s < 1800.0:
        print(f"[GLM Stage] Remaining budget {rem_s:.0f}s < 1800s; skipping GLM ntl-segrun stage.")
        return None, None

    try:
        assets = _discover_glm_segrun_assets(input_dir)
        calibrator = fit_glm_view2b_calibrator(train_path, input_dir=input_dir, max_tokens=max_tokens)
    except Exception as e:
        print(f"[GLM Stage] Warning: Asset/calibrator setup failed ({e}); skipping GLM likelihood stage.")
        return None, None

    cand_idx = select_glm_candidates(P_pre_glm, coverage=coverage, queue_policy=queue_policy)
    if len(cand_idx) == 0:
        return None, None

    work_root = Path("/kaggle/temp/glm_score")
    out_dir = work_root / "out"
    state_dir = work_root / "state"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    _materialize_segrun_scripts(work_root)

    cand_ids = [str(test_ids[i]) for i in cand_idx]
    query_csv = work_root / "query.csv"
    pd.DataFrame({"id": cand_ids, "text": ["" if test_texts[i] is None else str(test_texts[i]) for i in cand_idx]}).to_csv(
        query_csv, index=False
    )

    flash_budget_s = max(1, int(rem_s * 0.35))
    glm53_budget_s = max(1, int(rem_s * 0.65))
    common_flags = [
        "--bin", str(assets["bin_dir"]),
        "--csv", str(query_csv),
        "--out", str(out_dir),
        "--work", str(state_dir),
        "--seq-batch", str(seq_batch),
        "--state-dtype", "auto",
        "--max-text-tokens", str(max_tokens),
        "--prefix", _SEGRUN_PREFIX,
        "--user-template", _SEGRUN_USER_TEMPLATE,
        "--prefetch",
        "--shrink-min", str(shrink_min),
        "--shrink-fixed", str(shrink_fixed),
    ]

    try:
        for tag, seg_dir, b_s, extra in (
            ("flash", assets["flash_dir"], flash_budget_s, ["--prefetch-after", str(assets["first_glm53_seg"])]),
            ("glm53", assets["glm53_dir"], glm53_budget_s, []),
        ):
            cmd = (
                [sys.executable, str(work_root / "run_pipeline.py"), "--segs", str(seg_dir / "*.gguf"), "--tag", tag]
                + common_flags
                + ["--budget-s", str(b_s)]
                + extra
            )
            res = subprocess.run(cmd, env=assets["env"], check=False)
            if res.returncode != 0:
                print(f"[GLM Stage] Warning: {tag} ntl-segrun exited with code {res.returncode}; falling back without GLM stage.")
                return None, None

        with np.load(str(out_dir / "flash_scores.npz"), allow_pickle=True) as zfl, np.load(
            str(out_dir / "glm53_scores.npz"), allow_pickle=True
        ) as z53:
            fl_ids = zfl["ids"].astype(str)
            g53_ids = z53["ids"].astype(str)
            fl_scores, fl_off = zfl["scores"], zfl["offsets"]
            g53_scores, g53_off = z53["scores"], z53["offsets"]

        fl_map = {gid: i for i, gid in enumerate(fl_ids)}
        g53_map = {gid: i for i, gid in enumerate(g53_ids)}
        id_to_test_idx = {str(gid): idx for idx, gid in enumerate(test_ids)}

        scored_test_indices: List[int] = []
        seq53_list: List[np.ndarray] = []
        seqfl_list: List[np.ndarray] = []
        for gid in cand_ids:
            ifl = fl_map.get(gid)
            i53 = g53_map.get(gid)
            t_idx = id_to_test_idx.get(gid)
            if ifl is None or i53 is None or t_idx is None:
                continue
            scored_test_indices.append(t_idx)
            seq53_list.append(g53_scores[g53_off[i53] : g53_off[i53 + 1]])
            seqfl_list.append(fl_scores[fl_off[ifl] : fl_off[ifl + 1]])

        if not scored_test_indices:
            return None, None

        X_54, _ = extract_glm_54_features(seq53_list, seqfl_list, max_tokens=max_tokens)
        llr_m = compute_glm_llr_3(calibrator, X_54)

        llr_3_full = np.zeros((N_test, K), dtype=np.float64)
        scored_mask = np.zeros(N_test, dtype=bool)
        sel = np.asarray(scored_test_indices, dtype=int)
        llr_3_full[sel] = llr_m
        scored_mask[sel] = True
        print(f"[GLM Stage] Scored {len(sel)}/{len(cand_idx)} queued candidates cleanly (max_tokens={max_tokens}).")
        return llr_3_full, scored_mask
    except Exception as e:
        print(f"[GLM Stage] Warning: Segment execution failed ({e}); skipping GLM marginal odds.")
        return None, None
    finally:
        shutil.rmtree(state_dir, ignore_errors=True)
