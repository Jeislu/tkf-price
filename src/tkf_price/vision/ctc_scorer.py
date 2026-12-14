"""Step 4B-3 混合闭集 CTC 似然打分器（切片 Trie-CTC 束搜索 + 精确 CTC Forward 对数似然）。

两级混合架构（复用 PP-OCRv6 已有 `(T, 18710)` post-softmax 矩阵，零额外神经网络推理开销）：
1. 词表切片：将 18,710 维字符表切片至塔科夫物品简称实际字符集（~1,000 字符，缩减 ~18.7×），
   在同尺寸前缀 Trie 上执行 `< 0.4ms` 切片束搜索，召回 Top-15 闭集文本候选；
2. 精确 CTC Forward 对数似然：合并视觉 Top-10 与 Trie 召回候选（合计 ~20–25 条，绝不对 2,500+
   1×1 物品全量暴力循环），逐条计算精确 `log P_CTC(y | X)`，输出 `top1_logp` 与精确对数似然差
   `margin = top1_logp - top2_logp`（专门捕获高置信单字符误读，如编号钥匙 306 vs 308）。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from tkf_price.data.price_db import PriceDatabase, normalize_text


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


_CTC_CHAR_NORM_TRANS = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "С": "C",
        "Е": "E",
        "Н": "H",
        "К": "K",
        "М": "M",
        "О": "O",
        "Р": "P",
        "Т": "T",
        "Х": "X",
        "У": "Y",
        "а": "a",
        "в": "b",
        "с": "c",
        "е": "e",
        "н": "h",
        "к": "k",
        "м": "m",
        "о": "o",
        "р": "p",
        "т": "t",
        "х": "x",
        "у": "y",
        "×": "x",
        "✕": "x",
    }
)


@dataclass(slots=True)
class CtcScoreResult:
    """单格混合闭集 CTC 似然打分输出。"""

    best_short_name: str
    best_logp: float
    second_short_name: str
    second_logp: float
    margin: float
    has_runner_up: bool = True
    ranked_shortnames: list[tuple[str, float]] = field(default_factory=list)
    uid_logp: dict[str, float] = field(default_factory=dict)


class _TrieNode:
    __slots__ = ("children", "terminals", "last_tok")

    def __init__(self, last_tok: int = 0) -> None:
        self.children: dict[int, int] = {}
        self.terminals: list[str] = []
        self.last_tok: int = last_tok


class _CompactTrie:
    """紧凑数组索引前缀树，专为切片 CTC 束搜索优化缓存局部性。"""

    def __init__(self) -> None:
        self.nodes: list[_TrieNode] = [_TrieNode(0)]

    def insert(self, seq: tuple[int, ...], label: str) -> None:
        cur = 0
        for tok in seq:
            node = self.nodes[cur]
            nxt = node.children.get(tok)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes.append(_TrieNode(tok))
                node.children[tok] = nxt
            cur = nxt
        if label not in self.nodes[cur].terminals:
            self.nodes[cur].terminals.append(label)


def exact_ctc_forward_logp(log_probs_sub: np.ndarray, seq: tuple[int, ...]) -> float:
    """计算给定切片 log-prob 矩阵 `(T, V_s)` 与目标 token 序列 `seq` 的精确 CTC Forward 对数似然。

    注：索引 `0` 固定为 CTC blank token；同一帧长度 `T` 下不同长度候选的对数似然直接可比，
    差值 `log P(y1|X) - log P(y2|X)` 即为精确对数贝叶斯因子。
    """
    t_steps = int(log_probs_sub.shape[0])
    seq_len = len(seq)
    if t_steps <= 0 or seq_len <= 0:
        return -math.inf

    # 计算至少需要的最短帧数（含相邻重复字符间的强制 blank）
    min_frames = seq_len + sum(1 for i in range(1, seq_len) if seq[i] == seq[i - 1])
    if t_steps < min_frames:
        return -math.inf

    s_len = 2 * seq_len + 1
    ext = np.zeros(s_len, dtype=np.int32)
    ext[1::2] = np.asarray(seq, dtype=np.int32)

    # can_skip2[s] = True 表示可从 s-2 直接跳过 s-1 (blank) 到达 s（仅限非 blank 且字符不同于 ext[s-2]）
    can_skip2 = np.zeros(s_len, dtype=bool)
    for s in range(3, s_len, 2):
        if ext[s] != ext[s - 2]:
            can_skip2[s] = True

    neg_inf = -1e30
    alpha = np.full(s_len, neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs_sub[0, 0])
    alpha[1] = float(log_probs_sub[0, ext[1]])

    # 预抽取仅涉及当前候选字符的帧发射对数概率 (T, S)
    emit = log_probs_sub[:, ext].astype(np.float64, copy=False)

    for t in range(1, t_steps):
        prev1 = np.empty_like(alpha)
        prev1[0] = neg_inf
        prev1[1:] = alpha[:-1]

        merged = np.logaddexp(alpha, prev1)
        if s_len >= 4:
            prev2 = np.full_like(alpha, neg_inf)
            prev2[2:] = np.where(can_skip2[2:], alpha[:-2], neg_inf)
            merged = np.logaddexp(merged, prev2)

        alpha = merged + emit[t]

    res = float(np.logaddexp(alpha[s_len - 1], alpha[s_len - 2]))
    return res if res > neg_inf * 0.5 else -math.inf


def exact_ctc_forward_logp_batch(
    log_probs_sub: np.ndarray,
    seqs: list[tuple[int, ...]],
) -> np.ndarray:
    """向量化批量计算 M 条候选序列的精确 CTC Forward 对数似然（较逐条循环提速 ~12–20×）。"""
    m = len(seqs)
    out = np.full(m, -math.inf, dtype=np.float64)
    t_steps = int(log_probs_sub.shape[0])
    if m == 0 or t_steps <= 0:
        return out

    valid_indices: list[int] = []
    valid_seqs: list[tuple[int, ...]] = []
    max_s = 0
    for idx, seq in enumerate(seqs):
        seq_len = len(seq)
        if seq_len <= 0:
            continue
        min_frames = seq_len + sum(1 for i in range(1, seq_len) if seq[i] == seq[i - 1])
        if t_steps < min_frames:
            continue
        s_len = 2 * seq_len + 1
        valid_indices.append(idx)
        valid_seqs.append(seq)
        if s_len > max_s:
            max_s = s_len

    k = len(valid_seqs)
    if k == 0:
        return out

    ext = np.zeros((k, max_s), dtype=np.int32)
    can_skip2 = np.zeros((k, max_s), dtype=bool)
    s_lens = np.empty(k, dtype=np.int32)
    for r, seq in enumerate(valid_seqs):
        sl = 2 * len(seq) + 1
        s_lens[r] = sl
        ext[r, 1:sl:2] = seq
        for s in range(3, sl, 2):
            if ext[r, s] != ext[r, s - 2]:
                can_skip2[r, s] = True

    neg_inf = -1e30
    # 屏蔽每行有效长度 s_lens[r] 之外的填充状态
    valid_state = np.arange(max_s, dtype=np.int32)[None, :] < s_lens[:, None]

    # 预抽取全部候选的发射对数概率 (T, K, max_s) —— 单次索引零循环！
    emit = log_probs_sub[:, ext].astype(np.float64, copy=False)
    alpha = np.full((k, max_s), neg_inf, dtype=np.float64)
    alpha[:, 0] = emit[0, :, 0]
    alpha[:, 1] = emit[0, :, 1]

    prev1 = np.empty_like(alpha)
    prev2 = np.empty_like(alpha)
    skip2_mask = can_skip2[:, 2:]

    for t in range(1, t_steps):
        prev1[:, 0] = neg_inf
        prev1[:, 1:] = alpha[:, :-1]
        merged = np.logaddexp(alpha, prev1)
        if max_s >= 4:
            prev2[:, :2] = neg_inf
            prev2[:, 2:] = np.where(skip2_mask, alpha[:, :-2], neg_inf)
            merged = np.logaddexp(merged, prev2)
        alpha = np.where(valid_state, merged + emit[t], neg_inf)

    rows = np.arange(k, dtype=np.int32)
    final_lp = np.logaddexp(alpha[rows, s_lens - 1], alpha[rows, s_lens - 2])
    for r, orig_idx in enumerate(valid_indices):
        v = float(final_lp[r])
        out[orig_idx] = v if v > neg_inf * 0.5 else -math.inf
    return out


class HybridCtcScorer:
    """塔科夫闭集混合 CTC 似然打分器（按占格维度分桶，零额外 ONNX 推理）。"""

    def __init__(
        self,
        db: PriceDatabase,
        ocr_vocab: list[str],
    ) -> None:
        self.db = db
        # 强引用可识别集合，报价变化不会使词表失效，换库也不会因 id 重用误命中。
        self.recognition_token = getattr(db, "recognition_token", getattr(db, "_snap", db))
        self.ocr_vocab = tuple(ocr_vocab)
        # 构建原 OCR 词表映射（0 固定为 blank；与 RapidOCR CTCLabelDecode 保持一致：重复字符取末次索引）
        self._orig_char_to_id: dict[str, int] = {}
        for idx, ch in enumerate(ocr_vocab):
            if idx == 0:
                continue
            self._orig_char_to_id[ch] = idx

        # 收集全部塔科夫物品有效简称与所需字符子集
        dim_shortnames: dict[tuple[int, int], set[str]] = defaultdict(set)
        self._dim_sn_to_uids: dict[tuple[int, int, str], list[str]] = defaultdict(list)
        self._uid_to_shortnames: dict[str, list[str]] = defaultdict(list)
        used_orig_ids: set[int] = {0}
        ascii_canonical_alt: dict[int, int] = {}

        def _encode_orig(text: str) -> list[int] | None:
            raw = text.strip().translate(_CTC_CHAR_NORM_TRANS)
            if not raw:
                return None
            ids: list[int] = []
            for ch in raw:
                if "A" <= ch <= "Z" or "a" <= ch <= "z":
                    lo, up = ch.lower(), ch.upper()
                    lo_id = self._orig_char_to_id.get(lo)
                    up_id = self._orig_char_to_id.get(up)
                    if lo_id is not None:
                        tid = lo_id
                        if up_id is not None and up_id != lo_id:
                            ascii_canonical_alt[lo_id] = up_id
                    elif up_id is not None:
                        tid = up_id
                    else:
                        return None
                else:
                    tid = self._orig_char_to_id.get(ch)
                    if tid is None:
                        if ch in (" ", "·", "•", "“", "”", "'", '"'):
                            continue
                        return None
                ids.append(tid)
            return ids if ids else None

        raw_encoded: dict[str, list[int]] = {}
        for it in db.all_items():
            if it.width <= 0 or it.height <= 0:
                continue
            if it.best_price <= 0 and "安全箱" not in it.name:
                continue
            dim_key = (min(it.width, it.height), max(it.width, it.height))
            for cand_sn in (it.short_name, it.en_short_name):
                sn = (cand_sn or "").strip()
                if not sn:
                    continue
                enc = raw_encoded.get(sn)
                if enc is None:
                    enc = _encode_orig(sn)
                    if enc is None:
                        continue
                    raw_encoded[sn] = enc
                    used_orig_ids.update(enc)
                dim_shortnames[dim_key].add(sn)
                self._dim_sn_to_uids[(dim_key[0], dim_key[1], sn)].append(it.uid)
                if sn not in self._uid_to_shortnames[it.uid]:
                    self._uid_to_shortnames[it.uid].append(sn)
                # 同时收录去空格版本（塔科夫右上角窄格常吞空格，如 "San.306" / "东 306"）
                compact = sn.replace(" ", "")
                if compact and compact != sn:
                    c_enc = raw_encoded.get(compact)
                    if c_enc is None:
                        c_enc = _encode_orig(compact)
                        if c_enc is not None:
                            raw_encoded[compact] = c_enc
                            used_orig_ids.update(c_enc)
                    if compact in raw_encoded:
                        dim_shortnames[dim_key].add(compact)
                        self._dim_sn_to_uids[(dim_key[0], dim_key[1], compact)].append(it.uid)
                        if compact not in self._uid_to_shortnames[it.uid]:
                            self._uid_to_shortnames[it.uid].append(compact)

        # 切片词表：索引 0 保持 blank，其余按原索引升序排列；同时记录 ASCII 大小写边缘化合并对 (sub_dst, orig_alt)
        sorted_orig = [0] + sorted(i for i in used_orig_ids if i != 0)
        self.slice_orig_ids: np.ndarray = np.asarray(sorted_orig, dtype=np.int32)
        orig_to_sub = {orig_id: sub_id for sub_id, orig_id in enumerate(sorted_orig)}
        fold_dst: list[int] = []
        fold_alt: list[int] = []
        for canon_orig, alt_orig in sorted(ascii_canonical_alt.items()):
            sub_dst = orig_to_sub.get(canon_orig)
            if sub_dst is not None:
                fold_dst.append(sub_dst)
                fold_alt.append(alt_orig)
        self._case_fold_dst: np.ndarray = np.asarray(fold_dst, dtype=np.int32)
        self._case_fold_alt_orig: np.ndarray = np.asarray(fold_alt, dtype=np.int32)
        self._max_required_vocab_id: int = max(
            int(self.slice_orig_ids.max()),
            int(self._case_fold_alt_orig.max()) if self._case_fold_alt_orig.size > 0 else 0,
        )

        self._sn_to_sub_seq: dict[str, tuple[int, ...]] = {
            sn: tuple(orig_to_sub[i] for i in orig_ids) for sn, orig_ids in raw_encoded.items()
        }
        self._dim_shortnames: dict[tuple[int, int], set[str]] = dim_shortnames
        self._dim_norm_to_sns: dict[tuple[int, int, str], list[str]] = defaultdict(list)
        for dim_key, sn_set in dim_shortnames.items():
            for sn in sn_set:
                nk = normalize_text(sn)
                if nk:
                    self._dim_norm_to_sns[(dim_key[0], dim_key[1], nk)].append(sn)

        # 按归一化尺寸桶 (min_dim, max_dim) 构建紧凑 Trie
        self._tries: dict[tuple[int, int], _CompactTrie] = {}
        for dim_key, sn_set in dim_shortnames.items():
            trie = _CompactTrie()
            for sn in sorted(sn_set):
                seq = self._sn_to_sub_seq.get(sn)
                if seq:
                    trie.insert(seq, sn)
            self._tries[dim_key] = trie

    @property
    def vocab_slice_size(self) -> int:
        return int(self.slice_orig_ids.size)

    def _beam_search_trie(
        self,
        sub_probs: np.ndarray,
        log_probs_sub: np.ndarray,
        trie: _CompactTrie,
        *,
        beam_width: int = 16,
        top_k: int = 15,
        min_char_prob: float = 1e-3,
    ) -> list[tuple[str, float]]:
        """阶段 1：在切片字符空间上执行 `< 0.4ms` 前缀树受限 CTC 束搜索。"""
        t_steps = int(sub_probs.shape[0])
        nodes = trie.nodes
        # beam: node_idx -> (log_p_blank, log_p_nonblank)
        beam: dict[int, tuple[float, float]] = {0: (0.0, -math.inf)}

        for t in range(t_steps):
            row_p = sub_probs[t]
            row_lp = log_probs_sub[t]
            lp_blank = float(row_lp[0])
            # 仅遍历当前帧概率 >= min_char_prob 的活跃非空字符（通常每帧仅 1~4 个！）
            active_toks = np.flatnonzero(row_p[1:] >= min_char_prob) + 1
            active_list = [(int(tok), float(row_lp[int(tok)])) for tok in active_toks]

            next_beam: dict[int, tuple[float, float]] = {}

            for node_id, (pb, pnb) in beam.items():
                node = nodes[node_id]
                p_tot = _logaddexp(pb, pnb)

                # 1) 发射 blank -> 停留在当前节点
                cur_b, cur_nb = next_beam.get(node_id, (-math.inf, -math.inf))
                cur_b = _logaddexp(cur_b, p_tot + lp_blank)

                # 2) 重复当前节点末字符 -> 仅非空路径延续（停留在当前节点）
                last_tok = node.last_tok
                if last_tok > 0 and pnb > -math.inf and row_p[last_tok] >= min_char_prob:
                    cur_nb = _logaddexp(cur_nb, pnb + float(row_lp[last_tok]))
                next_beam[node_id] = (cur_b, cur_nb)

                # 3) 扩展 Trie 子节点
                children = node.children
                if not children or not active_list:
                    continue
                for tok, lp_tok in active_list:
                    child_id = children.get(tok)
                    if child_id is None:
                        continue
                    # 连续相同字符中间必须有 blank 隔开
                    src_lp = pb if tok == last_tok else p_tot
                    if src_lp == -math.inf:
                        continue
                    cb, cnb = next_beam.get(child_id, (-math.inf, -math.inf))
                    next_beam[child_id] = (cb, _logaddexp(cnb, src_lp + lp_tok))

            # 剪枝保留 Top beam_width
            if len(next_beam) > beam_width:
                top_items = sorted(
                    next_beam.items(),
                    key=lambda kv: _logaddexp(kv[1][0], kv[1][1]),
                    reverse=True,
                )[:beam_width]
                beam = dict(top_items)
            else:
                beam = next_beam

        # 汇总终结节点
        sn_best: dict[str, float] = {}
        for node_id, (pb, pnb) in beam.items():
            terms = nodes[node_id].terminals
            if not terms:
                continue
            sc = _logaddexp(pb, pnb)
            for sn in terms:
                prev = sn_best.get(sn)
                if prev is None or sc > prev:
                    sn_best[sn] = sc
        ranked = sorted(sn_best.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def score_cell(
        self,
        probs_full: np.ndarray,
        cols: int,
        rows: int,
        *,
        extra_candidate_uids: list[str] | None = None,
        extra_shortnames: list[str] | None = None,
        beam_width: int = 16,
        trie_top_k: int = 15,
    ) -> CtcScoreResult | None:
        """两级混合闭集 CTC 打分：Trie 束搜索召回 + 视觉候选合并 + 精确 CTC Forward 似然计算。"""
        if probs_full is None or probs_full.ndim != 2 or probs_full.shape[0] <= 0:
            return None
        if self._max_required_vocab_id >= int(probs_full.shape[1]):
            return None

        # 防御性校验：若未来替换的自定义模型输出 raw logits 而非 post-softmax 概率，先执行全词表数值稳定 softmax
        if float(probs_full.min()) < -1e-4 or float(probs_full.max()) > 1.001:
            shifted = probs_full.astype(np.float32, copy=False)
            shifted = shifted - np.max(shifted, axis=1, keepdims=True)
            exp_p = np.exp(shifted)
            probs_full = exp_p / np.maximum(np.sum(exp_p, axis=1, keepdims=True), 1e-12)

        sub_probs = probs_full[:, self.slice_orig_ids].astype(np.float32, copy=True)
        # 精确概率边缘化：合并 ASCII 大小写互斥事件 P(a/A) = P(a) + P(A)，杜绝大小写差异导致似然雪崩
        if self._case_fold_dst.size > 0:
            sub_probs[:, self._case_fold_dst] += probs_full[:, self._case_fold_alt_orig]
        log_probs_sub = np.log(np.maximum(sub_probs, 1e-12))

        dim_key = (min(max(1, cols), max(1, rows)), max(max(1, cols), max(1, rows)))
        trie = self._tries.get(dim_key)
        dim_allowed_sns = self._dim_shortnames.get(dim_key, set())

        shortlist_sns: set[str] = set()
        if trie is not None:
            for sn, _sc in self._beam_search_trie(
                sub_probs, log_probs_sub, trie, beam_width=beam_width, top_k=trie_top_k
            ):
                shortlist_sns.add(sn)

        # 合并视觉 Top-10 / 外部候选 UID 对应的同尺寸简称变体（严禁跨尺寸候选污染当前格 ranked 与 margin！）
        if extra_candidate_uids and dim_allowed_sns:
            for uid in extra_candidate_uids[:16]:
                for sn in self._uid_to_shortnames.get(uid, ()):
                    if sn in dim_allowed_sns:
                        shortlist_sns.add(sn)
        if extra_shortnames and dim_allowed_sns:
            for raw_sn in extra_shortnames:
                s = (raw_sn or "").strip()
                if s in dim_allowed_sns:
                    shortlist_sns.add(s)
                nk = normalize_text(s)
                if nk:
                    for sn in self._dim_norm_to_sns.get((dim_key[0], dim_key[1], nk), ())[:6]:
                        shortlist_sns.add(sn)

        if not shortlist_sns:
            return None

        # 阶段 2：对合并后的 shortlist 一次性向量化批量计算精确 CTC Forward 对数似然
        cand_sns: list[str] = []
        cand_seqs: list[tuple[int, ...]] = []
        for sn in shortlist_sns:
            seq = self._sn_to_sub_seq.get(sn)
            if seq:
                cand_sns.append(sn)
                cand_seqs.append(seq)

        if not cand_seqs:
            return None

        batch_lps = exact_ctc_forward_logp_batch(log_probs_sub, cand_seqs)
        exact_by_sn: list[tuple[str, float]] = [
            (sn, float(lp)) for sn, lp in zip(cand_sns, batch_lps, strict=True) if math.isfinite(float(lp))
        ]

        if not exact_by_sn:
            return None

        # 按归一化简称去重（合并 "东 306" 与 "东306" 取更高精确似然，避免同一物品的空格变体把 margin 拉成 0！）
        best_by_norm: dict[str, tuple[str, float]] = {}
        uid_logp: dict[str, float] = {}
        for sn, lp in exact_by_sn:
            nk = normalize_text(sn) or sn
            prev = best_by_norm.get(nk)
            if prev is None or lp > prev[1]:
                best_by_norm[nk] = (sn, lp)
            for u in self._dim_sn_to_uids.get((dim_key[0], dim_key[1], sn), ()):
                pu = uid_logp.get(u)
                if pu is None or lp > pu:
                    uid_logp[u] = lp

        ranked = sorted(best_by_norm.values(), key=lambda kv: kv[1], reverse=True)
        best_sn, best_lp = ranked[0]
        has_runner_up = len(ranked) >= 2
        if has_runner_up:
            sec_sn, sec_lp = ranked[1]
            margin = float(best_lp - sec_lp)
        else:
            sec_sn, sec_lp = "", -math.inf
            margin = 0.0

        return CtcScoreResult(
            best_short_name=best_sn,
            best_logp=float(best_lp),
            second_short_name=sec_sn,
            second_logp=float(sec_lp),
            margin=margin,
            has_runner_up=has_runner_up,
            ranked_shortnames=ranked[:12],
            uid_logp=uid_logp,
        )
