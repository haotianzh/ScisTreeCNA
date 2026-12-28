"""Allele-specific (homolog-resolved) extension of the JSC model: the JSC-AS model.

State of a site in a cell: (c_M, c_O, g1)
    c_M : copies of the parental homolog that carries (or will carry) the point mutation (PM),
    c_O : copies of the other parental homolog,
    g1  : mutant copies (0 <= g1 <= c_M); the remaining c_M - g1 copies of M are wild type.
Before the PM, and after all mutant copies are lost, the two homologs are exchangeable, so
those states are stored *unordered* as (max, min, 0). Total copy number c_M + c_O is bounded
to [CN_MIN, CN_MAX] exactly as in the JSC model, and the JSC genotype is recovered by
    (g0, g1) = (c_M + c_O - g1, g1).

Branch process (same rates and the same timeout construction as the JSC model):
  * CNM: one of the c_M + c_O copies is chosen uniformly and duplicated or deleted
    (gain/loss direction as in the JSC model). Hence the gain/loss is attributed to a specific
    parental homolog, and a mutant or a wild-type copy of M.
  * PM: one of the wild-type copies is chosen uniformly; it lies on the homolog with c copies
    with probability c / (c_M + c_O), which becomes homolog M.
Marginalising (c_M, c_O, g1) onto (g0, g1) recovers the JSC transition probabilities exactly
(the chain is lumpable), so with total copy-number input the JSC-AS likelihood equals the JSC
likelihood; the extension only adds resolution, it never changes the total-CN model.

Leaf likelihood: P(reads | g0, g1) (unchanged) times
    total-CN input:  P(z | c_M + c_O)                      (JSC copy-number term)
    allele input:    P(c_maj, c_min | A, B) = P(c_maj|A) P(c_min|B) + 1[c_maj != c_min] P(c_min|A) P(c_maj|B),
                     A = max(c_M, c_O), B = min(c_M, c_O) (sorted, unphased calls)
with the same noise mixture P(o | t) = (1-xi) 1[o=t] + xi Poisson(o; t) as the JSC model.
Allele-specific calls are unphased (major/minor), which is why only the unordered pair enters.

Output: Viterbi decoding of (c_M, c_O, g1) at every node of the inferred tree gives, for every
branch and site, which parental homolog gained or lost a copy (see `homolog_events`).
"""
import numpy as np
import cupy as cp

from . import util
from .scistreecna import ScisTreeCNA

EVENT_CATS = ("PM", "mut+", "mut-", "M+", "M-", "O+", "O-", "LOHmut", "U")


class AlleleStateSpace:
    def __init__(self, cn_min, cn_max):
        assert cn_min >= 1, "CN_MIN must be >= 1"
        self.cn_min, self.cn_max = cn_min, cn_max
        states = []
        for t in range(cn_min, cn_max + 1):          # unordered, no mutant copy
            for b in range(0, t // 2 + 1):
                states.append((t - b, b, 0))
        for t in range(cn_min, cn_max + 1):          # ordered, g1 >= 1
            for cM in range(1, t + 1):
                for g1 in range(1, cM + 1):
                    states.append((cM, t - cM, g1))
        self.states = states
        self.index = {s: i for i, s in enumerate(states)}
        self.N = len(states)

    @staticmethod
    def canon(a, b, g1):
        return (max(a, b), min(a, b), 0) if g1 == 0 else (a, b, g1)

    def idx(self, a, b, g1):
        return self.index[self.canon(a, b, g1)]

    @staticmethod
    def to_g(s):
        a, b, g1 = s
        return (a + b - g1, g1)


class AlleleTransitionProbability:
    """tau (no PM on the branch) and tau_M (branch carrying the PM) for the JSC-AS model.

    With M the one-step CNM matrix, r_c = P(CNM before timeout) and r_s = P(PM before CNM):
        tau   = (1 - r_c) (I - r_c M)^{-1}
        tau_M = (I - (1 - r_s) M_pre)^{-1} r_s P tau,
    where M_pre keeps only the rows of pre-PM states and P is the PM step. These are the
    closed forms of the first-step recurrences used for the JSC model.
    """

    def __init__(self, space, LAMBDA_C=1.0, LAMBDA_S=1.0, LAMBDA_T=50.0):
        self.sp = space
        self.r_c = LAMBDA_C / (LAMBDA_C + LAMBDA_T)
        self.r_cs = LAMBDA_C / (LAMBDA_C + LAMBDA_S)  # P(CNM before PM) = 1 - r_s

    def cnm_matrix(self):
        sp = self.sp
        M = np.zeros((sp.N, sp.N))
        for s, i in sp.index.items():
            a, b, g1 = s
            t = a + b
            inc, dec = t < sp.cn_max, t > sp.cn_min
            if not inc and not dec:
                M[i, i] = 1.0
                continue
            pg = inc / (inc + dec)
            moves = []
            if inc:
                moves += [(pg * (a - g1) / t, (a + 1, b, g1)),
                          (pg * g1 / t, (a + 1, b, g1 + 1)),
                          (pg * b / t, (a, b + 1, g1))]
            if dec:
                moves += [((1 - pg) * (a - g1) / t, (a - 1, b, g1)),
                          ((1 - pg) * g1 / t, (a - 1, b, g1 - 1)),
                          ((1 - pg) * b / t, (a, b - 1, g1))]
            for p, s2 in moves:
                if p > 0:
                    M[i, sp.idx(*s2)] += p
        return M

    def pm_matrix(self):
        sp = self.sp
        P = np.zeros((sp.N, sp.N))
        for s, i in sp.index.items():
            a, b, g1 = s
            if g1:
                continue
            t = a + b
            P[i, sp.idx(a, b, 1)] += a / t
            if b > 0:
                P[i, sp.idx(b, a, 1)] += b / t
        return P

    def solve(self):
        sp = self.sp
        M = self.cnm_matrix()
        I = np.eye(sp.N)
        tau = (1 - self.r_c) * np.linalg.solve(I - self.r_c * M, I)
        pre = np.array([s[2] == 0 for s in sp.states])
        Mpre = M * pre[:, None]
        rhs = (1 - self.r_cs) * (self.pm_matrix() @ tau)
        tauM = np.linalg.solve(I - self.r_cs * Mpre, rhs)
        tauM[~pre] = 0.0
        return np.clip(tau, 0, None), np.clip(tauM, 0, None)


def lump(space, mat, base):
    """Aggregate a JSC-AS matrix onto JSC genotypes (for checking lumpability)."""
    out = np.zeros((base.N, base.N))
    cnt = np.zeros(base.N)
    for s, i in space.index.items():
        gi = base.index_gt(*space.to_g(s))
        cnt[gi] += 1
        for s2, j in space.index.items():
            out[gi, base.index_gt(*space.to_g(s2))] += mat[i, j]
    return out / cnt[:, None]


def _logpcn(obs, true, xi):
    """log[(1-xi) 1[obs==true] + xi Poisson(obs; lambda=true)].

    The Poisson mean is floored at 0.25 so that a lost homolog (true copies 0) still has a
    small probability of a spurious non-zero call instead of excluding the state outright.
    """
    import cupyx.scipy.special as sps
    lam = cp.maximum(true, 0.25)
    lp = obs * cp.log(lam) - lam - sps.gammaln(obs + 1.0)
    a = (np.log(xi) + lp) if xi > 0 else cp.full_like(lp, -cp.inf)
    deg = cp.where(obs == true, (np.log1p(-xi) if xi < 1 else -np.inf), -cp.inf)
    return cp.logaddexp(a, deg)


class AlleleScisTreeCNA(ScisTreeCNA):
    """ScisTreeCNA with the JSC-AS state space. All DP / search code is inherited."""

    EVENT_CATS = EVENT_CATS

    @staticmethod
    def branch_events(sp, sc):
        return branch_events(sp, sc)

    def __init__(self, CN_MAX=5, CN_MIN=1, LAMBDA_C=1, LAMBDA_S=1, LAMBDA_T=50, verbose=False):
        self.CN_MAX, self.CN_MIN = CN_MAX, CN_MIN
        self.LAMBDA_C, self.LAMBDA_S, self.LAMBDA_T = LAMBDA_C, LAMBDA_S, LAMBDA_T
        self.space = AlleleStateSpace(CN_MIN, CN_MAX)
        self.N = self.space.N
        self._indexing()
        tau, tauM = AlleleTransitionProbability(self.space, LAMBDA_C, LAMBDA_S, LAMBDA_T).solve()
        self.tau_np, self.tauM_np = tau, tauM
        self.tran_prob_mutation_free = cp.log(cp.asarray(tau, dtype=cp.float32))
        self.tran_prob_mutation = cp.log(cp.asarray(tauM, dtype=cp.float32))
        self.traversor = util.TraversalGenerator()
        # the JSC model is used only to compute the reads term of the leaf likelihood
        self._base = ScisTreeCNA(CN_MAX=CN_MAX, CN_MIN=CN_MIN, LAMBDA_C=LAMBDA_C,
                                 LAMBDA_S=LAMBDA_S, LAMBDA_T=LAMBDA_T, verbose=False)
        self._phi = cp.asarray([self._base.index_gt(*self.space.to_g(s)) for s in self.space.states])
        st = np.array(self.space.states)
        self._cM, self._cO = cp.asarray(st[:, 0], cp.float32), cp.asarray(st[:, 1], cp.float32)
        if verbose:
            print(f"JSC-AS model: {self.N} states for copy numbers in [{CN_MIN}, {CN_MAX}]")

    def _indexing(self):
        self.state2index = dict(self.space.index)
        self.index2state = {i: s for s, i in self.space.index.items()}
        self.ROOT_WT_IDX = self.space.idx(1, 1, 0)
        self.ROOT_HET_IDX = self.space.idx(1, 1, 1)
        self.ROOT_HOM_IDX = self.space.idx(2, 0, 2)

    def index_gt(self, i, j):
        raise NotImplementedError("JSC-AS states are (c_M, c_O, g1); use self.space.idx")

    def mutant_copies(self, state):
        return state[2]

    def init_prob_leaves_gpu(self, reads, ado=0.1, seqerr=0.001, cnerr=0.2, af=0.5):
        reads = np.asarray(reads, dtype=np.float32)
        nsite, ncell = reads.shape[:2]
        allele = reads.shape[2] >= 4
        reads3 = np.concatenate([reads[:, :, :2], np.full((nsite, ncell, 1), -1.0, np.float32)], -1)
        base = self._base.init_prob_leaves_gpu(reads3, ado=ado, seqerr=seqerr, cnerr=cnerr,
                                               af=0.5 if af is None else af)  # (ncell, nsite, N_jsc): reads term only
        probs = base[:, :, self._phi]
        cM, cO = self._cM[None, None, :], self._cO[None, None, :]
        if allele:
            cmaj = cp.asarray(reads[:, :, 2].T)[:, :, None]
            cmin = cp.asarray(reads[:, :, 3].T)[:, :, None]
            # The calls are unphased and sorted (c_maj >= c_min) after the noise has acted on each
            # homolog, so both assignments of the observed pair to the true pair (A, B) contribute
            # when c_maj != c_min, and a tie is counted once:
            #   P(c_maj, c_min | A, B) = P(c_maj|A) P(c_min|B) + 1[c_maj != c_min] P(c_min|A) P(c_maj|B),
            # which sums to one over all sorted pairs.
            A, B = cp.maximum(cM, cO), cp.minimum(cM, cO)
            straight = _logpcn(cmaj, A, cnerr) + _logpcn(cmin, B, cnerr)
            swapped = _logpcn(cmin, A, cnerr) + _logpcn(cmaj, B, cnerr)
            term = cp.where(cmaj == cmin, straight, cp.logaddexp(straight, swapped))
            term = cp.where((cmaj < 0) | (cmin < 0), 0.0, term)
        else:
            z = cp.asarray(reads[:, :, 2].T)[:, :, None]
            term = cp.where(z < 0, 0.0, _logpcn(z, cM + cO, cnerr))
        return cp.ascontiguousarray((probs + term).astype(cp.float32))


# ----------------------------------------------------------------------------- events
def branch_events(sp, sc):
    """Classify the change from parent state sp=(a,b,g1) to child state sc on one branch.

    Returns a list of (event, k) with k = number of copies, event in
      'PM'       point mutation on this branch
      'M+'/'M-'  gain/loss of copies of the mutation-bearing homolog M (wild-type copies of M)
      'mut+'/'mut-' gain/loss of mutant copies (copies of M carrying the mutation)
      'O+'/'O-'  gain/loss of copies of the other homolog O
      'LOHmut'   all mutant copies lost (the mutation disappears from the cell)
      'U+'/'U-'  gain/loss on an (unphased) homolog while no mutant copy is present,
                 reported as the unordered pair change, e.g. ('U', (1,1)->(2,1)).
    """
    a0, b0, g0 = sp
    a1, b1, g1 = sc
    ev = []
    if g0 == 0 and g1 == 0:
        if (a0, b0) != (a1, b1):
            ev.append(("U", ((a0, b0), (a1, b1))))
        return ev
    if g0 == 0 and g1 >= 1:
        ev.append(("PM", 1))
        # the PM homolog had a0 or b0 copies before; attribute the rest to M/O changes
        # relative to the configuration (cM0, cO0) closest to (a1, b1)
        cands = [(a0, b0), (b0, a0)]
        a0, b0 = min(cands, key=lambda c: abs(c[0] - a1) + abs(c[1] - b1))
        g0 = 1 if g1 >= 1 else 0
        if g1 > 1:
            ev.append(("mut+", g1 - 1))
        wt0, wt1 = a0 - 1, a1 - g1
        if wt1 != wt0:
            ev.append(("M+" if wt1 > wt0 else "M-", abs(wt1 - wt0)))
        if b1 != b0:
            ev.append(("O+" if b1 > b0 else "O-", abs(b1 - b0)))
        return ev
    if g0 >= 1 and g1 == 0:
        ev.append(("LOHmut", g0))
        # remaining copies: compare unordered totals
        rest0 = (a0 - g0, b0)
        if sorted(rest0, reverse=True) != [a1, b1]:
            ev.append(("U", (rest0, (a1, b1))))
        return ev
    # both ordered
    if g1 != g0:
        ev.append(("mut+" if g1 > g0 else "mut-", abs(g1 - g0)))
    wt0, wt1 = a0 - g0, a1 - g1
    if wt1 != wt0:
        ev.append(("M+" if wt1 > wt0 else "M-", abs(wt1 - wt0)))
    if b1 != b0:
        ev.append(("O+" if b1 > b0 else "O-", abs(b1 - b0)))
    return ev


def homolog_events(decoded_trees, site_names=None):
    """Annotate one tree with the JSC-AS events of every site on every branch.

    decoded_trees: one tree per site from AlleleScisTreeCNA.viterbi_decoding (nodes carry
    .cn = (c_M, c_O, g1)). Returns a copy of the first tree whose nodes have
    node.as_events = {site_name: [(event, k), ...]} for the branch entering the node, and
    node.as_states = {site_name: (c_M, c_O, g1)}.
    """
    if site_names is None:
        site_names = [f"site_{i}" for i in range(len(decoded_trees))]
    traversor = util.TraversalGenerator()
    tree = decoded_trees[0].copy()
    by_name = {}
    for node in traversor(tree):
        node.as_events, node.as_states = {}, {}
        by_name[node.name] = node
    for d_tree, name in zip(decoded_trees, site_names):
        for node in traversor(d_tree):
            tgt = by_name[node.name]
            tgt.as_states[name] = tuple(node.cn)
            if node.is_root():
                if node.cn[2] > 0:
                    tgt.as_events[name] = [("PM", 1)] + ([("mut+", node.cn[2] - 1)] if node.cn[2] > 1 else [])
                continue
            ev = branch_events(tuple(node.parent.cn), tuple(node.cn))
            if ev:
                tgt.as_events[name] = ev
    return tree


# ----------------------------------------------------------------------------- event posteriors

def event_posteriors(model, probs, tree, sites=None, top_k=5):
    """Same as model.event_posteriors(probs, tree, sites, top_k) (ScisTreeCNA.event_posteriors);
    works for both the JSC and the JSC-AS model."""
    return model.event_posteriors(probs, tree, sites, top_k=top_k)
