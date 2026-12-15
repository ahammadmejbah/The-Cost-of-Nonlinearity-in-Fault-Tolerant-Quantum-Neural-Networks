// lift.cpp - greedy ancilla-free factorisation of an integer weight matrix into
// in-place shift-add ("lifting") steps, for reversible linear layers.
//
// A layer computes y = W^T x, with x the input registers and y the accumulators.
// Two kinds of step are allowed; both are bijections on registers, so they need
// no new register and are undone by the opposite step:
//   row step    (a,b,d,s): x_a <- x_a + s 2^d x_b   before the layer
//                          (row b of W becomes W[b] - s 2^d W[a])
//   column step (p,q,d,s): y_q <- y_q + s 2^d y_p   after the layer
//                          (column q of W becomes W[:,q] - s 2^d W[:,p])
// Each remaining non-zero canonical-signed-digit (CSD) digit of W costs one
// adder. A row step costs ROWCOST adders and a column step COLCOST, in the same
// units, so the caller sets them from how often each is applied and undone.
// The search takes the step with the largest net saving until none saves.
//
// Usage: lift ROWCOST COLCOST [DMAX]   (stdin: "n m" then n*m integers, row-major)
// Output: lines "R a b d s" and "C p q d s" in the order found, then "M" and
//         the n*m final matrix. Row steps are applied in the order found, column
//         steps in reverse order (see ftqnn_tools/cse.py: apply_lift).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace std;
typedef long long ll;

static inline int naf(ll v) {
    unsigned long long x = (unsigned long long)(v < 0 ? -v : v);
    unsigned long long h = x >> 1, t = x + h, c = h ^ t;
    return __builtin_popcountll(c);
}

int n, m, DM; ll RC, CC;
vector<ll> W;  // n*m
inline ll &w(int i, int j) { return W[(size_t)i * m + j]; }
int K;  // shifts*2
vector<int> GR, GC;  // GR[(a*n+b)*K+k], GC[(p*m+q)*K+k]

inline ll stepv(int k) { int d = k >> 1; ll s = (k & 1) ? -1 : 1; return s * (1LL << d); }

void row_pair(int a, int b) {  // recompute GR for pair a->b
    int *g = &GR[((size_t)a * n + b) * K];
    for (int k = 0; k < K; k++) g[k] = 0;
    if (a == b) { for (int k = 0; k < K; k++) g[k] = -1000000000; return; }
    for (int j = 0; j < m; j++) {
        ll wb = w(b, j), wa = w(a, j); int base = naf(wb);
        if (wa == 0) continue;
        for (int k = 0; k < K; k++) g[k] += base - naf(wb - stepv(k) * wa);
    }
}
void col_pair(int p, int q) {
    int *g = &GC[((size_t)p * m + q) * K];
    for (int k = 0; k < K; k++) g[k] = 0;
    if (p == q) { for (int k = 0; k < K; k++) g[k] = -1000000000; return; }
    for (int i = 0; i < n; i++) {
        ll wq = w(i, q), wp = w(i, p); int base = naf(wq);
        if (wp == 0) continue;
        for (int k = 0; k < K; k++) g[k] += base - naf(wq - stepv(k) * wp);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: lift ROWCOST COLCOST [DMAX]\n"); return 1; }
    RC = atoll(argv[1]); CC = atoll(argv[2]); DM = argc > 3 ? atoi(argv[3]) : 7;
    K = 2 * (DM + 1);
    if (scanf("%d %d", &n, &m) != 2) return 1;
    W.resize((size_t)n * m);
    for (auto &v : W) if (scanf("%lld", &v) != 1) return 1;
    GR.assign((size_t)n * n * K, 0); GC.assign((size_t)m * m * K, 0);
    for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) row_pair(a, b);
    for (int p = 0; p < m; p++) for (int q = 0; q < m; q++) col_pair(p, q);
    vector<ll> old;
    while (true) {
        ll best = 0; int kind = -1, A = 0, B = 0, KK = 0;
        for (size_t idx = 0; idx < GR.size(); idx++) if (GR[idx] - RC > best) { best = GR[idx] - RC; kind = 0; KK = idx % K; A = (idx / K) / n; B = (idx / K) % n; }
        for (size_t idx = 0; idx < GC.size(); idx++) if (GC[idx] - CC > best) { best = GC[idx] - CC; kind = 1; KK = idx % K; A = (idx / K) / m; B = (idx / K) % m; }
        if (kind < 0) break;
        ll st = stepv(KK); int d = KK >> 1, s = (KK & 1) ? -1 : 1;
        if (kind == 0) {  // row step: row B -= st * row A
            old.assign(&W[(size_t)B * m], &W[(size_t)B * m] + m);
            for (int j = 0; j < m; j++) w(B, j) -= st * w(A, j);
            printf("R %d %d %d %d\n", A, B, d, s);
            for (int a = 0; a < n; a++) row_pair(a, B);
            for (int b = 0; b < n; b++) row_pair(B, b);
            // column gains: only the term of row B changed
            for (int p = 0; p < m; p++) for (int q = 0; q < m; q++) {
                if (p == q) continue;
                int *g = &GC[((size_t)p * m + q) * K];
                ll op = old[p], oq = old[q], np = w(B, p), nq = w(B, q);
                for (int k = 0; k < K; k++) {
                    ll sv = stepv(k);
                    g[k] -= naf(oq) - naf(oq - sv * op);
                    g[k] += naf(nq) - naf(nq - sv * np);
                }
            }
        } else {  // column step: col B -= st * col A
            old.resize(n);
            for (int i = 0; i < n; i++) { old[i] = w(i, B); w(i, B) -= st * w(i, A); }
            printf("C %d %d %d %d\n", A, B, d, s);
            for (int p = 0; p < m; p++) col_pair(p, B);
            for (int q = 0; q < m; q++) col_pair(B, q);
            for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) {
                if (a == b) continue;
                int *g = &GR[((size_t)a * n + b) * K];
                ll oa = old[a], ob = old[b], na = w(a, B), nb = w(b, B);
                for (int k = 0; k < K; k++) {
                    ll sv = stepv(k);
                    g[k] -= naf(ob) - naf(ob - sv * oa);
                    g[k] += naf(nb) - naf(nb - sv * na);
                }
            }
        }
        fflush(stdout);
    }
    printf("M\n");
    for (int i = 0; i < n; i++) { for (int j = 0; j < m; j++) printf("%lld ", w(i, j)); printf("\n"); }
    return 0;
}
