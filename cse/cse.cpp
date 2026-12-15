// Shared sub-sums for the linear layers of a coherent network.
//
// Each neuron of a layer computes sum_k g_k * 2^{s_k} * x_{i_k}: one adder per non-zero CSD digit
// of its weights. A pair of terms that occurs, with the same relative shift and relative sign,
// in several neurons can be computed once into its own register (one adder) and then added to
// each of those neurons as a single term, saving one adder per use. Patterns may contain
// patterns (nesting). This program runs a greedy search for such patterns.
//
// Input (stdin, whitespace separated):
//   I J                         number of input symbols and of neurons
//   then for each neuron: T, followed by T triples "symbol shift sign" (sign = +1 or -1)
// Output (stdout):
//   PATTERN id s1 o1 s2 o2 sp    value(id) = 2^o1 * value(s1) + sp * 2^o2 * value(s2)
//   NEURON j T                    followed by T lines "symbol shift sign"
//   ADDERS before after patterns
//
// Greedy rule, applied in rounds: count, for every pattern key, the neurons that contain it;
// take up to TOPK keys with count >= 2, most frequent first (ties by key), and replace
// non-overlapping occurrences; a key is committed only if it is used in at least two places.
// Stop when no key is left with count >= 2.
//
// Usage: cse [TOPK [MINUSE]] < layer.txt
//   TOPK: keys committed per round (default 64; 1 = strict greedy)
//   MINUSE: minimum number of uses for a pattern (default 2); larger values trade adders for fewer pattern registers
// Build: g++ -O3 -march=native -o cse cse.cpp
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

struct Term { int32_t sym; int32_t sh; int8_t sg; };
struct Pattern { int32_t s1, o1, s2, o2, sp; };

static int TOPK = 64;   // keys committed per round; first argument
static int MINUSE = 2;  // a pattern is committed only if used at least this often; second argument

static inline uint64_t pack(int s1, int o1, int s2, int o2, int sp) {
    return ((uint64_t)s1 << 32) | ((uint64_t)s2 << 11) | ((uint64_t)o1 << 6) | ((uint64_t)o2 << 1) | (uint64_t)(sp > 0);
}
static inline void unpack(uint64_t k, int &s1, int &o1, int &s2, int &o2, int &sp) {
    s1 = (int)(k >> 32); s2 = (int)((k >> 11) & 0x1FFFFF); o1 = (int)((k >> 6) & 31); o2 = (int)((k >> 1) & 31);
    sp = (k & 1) ? 1 : -1;
}
// Canonical key of a pair of terms, and the base shift and sign of its occurrence.
static inline uint64_t key_of(const Term &a, const Term &b, int &base, int &sign) {
    const Term *p = &a, *q = &b;
    if (q->sym < p->sym || (q->sym == p->sym && q->sh < p->sh)) std::swap(p, q);
    base = std::min(p->sh, q->sh);
    sign = p->sg;
    return pack(p->sym, p->sh - base, q->sym, q->sh - base, p->sg * q->sg);
}

int main(int argc, char **argv) {
    if (argc > 1) TOPK = atoi(argv[1]);
    if (argc > 2) MINUSE = atoi(argv[2]);
    int I, J;
    if (scanf("%d %d", &I, &J) != 2) return 1;
    std::vector<std::vector<Term>> N(J);
    long before = 0;
    for (int j = 0; j < J; j++) {
        int T; if (scanf("%d", &T) != 1) return 1;
        N[j].resize(T);
        for (int t = 0; t < T; t++) {
            int s, h, g; if (scanf("%d %d %d", &s, &h, &g) != 3) return 1;
            N[j][t] = {s, h, (int8_t)g};
        }
        before += T;
    }
    std::vector<Pattern> pats;
    int next_sym = I;
    for (;;) {
        // 1. count neurons containing each key
        std::vector<uint64_t> all;
        for (int j = 0; j < J; j++) {
            const auto &t = N[j];
            std::vector<uint64_t> ks;
            ks.reserve(t.size() * (t.size() - (t.empty() ? 0 : 1)) / 2);
            for (size_t a = 0; a < t.size(); a++)
                for (size_t b = a + 1; b < t.size(); b++) {
                    int base, sign;
                    ks.push_back(key_of(t[a], t[b], base, sign));
                }
            std::sort(ks.begin(), ks.end());
            ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
            all.insert(all.end(), ks.begin(), ks.end());
        }
        std::sort(all.begin(), all.end());
        std::vector<std::pair<int, uint64_t>> cand;
        for (size_t a = 0; a < all.size();) {
            size_t b = a; while (b < all.size() && all[b] == all[a]) b++;
            if ((int)(b - a) >= MINUSE) cand.push_back({(int)(b - a), all[a]});
            a = b;
        }
        std::vector<uint64_t>().swap(all);
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](auto &x, auto &y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
        if ((int)cand.size() > TOPK) cand.resize(TOPK);

        // 2. apply keys in order, non-overlapping within each neuron
        std::vector<std::vector<char>> used(J);
        std::vector<std::unordered_map<int64_t, std::vector<int>>> where(J);
        for (int j = 0; j < J; j++) {
            used[j].assign(N[j].size(), 0);
            for (size_t a = 0; a < N[j].size(); a++)
                where[j][((int64_t)N[j][a].sym << 8) | N[j][a].sh].push_back((int)a);
        }
        std::vector<std::vector<Term>> added(J);
        int committed = 0;
        for (auto &c : cand) {
            int s1, o1, s2, o2, sp; unpack(c.second, s1, o1, s2, o2, sp);
            // collect occurrences
            std::vector<std::tuple<int, int, int, int, int>> occ;  // neuron, a, b, base, sign
            for (int j = 0; j < J; j++) {
                for (int sh = 0; sh < 64; sh++) {
                    auto it = where[j].find(((int64_t)s1 << 8) | sh);
                    if (it == where[j].end()) continue;
                    for (int a : it->second) {
                        if (used[j][a]) continue;
                        int base = sh - o1;
                        if (base < 0) continue;
                        auto it2 = where[j].find(((int64_t)s2 << 8) | (base + o2));
                        if (it2 == where[j].end()) continue;
                        for (int b : it2->second) {
                            if (b == a || used[j][b]) continue;
                            if (N[j][a].sg * N[j][b].sg != sp) continue;
                            used[j][a] = used[j][b] = 1;
                            occ.emplace_back(j, a, b, base, N[j][a].sg);
                            break;
                        }
                    }
                }
            }
            if ((int)occ.size() < MINUSE) {  // too few uses: release
                for (auto &o : occ) { used[std::get<0>(o)][std::get<1>(o)] = 0; used[std::get<0>(o)][std::get<2>(o)] = 0; }
                continue;
            }
            int id = next_sym++;
            pats.push_back({s1, o1, s2, o2, sp});
            for (auto &o : occ) added[std::get<0>(o)].push_back({id, std::get<3>(o), (int8_t)std::get<4>(o)});
            committed++;
        }
        if (committed == 0) break;
        for (int j = 0; j < J; j++) {
            std::vector<Term> nt;
            for (size_t a = 0; a < N[j].size(); a++) if (!used[j][a]) nt.push_back(N[j][a]);
            nt.insert(nt.end(), added[j].begin(), added[j].end());
            N[j].swap(nt);
        }
        fprintf(stderr, "round: %d patterns committed, %zu total\n", committed, pats.size());
    }
    long after = (long)pats.size();
    for (int j = 0; j < J; j++) after += (long)N[j].size();
    for (size_t p = 0; p < pats.size(); p++)
        printf("PATTERN %d %d %d %d %d %d\n", I + (int)p, pats[p].s1, pats[p].o1, pats[p].s2, pats[p].o2, pats[p].sp);
    for (int j = 0; j < J; j++) {
        printf("NEURON %d %zu\n", j, N[j].size());
        for (auto &t : N[j]) printf("%d %d %d\n", t.sym, t.sh, (int)t.sg);
    }
    printf("ADDERS %ld %ld %zu\n", before, after, pats.size());
    return 0;
}
