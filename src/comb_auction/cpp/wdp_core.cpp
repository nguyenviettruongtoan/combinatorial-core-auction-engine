#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kEps = 1e-9;

struct BidItem {
    int orig_idx;
    int bidder;
    double value;
    std::vector<int64_t> demand;
};

struct Segment {
    double delta_d;
    double delta_v;
    double slope;
};

struct HullPt {
    double d;
    double v;
};

struct WDPInternalResult {
    double objective = 0.0;
    double upper_bound = 0.0;
    std::vector<int> winners;  // original indices
    int64_t nodes_explored = 0;
    int64_t pruned_by_bound = 0;
    int64_t pruned_by_conflict = 0;
    double elapsed_us = 0.0;
    bool optimal = true;
};

class WDPSolver {
public:
    WDPSolver(
        const double* values,
        const int* bidders,
        const int64_t* demands,
        int m_raw,
        int n_res,
        const int64_t* capacities,
        const bool* allowed_bidders,
        int n_bidders,
        int excluded_bidder,
        bool xor_per_bidder,
        bool use_ordering,
        bool use_conflict_pruning,
        int bound_mode,
        int64_t max_nodes,
        double timeout_ms
    )
        : n_res_(n_res),
          n_bidders_(n_bidders),
          xor_per_bidder_(xor_per_bidder),
          use_ordering_(use_ordering),
          use_conflict_pruning_(use_conflict_pruning),
          bound_mode_(bound_mode),
          max_nodes_(max_nodes > 0 ? max_nodes : std::numeric_limits<int64_t>::max()),
          timeout_ms_(timeout_ms) {
        caps_.assign(capacities, capacities + n_res);
        inv_caps_.resize(n_res);
        for (int r = 0; r < n_res; ++r) {
            inv_caps_[r] = caps_[r] > 0 ? (1.0 / static_cast<double>(caps_[r])) : 0.0;
        }

        items_.reserve(m_raw);
        for (int j = 0; j < m_raw; ++j) {
            const int b = bidders[j];
            if (b < 0 || b >= n_bidders) continue;
            if (b == excluded_bidder) continue;
            if (allowed_bidders != nullptr && !allowed_bidders[b]) continue;
            const double val = values[j];
            if (!(val > 1e-12)) continue;
            bool feasible = true;
            for (int r = 0; r < n_res; ++r) {
                const int64_t d = demands[static_cast<size_t>(j) * n_res + r];
                if (d < 0 || d > caps_[r]) {
                    feasible = false;
                    break;
                }
            }
            if (!feasible) continue;
            BidItem it;
            it.orig_idx = j;
            it.bidder = b;
            it.value = val;
            it.demand.assign(
                demands + static_cast<size_t>(j) * n_res,
                demands + static_cast<size_t>(j + 1) * n_res
            );
            items_.push_back(std::move(it));
        }

        m_ = static_cast<int>(items_.size());
        if (m_ == 0) return;

        if (use_ordering_) {
            std::vector<double> score(m_, 0.0);
            for (int i = 0; i < m_; ++i) {
                double norm_cost = 0.0;
                for (int r = 0; r < n_res_; ++r) {
                    if (caps_[r] > 0) {
                        norm_cost += static_cast<double>(items_[i].demand[r]) * inv_caps_[r];
                    }
                }
                score[i] = items_[i].value / std::max(1e-6, norm_cost);
            }
            std::vector<int> perm(m_);
            std::iota(perm.begin(), perm.end(), 0);
            std::sort(perm.begin(), perm.end(), [&](int a, int b) {
                if (std::abs(score[a] - score[b]) > 1e-12) return score[a] > score[b];
                if (std::abs(items_[a].value - items_[b].value) > 1e-12) {
                    return items_[a].value > items_[b].value;
                }
                return items_[a].orig_idx < items_[b].orig_idx;
            });
            std::vector<BidItem> sorted_items;
            sorted_items.reserve(m_);
            for (int p : perm) sorted_items.push_back(std::move(items_[p]));
            items_ = std::move(sorted_items);
        }

        // Flatten demands & values for cache locality
        flat_vals_.resize(m_);
        flat_bidders_.resize(m_);
        flat_dem_.resize(static_cast<size_t>(m_) * n_res_);
        for (int i = 0; i < m_; ++i) {
            flat_vals_[i] = items_[i].value;
            flat_bidders_[i] = items_[i].bidder;
            for (int r = 0; r < n_res_; ++r) {
                flat_dem_[static_cast<size_t>(i) * n_res_ + r] = items_[i].demand[r];
            }
        }

        n_words_ = (m_ + 63) / 64;
        // Precompute forward compatibility bitsets: bit k (for k > j) is 1 iff compatible with j.
        compat_.assign(static_cast<size_t>(m_) * n_words_, 0ULL);
        for (int j = 0; j < m_; ++j) {
            uint64_t* row = &compat_[static_cast<size_t>(j) * n_words_];
            for (int k = j + 1; k < m_; ++k) {
                if (xor_per_bidder_ && flat_bidders_[j] == flat_bidders_[k]) continue;
                bool ok = true;
                for (int r = 0; r < n_res_; ++r) {
                    if (flat_dem_[static_cast<size_t>(j) * n_res_ + r] +
                            flat_dem_[static_cast<size_t>(k) * n_res_ + r] >
                        caps_[r]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    row[k >> 6] |= (1ULL << (k & 63));
                }
            }
        }

        // Scratch buffers to minimize heap allocations during DFS
        bidder_max_.assign(n_bidders_, 0.0);
        bidder_stamp_.assign(n_bidders_, 0);
        bidder_base_.assign(n_bidders_, 0.0);
        bidder_pairs_.assign(n_bidders_, {});
        bidder_used_.assign(n_bidders_, 0);
        for (int b = 0; b < n_bidders_; ++b) bidder_pairs_[b].reserve(8);
        hull_buf_.reserve(32);
        seg_buf_.reserve(m_);
        item_idx_buf_.reserve(m_);
        avail_stack_.assign(static_cast<size_t>(m_ + 2) * n_words_, 0ULL);
        rem_cap_ = caps_;
        cur_sel_.reserve(m_);
        best_sel_.reserve(m_);
    }

    WDPInternalResult solve() {
        const auto t0 = std::chrono::steady_clock::now();
        start_time_ = t0;
        WDPInternalResult res;
        if (m_ == 0) {
            const auto t1 = std::chrono::steady_clock::now();
            res.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            return res;
        }

        // Initialize root availability bitset (all bits 0..m_-1 set to 1)
        uint64_t* root_avail = avail_stack_.data();
        std::fill(root_avail, root_avail + n_words_, 0ULL);
        for (int i = 0; i < m_; ++i) {
            root_avail[i >> 6] |= (1ULL << (i & 63));
        }

        // Compute root upper bound first
        root_ub_ = compute_upper_bound(root_avail, 0.0, 0);

        // Warm-start incumbent with fast greedy pass (ordered bids)
        greedy_warm_start();

        // Check if warm start already proves optimality
        const double tol = 1e-8 * (1.0 + std::max(std::abs(root_ub_), std::abs(best_val_)));
        if (root_ub_ <= best_val_ + tol) {
            res.pruned_by_bound = 1;
        } else {
            dfs(0, 0.0, root_avail, 0);
        }

        const auto t1 = std::chrono::steady_clock::now();
        res.objective = best_val_;
        res.upper_bound = aborted_ ? root_ub_ : best_val_;
        res.optimal = !aborted_;
        res.nodes_explored = nodes_;
        res.pruned_by_bound = pruned_bound_;
        res.pruned_by_conflict = pruned_conflict_;
        res.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        res.winners.reserve(best_sel_.size());
        for (int idx : best_sel_) {
            res.winners.push_back(items_[idx].orig_idx);
        }
        std::sort(res.winners.begin(), res.winners.end());
        return res;
    }

private:
    bool check_limits() {
        if (nodes_ >= max_nodes_) {
            aborted_ = true;
            return true;
        }
        if (timeout_ms_ > 0.0 && ((nodes_ & 1023LL) == 0LL)) {
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - start_time_).count();
            if (ms >= timeout_ms_) {
                aborted_ = true;
                return true;
            }
        }
        return false;
    }

    void greedy_warm_start() {
        std::vector<int64_t> rem = caps_;
        std::vector<uint8_t> used(n_bidders_, 0);
        double val = 0.0;
        std::vector<int> sel;
        sel.reserve(std::min(m_, n_bidders_));
        for (int i = 0; i < m_; ++i) {
            const int b = flat_bidders_[i];
            if (xor_per_bidder_ && used[b]) continue;
            bool ok = true;
            for (int r = 0; r < n_res_; ++r) {
                if (flat_dem_[static_cast<size_t>(i) * n_res_ + r] > rem[r]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (int r = 0; r < n_res_; ++r) {
                rem[r] -= flat_dem_[static_cast<size_t>(i) * n_res_ + r];
            }
            used[b] = 1;
            val += flat_vals_[i];
            sel.push_back(i);
        }
        if (val > best_val_) {
            best_val_ = val;
            best_sel_ = std::move(sel);
        }
    }

    // Exact Sinha-Zoltners (1979) MCKP LP relaxation for scalarized resource weights w >= 0.
    // Returns valid upper bound on remaining value given avail bitset and rem_cap_.
    double mckp_scalar_bound(
        const uint64_t* avail,
        double cur_val,
        const double* weights,
        double rem_wcap,
        bool is_single_res,
        int single_res_idx
    ) {
        if (!xor_per_bidder_) {
            // Standard 0-1 fractional knapsack (valid upper bound)
            double free_val = 0.0;
            seg_buf_.clear();
            for (int w = 0; w < n_words_; ++w) {
                uint64_t word = avail[w];
                while (word) {
                    const unsigned long bit = ctz64(word);
                    word &= word - 1;
                    const int i = (w << 6) + static_cast<int>(bit);
                    if (i >= m_) break;
                    double dw = 0.0;
                    if (is_single_res) {
                        dw = static_cast<double>(flat_dem_[static_cast<size_t>(i) * n_res_ + single_res_idx]);
                    } else {
                        const int64_t* drow = &flat_dem_[static_cast<size_t>(i) * n_res_];
                        for (int r = 0; r < n_res_; ++r) {
                            dw += weights[r] * static_cast<double>(drow[r]);
                        }
                    }
                    if (dw <= 1e-12) {
                        free_val += flat_vals_[i];
                    } else if (dw <= rem_wcap + 1e-9) {
                        seg_buf_.push_back({dw, flat_vals_[i], flat_vals_[i] / dw});
                    }
                }
            }
            if (cur_val + free_val > best_val_ + 1e-8 && !seg_buf_.empty()) {
                // Sort descending by slope
                std::sort(seg_buf_.begin(), seg_buf_.end(), [](const Segment& a, const Segment& b) {
                    return a.slope > b.slope;
                });
            } else {
                std::sort(seg_buf_.begin(), seg_buf_.end(), [](const Segment& a, const Segment& b) {
                    return a.slope > b.slope;
                });
            }
            double rem = rem_wcap;
            double gain = free_val;
            for (const auto& s : seg_buf_) {
                if (rem <= 1e-12) break;
                if (s.delta_d <= rem) {
                    gain += s.delta_v;
                    rem -= s.delta_d;
                } else {
                    gain += s.slope * rem;
                    rem = 0.0;
                    break;
                }
            }
            return cur_val + gain;
        }

        // XOR per bidder: group by bidder, compute upper concave envelope in (dw, value).
        ++stamp_;
        if (stamp_ == 0) {
            std::fill(bidder_stamp_.begin(), bidder_stamp_.end(), 0);
            stamp_ = 1;
        }
        active_bidders_.clear();

        for (int w = 0; w < n_words_; ++w) {
            uint64_t word = avail[w];
            while (word) {
                const unsigned long bit = ctz64(word);
                word &= word - 1;
                const int i = (w << 6) + static_cast<int>(bit);
                if (i >= m_) break;
                const int b = flat_bidders_[i];
                if (bidder_used_[b]) continue;
                double dw = 0.0;
                if (is_single_res) {
                    dw = static_cast<double>(flat_dem_[static_cast<size_t>(i) * n_res_ + single_res_idx]);
                } else {
                    const int64_t* drow = &flat_dem_[static_cast<size_t>(i) * n_res_];
                    for (int r = 0; r < n_res_; ++r) {
                        dw += weights[r] * static_cast<double>(drow[r]);
                    }
                }
                if (dw > rem_wcap + 1e-9) continue;
                if (bidder_stamp_[b] != stamp_) {
                    bidder_stamp_[b] = stamp_;
                    bidder_base_[b] = 0.0;
                    bidder_pairs_[b].clear();
                    active_bidders_.push_back(b);
                }
                const double v = flat_vals_[i];
                if (dw <= 1e-12) {
                    if (v > bidder_base_[b]) bidder_base_[b] = v;
                } else {
                    bidder_pairs_[b].push_back({dw, v});
                }
            }
        }

        double total_base = 0.0;
        seg_buf_.clear();
        for (int b : active_bidders_) {
            const double base_v = bidder_base_[b];
            total_base += base_v;
            auto& pts = bidder_pairs_[b];
            if (pts.empty()) continue;

            // Keep only items strictly above base_v
            size_t write_pos = 0;
            for (size_t k = 0; k < pts.size(); ++k) {
                if (pts[k].v > base_v + 1e-12) pts[write_pos++] = pts[k];
            }
            pts.resize(write_pos);
            if (pts.empty()) continue;

            if (pts.size() == 1) {
                const double dd = pts[0].d;
                const double dv = pts[0].v - base_v;
                seg_buf_.push_back({dd, dv, dv / dd});
                continue;
            }

            std::sort(pts.begin(), pts.end(), [](const HullPt& a, const HullPt& b) {
                if (std::abs(a.d - b.d) > 1e-12) return a.d < b.d;
                return a.v > b.v;
            });

            // Build strictly increasing Pareto frontier + upper concave envelope
            hull_buf_.clear();
            hull_buf_.push_back({0.0, base_v});
            double max_v = base_v;
            for (const auto& p : pts) {
                if (p.v <= max_v + 1e-12) continue;
                // Same weight as previous hull point is skipped since sorted by v descending
                if (std::abs(p.d - hull_buf_.back().d) <= 1e-12) continue;
                max_v = p.v;
                while (hull_buf_.size() >= 2) {
                    const HullPt& a = hull_buf_[hull_buf_.size() - 2];
                    const HullPt& c = hull_buf_.back();
                    const double s1 = (c.v - a.v) / (c.d - a.d);
                    const double s2 = (p.v - c.v) / (p.d - c.d);
                    if (s1 <= s2 + 1e-12) {
                        hull_buf_.pop_back();
                    } else {
                        break;
                    }
                }
                hull_buf_.push_back(p);
            }

            for (size_t k = 1; k < hull_buf_.size(); ++k) {
                const double dd = hull_buf_[k].d - hull_buf_[k - 1].d;
                const double dv = hull_buf_[k].v - hull_buf_[k - 1].v;
                if (dd > 1e-12 && dv > 0.0) {
                    seg_buf_.push_back({dd, dv, dv / dd});
                }
            }
        }

        double gain = total_base;
        if (!seg_buf_.empty() && rem_wcap > 1e-12) {
            std::sort(seg_buf_.begin(), seg_buf_.end(), [](const Segment& a, const Segment& b) {
                return a.slope > b.slope;
            });
            double rem = rem_wcap;
            for (const auto& s : seg_buf_) {
                if (rem <= 1e-12) break;
                if (s.delta_d <= rem) {
                    gain += s.delta_v;
                    rem -= s.delta_d;
                } else {
                    gain += s.slope * rem;
                    rem = 0.0;
                    break;
                }
            }
        }
        return cur_val + gain;
    }

    double compute_upper_bound(const uint64_t* avail, double cur_val, int /*depth*/) {
        // Bound mode 0: trivial sum of all available bids
        if (bound_mode_ == 0) {
            double s = cur_val;
            for (int w = 0; w < n_words_; ++w) {
                uint64_t word = avail[w];
                while (word) {
                    const unsigned long bit = ctz64(word);
                    word &= word - 1;
                    const int i = (w << 6) + static_cast<int>(bit);
                    if (i >= m_) break;
                    s += flat_vals_[i];
                }
            }
            return s;
        }

        // Bound mode >= 1: XOR per-bidder max remaining (or trivial sum if !xor_per_bidder_)
        double best_ub = std::numeric_limits<double>::infinity();
        if (xor_per_bidder_) {
            ++stamp_;
            if (stamp_ == 0) {
                std::fill(bidder_stamp_.begin(), bidder_stamp_.end(), 0);
                stamp_ = 1;
            }
            double xor_sum = cur_val;
            for (int w = 0; w < n_words_; ++w) {
                uint64_t word = avail[w];
                while (word) {
                    const unsigned long bit = ctz64(word);
                    word &= word - 1;
                    const int i = (w << 6) + static_cast<int>(bit);
                    if (i >= m_) break;
                    const int b = flat_bidders_[i];
                    if (bidder_used_[b]) continue;
                    const double v = flat_vals_[i];
                    if (bidder_stamp_[b] != stamp_) {
                        bidder_stamp_[b] = stamp_;
                        bidder_max_[b] = v;
                        xor_sum += v;
                    } else if (v > bidder_max_[b]) {
                        xor_sum += (v - bidder_max_[b]);
                        bidder_max_[b] = v;
                    }
                }
            }
            best_ub = xor_sum;
        } else {
            double s = cur_val;
            for (int w = 0; w < n_words_; ++w) {
                uint64_t word = avail[w];
                while (word) {
                    const unsigned long bit = ctz64(word);
                    word &= word - 1;
                    const int i = (w << 6) + static_cast<int>(bit);
                    if (i >= m_) break;
                    s += flat_vals_[i];
                }
            }
            best_ub = s;
        }

        if (bound_mode_ == 1) return best_ub;

        const double prune_tol = 1e-8 * (1.0 + std::max(std::abs(best_ub), std::abs(best_val_)));
        if (best_ub + prune_tol <= best_val_) return best_ub;

        // Bound mode 2: dynamic residual-capacity surrogate MCKP + per-resource MCKP cascade
        dyn_weights_.resize(n_res_);
        double rem_wcap = 0.0;
        for (int r = 0; r < n_res_; ++r) {
            if (rem_cap_[r] > 0) {
                dyn_weights_[r] = 1.0 / static_cast<double>(rem_cap_[r]);
                rem_wcap += 1.0;
            } else {
                // Zero residual capacity: huge penalty keeps only d_{i,r}==0 items free
                dyn_weights_[r] = 1e6;
            }
        }
        double ub_sur = mckp_scalar_bound(avail, cur_val, dyn_weights_.data(), rem_wcap, false, -1);
        if (ub_sur < best_ub) best_ub = ub_sur;
        if (best_ub + 1e-8 * (1.0 + std::max(std::abs(best_ub), std::abs(best_val_))) <= best_val_) {
            return best_ub;
        }

        // Static normalized surrogate (1 / C_r) when different from dynamic
        double static_rem = 0.0;
        for (int r = 0; r < n_res_; ++r) {
            static_rem += inv_caps_[r] * static_cast<double>(rem_cap_[r]);
        }
        double ub_static = mckp_scalar_bound(avail, cur_val, inv_caps_.data(), static_rem, false, -1);
        if (ub_static < best_ub) best_ub = ub_static;
        if (best_ub + 1e-8 * (1.0 + std::max(std::abs(best_ub), std::abs(best_val_))) <= best_val_) {
            return best_ub;
        }

        // Individual-resource MCKP bounds (catches single bottleneck dimensions cleanly)
        for (int r = 0; r < n_res_; ++r) {
            double ub_r = mckp_scalar_bound(
                avail, cur_val, nullptr, static_cast<double>(rem_cap_[r]), true, r
            );
            if (ub_r < best_ub) best_ub = ub_r;
            if (best_ub + 1e-8 * (1.0 + std::max(std::abs(best_ub), std::abs(best_val_))) <= best_val_) {
                return best_ub;
            }
        }
        return best_ub;
    }

    static inline unsigned long ctz64(uint64_t x) {
#if defined(_MSC_VER)
        unsigned long idx = 0;
        _BitScanForward64(&idx, x);
        return idx;
#else
        return static_cast<unsigned long>(__builtin_ctzll(x));
#endif
    }

    void dfs(int start_idx, double cur_val, const uint64_t* avail, int depth) {
        ++nodes_;
        if (check_limits()) return;

        if (cur_val > best_val_) {
            best_val_ = cur_val;
            best_sel_ = cur_sel_;
        }

        // Compute upper bound & prune
        if (start_idx >= m_) return;
        const double ub = compute_upper_bound(avail, cur_val, depth);
        const double tol = 1e-8 * (1.0 + std::max(std::abs(ub), std::abs(best_val_)));
        if (ub + tol <= best_val_) {
            ++pruned_bound_;
            return;
        }

        // Iterate over remaining available bids >= start_idx
        const int start_word = start_idx >> 6;
        uint64_t* next_avail = &avail_stack_[static_cast<size_t>(depth + 1) * n_words_];

        for (int w = start_word; w < n_words_; ++w) {
            uint64_t word = avail[w];
            if (w == start_word) {
                const int shift = start_idx & 63;
                if (shift > 0) word &= (~0ULL << shift);
            }
            while (word) {
                const unsigned long bit = ctz64(word);
                word &= word - 1;
                const int j = (w << 6) + static_cast<int>(bit);
                if (j >= m_) break;

                const int b = flat_bidders_[j];
                if (xor_per_bidder_ && bidder_used_[b]) {
                    ++pruned_conflict_;
                    continue;
                }
                const int64_t* drow = &flat_dem_[static_cast<size_t>(j) * n_res_];
                bool fits = true;
                for (int r = 0; r < n_res_; ++r) {
                    if (drow[r] > rem_cap_[r]) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) {
                    ++pruned_conflict_;
                    continue;
                }

                // Select bid j
                for (int r = 0; r < n_res_; ++r) rem_cap_[r] -= drow[r];
                bidder_used_[b] = 1;
                cur_sel_.push_back(j);

                if (use_conflict_pruning_) {
                    const uint64_t* crow = &compat_[static_cast<size_t>(j) * n_words_];
                    int pruned_words = 0;
                    for (int nw = w; nw < n_words_; ++nw) {
                        next_avail[nw] = avail[nw] & crow[nw];
                        if (next_avail[nw] == 0ULL && avail[nw] != 0ULL) ++pruned_words;
                    }
                    for (int nw = 0; nw < w; ++nw) next_avail[nw] = 0ULL;
                    // Also filter out bids exceeding residual capacity (stronger forward checking!)
                    for (int nw = w; nw < n_words_; ++nw) {
                        uint64_t cand = next_avail[nw];
                        uint64_t keep = cand;
                        while (cand) {
                            const unsigned long cbit = ctz64(cand);
                            cand &= cand - 1;
                            const int k = (nw << 6) + static_cast<int>(cbit);
                            if (k >= m_) break;
                            const int64_t* krow = &flat_dem_[static_cast<size_t>(k) * n_res_];
                            for (int r = 0; r < n_res_; ++r) {
                                if (krow[r] > rem_cap_[r]) {
                                    keep &= ~(1ULL << cbit);
                                    ++pruned_conflict_;
                                    break;
                                }
                            }
                        }
                        next_avail[nw] = keep;
                    }
                } else {
                    std::copy(avail, avail + n_words_, next_avail);
                    // Exclude bid j itself
                    next_avail[j >> 6] &= ~(1ULL << (j & 63));
                }

                dfs(j + 1, cur_val + flat_vals_[j], next_avail, depth + 1);

                // Backtrack
                cur_sel_.pop_back();
                bidder_used_[b] = 0;
                for (int r = 0; r < n_res_; ++r) rem_cap_[r] += drow[r];

                if (aborted_) return;
            }
        }
    }

    int n_res_ = 0;
    int n_bidders_ = 0;
    int m_ = 0;
    int n_words_ = 0;
    bool xor_per_bidder_ = true;
    bool use_ordering_ = true;
    bool use_conflict_pruning_ = true;
    int bound_mode_ = 2;
    int64_t max_nodes_ = 5000000;
    double timeout_ms_ = 0.0;

    std::vector<int64_t> caps_;
    std::vector<double> inv_caps_;
    std::vector<BidItem> items_;
    std::vector<double> flat_vals_;
    std::vector<int> flat_bidders_;
    std::vector<int64_t> flat_dem_;
    std::vector<uint64_t> compat_;

    // Mutable DFS & bound state
    std::vector<int64_t> rem_cap_;
    std::vector<uint8_t> bidder_used_;
    std::vector<int> cur_sel_;
    std::vector<int> best_sel_;
    double best_val_ = 0.0;
    double root_ub_ = 0.0;
    int64_t nodes_ = 0;
    int64_t pruned_bound_ = 0;
    int64_t pruned_conflict_ = 0;
    bool aborted_ = false;
    std::chrono::steady_clock::time_point start_time_;

    uint32_t stamp_ = 0;
    std::vector<uint32_t> bidder_stamp_;
    std::vector<double> bidder_max_;
    std::vector<double> bidder_base_;
    std::vector<int> active_bidders_;
    std::vector<std::vector<HullPt>> bidder_pairs_;
    std::vector<HullPt> hull_buf_;
    std::vector<Segment> seg_buf_;
    std::vector<int> item_idx_buf_;
    std::vector<double> dyn_weights_;
    std::vector<uint64_t> avail_stack_;
};

py::dict to_py_dict(const WDPInternalResult& r) {
    py::dict d;
    d["objective"] = r.objective;
    d["upper_bound"] = r.upper_bound;
    d["winners"] = r.winners;
    d["nodes_explored"] = r.nodes_explored;
    d["pruned_by_bound"] = r.pruned_by_bound;
    d["pruned_by_conflict"] = r.pruned_by_conflict;
    d["elapsed_us"] = r.elapsed_us;
    d["optimal"] = r.optimal;
    return d;
}

int infer_n_bidders(const int* bidders, int m) {
    int n = 0;
    for (int i = 0; i < m; ++i) {
        if (bidders[i] + 1 > n) n = bidders[i] + 1;
    }
    return n;
}

py::dict solve_wdp_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> values,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> bidders,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> demands,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> capacities,
    bool xor_per_bidder = true,
    bool use_ordering = true,
    bool use_conflict_pruning = true,
    int bound_mode = 2,
    int64_t max_nodes = 5000000,
    double timeout_ms = 0.0,
    int excluded_bidder = -1,
    py::object allowed_bidders_obj = py::none()
) {
    if (values.ndim() != 1 || bidders.ndim() != 1 || demands.ndim() != 2 || capacities.ndim() != 1) {
        throw std::invalid_argument("Invalid array dimensions for solve_wdp");
    }
    const int m = static_cast<int>(values.shape(0));
    const int n_res = static_cast<int>(capacities.shape(0));
    if (bidders.shape(0) != m || demands.shape(0) != m || demands.shape(1) != n_res) {
        throw std::invalid_argument("Inconsistent array shapes for solve_wdp");
    }

    const int n_bidders = infer_n_bidders(bidders.data(), m);
    std::vector<uint8_t> allowed_vec;
    const bool* allowed_ptr = nullptr;
    if (!allowed_bidders_obj.is_none()) {
        auto arr = py::cast<py::array_t<bool, py::array::c_style | py::array::forcecast>>(
            allowed_bidders_obj
        );
        if (arr.ndim() != 1 || arr.shape(0) < n_bidders) {
            throw std::invalid_argument("allowed_bidders length must be >= n_bidders");
        }
        allowed_ptr = arr.data();
    }

    WDPSolver solver(
        values.data(),
        bidders.data(),
        demands.data(),
        m,
        n_res,
        capacities.data(),
        allowed_ptr,
        n_bidders,
        excluded_bidder,
        xor_per_bidder,
        use_ordering,
        use_conflict_pruning,
        bound_mode,
        max_nodes,
        timeout_ms
    );
    return to_py_dict(solver.solve());
}

py::dict solve_vcg_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> values,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> bidders,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> demands,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> capacities,
    bool xor_per_bidder = true,
    int64_t max_nodes = 5000000,
    double timeout_ms = 0.0
) {
    const auto t0 = std::chrono::steady_clock::now();
    const int m = static_cast<int>(values.shape(0));
    const int n_res = static_cast<int>(capacities.shape(0));
    const int n_bidders = infer_n_bidders(bidders.data(), m);

    WDPSolver full(
        values.data(), bidders.data(), demands.data(), m, n_res, capacities.data(),
        nullptr, n_bidders, -1, xor_per_bidder, true, true, 2, max_nodes, timeout_ms
    );
    WDPInternalResult full_res = full.solve();
    int64_t total_nodes = full_res.nodes_explored;
    bool all_opt = full_res.optimal;

    const double* v_ptr = values.data();
    const int* b_ptr = bidders.data();

    // Group winning values per winning bidder
    std::vector<int> win_bidders;
    std::vector<double> win_vals;
    std::vector<int> b_to_pos(n_bidders, -1);
    for (int idx : full_res.winners) {
        const int b = b_ptr[idx];
        if (b_to_pos[b] == -1) {
            b_to_pos[b] = static_cast<int>(win_bidders.size());
            win_bidders.push_back(b);
            win_vals.push_back(v_ptr[idx]);
        } else {
            win_vals[b_to_pos[b]] += v_ptr[idx];
        }
    }

    std::vector<double> payments(win_bidders.size(), 0.0);
    double revenue = 0.0;
    for (size_t k = 0; k < win_bidders.size(); ++k) {
        const int wb = win_bidders[k];
        WDPSolver loo(
            values.data(), bidders.data(), demands.data(), m, n_res, capacities.data(),
            nullptr, n_bidders, wb, xor_per_bidder, true, true, 2, max_nodes, timeout_ms
        );
        WDPInternalResult loo_res = loo.solve();
        total_nodes += loo_res.nodes_explored;
        all_opt = all_opt && loo_res.optimal;
        const double others_val = full_res.objective - win_vals[k];
        double p = loo_res.objective - others_val;
        if (p < 0.0 && p > -1e-9) p = 0.0;
        if (p > win_vals[k] && p < win_vals[k] + 1e-9) p = win_vals[k];
        payments[k] = std::max(0.0, p);
        revenue += payments[k];
    }

    const auto t1 = std::chrono::steady_clock::now();
    py::dict d;
    d["welfare"] = full_res.objective;
    d["winners"] = full_res.winners;
    d["winning_bidders"] = win_bidders;
    d["winning_values"] = win_vals;
    d["payments"] = payments;
    d["revenue"] = revenue;
    d["nodes_total"] = total_nodes;
    d["elapsed_us"] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    d["all_optimal"] = all_opt;
    return d;
}

py::dict solve_ama_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> values,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> bidders,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> demands,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> capacities,
    py::array_t<double, py::array::c_style | py::array::forcecast> bidder_weights,
    py::array_t<double, py::array::c_style | py::array::forcecast> unit_reserves,
    double empty_boost = 0.0,
    bool xor_per_bidder = true,
    int64_t max_nodes = 5000000,
    double timeout_ms = 0.0
) {
    const auto t0 = std::chrono::steady_clock::now();
    const int m = static_cast<int>(values.shape(0));
    const int n_res = static_cast<int>(capacities.shape(0));
    const int n_bidders = static_cast<int>(bidder_weights.shape(0));

    const double* v_ptr = values.data();
    const int* b_ptr = bidders.data();
    const int64_t* d_ptr = demands.data();
    const double* w_ptr = bidder_weights.data();
    const double* r_ptr = unit_reserves.data();

    // Effective bid score: w_{b_j} * v_j - sum_r tau_r * d_{j,r}
    std::vector<double> eff_vals(m, 0.0);
    for (int j = 0; j < m; ++j) {
        const int b = b_ptr[j];
        if (b < 0 || b >= n_bidders) continue;
        double reserve_cost = 0.0;
        for (int r = 0; r < n_res; ++r) {
            reserve_cost += r_ptr[r] * static_cast<double>(d_ptr[static_cast<size_t>(j) * n_res + r]);
        }
        eff_vals[j] = w_ptr[b] * v_ptr[j] - reserve_cost;
    }

    WDPSolver full(
        eff_vals.data(), bidders.data(), demands.data(), m, n_res, capacities.data(),
        nullptr, n_bidders, -1, xor_per_bidder, true, true, 2, max_nodes, timeout_ms
    );
    WDPInternalResult full_res = full.solve();
    int64_t total_nodes = full_res.nodes_explored;
    bool all_opt = full_res.optimal;

    if (full_res.objective <= empty_boost + kEps || full_res.winners.empty()) {
        const auto t1 = std::chrono::steady_clock::now();
        py::dict d;
        d["welfare"] = 0.0;
        d["total_score"] = empty_boost;
        d["winners"] = std::vector<int>{};
        d["winning_bidders"] = std::vector<int>{};
        d["winning_values"] = std::vector<double>{};
        d["payments"] = std::vector<double>{};
        d["revenue"] = 0.0;
        d["nodes_total"] = total_nodes;
        d["elapsed_us"] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        d["all_optimal"] = all_opt;
        return d;
    }

    std::vector<int> win_bidders;
    std::vector<double> win_true_vals;
    std::vector<int> b_to_pos(n_bidders, -1);
    double true_welfare = 0.0;
    for (int idx : full_res.winners) {
        const int b = b_ptr[idx];
        true_welfare += v_ptr[idx];
        if (b_to_pos[b] == -1) {
            b_to_pos[b] = static_cast<int>(win_bidders.size());
            win_bidders.push_back(b);
            win_true_vals.push_back(v_ptr[idx]);
        } else {
            win_true_vals[b_to_pos[b]] += v_ptr[idx];
        }
    }

    // Exact Roberts / Weighted Clarke pivot payment:
    // p_i = v_i(x*) - (score(x*) - max(empty_boost, score_{-i})) / w_i
    std::vector<double> payments(win_bidders.size(), 0.0);
    double revenue = 0.0;
    for (size_t k = 0; k < win_bidders.size(); ++k) {
        const int wb = win_bidders[k];
        WDPSolver loo(
            eff_vals.data(), bidders.data(), demands.data(), m, n_res, capacities.data(),
            nullptr, n_bidders, wb, xor_per_bidder, true, true, 2, max_nodes, timeout_ms
        );
        WDPInternalResult loo_res = loo.solve();
        total_nodes += loo_res.nodes_explored;
        all_opt = all_opt && loo_res.optimal;
        const double alt_score = std::max(empty_boost, loo_res.objective);
        double p = win_true_vals[k] - (full_res.objective - alt_score) / w_ptr[wb];
        if (p < 0.0 && p > -1e-9) p = 0.0;
        if (p > win_true_vals[k] && p < win_true_vals[k] + 1e-9) p = win_true_vals[k];
        payments[k] = std::max(0.0, p);
        revenue += payments[k];
    }

    const auto t1 = std::chrono::steady_clock::now();
    py::dict d;
    d["welfare"] = true_welfare;
    d["total_score"] = full_res.objective;
    d["winners"] = full_res.winners;
    d["winning_bidders"] = win_bidders;
    d["winning_values"] = win_true_vals;
    d["payments"] = payments;
    d["revenue"] = revenue;
    d["nodes_total"] = total_nodes;
    d["elapsed_us"] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    d["all_optimal"] = all_opt;
    return d;
}

py::dict find_blocking_coalition_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> values,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> bidders,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> demands,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> capacities,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> winner_bidders,
    py::array_t<double, py::array::c_style | py::array::forcecast> winner_values,
    py::array_t<double, py::array::c_style | py::array::forcecast> winner_payments,
    bool xor_per_bidder = true,
    int64_t max_nodes = 5000000
) {
    const int m = static_cast<int>(values.shape(0));
    const int n_res = static_cast<int>(capacities.shape(0));
    const int n_bidders = infer_n_bidders(bidders.data(), m);

    std::vector<double> payoff(n_bidders, 0.0);
    double total_rev = 0.0;
    const int nw = static_cast<int>(winner_bidders.shape(0));
    for (int k = 0; k < nw; ++k) {
        const int wb = winner_bidders.data()[k];
        if (wb >= 0 && wb < n_bidders) {
            payoff[wb] = winner_values.data()[k] - winner_payments.data()[k];
        }
        total_rev += winner_payments.data()[k];
    }

    // Adjusted bid values: v_j - payoff[b_j]
    std::vector<double> adj_vals(m, 0.0);
    for (int j = 0; j < m; ++j) {
        const int b = bidders.data()[j];
        if (b >= 0 && b < n_bidders) {
            adj_vals[j] = values.data()[j] - payoff[b];
        }
    }

    WDPSolver sep(
        adj_vals.data(), bidders.data(), demands.data(), m, n_res, capacities.data(),
        nullptr, n_bidders, -1, xor_per_bidder, true, true, 2, max_nodes, 0.0
    );
    WDPInternalResult sep_res = sep.solve();

    double coal_welfare = 0.0;
    std::vector<int> coal_bidders;
    std::vector<uint8_t> seen(n_bidders, 0);
    for (int idx : sep_res.winners) {
        coal_welfare += values.data()[idx];
        const int b = bidders.data()[idx];
        if (!seen[b]) {
            seen[b] = 1;
            coal_bidders.push_back(b);
        }
    }
    std::sort(coal_bidders.begin(), coal_bidders.end());

    const double max_violation = sep_res.objective - total_rev;
    py::dict d;
    d["max_violation"] = max_violation;
    d["coalition_bidders"] = coal_bidders;
    d["coalition_welfare"] = coal_welfare;
    d["coalition_winners"] = sep_res.winners;
    d["nodes_explored"] = sep_res.nodes_explored;
    d["elapsed_us"] = sep_res.elapsed_us;
    d["optimal"] = sep_res.optimal;
    return d;
}

}  // namespace

PYBIND11_MODULE(_wdp_core, m) {
    m.doc() = "C++17 exact Branch-and-Bound WDP, VCG, Roberts AMA, and Core separation oracle.";
    m.def(
        "solve_wdp", &solve_wdp_py,
        py::arg("values"), py::arg("bidders"), py::arg("demands"), py::arg("capacities"),
        py::arg("xor_per_bidder") = true,
        py::arg("use_ordering") = true,
        py::arg("use_conflict_pruning") = true,
        py::arg("bound_mode") = 2,
        py::arg("max_nodes") = 5000000,
        py::arg("timeout_ms") = 0.0,
        py::arg("excluded_bidder") = -1,
        py::arg("allowed_bidders") = py::none()
    );
    m.def(
        "solve_vcg", &solve_vcg_py,
        py::arg("values"), py::arg("bidders"), py::arg("demands"), py::arg("capacities"),
        py::arg("xor_per_bidder") = true,
        py::arg("max_nodes") = 5000000,
        py::arg("timeout_ms") = 0.0
    );
    m.def(
        "solve_ama", &solve_ama_py,
        py::arg("values"), py::arg("bidders"), py::arg("demands"), py::arg("capacities"),
        py::arg("bidder_weights"), py::arg("unit_reserves"),
        py::arg("empty_boost") = 0.0,
        py::arg("xor_per_bidder") = true,
        py::arg("max_nodes") = 5000000,
        py::arg("timeout_ms") = 0.0
    );
    m.def(
        "find_blocking_coalition", &find_blocking_coalition_py,
        py::arg("values"), py::arg("bidders"), py::arg("demands"), py::arg("capacities"),
        py::arg("winner_bidders"), py::arg("winner_values"), py::arg("winner_payments"),
        py::arg("xor_per_bidder") = true,
        py::arg("max_nodes") = 5000000
    );
}
