// Fixed-time buckets of best-bid/ask state, order-flow imbalance and trade flow.
#pragma once
#include <cstdint>
#include <vector>

#include "flowmaker/data.hpp"

namespace fm {

// Order-flow imbalance contribution of one best-bid/ask update
// (Cont, Kukanov and Stoikov 2014): bid-side size added minus ask-side size added.
inline double ofi_event(const Quote& prev, const Quote& cur) {
    double e = 0.0;
    if (cur.bid >= prev.bid) e += cur.bq;
    if (cur.bid <= prev.bid) e -= prev.bq;
    if (cur.ask <= prev.ask) e -= cur.aq;
    if (cur.ask >= prev.ask) e += prev.aq;
    return e;
}

struct Buckets {
    int32_t bucket_ms = 1000;
    std::vector<int32_t> bid, ask;      // state at the end of the bucket, ticks
    std::vector<float> bq, aq;          // sizes at the end of the bucket
    std::vector<uint8_t> has_state;     // 0 until the first quote of the day
    std::vector<double> ofi;            // sum of ofi_event over updates inside the bucket
    std::vector<double> buy_vol, sell_vol;
    std::vector<int32_t> n_trades, n_quotes;
};

// Bucket i holds events with t in [i*bucket_ms, (i+1)*bucket_ms).
inline Buckets bucketize(const Quote* q, size_t nq, const Trade* tr, size_t nt, int32_t bucket_ms) {
    Buckets b;
    b.bucket_ms = bucket_ms;
    const size_t n = static_cast<size_t>(86400000 / bucket_ms);
    b.bid.assign(n, 0); b.ask.assign(n, 0); b.bq.assign(n, 0.f); b.aq.assign(n, 0.f);
    b.has_state.assign(n, 0); b.ofi.assign(n, 0.0); b.buy_vol.assign(n, 0.0); b.sell_vol.assign(n, 0.0);
    b.n_trades.assign(n, 0); b.n_quotes.assign(n, 0);
    for (size_t i = 0; i < nq; ++i) {
        size_t k = static_cast<size_t>(q[i].t / bucket_ms);
        if (k >= n) continue;
        if (i > 0) b.ofi[k] += ofi_event(q[i - 1], q[i]);
        b.n_quotes[k] += 1;
        b.bid[k] = q[i].bid; b.ask[k] = q[i].ask; b.bq[k] = q[i].bq; b.aq[k] = q[i].aq;
        b.has_state[k] = 1;
    }
    for (size_t k = 1; k < n; ++k) {           // carry the book forward through quiet buckets
        if (!b.has_state[k] && b.has_state[k - 1]) {
            b.bid[k] = b.bid[k - 1]; b.ask[k] = b.ask[k - 1]; b.bq[k] = b.bq[k - 1]; b.aq[k] = b.aq[k - 1];
            b.has_state[k] = 1;
        }
    }
    for (size_t i = 0; i < nt; ++i) {
        size_t k = static_cast<size_t>(tr[i].t / bucket_ms);
        if (k >= n) continue;
        if (tr[i].side > 0) b.buy_vol[k] += tr[i].qty; else b.sell_vol[k] += tr[i].qty;
        b.n_trades[k] += 1;
    }
    return b;
}

}  // namespace fm
