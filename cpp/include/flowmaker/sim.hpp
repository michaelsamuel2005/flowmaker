// Event-driven simulator of a small passive market maker that quotes at the best bid and ask.
//
// Model
//  * Our orders are small enough not to move the market (they are not in the recorded data).
//  * A new order joins the back of the queue: everything displayed at that price is ahead of it.
//  * Trades at our price use up the queue ahead first; a trade at a worse price means the whole
//    level traded, so our order filled in full (price-time priority).
//  * Size that leaves the level without trading is a cancellation. Where those cancellations sat
//    in the queue is unknown, so three rules bound it: all behind us (pessimistic), spread evenly
//    (proportional) or all ahead of us (optimistic).
//  * An order we lose sight of (a better price appears) has an unknown queue ahead; if the price
//    comes back we assume we are at the back again.
//  * Every order, cancel or replace reaches the exchange after a fixed latency. Orders are post-only:
//    one that would cross the spread on arrival is rejected.
//  * Events in the same millisecond are processed trades first, then quotes, then our messages.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

#include "flowmaker/data.hpp"

namespace fm {

enum Strategy : int32_t { SYMMETRIC = 0, INVENTORY = 1, SIGNAL = 2, SIGNAL_INVENTORY = 3 };
enum CancelModel : int32_t { PESSIMISTIC = 0, PROPORTIONAL = 1, OPTIMISTIC = 2 };

struct SimConfig {
    int32_t strategy = SYMMETRIC;
    int32_t latency_ms = 20;
    double lot = 0.01;               // order size, base units
    int32_t max_inv_lots = 10;       // hard inventory limit, both directions
    int32_t inv_skew_lots = 2;       // INVENTORY: beyond this, quote only the side that reduces it
    double theta_ticks = 0.5;        // SIGNAL: pull a side when the predicted move against it exceeds this
    int32_t cancel_model = PROPORTIONAL;
    int32_t start_ms = 600000;       // start quoting at 00:10 UTC (signal warm-up)
    int32_t end_ms = 86340000;       // stop at 23:59 UTC
    int32_t signal_bucket_ms = 1000; // signal[i] uses data up to the end of bucket i
};

struct Fill {
    int32_t t;      // ms since 00:00 UTC
    int32_t side;   // +1 our bid was filled (we bought), -1 our ask was filled (we sold)
    int32_t px;     // ticks
    float qty;      // base units
    double mid;     // market mid (ticks) just before the fill
    double mid_1s, mid_5s, mid_30s;  // market mid 1 s, 5 s and 30 s later
};

struct SimResult {
    std::vector<Fill> fills;
    int64_t n_orders = 0, n_cancels = 0, n_rejects = 0;
    double quoted_ms_bid = 0, quoted_ms_ask = 0;  // time with our order resting at the best
    double cash_ticks = 0;                        // -sum(side * px * qty), ticks * base units
    double inventory = 0;                         // base units
    double final_mid = 0;                         // ticks
    int64_t events = 0;
};

constexpr double INF_Q = std::numeric_limits<double>::infinity();

class Simulator {
public:
    Simulator(const Quote* q, size_t nq, const Trade* t, size_t nt, const SimConfig& c,
              const double* signal = nullptr, size_t nsig = 0)
        : Q_(q), nq_(nq), T_(t), nt_(nt), c_(c), sig_(signal), nsig_(nsig) {}

    SimResult run() {
        size_t qi = 0, ti = 0;
        while (qi < nq_ || ti < nt_) {
            const int32_t tq = qi < nq_ ? Q_[qi].t : std::numeric_limits<int32_t>::max();
            const int32_t tt = ti < nt_ ? T_[ti].t : std::numeric_limits<int32_t>::max();
            const int32_t tev = std::min(tq, tt);
            if (!pending_.empty() && pending_.front().arrive < tev) {
                const Action a = pending_.front();
                pending_.pop_front();
                advance_clock(a.arrive);
                apply(a);
                continue;
            }
            advance_clock(tev);
            if (tt <= tq) on_trade(T_[ti++]); else on_quote(Q_[qi++]);
            ++r_.events;
            decide(tev);
        }
        r_.final_mid = mid();
        add_markouts();
        return r_;
    }

private:
    struct Order { bool live = false; int32_t px = 0; double rem = 0, ahead = 0; };
    struct Action { int32_t arrive; int side; bool want; int32_t px; };
    struct Request { bool want = false; int32_t px = 0; bool valid = false; };

    double mid() const { return 0.5 * (static_cast<double>(bid_) + ask_); }

    void advance_clock(int32_t now) {
        if (have_ && now > clock_) {
            const double dt = now - clock_;
            if (o_[0].live && o_[0].px == bid_ && o_[0].ahead != INF_Q) r_.quoted_ms_bid += dt;
            if (o_[1].live && o_[1].px == ask_ && o_[1].ahead != INF_Q) r_.quoted_ms_ask += dt;
        }
        if (now > clock_) clock_ = now;
    }

    void fill(int s, int32_t t, double qty) {
        Order& o = o_[s];
        qty = std::min(qty, o.rem);
        if (qty <= 0) return;
        const int32_t side = s == 0 ? +1 : -1;
        r_.fills.push_back(Fill{t, side, o.px, static_cast<float>(qty), mid(), 0, 0, 0});
        r_.inventory += side * qty;
        r_.cash_ticks -= side * qty * static_cast<double>(o.px);
        o.rem -= qty;
        if (o.rem <= 1e-12) { o.live = false; req_[s].valid = false; }  // re-quote on the next decision
    }

    void on_trade(const Trade& tr) {
        if (!have_) return;
        if (tr.side < 0 && tr.px == bid_) traded_bid_ += tr.qty;
        if (tr.side > 0 && tr.px == ask_) traded_ask_ += tr.qty;
        if (tr.side < 0 && o_[0].live) {                 // sellers hit the bids
            Order& o = o_[0];
            if (tr.px < o.px) fill(0, tr.t, o.rem);       // level traded through
            else if (tr.px == o.px && o.ahead != INF_Q) {
                double x = tr.qty, take = std::min(x, o.ahead);
                o.ahead -= take; x -= take;
                if (x > 0) fill(0, tr.t, x);
            }
        }
        if (tr.side > 0 && o_[1].live) {                 // buyers lift the offers
            Order& o = o_[1];
            if (tr.px > o.px) fill(1, tr.t, o.rem);
            else if (tr.px == o.px && o.ahead != INF_Q) {
                double x = tr.qty, take = std::min(x, o.ahead);
                o.ahead -= take; x -= take;
                if (x > 0) fill(1, tr.t, x);
            }
        }
    }

    void cancelled(Order& o, double drop, double level_before) {
        if (drop <= 0 || o.ahead == INF_Q) return;
        if (c_.cancel_model == OPTIMISTIC) o.ahead = std::max(0.0, o.ahead - drop);
        else if (c_.cancel_model == PROPORTIONAL && level_before > 0)
            o.ahead = std::max(0.0, o.ahead * (1.0 - std::min(1.0, drop / level_before)));
    }

    // side 0: our bid against the market bid; side 1: our ask against the market ask
    void requeue(int s, int32_t new_px, double new_size, int32_t old_px, double old_size, double traded) {
        Order& o = o_[s];
        if (!o.live) return;
        const bool better = s == 0 ? new_px > o.px : new_px < o.px;   // market now better than us
        const bool worse = s == 0 ? new_px < o.px : new_px > o.px;    // our level emptied
        if (better) { o.ahead = INF_Q; return; }
        if (worse) { o.ahead = 0.0; return; }
        if (o.ahead == INF_Q) { o.ahead = new_size; return; }         // back at the best, assume back of queue
        if (old_px == o.px) {
            const double after_trades = std::max(0.0, old_size - traded);
            cancelled(o, after_trades - new_size, after_trades);
        }
        o.ahead = std::min(o.ahead, new_size);
    }

    void on_quote(const Quote& q) {
        if (have_) {
            requeue(0, q.bid, q.bq, bid_, bq_, traded_bid_);
            requeue(1, q.ask, q.aq, ask_, aq_, traded_ask_);
        }
        bid_ = q.bid; ask_ = q.ask; bq_ = q.bq; aq_ = q.aq;
        traded_bid_ = traded_ask_ = 0.0;
        have_ = true;
    }

    double signal_at(int32_t now) const {
        if (!sig_) return 0.0;
        const int64_t b = static_cast<int64_t>(now) / c_.signal_bucket_ms - 1;   // last completed bucket
        if (b < 0 || static_cast<size_t>(b) >= nsig_) return 0.0;
        const double v = sig_[b];
        return v == v ? v : 0.0;   // NaN -> no view
    }

    void decide(int32_t now) {
        if (!have_) return;
        const bool on = now >= c_.start_ms && now < c_.end_ms;
        const double inv = r_.inventory / c_.lot;
        bool want_bid = on, want_ask = on;
        if (inv >= c_.max_inv_lots - 1e-9) want_bid = false;
        if (inv <= -c_.max_inv_lots + 1e-9) want_ask = false;
        if (c_.strategy == INVENTORY || c_.strategy == SIGNAL_INVENTORY) {
            if (inv > c_.inv_skew_lots + 1e-9) want_bid = false;
            if (inv < -c_.inv_skew_lots - 1e-9) want_ask = false;
        }
        if (c_.strategy == SIGNAL || c_.strategy == SIGNAL_INVENTORY) {
            const double s = signal_at(now);
            if (s < -c_.theta_ticks) want_bid = false;
            if (s > c_.theta_ticks) want_ask = false;
        }
        request(0, want_bid, bid_, now);
        request(1, want_ask, ask_, now);
    }

    void request(int s, bool want, int32_t px, int32_t now) {
        Request& r = req_[s];
        if (r.valid && r.want == want && (!want || r.px == px)) return;
        r = Request{want, px, true};
        pending_.push_back(Action{now + c_.latency_ms, s, want, px});
    }

    void apply(const Action& a) {
        Order& o = o_[a.side];
        if (!a.want) {
            if (o.live) { o.live = false; ++r_.n_cancels; }
            return;
        }
        if (o.live && o.px == a.px) return;   // already there: keep our place in the queue
        if (o.live) { o.live = false; ++r_.n_cancels; }
        if (!have_) return;
        if (a.side == 0 ? a.px >= ask_ : a.px <= bid_) { ++r_.n_rejects; req_[a.side].valid = false; return; }
        o.live = true; o.px = a.px; o.rem = c_.lot; ++r_.n_orders;
        if (a.side == 0) o.ahead = a.px == bid_ ? bq_ : (a.px > bid_ ? 0.0 : INF_Q);
        else o.ahead = a.px == ask_ ? aq_ : (a.px < ask_ ? 0.0 : INF_Q);
    }

    double mid_at(int32_t t) const {   // mid of the last quote at or before t
        size_t lo = 0, hi = nq_;
        while (lo < hi) { size_t m = (lo + hi) / 2; if (Q_[m].t <= t) lo = m + 1; else hi = m; }
        if (lo == 0) return 0.5 * (static_cast<double>(Q_[0].bid) + Q_[0].ask);
        const Quote& x = Q_[lo - 1];
        return 0.5 * (static_cast<double>(x.bid) + x.ask);
    }

    void add_markouts() {
        for (Fill& f : r_.fills) {
            f.mid_1s = mid_at(f.t + 1000);
            f.mid_5s = mid_at(f.t + 5000);
            f.mid_30s = mid_at(f.t + 30000);
        }
    }

    const Quote* Q_; size_t nq_;
    const Trade* T_; size_t nt_;
    SimConfig c_;
    const double* sig_; size_t nsig_;
    SimResult r_;
    Order o_[2];
    Request req_[2];
    std::deque<Action> pending_;
    bool have_ = false;
    int32_t bid_ = 0, ask_ = 0; double bq_ = 0, aq_ = 0;
    double traded_bid_ = 0, traded_ask_ = 0;
    int32_t clock_ = 0;
};

inline SimResult simulate(const Quote* q, size_t nq, const Trade* t, size_t nt, const SimConfig& c,
                          const double* signal = nullptr, size_t nsig = 0) {
    return Simulator(q, nq, t, nt, c, signal, nsig).run();
}

}  // namespace fm
