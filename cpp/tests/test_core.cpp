#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <cstdio>
#include <string>
#include <vector>

#include "flowmaker/buckets.hpp"
#include "flowmaker/data.hpp"
#include "flowmaker/sim.hpp"

using namespace fm;

static std::string write_tmp(const char* name, const std::string& text) {
    std::string p = std::string("/tmp/") + name;
    std::FILE* f = std::fopen(p.c_str(), "wb");
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    return p;
}

template <class T>
static std::vector<T> read_bin(const std::string& p) {
    Mapped<T> m(p);
    return std::vector<T>(m.data(), m.data() + m.size());
}

TEST_CASE("fixed-point parsing") {
    int64_t v; bool ok = true;
    const char* s = "61203.30000000";
    parse_e8(s, s + 14, v, ok);
    CHECK(ok); CHECK(v == 6120330000000LL);
    const char* s2 = "0.001";
    parse_e8(s2, s2 + 5, v, ok);
    CHECK(v == 100000);
    const char* s3 = "12";
    parse_e8(s3, s3 + 2, v, ok);
    CHECK(v == 1200000000LL);
    bool ok2 = true;
    const char* s4 = "1.123456789";
    parse_e8(s4, s4 + 11, v, ok2);
    CHECK_FALSE(ok2);
}

TEST_CASE("bookTicker and trades conversion") {
    const int64_t day = 1709251200000LL;  // 2024-03-01 00:00 UTC
    std::string q = write_tmp("fm_q.csv",
        "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
        "1,61203.30000000,2.651,61203.40000000,2.559,1709251200006,1709251200012\n"
        "2,61203.35000000,1.0,61203.40000000,2.0,1709251200009,1709251200020\n"   // off the 0.1 grid
        "3,61203.30000000,1.5,61203.40000000,2.0,1709251200005,1709251200030\n"   // earlier time -> clamped
        "4,61203.30000000,1.5,61203.40000000,2.0,1709337600000,1709337600001\n"); // next day -> skipped
    ConvertStats s = convert_quotes(q, "/tmp/fm_q.bin", 10000000, day);
    CHECK(s.rows == 3); CHECK(s.header_rows == 1); CHECK(s.off_tick == 1);
    CHECK(s.time_clamped == 1); CHECK(s.out_of_day == 1);
    auto Q = read_bin<Quote>("/tmp/fm_q.bin");
    REQUIRE(Q.size() == 3);
    CHECK(Q[0].t == 6); CHECK(Q[0].bid == 612033); CHECK(Q[0].ask == 612034);
    CHECK(Q[0].bq == doctest::Approx(2.651)); CHECK(Q[2].t == 9);

    std::string t = write_tmp("fm_t.csv",
        "id,price,qty,quote_qty,time,is_buyer_maker\n"
        "10,61203.3,0.531,32498.9523,1709251200019,true\n"
        "11,61203.4,0.100,6120.34,1709251200020,false\n");
    ConvertStats st = convert_trades(t, "/tmp/fm_t.bin", 10000000, day);
    CHECK(st.rows == 2);
    auto T = read_bin<Trade>("/tmp/fm_t.bin");
    REQUIRE(T.size() == 2);
    CHECK(T[0].side == -1); CHECK(T[1].side == +1); CHECK(T[0].px == 612033); CHECK(T[1].t == 20);
}

TEST_CASE("order-flow imbalance by bucket") {
    std::vector<Quote> q = {{100, 1000, 1001, 5, 4}, {200, 1000, 1001, 7, 4},
                            {1500, 1001, 1002, 3, 6}, {1700, 1000, 1002, 9, 2}};
    std::vector<Trade> t = {{500, 1001, 1.0f, +1}, {1200, 1001, 0.5f, -1}, {1900, 1000, 2.0f, -1}};
    Buckets b = bucketize(q.data(), q.size(), t.data(), t.size(), 1000);
    CHECK(b.ofi[0] == doctest::Approx(2.0));   // bid size 5 -> 7
    CHECK(b.ofi[1] == doctest::Approx(8.0));   // +7 (both prices up), then +1
    CHECK(b.n_quotes[1] == 2);
    CHECK(b.bq[5] == doctest::Approx(9.0));    // carried forward
    CHECK(b.buy_vol[0] == doctest::Approx(1.0));
    CHECK(b.sell_vol[1] == doctest::Approx(2.5));
}

static SimConfig cfg(int strategy = SYMMETRIC, int latency = 1) {
    SimConfig c;
    c.strategy = strategy; c.latency_ms = latency; c.lot = 1.0; c.max_inv_lots = 100;
    c.start_ms = 0; c.end_ms = 86400000;
    return c;
}

TEST_CASE("queue ahead is used up before we fill") {
    std::vector<Quote> q = {{0, 100, 101, 5, 5}, {30, 100, 101, 5, 5}};
    std::vector<Trade> t = {{10, 100, 3.0f, -1}, {20, 100, 3.0f, -1}};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg());
    REQUIRE(r.fills.size() == 1);
    CHECK(r.fills[0].t == 20); CHECK(r.fills[0].side == +1); CHECK(r.fills[0].px == 100);
    CHECK(r.fills[0].qty == doctest::Approx(1.0)); CHECK(r.fills[0].mid == doctest::Approx(100.5));
    CHECK(r.inventory == doctest::Approx(1.0)); CHECK(r.cash_ticks == doctest::Approx(-100.0));
}

TEST_CASE("a trade through our price fills us in full") {
    std::vector<Quote> q = {{0, 100, 101, 50, 50}};
    std::vector<Trade> t = {{10, 99, 0.2f, -1}};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg());
    REQUIRE(r.fills.size() == 1);
    CHECK(r.fills[0].px == 100); CHECK(r.fills[0].qty == doctest::Approx(1.0));
}

TEST_CASE("cancellation rules bound the queue position") {
    // We join behind 2; 8 more join behind us (level 10); then the level drops to 6 with no trades.
    // Afterwards a 1.5 sell at our price arrives.
    std::vector<Quote> q = {{0, 100, 101, 2, 5}, {10, 100, 101, 10, 5}, {20, 100, 101, 6, 5}};
    std::vector<Trade> t = {{30, 100, 1.5f, -1}};
    double filled[3];
    for (int m = 0; m < 3; ++m) {
        SimConfig c = cfg(); c.cancel_model = m; c.lot = 1.0;
        SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), c);
        filled[m] = r.fills.empty() ? 0.0 : r.fills[0].qty;
    }
    CHECK(filled[PESSIMISTIC] == doctest::Approx(0.0));   // still 2 ahead
    CHECK(filled[PROPORTIONAL] == doctest::Approx(0.3));  // ahead 2*(1-4/10)=1.2 -> 0.3 left for us
    CHECK(filled[OPTIMISTIC] == doctest::Approx(1.0));    // all 4 cancels were ahead -> 0 ahead
}

TEST_CASE("latency: trades before our order arrives cannot fill it") {
    std::vector<Quote> q = {{0, 100, 101, 0.5f, 5}};
    std::vector<Trade> t = {{20, 99, 1.0f, -1}, {80, 99, 1.0f, -1}};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg(SYMMETRIC, 50));
    REQUIRE(r.fills.size() == 1);
    CHECK(r.fills[0].t == 80);
}

TEST_CASE("post-only order that would cross on arrival is rejected") {
    // bid sent at 100 at t=0; by its arrival (t=10) the ask has dropped to 100, so it would cross
    std::vector<Quote> q = {{0, 100, 101, 5, 5}, {5, 99, 100, 5, 5}, {50, 99, 100, 5, 5}};
    std::vector<Trade> t = {};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg(SYMMETRIC, 10));
    CHECK(r.n_rejects == 1);
    CHECK(r.fills.empty());
}

TEST_CASE("inventory limit stops further buying") {
    std::vector<Quote> q = {{0, 100, 101, 0, 50}, {100, 100, 101, 0, 50}};
    std::vector<Trade> t = {{10, 99, 1.0f, -1}, {50, 99, 1.0f, -1}, {90, 99, 1.0f, -1}};
    SimConfig c = cfg(); c.max_inv_lots = 1;
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), c);
    CHECK(r.fills.size() == 1);
    CHECK(r.inventory == doctest::Approx(1.0));
}

TEST_CASE("an order behind a better price only fills when the price trades through it") {
    // Our bid reaches the book at 100 at t=3. At t=5 a better bid (101) appears, so our queue is
    // unknown; the move to 101 is only sent at t=5 and arrives at t=8. A print at our price (t=6)
    // cannot fill us, a print through our price (t=7) does.
    std::vector<Quote> q = {{0, 100, 102, 5, 5}, {5, 101, 102, 5, 5}, {50, 101, 102, 5, 5}};
    std::vector<Trade> t = {{6, 100, 100.0f, -1}, {7, 99, 1.0f, -1}};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg(SYMMETRIC, 3));
    REQUIRE(r.fills.size() >= 1);
    CHECK(r.fills[0].t == 7);
    CHECK(r.fills[0].px == 100);
}

TEST_CASE("signal-aware quoting pulls the bid ahead of a predicted fall") {
    std::vector<Quote> q = {{0, 100, 101, 0, 50}, {1500, 100, 101, 0, 50}};
    std::vector<Trade> t = {{1600, 99, 1.0f, -1}};
    std::vector<double> sig = {-5.0, -5.0, -5.0};   // predicted move, ticks
    SimConfig c = cfg(SIGNAL); c.theta_ticks = 0.5;
    SimResult with = simulate(q.data(), q.size(), t.data(), t.size(), c, sig.data(), sig.size());
    SimResult without = simulate(q.data(), q.size(), t.data(), t.size(), cfg(SYMMETRIC));
    CHECK(with.fills.empty());
    CHECK(without.fills.size() == 1);
}

TEST_CASE("markouts read the mid 1 s, 5 s and 30 s after the fill") {
    std::vector<Quote> q = {{0, 100, 101, 0, 5}, {1500, 98, 99, 5, 5}, {6000, 96, 97, 5, 5}, {40000, 90, 91, 5, 5}};
    std::vector<Trade> t = {{10, 99, 1.0f, -1}};
    SimResult r = simulate(q.data(), q.size(), t.data(), t.size(), cfg());
    REQUIRE(r.fills.size() >= 1);
    CHECK(r.fills[0].mid_1s == doctest::Approx(100.5));
    CHECK(r.fills[0].mid_5s == doctest::Approx(98.5));
    CHECK(r.fills[0].mid_30s == doctest::Approx(96.5));
}
