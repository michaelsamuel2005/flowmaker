// Raw Binance CSV -> compact binary event files, and memory-mapped access to them.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fm {

// One change in the best bid/ask (Binance "bookTicker"), 20 bytes.
struct Quote {
    int32_t t;    // exchange transaction time, ms since 00:00 UTC of the file's day
    int32_t bid;  // best bid price in ticks
    int32_t ask;  // best ask price in ticks
    float bq;     // size at best bid, base units
    float aq;     // size at best ask, base units
};
// One trade (Binance "trades"), 16 bytes.
struct Trade {
    int32_t t;     // ms since 00:00 UTC
    int32_t px;    // price in ticks
    float qty;     // base units
    int32_t side;  // +1 buyer was the taker, -1 seller was the taker
};
static_assert(sizeof(Quote) == 20, "Quote must be 20 bytes");
static_assert(sizeof(Trade) == 16, "Trade must be 16 bytes");

constexpr int64_t E8 = 100000000;

// Parses a non-negative decimal like "61203.30000000" into an integer scaled by 1e8.
// Returns pointer past the number; sets ok=false on malformed input.
inline const char* parse_e8(const char* p, const char* end, int64_t& out, bool& ok) {
    int64_t ip = 0, fp = 0;
    int nd = 0;
    const char* s = p;
    while (p < end && *p >= '0' && *p <= '9') ip = ip * 10 + (*p++ - '0');
    if (p < end && *p == '.') {
        ++p;
        while (p < end && *p >= '0' && *p <= '9') {
            if (nd < 8) { fp = fp * 10 + (*p - '0'); ++nd; }
            else if (*p != '0') ok = false;  // more than 8 significant decimals
            ++p;
        }
    }
    if (p == s) ok = false;
    while (nd < 8) { fp *= 10; ++nd; }
    out = ip * E8 + fp;
    return p;
}

inline const char* parse_i64(const char* p, const char* end, int64_t& out, bool& ok) {
    int64_t v = 0;
    const char* s = p;
    while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
    if (p == s) ok = false;
    out = v;
    return p;
}

inline const char* skip_field(const char* p, const char* end) {
    while (p < end && *p != ',') ++p;
    return p;
}

// Buffered line reader over a FILE*, fast enough for multi-GB CSV streams.
class LineReader {
public:
    explicit LineReader(std::FILE* f, size_t cap = 1 << 24) : f_(f), buf_(cap) {}
    bool next(std::string_view& line) {
        for (;;) {
            const char* b = buf_.data();
            const void* nl = std::memchr(b + pos_, '\n', len_ - pos_);
            if (nl) {
                size_t e = static_cast<const char*>(nl) - b;
                line = std::string_view(b + pos_, e - pos_);
                if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
                pos_ = e + 1;
                return true;
            }
            if (eof_) {
                if (pos_ < len_) { line = std::string_view(b + pos_, len_ - pos_); pos_ = len_; return true; }
                return false;
            }
            std::memmove(buf_.data(), b + pos_, len_ - pos_);
            len_ -= pos_;
            pos_ = 0;
            if (len_ == buf_.size()) buf_.resize(buf_.size() * 2);
            size_t n = std::fread(buf_.data() + len_, 1, buf_.size() - len_, f_);
            if (n == 0) eof_ = true;
            len_ += n;
        }
    }
private:
    std::FILE* f_;
    std::vector<char> buf_;
    size_t pos_ = 0, len_ = 0;
    bool eof_ = false;
};

struct ConvertStats {
    int64_t rows = 0;          // rows written
    int64_t header_rows = 0;   // non-numeric lines skipped
    int64_t bad_rows = 0;      // malformed lines skipped
    int64_t off_tick = 0;      // prices not on the tick grid (rounded)
    int64_t out_of_day = 0;    // timestamps outside the file's UTC day (skipped)
    int64_t time_clamped = 0;  // timestamps earlier than the previous row (set to previous)
    int32_t first_t = -1, last_t = -1;
};

inline int32_t to_ticks(int64_t px_e8, int64_t tick_e8, ConvertStats& st) {
    int64_t q = px_e8 / tick_e8, r = px_e8 % tick_e8;
    if (r != 0) {
        ++st.off_tick;
        if (2 * r >= tick_e8) ++q;
    }
    return static_cast<int32_t>(q);
}

// bookTicker columns: update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time
inline ConvertStats convert_quotes(const std::string& src, const std::string& dst, int64_t tick_e8, int64_t day_start_ms) {
    std::FILE* in = std::fopen(src.c_str(), "rb");
    if (!in) throw std::runtime_error("cannot open " + src);
    std::FILE* out = std::fopen(dst.c_str(), "wb");
    if (!out) { std::fclose(in); throw std::runtime_error("cannot write " + dst); }
    LineReader lr(in);
    std::string_view line;
    ConvertStats st;
    std::vector<Quote> batch;
    batch.reserve(1 << 16);
    int32_t prev_t = 0;
    while (lr.next(line)) {
        if (line.empty()) continue;
        const char* p = line.data();
        const char* e = p + line.size();
        if (*p < '0' || *p > '9') { ++st.header_rows; continue; }
        bool ok = true;
        int64_t uid, bpx, bq, apx, aq, tt;
        p = parse_i64(p, e, uid, ok); if (p < e) ++p;
        p = parse_e8(p, e, bpx, ok); if (p < e) ++p;
        p = parse_e8(p, e, bq, ok); if (p < e) ++p;
        p = parse_e8(p, e, apx, ok); if (p < e) ++p;
        p = parse_e8(p, e, aq, ok); if (p < e) ++p;
        p = parse_i64(p, e, tt, ok);
        if (!ok) { ++st.bad_rows; continue; }
        int64_t rel = tt - day_start_ms;
        if (rel < 0 || rel >= 86400000) { ++st.out_of_day; continue; }
        int32_t t = static_cast<int32_t>(rel);
        if (st.rows > 0 && t < prev_t) { t = prev_t; ++st.time_clamped; }
        Quote q{t, to_ticks(bpx, tick_e8, st), to_ticks(apx, tick_e8, st),
                static_cast<float>(static_cast<double>(bq) / E8), static_cast<float>(static_cast<double>(aq) / E8)};
        batch.push_back(q);
        prev_t = t;
        if (st.first_t < 0) st.first_t = t;
        st.last_t = t;
        ++st.rows;
        if (batch.size() == batch.capacity()) { std::fwrite(batch.data(), sizeof(Quote), batch.size(), out); batch.clear(); }
    }
    std::fwrite(batch.data(), sizeof(Quote), batch.size(), out);
    std::fclose(in);
    if (std::fclose(out) != 0) throw std::runtime_error("write failed: " + dst);
    return st;
}

// trades columns: id,price,qty,quote_qty,time,is_buyer_maker
inline ConvertStats convert_trades(const std::string& src, const std::string& dst, int64_t tick_e8, int64_t day_start_ms) {
    std::FILE* in = std::fopen(src.c_str(), "rb");
    if (!in) throw std::runtime_error("cannot open " + src);
    std::FILE* out = std::fopen(dst.c_str(), "wb");
    if (!out) { std::fclose(in); throw std::runtime_error("cannot write " + dst); }
    LineReader lr(in);
    std::string_view line;
    ConvertStats st;
    std::vector<Trade> batch;
    batch.reserve(1 << 16);
    int32_t prev_t = 0;
    while (lr.next(line)) {
        if (line.empty()) continue;
        const char* p = line.data();
        const char* e = p + line.size();
        if (*p < '0' || *p > '9') { ++st.header_rows; continue; }
        bool ok = true;
        int64_t id, px, qty, qq, tt;
        p = parse_i64(p, e, id, ok); if (p < e) ++p;
        p = parse_e8(p, e, px, ok); if (p < e) ++p;
        p = parse_e8(p, e, qty, ok); if (p < e) ++p;
        p = parse_e8(p, e, qq, ok); if (p < e) ++p;
        p = parse_i64(p, e, tt, ok); if (p < e) ++p;
        if (!ok || p >= e) { ++st.bad_rows; continue; }
        int32_t side;
        if (e - p >= 4 && (p[0] == 't' || p[0] == 'T')) side = -1;       // buyer is maker -> seller took
        else if (e - p >= 5 && (p[0] == 'f' || p[0] == 'F')) side = +1;  // buyer took
        else { ++st.bad_rows; continue; }
        int64_t rel = tt - day_start_ms;
        if (rel < 0 || rel >= 86400000) { ++st.out_of_day; continue; }
        int32_t t = static_cast<int32_t>(rel);
        if (st.rows > 0 && t < prev_t) { t = prev_t; ++st.time_clamped; }
        batch.push_back(Trade{t, to_ticks(px, tick_e8, st), static_cast<float>(static_cast<double>(qty) / E8), side});
        prev_t = t;
        if (st.first_t < 0) st.first_t = t;
        st.last_t = t;
        ++st.rows;
        if (batch.size() == batch.capacity()) { std::fwrite(batch.data(), sizeof(Trade), batch.size(), out); batch.clear(); }
    }
    std::fwrite(batch.data(), sizeof(Trade), batch.size(), out);
    std::fclose(in);
    if (std::fclose(out) != 0) throw std::runtime_error("write failed: " + dst);
    return st;
}

// Read-only memory map of a binary event file.
template <class T>
class Mapped {
public:
    Mapped() = default;
    explicit Mapped(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot open " + path);
        struct stat sb {};
        ::fstat(fd_, &sb);
        bytes_ = static_cast<size_t>(sb.st_size);
        if (bytes_ % sizeof(T) != 0) throw std::runtime_error("size not a multiple of record: " + path);
        if (bytes_ > 0) {
            void* m = ::mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
            ::madvise(m, bytes_, MADV_SEQUENTIAL);
            data_ = static_cast<const T*>(m);
        }
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    Mapped(Mapped&& o) noexcept { swap(o); }
    Mapped& operator=(Mapped&& o) noexcept { swap(o); return *this; }
    ~Mapped() {
        if (data_) ::munmap(const_cast<T*>(data_), bytes_);
        if (fd_ >= 0) ::close(fd_);
    }
    const T* data() const { return data_; }
    size_t size() const { return bytes_ / sizeof(T); }
    const T& operator[](size_t i) const { return data_[i]; }
private:
    void swap(Mapped& o) { std::swap(fd_, o.fd_); std::swap(data_, o.data_); std::swap(bytes_, o.bytes_); }
    int fd_ = -1;
    const T* data_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace fm
