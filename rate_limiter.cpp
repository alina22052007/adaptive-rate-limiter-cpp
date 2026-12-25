#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Case Study No. 103: Adaptive Rate Limiter Simulation (C++17)
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -pedantic rate_limiter.cpp -o rate_limiter

enum class Decision { ACCEPT, REJECT, INVALID };
struct Request { long long time_ms; std::string client_id; };
struct Stats { long long total = 0, accepted = 0, rejected = 0, invalid = 0, ops = 0; std::size_t peak = 0; };

inline const char* to_str(Decision d) {
    return d == Decision::ACCEPT ? "ACCEPT" : (d == Decision::REJECT ? "REJECT" : "INVALID");
}

class RateLimiter {
protected:
    bool has_last_ = false;
    long long last_time_ = 0;
    Stats stats_;

    bool check_valid(const Request& r) {
        stats_.total++;
        if (r.client_id.empty() || r.time_ms < 0 || (has_last_ && r.time_ms < last_time_)) {
            stats_.invalid++;
            return false;
        }
        has_last_ = true;
        last_time_ = r.time_ms;
        return true;
    }

    Decision accept(std::size_t stored) {
        stats_.accepted++;
        stats_.peak = std::max(stats_.peak, stored);
        return Decision::ACCEPT;
    }

    Decision reject() {
        stats_.rejected++;
        return Decision::REJECT;
    }

    std::size_t pop_expired(std::queue<long long>& q, long long cutoff) {
        std::size_t n = 0;
        while (!q.empty() && q.front() <= cutoff) { q.pop(); n++; stats_.ops++; }
        return n;
    }

public:
    virtual ~RateLimiter() = default;
    virtual const char* name() const = 0;
    virtual Decision process(const Request& r) = 0;
    virtual std::size_t clients() const = 0;
    virtual std::size_t memory_bytes() const = 0;
    virtual void reset() { has_last_ = false; last_time_ = 0; stats_ = {}; }
    Stats stats() const { return stats_; }
};

// 1. Baseline / Oracle: keeps every accepted timestamp in a vector and rescans
class BruteForceSlidingLog : public RateLimiter {
    int limit_;
    long long window_;
    std::unordered_map<std::string, std::vector<long long>> logs_;
public:
    BruteForceSlidingLog(int limit, long long win) : limit_(limit), window_(win) {
        if (limit_ < 1 || window_ < 1) throw std::invalid_argument("limit and window must be >= 1");
    }
    const char* name() const override { return "BruteForceSlidingLog"; }
    std::size_t clients() const override { return logs_.size(); }
    void reset() override { RateLimiter::reset(); logs_.clear(); }

    Decision process(const Request& r) override {
        if (!check_valid(r)) return Decision::INVALID;
        auto& log = logs_[r.client_id];
        stats_.ops++;
        int count = 0;
        for (long long ts : log) { stats_.ops++; if (ts > r.time_ms - window_) count++; }
        if (count >= limit_) return reject();
        log.push_back(r.time_ms);
        return accept(static_cast<std::size_t>(stats_.accepted + 1));
    }

    std::size_t memory_bytes() const override {
        std::size_t b = sizeof(*this);
        for (auto& kv : logs_) b += 32 + kv.first.capacity() + sizeof(kv.second) + kv.second.capacity() * 8;
        return b;
    }
};

// 2. Fixed Window Counter: fast O(1) space, allows boundary bursts across edges
class FixedWindowLimiter : public RateLimiter {
    struct Win { long long id = -1; int count = 0; };
    int limit_;
    long long window_;
    std::unordered_map<std::string, Win> map_;
public:
    FixedWindowLimiter(int limit, long long win) : limit_(limit), window_(win) {
        if (limit_ < 1 || window_ < 1) throw std::invalid_argument("limit and window must be >= 1");
    }
    const char* name() const override { return "FixedWindowCounter"; }
    std::size_t clients() const override { return map_.size(); }
    void reset() override { RateLimiter::reset(); map_.clear(); }

    Decision process(const Request& r) override {
        if (!check_valid(r)) return Decision::INVALID;
        long long wid = r.time_ms / window_;
        auto& w = map_[r.client_id];
        stats_.ops++;
        stats_.peak = std::max(stats_.peak, map_.size());
        if (w.id != wid) { w = {wid, 0}; stats_.ops++; }
        if (w.count >= limit_) return reject();
        w.count++;
        return accept(map_.size());
    }

    std::size_t memory_bytes() const override {
        std::size_t b = sizeof(*this);
        for (auto& kv : map_) b += 32 + kv.first.capacity() + sizeof(Win);
        return b;
    }
};

// 3. Primary Algorithm: Sliding-Window Log (Hash Map + FIFO Queue)
class SlidingWindowLogLimiter : public RateLimiter {
    int limit_;
    long long window_;
    std::unordered_map<std::string, std::queue<long long>> queues_;
    std::size_t stored_ = 0;
public:
    SlidingWindowLogLimiter(int limit, long long win) : limit_(limit), window_(win) {
        if (limit_ < 1 || window_ < 1) throw std::invalid_argument("limit and window must be >= 1");
    }
    const char* name() const override { return "SlidingWindowLog"; }
    std::size_t clients() const override { return queues_.size(); }
    void reset() override { RateLimiter::reset(); queues_.clear(); stored_ = 0; }

    Decision process(const Request& r) override {
        if (!check_valid(r)) return Decision::INVALID;
        auto& q = queues_[r.client_id];
        stats_.ops++;
        stored_ -= pop_expired(q, r.time_ms - window_);
        if (q.size() >= static_cast<std::size_t>(limit_)) return reject();
        q.push(r.time_ms);
        stored_++;
        stats_.ops++;
        return accept(stored_);
    }

    std::size_t memory_bytes() const override {
        std::size_t b = sizeof(*this);
        for (auto& kv : queues_) b += 32 + kv.first.capacity() + sizeof(kv.second) + kv.second.size() * 8;
        return b;
    }
};

// 4. Alternative / Optimized: Token Bucket (O(1) time & O(1) space per client)
class TokenBucketLimiter : public RateLimiter {
    struct Bucket { double tokens = 0.0; long long last_t = 0; bool init = false; };
    int cap_;
    double rate_;
    std::unordered_map<std::string, Bucket> map_;
public:
    TokenBucketLimiter(int cap, double rate_per_ms) : cap_(cap), rate_(rate_per_ms) {
        if (cap_ < 1 || rate_ <= 0.0) throw std::invalid_argument("capacity >= 1 and rate > 0 required");
    }
    const char* name() const override { return "TokenBucket"; }
    std::size_t clients() const override { return map_.size(); }
    void reset() override { RateLimiter::reset(); map_.clear(); }

    Decision process(const Request& r) override {
        if (!check_valid(r)) return Decision::INVALID;
        auto& b = map_[r.client_id];
        stats_.ops += 2;
        stats_.peak = std::max(stats_.peak, map_.size());
        if (!b.init) b = {static_cast<double>(cap_), r.time_ms, true};
        else {
            b.tokens = std::min(static_cast<double>(cap_), b.tokens + (r.time_ms - b.last_t) * rate_);
            b.last_t = r.time_ms;
        }
        if (b.tokens + 1e-12 < 1.0) return reject();  // 1e-12 avoids float rounding rejects
        b.tokens = std::max(0.0, b.tokens - 1.0);
        return accept(map_.size());
    }

    std::size_t memory_bytes() const override {
        std::size_t b = sizeof(*this);
        for (auto& kv : map_) b += 32 + kv.first.capacity() + sizeof(Bucket);
        return b;
    }
};

// 5. Adaptive Policy: tightens per-client cap when global load crosses threshold
class AdaptiveSlidingLimiter : public RateLimiter {
    int base_, adapt_, thresh_, eff_;
    long long window_;
    std::queue<long long> global_q_;
    std::unordered_map<std::string, std::queue<long long>> queues_;
    std::size_t stored_ = 0;
public:
    AdaptiveSlidingLimiter(int base, int adapted, int global_thresh, long long win)
        : base_(base), adapt_(adapted), thresh_(global_thresh), eff_(base), window_(win) {
        if (base_ < 1 || adapt_ < 1 || adapt_ > base_ || thresh_ < 1 || window_ < 1)
            throw std::invalid_argument("invalid adaptive parameters");
    }
    const char* name() const override { return "AdaptiveSlidingWindow"; }
    std::size_t clients() const override { return queues_.size(); }
    int effective_limit() const { return eff_; }
    void reset() override { RateLimiter::reset(); global_q_ = {}; queues_.clear(); stored_ = 0; eff_ = base_; }

    Decision process(const Request& r) override {
        if (!check_valid(r)) return Decision::INVALID;
        long long cutoff = r.time_ms - window_;
        pop_expired(global_q_, cutoff);
        eff_ = (static_cast<int>(global_q_.size()) >= thresh_) ? adapt_ : base_;

        auto& q = queues_[r.client_id];
        stats_.ops++;
        stored_ -= pop_expired(q, cutoff);
        if (q.size() >= static_cast<std::size_t>(eff_)) return reject();

        q.push(r.time_ms);
        global_q_.push(r.time_ms);
        stored_++;
        stats_.ops += 2;
        return accept(stored_ + global_q_.size());
    }

    std::size_t memory_bytes() const override {
        std::size_t b = sizeof(*this) + global_q_.size() * 8;
        for (auto& kv : queues_) b += 32 + kv.first.capacity() + sizeof(kv.second) + kv.second.size() * 8;
        return b;
    }
};

// ---------------- Factory, Built-In Tests, Benchmarks & CLI ----------------

static std::unique_ptr<RateLimiter> make_limiter(const std::string& p, int l, long long w, int b, int a, int g) {
    if (p == "baseline" || p == "BruteForceSlidingLog") return std::make_unique<BruteForceSlidingLog>(l, w);
    if (p == "fixed"    || p == "FixedWindowCounter")   return std::make_unique<FixedWindowLimiter>(l, w);
    if (p == "sliding"  || p == "SlidingWindowLog")     return std::make_unique<SlidingWindowLogLimiter>(l, w);
    if (p == "token"    || p == "TokenBucket")          return std::make_unique<TokenBucketLimiter>(b, static_cast<double>(l) / w);
    if (p == "adaptive" || p == "AdaptiveSlidingWindow")return std::make_unique<AdaptiveSlidingLimiter>(l, a, g, w);
    return nullptr;
}

#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL line " << __LINE__ << ": " #c "\n"; std::exit(1); } } while (0)

static int run_tests() {
    // 1. Hand-worked example & 2. Boundary burst discrepancy
    SlidingWindowLogLimiter sw1(3, 10); BruteForceSlidingLog bf1(3, 10);
    std::vector<Request> t1 = {{0,"a"},{1,"a"},{2,"a"},{9,"a"},{10,"a"},{10,"a"}};
    Decision e1[] = {Decision::ACCEPT,Decision::ACCEPT,Decision::ACCEPT,Decision::REJECT,Decision::ACCEPT,Decision::REJECT};
    for (std::size_t i = 0; i < 6; ++i) CHECK(sw1.process(t1[i]) == e1[i] && bf1.process(t1[i]) == e1[i]);
    std::cout << "[PASS] Test 1: Hand-worked sliding window example\n";

    FixedWindowLimiter fw2(3, 10); SlidingWindowLogLimiter sw2(3, 10); BruteForceSlidingLog bf2(3, 10);
    int fw_ok = 0, sw_ok = 0;
    for (auto& r : std::vector<Request>{{8,"u1"},{9,"u1"},{9,"u1"},{10,"u1"},{10,"u1"},{11,"u1"}}) {
        if (fw2.process(r) == Decision::ACCEPT) fw_ok++;
        Decision d = sw2.process(r); CHECK(d == bf2.process(r));
        if (d == Decision::ACCEPT) sw_ok++;
    }
    CHECK(fw_ok == 6 && sw_ok == 3);
    std::cout << "[PASS] Test 2: Fixed vs Sliding boundary burst discrepancy\n";

    // 3. Token Bucket idle cap + IEEE-754 float check & 4. Client isolation
    TokenBucketLimiter tb(3, 0.1), tb_fp(1, 1.0 / 49.0);
    for (int i = 0; i < 3; ++i) CHECK(tb.process({0,"b"}) == Decision::ACCEPT);
    CHECK(tb.process({0,"b"}) == Decision::REJECT && tb.process({10,"b"}) == Decision::ACCEPT);
    for (int i = 0; i < 3; ++i) CHECK(tb.process({1000010,"b"}) == Decision::ACCEPT);
    CHECK(tb.process({1000010,"b"}) == Decision::REJECT);
    CHECK(tb_fp.process({0,"p"}) == Decision::ACCEPT && tb_fp.process({48,"p"}) == Decision::REJECT && tb_fp.process({49,"p"}) == Decision::ACCEPT);
    std::cout << "[PASS] Test 3: Token Bucket idle gap, capacity cap & float precision\n";

    SlidingWindowLogLimiter sw4(2, 100);
    CHECK(sw4.process({10,"c1"}) == Decision::ACCEPT && sw4.process({20,"c1"}) == Decision::ACCEPT && sw4.process({30,"c1"}) == Decision::REJECT);
    CHECK(sw4.process({30,"c2"}) == Decision::ACCEPT && sw4.process({35,"c2"}) == Decision::ACCEPT && sw4.process({40,"c2"}) == Decision::REJECT);
    std::cout << "[PASS] Test 4: Multi-client isolation\n";

    // 5. Adaptive overload/recovery & 6. Invalid inputs
    AdaptiveSlidingLimiter ad(4, 1, 6, 100);
    for (int i = 0; i < 3; ++i) CHECK(ad.process({10+i,"c1"}) == Decision::ACCEPT);
    for (int i = 0; i < 3; ++i) CHECK(ad.process({15+i,"c2"}) == Decision::ACCEPT);
    CHECK(ad.process({20,"c3"}) == Decision::ACCEPT && ad.effective_limit() == 1 && ad.process({21,"c3"}) == Decision::REJECT);
    CHECK(ad.process({200,"c3"}) == Decision::ACCEPT && ad.effective_limit() == 4 && ad.process({201,"c3"}) == Decision::ACCEPT);
    std::cout << "[PASS] Test 5: Adaptive overload tightening & recovery\n";

    SlidingWindowLogLimiter sw6(3, 100);
    CHECK(sw6.process({-5,"u"}) == Decision::INVALID && sw6.process({10,""}) == Decision::INVALID);
    CHECK(sw6.process({50,"u"}) == Decision::ACCEPT && sw6.process({40,"u"}) == Decision::INVALID);
    bool threw = false; try { SlidingWindowLogLimiter bad(0, 100); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw && sw6.stats().invalid == 3);
    std::cout << "[PASS] Test 6: Adversarial & invalid input rules\n";

    // 7. 5,000-request differential oracle & 8. Normal trace
    std::mt19937_64 rng(2026); std::uniform_int_distribution<int> cd(0, 19), dt(0, 15);
    BruteForceSlidingLog oracle(7, 100); SlidingWindowLogLimiter fast(7, 100);
    long long t = 0;
    for (int i = 0; i < 5000; ++i) {
        t += (i % 137 == 0) ? 250 : dt(rng);
        Request r{t, "cl_" + std::to_string(cd(rng))};
        CHECK(oracle.process(r) == fast.process(r));
    }
    std::cout << "[PASS] Test 7: 5,000-request differential oracle check\n";

    SlidingWindowLogLimiter sw8(3, 10);
    std::vector<std::pair<Request, Decision>> t8 = {
        {{0,"alice"},Decision::ACCEPT}, {{2,"alice"},Decision::ACCEPT}, {{4,"bob"},Decision::ACCEPT},
        {{5,"alice"},Decision::ACCEPT}, {{8,"alice"},Decision::REJECT}, {{9,"bob"},Decision::ACCEPT},
        {{10,"alice"},Decision::ACCEPT}, {{15,"bob"},Decision::ACCEPT}, {{20,"alice"},Decision::ACCEPT}
    };
    for (auto& c : t8) CHECK(sw8.process(c.first) == c.second);
    std::cout << "[PASS] Test 8: Reproducible normal/boundary/adversarial trace checks\n\nAll 8 test suites PASSED.\n";
    return 0;
}

static double bench_once(RateLimiter& lim, const std::vector<Request>& trace) {
    lim.reset();
    auto t0 = std::chrono::steady_clock::now();
    for (const auto& r : trace) lim.process(r);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static int run_benchmarks() {
    std::vector<std::string> pols = {"BruteForceSlidingLog","FixedWindowCounter","SlidingWindowLog","TokenBucket","AdaptiveSlidingWindow"};
    std::cout << "=== Scaling Benchmark (50 clients, limit=10, window=1000ms, 5 runs) ===\n"
              << std::left << std::setw(9) << "N" << std::setw(23) << "Policy" << std::right << std::setw(10) << "Mean(ms)"
              << std::setw(10) << "ns/req" << std::setw(13) << "Ops" << std::setw(11) << "PeakItems" << std::setw(10) << "Mem(KB)" << "  Oracle\n";

    for (std::size_t n : {1000, 5000, 10000, 25000, 50000, 100000, 200000}) {
        std::mt19937_64 rng(42 + n); std::uniform_int_distribution<int> cd(0, 49), sd(0, 5), bt(0, 99);
        std::vector<Request> trace; trace.reserve(n);
        for (long long t = 0, i = 0; i < static_cast<long long>(n); ++i) {
            int m = bt(rng); if (m >= 15 && m != 99) t += sd(rng); else if (m == 99) t += 1500;
            trace.push_back({t, "client_" + std::to_string(cd(rng))});
        }
        std::vector<Decision> oracle_dec;
        bool chk = (n <= 50000);
        if (chk) { BruteForceSlidingLog o(10, 1000); for (auto& r : trace) oracle_dec.push_back(o.process(r)); }
        for (const auto& pol : pols) {
            auto lim = make_limiter(pol, 10, 1000, 10, 5, 100);
            double ms = 0; for (int r = 0; r < 5; ++r) ms += bench_once(*lim, trace); ms /= 5.0;
            bool ok = true;
            if (chk && pol == "SlidingWindowLog") {
                lim->reset();
                for (std::size_t i = 0; i < n; ++i) if (lim->process(trace[i]) != oracle_dec[i]) ok = false;
            }
            const char* st = pol == "BruteForceSlidingLog" ? "ORACLE" : (chk && pol == "SlidingWindowLog" ? (ok ? "PASS" : "FAIL") : "NA");
            std::cout << std::left << std::setw(9) << n << std::setw(23) << pol << std::right << std::fixed
                      << std::setw(10) << std::setprecision(3) << ms << std::setw(10) << std::setprecision(1) << (ms * 1e6 / n)
                      << std::setw(13) << lim->stats().ops << std::setw(11) << lim->stats().peak
                      << std::setw(10) << std::setprecision(2) << (lim->memory_bytes() / 1024.0) << "  " << st << "\n";
        }
    }

    std::vector<Request> scen;
    for (long long t = 0; t < 5000; t += 50) scen.push_back({t, "user_" + std::to_string((t / 50) % 10)});
    for (int k = 0; k < 5; ++k) scen.push_back({5995 + k, "user_0"});
    for (int k = 0; k < 5; ++k) scen.push_back({6000 + k, "user_0"});
    for (long long t = 7000; t < 11000; t += 2) scen.push_back({t, "user_" + std::to_string(((t - 7000) / 2) % 20)});
    for (long long t = 13000; t < 16000; t += 100) scen.push_back({t, "user_" + std::to_string((t / 100) % 5)});

    std::cout << "\n=== Identical Scenario Trace (N=" << scen.size() << ", limit=5, window=1000ms) ===\n";
    for (const auto& pol : pols) {
        auto lim = make_limiter(pol, 5, 1000, 5, 2, 50);
        double ms = 0; for (int r = 0; r < 5; ++r) ms += bench_once(*lim, scen);
        std::cout << std::left << std::setw(23) << pol << " accepted=" << std::setw(4) << lim->stats().accepted
                  << " ns/req=" << std::fixed << std::setprecision(2) << std::setw(6) << (ms / 5.0 * 1e6 / scen.size())
                  << " mem=" << (lim->memory_bytes() / 1024.0) << " KB\n";
    }

    std::vector<Request> mem_trace(100000);
    for (std::size_t i = 0; i < 100000; ++i) mem_trace[i] = {static_cast<long long>(i / 150), "heavy_" + std::to_string(i % 150)};
    std::cout << "\n=== High-Limit Memory Stress (N=100000, L=2000, 150 clients) ===\n";
    for (const auto& pol : {"FixedWindowCounter", "SlidingWindowLog", "TokenBucket"}) {
        auto lim = make_limiter(pol, 2000, 1000, 2000, 1000, 10000);
        double ms = bench_once(*lim, mem_trace);
        std::cout << std::left << std::setw(23) << pol << " time=" << std::fixed << std::setprecision(3) << ms << " ms"
                  << " peak_items=" << std::setw(7) << lim->stats().peak << " mem=" << std::setprecision(2) << (lim->memory_bytes() / 1024.0) << " KB\n";
    }

    std::vector<Request> small_trace(200);
    for (int i = 0; i < 200; ++i) small_trace[i] = {i * 10LL, "c" + std::to_string(i % 50)};
    std::cout << "\n=== Small-Trace Baseline-Favorable Case (N=200, 50 clients) ===\n";
    for (const auto& pol : {"BruteForceSlidingLog", "SlidingWindowLog"}) {
        auto lim = make_limiter(pol, 5, 1000, 5, 2, 50);
        double ms = 0; for (int b = 0; b < 2000; ++b) ms += bench_once(*lim, small_trace);
        std::cout << std::left << std::setw(23) << pol << " ns/req=" << std::fixed << std::setprecision(2)
                  << (ms / 2000.0 * 1e6 / small_trace.size()) << " mem=" << (lim->memory_bytes() / 1024.0) << " KB\n";
    }
    return 0;
}

static bool parse_ll(const std::string& s, long long& out) {
    if (s.empty()) return false;
    try { std::size_t p = 0; long long v = std::stoll(s, &p); if (p != s.size()) return false; out = v; return true; }
    catch (...) { return false; }
}
static bool parse_int(const std::string& s, int& out) {
    long long v = 0; if (!parse_ll(s, v) || v < -2147483648LL || v > 2147483647LL) return false;
    out = static_cast<int>(v); return true;
}

int main(int argc, char* argv[]) {
    if (argc == 1) {
        std::cout << "=== Running Built-In Test Suite ===\n";
        run_tests();
        std::cout << "\n=== Quick Boundary Demo (limit=3, window=10ms, t=8,9,9,10,10,11) ===\n";
        FixedWindowLimiter fw(3, 10); SlidingWindowLogLimiter sw(3, 10);
        for (auto& r : std::vector<Request>{{8,"u1"},{9,"u1"},{9,"u1"},{10,"u1"},{10,"u1"},{11,"u1"}})
            std::cout << "t=" << std::setw(2) << r.time_ms << " " << r.client_id
                      << " | Fixed=" << std::setw(6) << to_str(fw.process(r))
                      << " | Sliding=" << to_str(sw.process(r)) << "\n";
        return 0;
    }

    std::string policy = "sliding", input_path;
    int limit = 5, burst = -1, adapted = -1, threshold = -1;
    long long window_ms = 1000;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--test") return run_tests();
        if (a == "--bench") return run_benchmarks();
        if (a == "--quiet") { quiet = true; continue; }
        if (a == "--help") { std::cout << "Usage: " << argv[0] << " [--test | --bench | --policy baseline|fixed|sliding|token|adaptive --limit L --window W --burst B --adapted A --threshold G --input file --quiet]\n"; return 0; }
        if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; return 1; }
        std::string v = argv[++i];
        if      (a == "--policy")    policy = v;
        else if (a == "--input")     input_path = v;
        else if (a == "--limit"     && !parse_int(v, limit))     { std::cerr << "Invalid --limit\n"; return 1; }
        else if (a == "--window"    && !parse_ll(v, window_ms))  { std::cerr << "Invalid --window\n"; return 1; }
        else if (a == "--burst"     && !parse_int(v, burst))     { std::cerr << "Invalid --burst\n"; return 1; }
        else if (a == "--adapted"   && !parse_int(v, adapted))   { std::cerr << "Invalid --adapted\n"; return 1; }
        else if (a == "--threshold" && !parse_int(v, threshold)) { std::cerr << "Invalid --threshold\n"; return 1; }
        else if (a != "--limit" && a != "--window" && a != "--burst" && a != "--adapted" && a != "--threshold") { std::cerr << "Unknown option: " << a << "\n"; return 1; }
    }

    if (burst < 0) burst = limit;
    if (adapted < 0) adapted = std::max(1, limit / 2);
    if (threshold < 0) threshold = limit * 3;

    std::unique_ptr<RateLimiter> limiter;
    try {
        limiter = make_limiter(policy, limit, window_ms, burst, adapted, threshold);
        if (!limiter) { std::cerr << "Invalid policy: " << policy << "\n"; return 1; }
    } catch (const std::exception& ex) { std::cerr << "Error: " << ex.what() << "\n"; return 1; }

    std::ifstream fin; std::istream* in = &std::cin;
    if (!input_path.empty()) { fin.open(input_path); if (!fin) { std::cerr << "Failed to open: " << input_path << "\n"; return 1; } in = &fin; }

    std::string line; long long malformed = 0;
    while (std::getline(*in, line)) {
        auto pos = line.find_first_not_of(" \t\r");
        if (pos == std::string::npos || line[pos] == '#') continue;
        std::istringstream iss(line); std::string ts_tok, cid, extra; long long ts = 0;
        if (!(iss >> ts_tok >> cid) || (iss >> extra) || !parse_ll(ts_tok, ts)) {
            malformed++; if (!quiet) std::cout << "INVALID malformed_line\n"; continue;
        }
        Decision d = limiter->process({ts, cid});
        if (!quiet) std::cout << ts << " " << cid << " " << to_str(d) << "\n";
    }

    auto s = limiter->stats(); s.total += malformed; s.invalid += malformed;
    double pct = s.total ? (100.0 * s.accepted / s.total) : 0.0;
    std::cout << "\n--- Summary (" << limiter->name() << ") ---\nTotal: " << s.total
              << " | Accepted: " << s.accepted << " (" << std::fixed << std::setprecision(2) << pct
              << "%) | Rejected: " << s.rejected << " | Invalid: " << s.invalid << "\nClients: " << limiter->clients()
              << " | Peak items: " << s.peak << " | Ops: " << s.ops << " | Est. memory: " << limiter->memory_bytes() << " B\n";
    return 0;
}
