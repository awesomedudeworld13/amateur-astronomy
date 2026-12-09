// Hostile inputs: broken track files and nonsense numbers. Each must either work or throw a
// std::exception; never crash, hang or touch memory it shouldn't. Run it under AddressSanitizer and
// UBSan (CI does: cmake -DSANITIZE=ON) so "touch memory it shouldn't" is actually caught.
//
//   test_robustness <scratch dir> [real MIST dir]
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "stellar_engine.hpp"

namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(cond)                                                \
    do {                                                           \
        if (!(cond)) {                                             \
            std::printf("FAIL line %d: %s\n", __LINE__, #cond);    \
            ++failures;                                            \
        }                                                          \
    } while (0)

// A minimal valid track block: n points with increasing ages, ending past the main sequence (phase 2).
// (The engine drops tracks that end young while still on the main sequence: crashed MIST models.)
static std::string track(double mass, int n, double age0 = 1e5) {
    std::string s = "TRACK " + std::to_string(mass) + " " + std::to_string(n) + "\n";
    for (int i = 0; i < n; ++i)
        s += std::to_string(i + 1) + " " + std::to_string(age0 * (i + 1)) + " " + std::to_string(mass) +
             " " + std::to_string(0.1 * i) + " 3.7 0.0 " + (i == n - 1 ? "2" : "0") + "\n";
    return s;
}

// Make a fresh folder holding the given files, and try to load an Engine from it.
// Returns true if it loaded, false if it threw a std::exception (anything else crashes the test).
static bool loads(const fs::path& root, const std::string& name,
                  const std::vector<std::pair<std::string, std::string>>& files) {
    fs::path dir = root / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (const auto& [file, text] : files) std::ofstream(dir / file) << text;
    try {
        stellar::Engine e(dir.string());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

template <class F>
static bool throws(F f) {
    try {
        f();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

int main(int argc, char** argv) {
    fs::path root = argc > 1 ? argv[1] : fs::temp_directory_path() / "engine_robustness";
    fs::create_directories(root);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // ---- broken files: all must be refused cleanly ----
    CHECK(loads(root, "good", {{"feh_p0.00.txt", track(1.0, 5) + track(2.0, 5)}}));
    CHECK(!loads(root, "empty_dir", {}));
    CHECK(!loads(root, "empty_file", {{"feh_p0.00.txt", ""}}));
    CHECK(!loads(root, "zero_points", {{"feh_p0.00.txt", "TRACK 1.0 0\n" + track(2.0, 5)}}));
    CHECK(!loads(root, "one_point", {{"feh_p0.00.txt", track(1.0, 1) + track(2.0, 5)}}));
    CHECK(!loads(root, "negative_count", {{"feh_p0.00.txt", "TRACK 1.0 -1\n"}}));
    CHECK(!loads(root, "huge_count", {{"feh_p0.00.txt", "TRACK 1.0 99999999999999\n1 1 1 1 1 1 0\n"}}));
    CHECK(!loads(root, "truncated", {{"feh_p0.00.txt", "TRACK 1.0 5\n1 1e5 1 0 3.7 0 0\n"}}));
    CHECK(!loads(root, "text_numbers", {{"feh_p0.00.txt", "TRACK 1.0 2\nx y z w v u t\n1 2 3 4 5 6 7\n"}}));
    CHECK(!loads(root, "nan_values", {{"feh_p0.00.txt", "TRACK 1.0 2\n1 nan 1 0 3.7 0 0\n2 2e5 1 0 3.7 0 0\n" +
                                                         track(2.0, 5)}}));
    CHECK(!loads(root, "ages_backwards", {{"feh_p0.00.txt", "TRACK 1.0 2\n1 2e5 1 0 3.7 0 0\n2 1e5 1 0 3.7 0 0\n" +
                                                             track(2.0, 5)}}));
    CHECK(!loads(root, "zero_age", {{"feh_p0.00.txt", "TRACK 1.0 2\n1 0 1 0 3.7 0 0\n2 1e5 1 0 3.7 0 0\n" +
                                                       track(2.0, 5)}}));
    CHECK(!loads(root, "negative_mass", {{"feh_p0.00.txt", track(-1.0, 5) + track(2.0, 5)}}));
    CHECK(!loads(root, "not_a_track", {{"feh_p0.00.txt", "hello world\n"}}));
    CHECK(!loads(root, "single_track", {{"feh_p0.00.txt", track(1.0, 5)}}));
    CHECK(!loads(root, "same_mass_twice", {{"feh_p0.00.txt", track(1.0, 5) + track(1.0, 5)}}));
    CHECK(!loads(root, "bad_name", {{"feh_x.txt", track(1.0, 5) + track(2.0, 5)}}));
    CHECK(!loads(root, "bad_name2", {{"feh_.txt", track(1.0, 5) + track(2.0, 5)}}));
    CHECK(!loads(root, "bad_name3", {{"feh_p1.0abc.txt", track(1.0, 5) + track(2.0, 5)}}));
    CHECK(!loads(root, "same_feh_twice", {{"feh_p0.00.txt", track(1.0, 5) + track(2.0, 5)},
                                          {"feh_p0.000.txt", track(1.0, 5) + track(2.0, 5)}}));
    // out-of-order masses are fine: they get sorted
    CHECK(loads(root, "unsorted", {{"feh_p0.00.txt", track(2.0, 5) + track(1.0, 5) + track(1.5, 5)}}));

    // ---- a tiny valid grid: nonsense numbers must throw, edge cases must work ----
    stellar::Engine tiny((root / "good").string());
    CHECK(throws([&] { tiny.state(nan, 0, 1e6); }));
    CHECK(throws([&] { tiny.state(1.5, nan, 1e6); }));
    CHECK(throws([&] { tiny.state(1.5, 0, nan); }));
    CHECK(throws([&] { tiny.state(inf, 0, 1e6); }));
    CHECK(throws([&] { tiny.state(0.5, 0, 1e6); }));   // below the grid
    CHECK(throws([&] { tiny.state(9.0, 0, 1e6); }));   // above the grid
    CHECK(!throws([&] { tiny.state(1.0, 0, 1e6); }));  // exactly on a grid point
    CHECK(!throws([&] { tiny.state(2.0, 0, 1e6); }));  // the top edge
    CHECK(!throws([&] { tiny.state(1.5, 0, -1e9); })); // before birth: clamps to the first point
    CHECK(!throws([&] { tiny.state(1.5, 0, 1e30); })); // long dead
    CHECK(!throws([&] { tiny.state(1.5, 99, 1e6); })); // off-grid metallicity: clamped
    CHECK(throws([&] { tiny.evolve(1.5, 0, 1e6, 1e6, 0); }));
    CHECK(throws([&] { tiny.evolve(1.5, 0, 1e6, 1e6, -5); }));
    CHECK(throws([&] { tiny.evolve(1.5, 0, 1e6, 1e6, std::numeric_limits<int>::max()); }));
    CHECK(throws([&] { tiny.evolve(1.5, 0, 1e6, nan, 10); }));
    CHECK(!throws([&] { tiny.evolve(1.5, 0, 1e6, -1e6, 10); }));  // backwards in time is allowed
    CHECK(throws([&] { tiny.locate(1.5, 0, nan, 0); }));
    CHECK(throws([&] { tiny.locate(1.5, 0, 3.7, inf); }));
    CHECK(throws([&] { tiny.fit_mass(0, 3.7, 0.1, 0, 0.05); }));
    CHECK(throws([&] { tiny.fit_mass(0, 3.7, 0.1, -1, 0.05); }));
    CHECK(throws([&] { tiny.fit_mass(0, 3.7, 0.1, 0.01, nan); }));
    CHECK(throws([&] { tiny.fit_mass(nan, 3.7, 0.1, 0.01, 0.05); }));
    CHECK(!throws([&] { tiny.fit_mass(0, 9.0, 9.0, 0.01, 0.05); }));  // nowhere near a track: ok = false
    CHECK(!tiny.fit_mass(0, 9.0, 9.0, 0.01, 0.05).ok);

    // ---- random fuzzing on the real grid (if given): never crash, results finite or a clean throw ----
    if (argc > 2) {
        stellar::Engine eng(argv[2]);
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> u(0, 1);
        auto wild = [&](double lo, double hi) {  // mostly in range, sometimes extreme
            double r = u(rng);
            if (r < 0.02) return nan;
            if (r < 0.04) return (u(rng) < 0.5 ? -1 : 1) * inf;
            if (r < 0.08) return (u(rng) - 0.5) * 1e300;
            return lo + (hi - lo) * u(rng);
        };
        int calls = 0, clean_throws = 0;
        for (int k = 0; k < 3000; ++k) {
            double m = wild(0.05, 400), f = wild(-3, 1), a = wild(-1e9, 2e10);
            double lt = wild(3.3, 5.0), ll = wild(-4, 7);
            try {
                switch (k % 4) {
                    case 0: { auto s = eng.state(m, f, a); CHECK(std::isfinite(s.logL)); break; }
                    case 1: { auto v = eng.evolve(m, f, a, wild(-1e10, 1e10), 1 + k % 50);
                              CHECK(v.size() == static_cast<std::size_t>(2 + k % 50)); break; }
                    case 2: { auto s = eng.locate(m, f, lt, ll); CHECK(std::isfinite(s.age)); break; }
                    case 3: { auto r = eng.fit_mass(f, lt, ll, 0.02, 0.03);
                              if (r.ok) CHECK(r.mass_lo <= r.mass && r.mass <= r.mass_hi &&
                                              r.age_lo <= r.age_hi); break; }
                }
            } catch (const std::exception&) {
                ++clean_throws;
            }
            ++calls;
        }
        std::printf("fuzz: %d calls, %d clean refusals\n", calls, clean_throws);
    }

    std::printf(failures ? "%d FAILURES\n" : "all robustness checks passed\n", failures);
    return failures ? 1 : 0;
}
