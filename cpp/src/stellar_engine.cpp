#include "stellar_engine.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>
 
namespace fs = std::filesystem;

namespace stellar {
namespace {  // anonymous namespace = file-private helpers (like `private static` in Java)

double lerp(double a, double b, double t) { return a + (b - a) * t; }

// "feh_m0.50.txt" -> -0.50, "feh_p0.25.txt" -> +0.25
double parse_feh(const std::string& stem) {
    std::string tag = stem.substr(4);  // drop "feh_"
    if (tag.size() < 2 || (tag[0] != 'm' && tag[0] != 'p'))
        throw std::runtime_error("bad MIST file name " + stem + " (expected feh_m0.50 or feh_p0.25)");
    std::size_t used = 0;
    double v = std::stod(tag.substr(1), &used);  // throws on non-numbers
    if (used != tag.size() - 1 || !std::isfinite(v))
        throw std::runtime_error("bad MIST file name " + stem);
    return tag[0] == 'm' ? -v : v;
}

// Real MIST tracks have ~1700 EEPs; anything far beyond that is a corrupt (or hostile) file.
constexpr std::size_t kMaxPoints = 100000;

std::vector<Track> load_file(const fs::path& path, double feh) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::vector<Track> tracks;
    std::string word;
    while (in >> word) {
        if (word != "TRACK") throw std::runtime_error("bad MIST file " + path.string());
        Track t;
        t.feh = feh;
        long long n = 0;  // signed: a "-1" in the file must be caught, not wrap around to a huge size
        in >> t.init_mass >> n;
        if (!in || !(t.init_mass > 0) || !std::isfinite(t.init_mass) || n < 2 ||
            n > static_cast<long long>(kMaxPoints))
            throw std::runtime_error("bad TRACK header in " + path.string());
        t.pts.resize(static_cast<std::size_t>(n));
        for (Point& p : t.pts)  // `Point&` = reference: we fill the element in place
            in >> p.eep >> p.age >> p.mass >> p.logL >> p.logTeff >> p.logR >> p.phase;
        if (!in) throw std::runtime_error("truncated MIST file " + path.string());
        for (std::size_t i = 0; i < t.pts.size(); ++i) {
            const Point& p = t.pts[i];
            if (!std::isfinite(p.age) || !std::isfinite(p.mass) || !std::isfinite(p.logL) ||
                !std::isfinite(p.logTeff) || !std::isfinite(p.logR) || !std::isfinite(p.eep) ||
                !(p.age > 0) || (i > 0 && p.age < t.pts[i - 1].age))
                throw std::runtime_error("bad values in a track of " + path.string());
        }
        // A few MIST models crashed early (e.g. 16 M_sun at [Fe/H]=-0.5 stops at ZAMS). Drop tracks
        // that end on/before the main sequence while young; low-mass tracks that end there because
        // they outlive the universe (> 20 Gyr) are fine.
        // note: some 38-50 M_sun tracks stop at core-He ignition (EEP 631), keeping them
        // underestimates those lifetimes by ~10%; drop/patch them if massive-star risk needs better.
        const Point& last = t.pts.back();
        if (last.phase <= 0 && last.age < 2e10) continue;
        tracks.push_back(std::move(t));
    }
    // Sorted by mass with no repeats: interpolation divides by the gap between neighbouring masses.
    std::sort(tracks.begin(), tracks.end(),
              [](const Track& a, const Track& b) { return a.init_mass < b.init_mass; });
    tracks.erase(std::unique(tracks.begin(), tracks.end(),
                             [](const Track& a, const Track& b) { return a.init_mass == b.init_mass; }),
                 tracks.end());
    if (tracks.size() < 2) throw std::runtime_error("fewer than 2 usable tracks in " + path.string());
    return tracks;
}

void check_finite(double v, const char* what) {
    if (!std::isfinite(v)) throw std::invalid_argument(std::string(what) + " must be a finite number");
}

// Blend two tracks EEP-by-EEP. Age is blended in log space (lifetimes scale like powers of mass).
Track blend(const Track& a, const Track& b, double t) {
    if (t <= 0) return a;  // exactly on a grid point: no need to touch (or truncate to) the neighbour
    if (t >= 1) return b;
    Track out;
    out.init_mass = lerp(a.init_mass, b.init_mass, t);
    out.feh = lerp(a.feh, b.feh, t);
    // Tracks can end at different EEPs; only the EEPs both have can be blended.
    std::size_t n = std::min(a.pts.size(), b.pts.size());
    out.pts.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const Point& p = a.pts[i];
        const Point& q = b.pts[i];
        out.pts.push_back({p.eep,
                           std::pow(10.0, lerp(std::log10(p.age), std::log10(q.age), t)),
                           lerp(p.mass, q.mass, t), lerp(p.logL, q.logL, t),
                           lerp(p.logTeff, q.logTeff, t), lerp(p.logR, q.logR, t),
                           t < 0.5 ? p.phase : q.phase});
    }
    // Blending can create tiny age inversions where tracks are steep; keep age increasing.
    for (std::size_t i = 1; i < out.pts.size(); ++i)
        out.pts[i].age = std::max(out.pts[i].age, out.pts[i - 1].age);
    return out;
}

// HR-diagram geometry shared by locate() and fit_mass(). Teff is weighted x10 because its
// range is ~10x smaller than luminosity's.
constexpr double kWT = 10.0;
constexpr double kUniverseAge = 13.8e9;  // yr

struct Projection {
    double d2;  // squared weighted distance from the point to segment a->b
    double f;   // where along the segment the closest point is (0..1)
};

// wt: how many times more a step in logTeff counts than the same step in logL.
Projection project(const Point& a, const Point& b, double logTeff, double logL, double wt = kWT) {
    double dx = wt * (b.logTeff - a.logTeff), dy = b.logL - a.logL;
    double px = wt * (logTeff - a.logTeff), py = logL - a.logL;
    double len2 = dx * dx + dy * dy;
    double f = len2 > 0 ? std::clamp((px * dx + py * dy) / len2, 0.0, 1.0) : 0.0;
    double ex = px - f * dx, ey = py - f * dy;
    return {ex * ex + ey * ey, f};
}

// log(exp(a) + exp(b)) without overflow
double logaddexp(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

// Kroupa initial mass function per unit log(mass): how many stars are born at each mass.
double imf_per_logm(double m) { return m < 0.5 ? std::pow(m, -0.3) : 0.5 * std::pow(m, -1.3); }

// Index i of the sorted values such that v[i] <= x <= v[i+1] (clamped to the ends).
std::size_t bracket(const std::vector<double>& v, double x) {
    auto it = std::upper_bound(v.begin(), v.end(), x);
    std::size_t i = it == v.begin() ? 0 : static_cast<std::size_t>(it - v.begin()) - 1;
    return std::min(i, v.size() - 2);
}

}  // namespace

Engine::Engine(const std::string& mist_dir) {
    std::vector<std::pair<double, fs::path>> files;
    for (const auto& e : fs::directory_iterator(mist_dir)) {
        std::string name = e.path().filename().string();
        if (name.rfind("feh_", 0) == 0 && e.path().extension() == ".txt")
            files.emplace_back(parse_feh(e.path().stem().string()), e.path());
    }
    if (files.empty())
        throw std::runtime_error("no MIST tracks in " + mist_dir + " (run: python -m amateurastro.mist)");
    std::sort(files.begin(), files.end());
    for (std::size_t k = 1; k < files.size(); ++k)
        if (files[k].first == files[k - 1].first)
            throw std::runtime_error("two MIST files for the same [Fe/H] in " + mist_dir);
    for (const auto& [feh, path] : files) {
        fehs_.push_back(feh);
        grids_.push_back(load_file(path, feh));
    }
}

std::vector<double> Engine::metallicities() const { return fehs_; }
double Engine::min_mass() const { return grids_[0].front().init_mass; }
double Engine::max_mass() const { return grids_[0].back().init_mass; }

Track Engine::track_at_feh(std::size_t grid, double mass) const {
    const std::vector<Track>& g = grids_[grid];
    if (mass < g.front().init_mass || mass > g.back().init_mass)
        throw std::out_of_range("mass " + std::to_string(mass) + " outside MIST grid " +
                                std::to_string(g.front().init_mass) + "-" +
                                std::to_string(g.back().init_mass) + " M_sun");
    std::vector<double> masses;
    masses.reserve(g.size());
    for (const Track& t : g) masses.push_back(t.init_mass);
    std::size_t i = bracket(masses, mass);
    // Interpolate in log(mass): stellar properties vary smoothly in log M.
    double t = (std::log10(mass) - std::log10(masses[i])) /
               (std::log10(masses[i + 1]) - std::log10(masses[i]));
    return blend(g[i], g[i + 1], t);
}

Track Engine::track(double mass, double feh) const {
    check_finite(mass, "mass");
    check_finite(feh, "[Fe/H]");
    if (fehs_.size() == 1) return track_at_feh(0, mass);
    feh = std::clamp(feh, fehs_.front(), fehs_.back());
    std::size_t i = bracket(fehs_, feh);
    double t = (feh - fehs_[i]) / (fehs_[i + 1] - fehs_[i]);
    return blend(track_at_feh(i, mass), track_at_feh(i + 1, mass), t);
}

StarState state_on_track(const Track& tr, double age_yr) {
    const std::vector<Point>& p = tr.pts;
    StarState s;
    s.lifetime = p.back().age;
    s.age = age_yr;

    std::size_t i = 0;  // segment p[i] -> p[i+1] containing age_yr
    double f = 0;       // fraction along that segment
    if (age_yr >= s.lifetime) {
        s.alive = false;
        i = p.size() - 2;
        f = 1;
    } else if (age_yr > p.front().age) {
        while (p[i + 1].age <= age_yr) ++i;
        double span = p[i + 1].age - p[i].age;
        f = span > 0 ? (age_yr - p[i].age) / span : 0;
    }
    const Point& a = p[i];
    const Point& b = p[i + 1];
    s.mass = lerp(a.mass, b.mass, f);
    s.logL = lerp(a.logL, b.logL, f);
    s.logTeff = lerp(a.logTeff, b.logTeff, f);
    s.logR = lerp(a.logR, b.logR, f);
    s.eep = lerp(a.eep, b.eep, f);
    s.phase = f < 1 ? a.phase : b.phase;

    s.next_phase = -99;
    s.next_phase_in = std::max(0.0, s.lifetime - age_yr);
    for (std::size_t j = i + 1; j < p.size(); ++j) {
        if (p[j].phase != s.phase) {
            s.next_phase = p[j].phase;
            s.next_phase_in = std::max(0.0, p[j].age - age_yr);
            break;
        }
    }
    return s;
}

StarState Engine::state(double mass, double feh, double age_yr) const {
    check_finite(age_yr, "age");
    return state_on_track(track(mass, feh), age_yr);
}

std::vector<StarState> Engine::evolve(double mass, double feh, double age_yr, double span_yr,
                                      int steps) const {
    if (steps < 1 || steps > 1000000) throw std::invalid_argument("steps must be 1 to 1000000");
    check_finite(age_yr, "age");
    check_finite(span_yr, "span");
    Track t = track(mass, feh);  // build the track once, sample it many times
    std::vector<StarState> out;
    out.reserve(steps + 1);
    for (int k = 0; k <= steps; ++k)
        out.push_back(state_on_track(t, age_yr + span_yr * k / steps));
    return out;
}

StarState Engine::locate(double mass, double feh, double logTeff, double logL) const {
    check_finite(logTeff, "logTeff");
    check_finite(logL, "logL");
    Track t = track(mass, feh);
    // Tracks cross themselves: a young contracting 1 M_sun star passes right through the Sun's
    // HR position, but only for ~1 Myr vs ~5 Gyr on the main sequence. So score each segment by
    // fit AND by how long the star spends there:  d^2 / (2 sigma^2) - ln(duration).
    // sigma ~ typical observational error in the weighted (10*logTeff, logL) space.
    const double sigma2x2 = 2 * 0.05 * 0.05;
    double best_d = 1e300, best_age = t.pts.front().age;
    for (std::size_t i = 0; i + 1 < t.pts.size(); ++i) {
        const Point& a = t.pts[i];
        const Point& b = t.pts[i + 1];
        Projection p = project(a, b, logTeff, logL);
        double duration = std::max(b.age - a.age, 1.0);  // yr; floor avoids log(0)
        double d = p.d2 / sigma2x2 - std::log(duration);
        if (d < best_d) {
            best_d = d;
            best_age = lerp(a.age, b.age, p.f);
        }
    }
    return state_on_track(t, best_age);
}

MassFit Engine::fit_mass(double feh, double logTeff, double logL, double sig_logT, double sig_logL) const {
    check_finite(feh, "[Fe/H]");
    check_finite(logTeff, "logTeff");
    check_finite(logL, "logL");
    if (!(sig_logT > 0) || !(sig_logL > 0) || !std::isfinite(sig_logT) || !std::isfinite(sig_logL))
        throw std::invalid_argument("fit_mass uncertainties must be positive and finite");
    // note: uses the nearest [Fe/H] grid instead of blending two (grid step is 0.25-0.5 dex,
    // a small mass bias); blend the two posteriors if metal-poor stars need better masses.
    std::size_t gi = 0;
    for (std::size_t k = 1; k < fehs_.size(); ++k)
        if (std::fabs(fehs_[k] - feh) < std::fabs(fehs_[gi] - feh)) gi = k;
    const std::vector<Track>& g = grids_[gi];
    // Distances are measured in logL units, with logTeff stretched by wt so that one sigma
    // in Teff and one sigma in L count the same. Then d^2 / sigma^2 is the usual chi-squared.
    const double wt = sig_logL / sig_logT;
    const double sigma = sig_logL;
    const double two_s2 = 2 * sigma * sigma;

    // log posterior weight of each grid mass
    std::vector<double> logw(g.size(), -INFINITY);
    // every track segment's age and log weight, for the age range
    std::vector<std::pair<double, double>> ages;
    double closest_d2 = INFINITY;
    for (std::size_t k = 0; k < g.size(); ++k) {
        // width of this grid point in log10(mass): half way to each neighbour
        double m = g[k].init_mass;
        double lo = k > 0 ? std::log10(g[k - 1].init_mass) : std::log10(m);
        double hi = k + 1 < g.size() ? std::log10(g[k + 1].init_mass) : std::log10(m);
        double prior = std::log(imf_per_logm(m)) + std::log(std::max((hi - lo) / 2, 1e-6));
        const std::vector<Point>& p = g[k].pts;
        double like = -INFINITY;  // log of sum over segments of exp(-d^2/2s^2) * duration
        for (std::size_t i = 0; i + 1 < p.size() && p[i].age < kUniverseAge; ++i) {
            double duration = std::min(p[i + 1].age, kUniverseAge) - p[i].age;
            if (duration <= 0) continue;
            Projection pr = project(p[i], p[i + 1], logTeff, logL, wt);
            closest_d2 = std::min(closest_d2, pr.d2);
            double seg = -pr.d2 / two_s2 + std::log(duration);
            like = logaddexp(like, seg);
            ages.push_back({p[i].age + pr.f * duration, seg + prior});
        }
        logw[k] = like + prior;
    }

    MassFit out;
    // Nothing within 6 sigma: the star isn't anywhere on a normal track (white dwarf, bad data...).
    if (!(closest_d2 < 36 * sigma * sigma)) return out;

    double maxw = *std::max_element(logw.begin(), logw.end());
    std::vector<double> cdf(g.size());
    double total = 0;
    for (std::size_t k = 0; k < g.size(); ++k) {
        total += std::exp(logw[k] - maxw);
        cdf[k] = total;
    }
    auto percentile = [&](double q) {  // mass where the cumulative weight reaches q (interpolated)
        double target = q * total;
        std::size_t k = static_cast<std::size_t>(std::lower_bound(cdf.begin(), cdf.end(), target) - cdf.begin());
        if (k == 0) return g[0].init_mass;
        if (k >= g.size()) return g.back().init_mass;
        double step = cdf[k] - cdf[k - 1];
        if (step <= 0) return g[k].init_mass;
        double f = (target - cdf[k - 1]) / step;
        return std::pow(10.0, lerp(std::log10(g[k - 1].init_mass), std::log10(g[k].init_mass), f));
    };
    out.ok = true;
    out.mass = percentile(0.5);
    out.mass_lo = percentile(0.16);
    out.mass_hi = percentile(0.84);
    StarState s = locate(out.mass, fehs_[gi], logTeff, logL);
    out.age = s.age;
    // age range: sort the segments by age and walk up their weights to the 16% and 84% marks
    std::sort(ages.begin(), ages.end());
    double amax = -INFINITY;
    for (const auto& a : ages) amax = std::max(amax, a.second);
    double atotal = 0;
    for (const auto& a : ages) atotal += std::exp(a.second - amax);
    double run = 0;
    for (const auto& a : ages) {
        double before = run;
        run += std::exp(a.second - amax);
        if (before < 0.16 * atotal && run >= 0.16 * atotal) out.age_lo = a.first;
        if (before < 0.84 * atotal && run >= 0.84 * atotal) out.age_hi = a.first;
    }
    out.phase = s.phase;
    return out;
}

}  // namespace stellar
