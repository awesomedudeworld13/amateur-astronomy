// Stellar evolution engine: interpolates MIST (MESA) evolutionary tracks.
//
// Java analogy: this header is like an interface + record declarations; the bodies
// live in src/stellar_engine.cpp. `const` after a method = "doesn't modify the object".
#pragma once
#include <string>
#include <vector>

namespace stellar {

// One row of a track = one "equivalent evolutionary point" (EEP). EEPs line up
// physically between masses (EEP 202 is always ZAMS, 454 always end of main sequence, ...),
// which is what makes interpolating between two masses meaningful.
struct Point {
    int eep;
    double age;      // yr
    double mass;     // current mass, M_sun (stars lose mass)
    double logL;     // log10(L / L_sun)
    double logTeff;  // log10(Teff / K)
    double logR;     // log10(R / R_sun)
    int phase;       // MIST phase: -1 PMS, 0 MS, 2 RGB, 3 CHeB, 4 EAGB, 5 TPAGB, 6 postAGB, 9 WR
};

struct Track {
    double init_mass = 0;  // M_sun
    double feh = 0;        // [Fe/H]
    std::vector<Point> pts;  // ordered by EEP (and therefore by age)
};

// A star at one moment in its life.
struct StarState {
    double age = 0, mass = 0, logL = 0, logTeff = 0, logR = 0;
    int phase = 0;
    double eep = 0;               // fractional EEP (position along the track)
    double next_phase_in = 0;     // yr until the phase changes (or until the track ends)
    int next_phase = 0;           // phase after that change (-99 = end of track)
    double lifetime = 0;          // yr, age at end of track (core collapse for massive stars)
    bool alive = true;            // false once age is past the end of the track
};

// Result of estimating a star's mass from its HR-diagram position.
struct MassFit {
    bool ok = false;         // false: no track comes near the point (white dwarf, bad data, binary...)
    double mass = 0;         // median initial mass, M_sun
    double mass_lo = 0;      // 16th percentile
    double mass_hi = 0;      // 84th percentile
    double age = 0;          // yr, most likely age at the median mass
    double age_lo = 0;       // yr, 16th percentile of age over all tracks that pass near the star
    double age_hi = 0;       // yr, 84th percentile
    int phase = 0;           // most likely phase
};

class Engine {
public:
    // Loads every data/mist/feh_*.txt file in the directory (written by `python -m astroml.mist`).
    explicit Engine(const std::string& mist_dir);

    std::vector<double> metallicities() const;
    double min_mass() const;
    double max_mass() const;

    // Track for any mass/metallicity inside the grid (interpolated). [Fe/H] outside the
    // grid is clamped to the nearest edge; mass outside throws std::out_of_range.
    Track track(double mass, double feh) const;

    // Where a star of this initial mass/metallicity is at a given age.
    StarState state(double mass, double feh, double age_yr) const;

    // steps+1 snapshots from age_yr to age_yr + span_yr (e.g. span 1e6 = the +1 Myr sim).
    std::vector<StarState> evolve(double mass, double feh, double age_yr,
                                  double span_yr, int steps) const;

    // Age-dating: the point on the track closest to an observed (Teff, L) on the HR diagram.
    // Note: on the main sequence a star barely moves, so ages there are inherently uncertain.
    StarState locate(double mass, double feh, double logTeff, double logL) const;

    // Mass from HR position alone (no mass given). Bayesian: each grid mass is weighted by how
    // closely its track passes the point x how long a star spends there (only ages < 13.8 Gyr)
    // x how common such stars are (Kroupa IMF). sig_logT and sig_logL are the 1-sigma errors
    // (in dex) of log10 Teff and log10 L; the defaults are 1.2% in Teff and 12% in L.
    MassFit fit_mass(double feh, double logTeff, double logL,
                     double sig_logT = 0.005, double sig_logL = 0.05) const;

private:
    std::vector<std::vector<Track>> grids_;  // one vector of tracks (sorted by mass) per [Fe/H]
    std::vector<double> fehs_;               // sorted, parallel to grids_

    Track track_at_feh(std::size_t grid, double mass) const;
};

StarState state_on_track(const Track& t, double age_yr);

}  // namespace stellar
