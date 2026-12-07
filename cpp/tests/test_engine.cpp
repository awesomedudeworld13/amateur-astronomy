// Physics sanity checks against well-known numbers. Run with: ctest --test-dir cpp/build -C Release
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "stellar_engine.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL line %d: %s\n", __LINE__, #cond);        \
            ++failures;                                                \
        }                                                              \
    } while (0)

int main(int argc, char** argv) {
    stellar::Engine eng(argc > 1 ? argv[1] : "../data/mist");

    // The Sun today: main sequence, L = 1 L_sun, Teff ~ 5772 K (log 3.761).
    auto sun = eng.state(1.0, 0.0, 4.57e9);
    std::printf("Sun: phase %d logL %.3f logTeff %.4f next phase in %.2f Gyr, lifetime %.2f Gyr\n",
                sun.phase, sun.logL, sun.logTeff, sun.next_phase_in / 1e9, sun.lifetime / 1e9);
    CHECK(sun.phase == 0 && sun.alive);
    CHECK(std::fabs(sun.logL) < 0.1);
    CHECK(std::fabs(sun.logTeff - 3.761) < 0.02);
    double sun_ms_end = sun.age + sun.next_phase_in;  // ~10 Gyr main-sequence lifetime
    CHECK(sun_ms_end > 8e9 && sun_ms_end < 11.5e9);
    CHECK(sun.next_phase == 2);  // leaves the MS for the subgiant/red giant branch

    // 15 M_sun: lives ~12-15 Myr, then core collapse. Dead at 30 Myr.
    auto big = eng.state(15.0, 0.0, 1e6);
    std::printf("15 Msun: lifetime %.2f Myr\n", big.lifetime / 1e6);
    CHECK(big.lifetime > 10e6 && big.lifetime < 18e6);
    CHECK(!eng.state(15.0, 0.0, 30e6).alive);

    // Interpolated mass must fall between its neighbours (heavier = shorter life).
    double l100 = eng.state(1.00, 0.0, 1e9).lifetime;
    double l103 = eng.state(1.03, 0.0, 1e9).lifetime;
    double l105 = eng.state(1.05, 0.0, 1e9).lifetime;
    CHECK(l105 < l103 && l103 < l100);

    // Metal-poor stars burn faster: lower [Fe/H] -> shorter MS at fixed mass.
    if (eng.metallicities().size() > 1) {
        auto poor = eng.state(1.0, -0.5, 1e9);
        CHECK(poor.age + poor.next_phase_in < sun_ms_end);
    }

    // +1 Myr simulation: 101 snapshots, ages exact, star stays alive.
    auto sim = eng.evolve(1.0, 0.0, 4.57e9, 1e6, 100);
    CHECK(sim.size() == 101);
    CHECK(std::fabs(sim.back().age - (4.57e9 + 1e6)) < 1.0);

    // Age-dating: locating the Sun's own HR position on the 1 M_sun track gives ~its age back.
    auto found = eng.locate(1.0, 0.0, sun.logTeff, sun.logL);
    std::printf("locate(Sun) -> %.2f Gyr\n", found.age / 1e9);
    CHECK(found.phase == 0 && std::fabs(found.age - 4.57e9) < 1.0e9);

    // The real Sun (5772 K, 1 L_sun) sits where the young pre-main-sequence track also crosses;
    // the time-weighting must still pick the main sequence.
    auto real_sun = eng.locate(1.0, 0.0, std::log10(5772.0), 0.0);
    std::printf("locate(real Sun) -> phase %d, %.2f Gyr\n", real_sun.phase, real_sun.age / 1e9);
    CHECK(real_sun.phase == 0 && real_sun.age > 1e9);

    // A bright, cool 1 M_sun star far above the main sequence is a young T Tauri star: pre-MS.
    auto ttauri = eng.locate(1.0, 0.0, std::log10(4300.0), std::log10(2.0));
    std::printf("locate(T Tauri-like) -> phase %d, %.2f Myr\n", ttauri.phase, ttauri.age / 1e6);
    CHECK(ttauri.phase == -1);

    // Mass from HR position alone.
    auto fsun = eng.fit_mass(0.0, std::log10(5772.0), 0.0);
    std::printf("fit_mass(Sun) -> %.3f (%.3f-%.3f)\n", fsun.mass, fsun.mass_lo, fsun.mass_hi);
    CHECK(fsun.ok && fsun.mass > 0.9 && fsun.mass < 1.1 && fsun.mass_lo < 1.0 && fsun.mass_hi > 0.95);

    auto dwarf = eng.state(0.5, 0.0, 5e9);  // a 0.5 M_sun star's own HR position
    auto fdwarf = eng.fit_mass(0.0, dwarf.logTeff, dwarf.logL);
    std::printf("fit_mass(0.5 Msun dwarf) -> %.3f\n", fdwarf.mass);
    CHECK(fdwarf.ok && std::fabs(fdwarf.mass - 0.5) < 0.05);

    auto rsg = eng.state(15.0, 0.0, 13.5e6);  // red supergiant
    auto frsg = eng.fit_mass(0.0, rsg.logTeff, rsg.logL);
    std::printf("fit_mass(15 Msun RSG) -> %.2f (%.2f-%.2f), phase %d\n", frsg.mass, frsg.mass_lo,
                frsg.mass_hi, frsg.phase);
    CHECK(frsg.ok && frsg.mass > 12 && frsg.mass < 18);

    // A white dwarf (hot but very faint) is on no track: must say so, not invent a mass.
    CHECK(!eng.fit_mass(0.0, 4.0, -3.0).ok);

    // Outside the mass grid must throw, not return garbage.
    bool threw = false;
    try { eng.state(1000.0, 0.0, 1e6); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);

    std::printf(failures ? "%d FAILED\n" : "all checks passed\n", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
