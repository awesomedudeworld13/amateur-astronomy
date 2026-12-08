package lab.astro;

import javafx.scene.paint.Color;
import lab.astro.Api.Star;
import lab.astro.Api.State;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class AppTest {

    @Test
    void parsesStarJsonFromTheApi() {
        String json = """
            {"source_id": "5853498713190525696", "ra": 217.39, "dec": -62.68, "distance_pc": 1.30,
             "teff": 2829.3, "lum": null, "mass": null, "mass_est": 0.12, "mass_est_lo": 0.11, "mass_est_hi": 0.13, "x": -0.47, "y": -0.36, "z": -1.15,
             "planets": [{"pl_name": "Proxima Cen b", "pl_orbsmax": 0.0485, "pl_rade": null}],
             "simbad": {"main_id": "NAME Proxima Centauri", "otype": "PM*", "sp_type": "M5.5Ve"},
             "state": null, "state_note": "no mass for this star yet", "parallax": 768.07}
            """;
        Star s = Api.GSON.fromJson(json, Star.class);
        assertEquals("5853498713190525696", s.sourceId());  // 19 digits survive as a string
        assertNull(s.lum());
        assertFalse(s.onHrDiagram());
        assertEquals("NAME Proxima Centauri", s.label());
        assertEquals("Proxima Cen b", s.planets().getFirst().plName());
        assertEquals("no mass for this star yet", s.stateNote());
        assertEquals(0.12, s.bestMass());  // no Gaia mass -> the ML estimate
        assertTrue(s.massIsEstimate());
    }

    @Test
    void parsesStateWithCamelCaseAstronomyNames() {
        State st = Api.GSON.fromJson("""
            {"age_yr": 4.57e9, "logL": 0.04, "logTeff": 3.767, "logR": 0.01, "teff": 5848,
             "phase": 0, "phase_name": "main sequence", "next_phase_in_yr": 5.3e9, "alive": true}
            """, State.class);
        assertEquals(0.04, st.logL());
        assertEquals(3.767, st.logTeff());
        assertEquals(5.3e9, st.nextPhaseInYr());
        assertEquals("main sequence", st.phaseName());
    }

    @Test
    void errorDetailComesFromTheApiMessage() {
        assertEquals("star 1 not in the local cache", Api.errorDetail("{\"detail\":\"star 1 not in the local cache\"}", 404));
        assertEquals("HTTP 500", Api.errorDetail("Internal Server Error", 500));
    }

    @Test
    void hrAxesPutHotAndBrightStarsTopLeft() {
        assertTrue(HrDiagram.xOf(Math.log10(20000), 800) < HrDiagram.xOf(Math.log10(3000), 800));
        assertTrue(HrDiagram.yOf(4, 600) < HrDiagram.yOf(-2, 600));
    }

    @Test
    void starColoursRunRedToBlue() {
        Color cool = HrDiagram.starColor(3000), hot = HrDiagram.starColor(20000);
        assertTrue(cool.getRed() > cool.getBlue());
        assertTrue(hot.getBlue() > hot.getRed());
    }

    @Test
    void formatsYears() {
        assertEquals("1.00 Myr", MainApp.formatYears(1e6));
        assertEquals("4.57 Gyr", MainApp.formatYears(4.57e9));
        assertEquals("672 kyr", MainApp.formatYears(672_000));
    }

    @Test
    void riskAndParamsJsonMap() {
        Api.Risk r = Api.GSON.fromJson("""
            {"source_id": "-27989", "name": "* alf Ori", "distance_pc": 131.0, "mass": 13.6, "mass_lo": 13.2,
             "mass_hi": 14.4, "phase_name": "core helium burning", "life_used": 0.91, "time_left_yr": 1.45e6,
             "time_left_lo": 1.26e6, "time_left_hi": 1.53e6, "hip": "27989", "phase": 3}
            """, Api.Risk.class);
        assertEquals("-27989", r.sourceId());
        assertEquals(1.45e6, r.timeLeftYr());
        Star s = Api.GSON.fromJson("""
            {"source_id": "1", "ra": 0, "dec": 0, "params": {"mh": [{"value": -0.1, "lo": -0.15, "hi": -0.05, "method": "xp_mlp"}]}}
            """, Star.class);
        assertEquals("xp_mlp", s.params().get("mh").getFirst().method());
        assertEquals("1.50 Tyr", MainApp.formatYears(1.5e12));
    }
}
