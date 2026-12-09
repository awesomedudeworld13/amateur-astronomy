// Exposes the engine to Python as `astroml.stellar_engine`. pybind11 converts std::vector <-> list;
// mass outside the grid (std::out_of_range) becomes stellar_engine.OutOfGrid, a ValueError.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "stellar_engine.hpp"

namespace py = pybind11;
using namespace stellar;

PYBIND11_MODULE(stellar_engine, m) {
    m.doc() = "MIST stellar evolution track interpolation";
    py::register_exception<std::out_of_range>(m, "OutOfGrid", PyExc_ValueError);

    py::class_<StarState>(m, "StarState")
        .def_readonly("age", &StarState::age)
        .def_readonly("mass", &StarState::mass)
        .def_readonly("logL", &StarState::logL)
        .def_readonly("logTeff", &StarState::logTeff)
        .def_readonly("logR", &StarState::logR)
        .def_readonly("phase", &StarState::phase)
        .def_readonly("eep", &StarState::eep)
        .def_readonly("next_phase_in", &StarState::next_phase_in)
        .def_readonly("next_phase", &StarState::next_phase)
        .def_readonly("lifetime", &StarState::lifetime)
        .def_readonly("alive", &StarState::alive)
        .def("__repr__", [](const StarState& s) {
            return "<StarState age=" + std::to_string(s.age) + " phase=" + std::to_string(s.phase) +
                   " logL=" + std::to_string(s.logL) + " logTeff=" + std::to_string(s.logTeff) + ">";
        });

    py::class_<MassFit>(m, "MassFit")
        .def_readonly("ok", &MassFit::ok)
        .def_readonly("mass", &MassFit::mass)
        .def_readonly("mass_lo", &MassFit::mass_lo)
        .def_readonly("mass_hi", &MassFit::mass_hi)
        .def_readonly("age", &MassFit::age)
        .def_readonly("age_lo", &MassFit::age_lo)
        .def_readonly("age_hi", &MassFit::age_hi)
        .def_readonly("phase", &MassFit::phase)
        .def("__repr__", [](const MassFit& f) {
            return f.ok ? "<MassFit " + std::to_string(f.mass) + " (" + std::to_string(f.mass_lo) + "-" +
                              std::to_string(f.mass_hi) + ") M_sun>"
                        : std::string("<MassFit no fit>");
        });

    py::class_<Engine>(m, "Engine")
        .def(py::init<const std::string&>(), py::arg("mist_dir"))
        .def("metallicities", &Engine::metallicities)
        .def("min_mass", &Engine::min_mass)
        .def("max_mass", &Engine::max_mass)
        .def("state", &Engine::state, py::arg("mass"), py::arg("feh"), py::arg("age_yr"))
        .def("evolve", &Engine::evolve, py::arg("mass"), py::arg("feh"), py::arg("age_yr"),
             py::arg("span_yr") = 1e6, py::arg("steps") = 100)
        .def("locate", &Engine::locate, py::arg("mass"), py::arg("feh"), py::arg("logTeff"),
             py::arg("logL"))
        .def("fit_mass", &Engine::fit_mass, py::arg("feh"), py::arg("logTeff"), py::arg("logL"),
             py::arg("sig_logT") = 0.005, py::arg("sig_logL") = 0.05);
}
