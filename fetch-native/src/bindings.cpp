#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <fetch_control.hpp>

namespace py = pybind11;
using robotics_sim::FetchController;

PYBIND11_MODULE(robolab_fetch, m) {
    py::class_<FetchController>(m, "FetchController")
        .def(py::init<int, bool>(), py::arg("delay_steps"), py::arg("filtered") = false)
        .def("step", &FetchController::step, py::arg("tick"), py::arg("gripper"),
             py::arg("relative_block"), py::arg("goal"));
}
