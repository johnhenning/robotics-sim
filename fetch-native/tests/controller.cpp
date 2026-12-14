#include <fetch_control.hpp>
#include <cassert>
#include <limits>

int main() {
    robotics_sim::FetchController baseline(0), delayed(2);
    const robotics_sim::FetchPoint offset{0.05, 0., -0.08};
    for (int t = 0; t < 50; ++t) {
        const auto raw = baseline.step(t, {}, offset, {});
        const auto predicted = delayed.step(t, {}, offset, {});
        assert(predicted[3] == (t < 19 ? 1. : -1.));
        if (!t) assert(raw == predicted);
        if (t == 1) assert(raw[0] > predicted[0] && predicted[0] > 0);
        if (t >= 19 && t < 29) assert(raw == predicted);
        for (auto x : predicted) assert(x >= -1 && x <= 1);
    }
    try {
        delayed.step(50, {}, {}, {});
        return 1;
    } catch (const std::invalid_argument&) {}
    robotics_sim::FetchController fresh(3);
    try {
        fresh.step(0, {}, {}, {0., 0., std::numeric_limits<double>::quiet_NaN()});
        return 1;
    } catch (const std::invalid_argument&) {}
    fresh.step(0, {}, {}, {});
    robotics_sim::FetchController filtered(3, true);
    assert(filtered.step(0, {}, offset, {})[0] == 0.8);
    try {
        filtered.step(1, {}, {}, {0., 0., std::numeric_limits<double>::quiet_NaN()});
        return 1;
    } catch (const std::invalid_argument&) {}
    const auto response = filtered.step(1, {}, {0.01, 0., -0.08}, {});
    assert(std::abs(response[0] - 16 * (0.35 * 0.01 + 0.65 * 0.05 - 0.032 * 0.8)) < 1e-14);
}
