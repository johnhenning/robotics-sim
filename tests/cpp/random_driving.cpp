#include <robotics_sim/driving.hpp>

#include <cassert>
#include <iostream>
#include <set>

using namespace robotics_sim::driving;

namespace {
void controls() {
    Episode e("random", 41, "normal", "busy");
    const auto& road = e.layout();
    assert(road.scenario == "city" && road.junction == "T-north");
    assert(std::abs(road.offset - 0.9358818177133799) < 1e-12);
    assert(std::abs(road.lane - 3.84518759639468) < 1e-12);

    // The next frame must apply the external command rather than replan using truth.
    int calls = 0;
    auto adapter = [&](int tick, const Actor& ego, std::span<const Actor> actors,
                       std::string_view light) {
        assert(tick == calls++ && !actors.empty() && light == "red");
        return detail::Plan{"test", 4., -4., 0.1, {{ego.x, ego.y}}};
    };
    const auto first = e.step_with(adapter);
    const auto next = e.step_with(adapter);
    assert(calls == 2 && first.tick == 0 && next.tick == 1);
    assert(first.decision == "test" && first.target_speed == 4. && first.path.size() == 1);
    assert(first.accel == -4. && first.steering == 0.1);
    assert(std::abs(next.ego.speed - first.ego.speed + 4. / 30) < 1e-12);
    assert(next.ego.y > first.ego.y && next.ego.yaw > 0.);
}

void early_stop() {
    // If sensing fails at launch, a stopped ego must not be driven through by
    // the queue when the light turns green or the pedestrians finish crossing.
    for (auto mode : {"city", "crosswalk", "random", "highway", "merge", "braking"}) {
        Episode e(mode, 41, "normal", "busy");
        for (;;) {
            const auto f = e.step_with([](int, const Actor& ego, std::span<const Actor>,
                                          std::string_view) {
                return detail::Plan{"halt", 0., -std::min(6., ego.speed * 30.), 0., {}};
            });
            assert(f.clearance > 0.);
            if (f.done.empty()) continue;
            assert(f.done == "timeout" && f.tick == 590 && f.ego.speed < 0.01);
            break;
        }
    }
}

void observations() {
    // Sensor estimates need not coincide with the lane centre.
    Layout road;
    road.lane = 3.3;
    road.offset = 10.;
    Actor ego{"ego", "ego", 10., -3.38, 0.001, 16., 4.5, 1.85};
    std::vector<Actor> traffic{{"lead", "car", 41., -3.21, 0.003, 13., 4.4, 1.8},
                               {"other", "car", -8., 0.02, -0.02, 26., 4.4, 1.8}};
    detail::Driver driver(false, road);
    assert(driver.plan("highway", {ego, traffic, "none"}).decision == "follow");
    traffic.back().x = 50.;
    assert(driver.plan("highway", {ego, traffic, "none"}).decision == "change lane");
}

void exercise(const Layout& road, Episode e) {
    const bool city = road.scenario == "city", street = city || road.scenario == "crosswalk";
    const bool turn = road.junction == "T-north" || road.junction == "T-south";
    const bool merge = road.scenario == "merge";
    const double side = road.junction == "T-north" ? 1. : -1.;
    detail::Driver oracle(false, road);
    Episode reference = e;
    bool curved = false, exited = false, stopped = false;
    for (;;) {
        const auto r = reference.step();
        auto f = e.step_with([&](int tick, const Actor& ego, std::span<const Actor> traffic,
                                 std::string_view light) {
            assert(tick == r.tick && light == r.signal && ego.x == r.ego.x);
            return oracle.plan(road.scenario, {ego, traffic, light});
        });
        assert(f.path == r.path && f.decision == r.decision && f.clearance == r.clearance);
        assert(f.clearance > 0. && f.ego.speed <= 23.01 && f.ego.speed >= 0.);
        if (f.tick == 0) {
            assert(f.ego.x == road.start_x && f.ego.y == road.start_y);
            const double length = city ? 31. : street ? 30. : merge ? 245. :
                                  road.scenario == "braking" ? 230. : 270.;
            assert(f.goal_x == road.offset + length);
        }
        if (street) {
            assert(f.ego.y == -road.lane / 2);
            if (f.signal == "red" || detail::occupied(f.actors)) {
                const double line = road.offset - (city ? 8.5 : 1.5);
                assert(f.ego.x + f.ego.length / 2 < line);
                if (f.ego.speed < 0.01) stopped = true;
            }
        } else if (merge) {
            assert(std::abs(f.ego.y - detail::ramp(f.ego.x, road)) < 0.35);
        }
        for (const auto& a : f.actors) {
            if (!street) {
                assert(a.y == -road.lane || a.y == 0. || (road.lanes == 3 && a.y == road.lane));
            } else if (turn && a.id == "turn") {
                assert(side * a.y >= -road.lane / 2);
                if (!f.tick) assert(a.x == road.offset - side * road.lane / 2);
                if (std::abs(a.yaw) > 0.1 && std::abs(a.yaw) < 1.4) curved = true;
                if (a.x > road.offset + 8.) {
                    assert(a.y == -road.lane / 2 && a.yaw == 0.);
                    exited = true;
                }
            }
            for (const auto& b : f.actors)
                if (&a < &b && std::abs(a.x - b.x) < 10 && std::abs(a.y - b.y) < 10)
                    assert(detail::clearance(a, b) > 0.);
        }
        if (f.done.empty()) continue;
        assert(f.done == "goal" && f.ego.x >= f.goal_x);
        if (turn) assert(curved && exited);
        if (street) assert(stopped);
        if (merge) assert(std::abs(f.ego.y + road.lane) < 0.01);
        break;
    }
}

void coverage() {
    std::set<std::string> scenarios, junctions;
    std::set<int> lanes;
    std::set<double> widths, ramp_lengths;
    for (int seed = 0; seed < 96; ++seed) {
        Episode e("random", seed, "normal", "busy");
        Episode other("random", seed, "cautious", "standard");
        const auto& a = e.layout();
        const auto& b = other.layout();
        assert(a.scenario == b.scenario && a.junction == b.junction && a.offset == b.offset);
        assert(a.lane == b.lane && a.lanes == b.lanes && a.lane >= 3.2 && a.lane <= 3.9);
        assert(a.ramp_start == b.ramp_start && a.ramp_end == b.ramp_end);
        assert(a.start_x == b.start_x && a.start_y == b.start_y);
        scenarios.insert(a.scenario);
        junctions.insert(a.junction);
        widths.insert(a.lane);
        if (a.junction == "motorway") lanes.insert(a.lanes);
        if (a.junction == "ramp") {
            assert(a.ramp_start > a.start_x && a.ramp_end > a.ramp_start);
            assert(detail::ramp(a.ramp_start, a) == -2 * a.lane);
            assert(detail::ramp(a.ramp_end, a) == -a.lane);
            ramp_lengths.insert(a.ramp_end - a.ramp_start);
        }
        exercise(a, e);
    }
    assert(scenarios.size() == 5 && junctions.size() == 6);
    assert(lanes.contains(2) && lanes.contains(3) && widths.size() > 90 && ramp_lengths.size() > 2);
}
} // namespace

int main() {
    controls();
    early_stop();
    observations();
    coverage();
    Episode regression("random", 439168, "normal", "busy");
    exercise(regression.layout(), regression);
    std::cout << "Random roads and external command checks passed\n";
}
