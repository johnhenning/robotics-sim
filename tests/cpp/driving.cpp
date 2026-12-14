#include <robotics_sim/driving.hpp>

#include <cassert>
#include <iostream>
#include <set>

using namespace robotics_sim::driving;

namespace {
const Actor& find(const Frame& f, std::string_view name) {
    for (const auto& a : f.actors)
        if (a.id == name) return a;
    throw std::runtime_error("Missing actor " + std::string(name));
}

void geometry() {
    Actor a{"one", "car", 0, 0, 0, 0, 4, 2};
    Actor b{"two", "car", 7, 6, 0, 0, 4, 2};
    assert(detail::clearance(a, b) == 5.);  // 3 m longitudinal, 4 m lateral.
    b.x = 4;
    b.y = 0;
    assert(detail::clearance(a, b) == 0.);
    b.yaw = detail::pi / 2;
    assert(std::abs(detail::clearance(a, b) - 1.) < 1e-12);
    b.x = 2.5;
    assert(std::abs(detail::clearance(a, b) + 0.5) < 1e-12);
    b.yaw = detail::pi / 4;
    b.x = 4;
    assert(detail::clearance(a, b) < 0.);
    assert(detail::clearance(a, b) == detail::clearance(b, a));

    a.speed = 5.;
    detail::advance(a, -6., 0., 0.5);
    assert(a.speed == 2. && a.x == 1.75 && a.y == 0.);
    detail::advance(a, 1., 0.2, 0.1);
    assert(a.y > 0. && a.yaw > 0.);
}

void parameters() {
    auto reject = [](auto mode, int seed, auto profile, auto density) {
        try {
            Episode e(mode, seed, profile, density);
            assert(false);
        } catch (const std::invalid_argument&) {}
    };
    reject("unknown", 0, "normal", "standard");
    reject("city", -1, "normal", "standard");
    reject("city", 1000000, "normal", "standard");
    reject("city", 0, "reckless", "standard");
    reject("city", 0, "normal", "empty");

    // In particular, changing argument evaluation order must not swap random draws.
    const auto first = Episode("highway", 41, "normal", "standard").step();
    const auto& lead = find(first, "lead");
    const auto& passing = find(first, "passing");
    assert(lead.x == 37.900498183909804 && lead.speed == 12.525996717158705);
    assert(passing.x == -8.9347397396340966);
    assert(std::abs(passing.speed - 23.132740575517527) < 1e-12);
    const auto other = Episode("highway", 42, "normal", "standard").step();
    assert(find(other, "lead").x != lead.x);
    const auto ramp = Episode("merge", 41, "normal", "standard").step();
    assert(find(ramp, "neighbor").x == -5.3915171686094254);
    assert(std::abs(find(ramp, "neighbor").speed - 18.970441641658546) < 1e-12);

    Episode left("merge", 999999, "normal", "busy"), right = left;
    for (;;) {
        const auto a = left.step(), b = right.step();
        assert(a.tick == b.tick && a.decision == b.decision && a.path == b.path);
        assert(a.ego.x == b.ego.x && a.ego.y == b.ego.y && a.ego.speed == b.ego.speed);
        assert(a.clearance == b.clearance && a.done == b.done);
        if (!a.done.empty()) break;
    }
}

void check_gap() {
    const Actor ego{"ego", "ego", 0., -3.6, 0., 16., 4.5, 1.85};
    std::vector<Actor> traffic{{"leader", "truck", 31., -3.6, 0., 12., 8., 2.3},
                               {"neighbor", "car", -18., 0., 0., 26., 4.4, 1.8}};
    detail::Driver driver(false);
    assert(driver.plan("highway", {ego, traffic, "none"}).decision == "follow");
    traffic.back().x = 30.;
    assert(driver.plan("highway", {ego, traffic, "none"}).decision == "change lane");
}

int exercise(const std::string& mode, int seed, const std::string& profile,
             const std::string& traffic) {
    Episode e(mode, seed, profile, traffic);
    std::set<std::string> decisions;
    bool stopped = false, green_yield = false, slowed = false;
    double x = -100., speed = 0., accel = 0.;
    for (int tick = 0; tick <= 590; ++tick) {
        const auto f = e.step();
        const auto& v = f.ego;
        decisions.insert(f.decision);
        assert(tick == f.tick && v.kind == "ego" && v.x >= x);
        assert(v.speed >= 0. && v.speed <= 23.01 && f.target_speed >= 0.);
        assert(std::abs(f.accel) <= 6. && std::abs(f.steering) < 0.3);
        assert(std::abs(v.speed * v.speed * std::tan(f.steering) / 2.75) < 3.);
        if (tick > 0) assert(std::abs(v.speed - std::max(0., speed + accel / 30)) < 1e-9);
        x = v.x;
        speed = v.speed;
        accel = f.accel;
        assert(!f.path.empty() && f.path.front()[0] == x && f.path.front()[1] == v.y);
        for (auto p : f.path) assert(std::isfinite(p[0]) && std::isfinite(p[1]));
        std::set<std::string> names{v.id};
        double closest = 1e6;
        for (const auto& a : f.actors) {
            if (!tick) assert(names.insert(a.id).second);
            assert(a.length > 0. && a.width > 0. && a.speed >= 0. && a.speed < 30.);
            assert(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.yaw));
            closest = std::min(closest, detail::clearance(v, a));
            for (const auto& b : f.actors) {
                if (&a < &b && std::abs(a.x - b.x) < 10 && std::abs(a.y - b.y) < 10)
                    assert(detail::clearance(a, b) > 0.);
            }
        }
        assert(f.clearance == closest && closest > 0.);
        if (mode == "city" || mode == "crosswalk") {
            assert(v.y == -1.8);
            assert((mode == "city") == (f.signal != "none"));
            if (f.signal == "red" || detail::occupied(f.actors)) {
                const double line = mode == "city" ? -8.5 : -1.5;
                assert(v.x + v.length / 2 < line);
                const auto& opposite = find(f, "opposite");
                assert(opposite.x - opposite.length / 2 > -line);
                if (v.speed < 0.01) stopped = true;
            }
            if (f.signal == "green" && f.decision == "yield") green_yield = true;
        } else {
            assert(f.signal == "none");
            if (mode == "merge") assert(std::abs(v.y - detail::ramp(v.x)) < 0.3);
            if (mode == "braking" && v.speed < 11. && find(f, "lead").speed < 6.) slowed = true;
        }
        if (f.done.empty()) continue;
        assert(f.done == "goal" && v.x >= f.goal_x);
        if (mode == "city" || mode == "crosswalk") assert(stopped && decisions.contains("yield"));
        if (mode == "city") assert(green_yield && decisions.contains("stop"));
        if (mode == "merge") assert(decisions.contains("merge") && std::abs(v.y + 3.6) < 0.01);
        if (mode == "braking") assert(slowed && decisions.contains("brake") && v.speed > 15.);
        if (mode == "highway") {
            assert(decisions.contains("follow") && decisions.contains("change lane"));
            assert(decisions.contains("pass") && v.x > find(f, "lead").x + 8.);
            assert(std::abs(v.y) < 0.01);
        }
        try {
            (void)e.step();
            assert(false);
        } catch (const std::runtime_error&) {}
        return tick;
    }
    throw std::runtime_error("No terminal frame");
}
} // namespace

int main() {
    geometry();
    parameters();
    check_gap();
    for (std::string mode : {"city", "crosswalk", "highway", "merge", "braking"}) {
        const auto standard = Episode(mode, 0, "normal", "standard").step();
        const auto busy = Episode(mode, 0, "normal", "busy").step();
        assert(busy.actors.size() > standard.actors.size());
        for (const auto& traffic : {"standard", "busy"}) {
            int normal = 0, cautious = 0;
            for (int seed : {0, 1, 7, 18, 41, 42, 709, 10139, 841225, 999999}) {
                normal += exercise(mode, seed, "normal", traffic);
                cautious += exercise(mode, seed, "cautious", traffic);
            }
            assert(cautious > normal);
        }
        std::cout << mode << " 40 native runs passed\n";
    }
}
