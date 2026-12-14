#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace robotics_sim::driving {
// Static map prior, in metres. The origin of a local road is (offset, 0).
// All positions including ramp endpoints and the launch pose are world-space.
struct Layout {
    std::string scenario = "city", junction = "four-way";
    double offset = 0., lane = 3.6;
    int lanes = 2;
    double ramp_start = 35., ramp_end = 110.;
    double start_x = -32., start_y = -1.8;
};

struct Actor {
    std::string id, kind;
    double x, y, yaw, speed, length, width;
};

struct Frame {
    int tick;
    std::string done, decision, signal;
    double goal_x, clearance, accel, steering, target_speed;
    Actor ego;
    std::vector<Actor> actors;
    std::vector<std::array<double, 2>> path;
};

namespace detail {
constexpr double pi = std::numbers::pi;
constexpr double wheelbase = 2.75;
constexpr double right_lane = -3.6;
constexpr double city_stop = -11.5, zebra_stop = -5.0;

// The evaluator treats all footprints as oriented rectangles. Use the separating
// axes for penetration and vertex-to-rectangle distances for disjoint corners.
struct Box {
    double x, y, c, s, a, b;
    explicit Box(const Actor& v)
        : x(v.x), y(v.y), c(std::cos(v.yaw)), s(std::sin(v.yaw)),
          a(v.length / 2), b(v.width / 2) {}

    double separation(const Box& q) const {
        const double dx = q.x - x, dy = q.y - y;
        const double u = std::abs(c * q.c + s * q.s), v = std::abs(c * q.s - s * q.c);
        return std::max(std::abs(c * dx + s * dy) - a - q.a * u - q.b * v,
                        std::abs(c * dy - s * dx) - b - q.b * u - q.a * v);
    }

    double vertex_distance_squared(const Box& q) const {
        double best = std::numeric_limits<double>::max();
        for (double i : {-q.a, q.a}) {
            for (double j : {-q.b, q.b}) {
                const double dx = q.x - x + i * q.c - j * q.s;
                const double dy = q.y - y + i * q.s + j * q.c;
                const double u = std::max(0., std::abs(c * dx + s * dy) - a);
                const double v = std::max(0., std::abs(c * dy - s * dx) - b);
                best = std::min(best, u * u + v * v);
            }
        }
        return best;
    }
};

inline double clearance(const Actor& a, const Actor& b) {
    const Box p(a), q(b);
    const double gap = std::max(p.separation(q), q.separation(p));
    if (gap <= 0) return gap;
    return std::sqrt(std::min(p.vertex_distance_squared(q), q.vertex_distance_squared(p)));
}

// Constant acceleration over each physics interval, with no reverse motion.
inline void advance(Actor& a, double accel, double steering, double dt) {
    const double speed = std::max(0., a.speed + accel * dt);
    const double distance = (speed + a.speed) * dt / 2;
    const double turn = distance * std::tan(steering) / wheelbase;
    a.x += distance * std::cos(a.yaw + turn / 2);
    a.y += distance * std::sin(a.yaw + turn / 2);
    a.yaw += turn;
    a.speed = speed;
}

inline double stop_accel(double speed, double distance) {
    if (distance < 0.002) return -std::min(6., speed * 30);
    return -std::min(6., speed * speed / (2 * distance));
}

inline bool occupied(std::span<const Actor> traffic) {
    for (const auto& a : traffic)
        if (a.kind == "person" && (std::abs(a.y) < 4.05 || a.y * std::sin(a.yaw) < 0))
            return true;
    return false;
}

inline double ramp(double x, const Layout& road = {}) {
    const double u = std::clamp((x - road.ramp_start) / (road.ramp_end - road.ramp_start), 0., 1.);
    return -2 * road.lane + road.lane * u * u * (3 - 2 * u);
}

inline double gap(const Actor& ego, const Actor& car) {
    return std::abs(ego.x - car.x) - (ego.length + car.length) / 2;
}

// Only current state and the visible signal enter the driver. No event times,
// future motion, random seed or scoring data are available here.
struct Observation {
    const Actor& ego;
    std::span<const Actor> traffic;
    std::string_view signal;
};

struct Plan {
    std::string decision;
    double target, accel = 0., steering = 0.;
    std::vector<std::array<double, 2>> path;
};

class Driver {
    bool cautious_;
    double headway_;
    Layout road_;
    bool merged_ = false;
    std::optional<double> lane_change_;

    double center(std::string_view mode, double x) const {
        if (mode == "city" || mode == "crosswalk") return -road_.lane / 2;
        if (mode == "merge") return ramp(x, road_);
        if (!lane_change_) return -road_.lane;
        const double u = std::clamp((x - *lane_change_) / 48, 0., 1.);
        return -road_.lane + road_.lane * u * u * (3 - 2 * u);
    }

    static bool in_lane(const Actor& car, double lane) {
        return std::abs(car.y - lane) <= 1.5;
    }

    bool open(const Observation& obs, double lane) const {
        for (const auto& car : obs.traffic) {
            if (!in_lane(car, lane)) continue;
            const bool ahead = car.x > obs.ego.x;
            const double closing = (ahead ? 1 : -1) * (obs.ego.speed - car.speed);
            const double reserve = (ahead ? obs.ego.speed : car.speed) * headway_ * 0.65;
            if (gap(obs.ego, car) < 3 + reserve + 2.4 * std::max(0., closing)) return false;
        }
        return true;
    }

  public:
    explicit Driver(bool cautious, const Layout& road = {})
        : cautious_(cautious), headway_(cautious ? 1.55 : 1.1), road_(road) {}

    Plan plan(std::string_view mode, const Observation& obs) {
        const auto& e = obs.ego;
        const bool street = mode == "city" || mode == "crosswalk";
        const double cruise = street ? (cautious_ ? 7.3 : 9.) : (cautious_ ? 20. : 23.);
        Plan p{"cruise", cruise, 0., 0., {}};
        std::optional<double> stop;
        const double yield_x = road_.ramp_start + 23;
        if (street) {
            const double line = road_.offset + (mode == "city" ? city_stop : zebra_stop);
            const bool red = obs.signal == "red" || obs.signal == "amber";
            if (e.x < line + 2. && (red || occupied(obs.traffic))) {
                stop = line;
                p.decision = red ? "stop" : "yield";
            }
        } else {
            if (mode == "highway" && !lane_change_) {
                for (const auto& car : obs.traffic) {
                    if (in_lane(car, -road_.lane) && car.x > e.x && gap(e, car) < 40 &&
                        car.speed < cruise - 2 && open(obs, 0.)) {
                        lane_change_ = e.x;
                        break;
                    }
                }
            }
            if (mode == "merge" && !merged_) {
                merged_ = open(obs, -road_.lane);
                if (!merged_) {
                    p.decision = "yield";
                    p.target = std::min(11., std::sqrt(4 * std::max(0., yield_x - e.x)));
                }
            }
            // Track the lead in every lane still occupied by our footprint.
            for (const auto& car : obs.traffic) {
                if (car.x <= e.x) continue;
                const bool entering = (lane_change_ && in_lane(car, 0.)) ||
                                      (merged_ && in_lane(car, -road_.lane));
                if (!entering && std::abs(car.y - e.y) >= 2.35) continue;
                const double spare = gap(e, car) - 3 - headway_ * e.speed;
                const double safe = std::max(0., car.speed + 0.55 * spare);
                if (safe < p.target) {
                    p.target = safe;
                    p.decision = "follow";
                }
            }
            if (lane_change_) {
                if (e.x < *lane_change_ + 48) p.decision = "change lane";
                else if (std::ranges::any_of(obs.traffic, [&](const Actor& car) {
                             return in_lane(car, -road_.lane) && car.x > e.x - 8;
                         }))
                    p.decision = "pass";
            }
            if (merged_ && e.x < road_.ramp_end) p.decision = "merge";
        }
        if (stop) {
            p.target = 0;
            p.accel = stop_accel(e.speed, *stop - e.x);
        } else {
            const double braking = mode == "braking" ? -6. : -3.5;
            p.accel = std::clamp(1.6 * (p.target - e.speed), braking, cautious_ ? 2. : 2.6);
            if (p.accel < -3.5 && mode == "braking") p.decision = "brake";
        }
        // Pure pursuit of the same route sampled for display.
        const double look = std::clamp(e.speed * 0.55, 5., 12.);
        const double angle = std::atan2(center(mode, e.x + look) - e.y, look);
        p.steering = std::atan2(2 * wheelbase * std::sin(angle - e.yaw),
                                std::hypot(look, center(mode, e.x + look) - e.y));
        double horizon = std::max(12., 2.5 * e.speed);
        if (stop) horizon = std::max(0., *stop - e.x);
        if (mode == "merge" && !merged_)
            horizon = std::min(horizon, std::max(0., yield_x - e.x));
        p.path.push_back({e.x, e.y});
        for (int i = 1; i <= 20; ++i) {
            const double x = e.x + horizon * i / 20;
            p.path.push_back({x, center(mode, x)});
        }
        return p;
    }
};
} // namespace detail

class Episode {
    static constexpr double dt = 1. / 30;
    static constexpr int substeps = 4;
    std::uint32_t state_;
    Layout layout_;
    detail::Driver driver_;
    bool busy_, finished_ = false;
    int tick_ = 0;
    double goal_, brake_time_ = 0., green_time_ = 0.;
    Actor ego_;
    std::vector<Actor> actors_;
    detail::Plan command_;

    // Mix adjacent seeds before the first draw (MurmurHash3 finalizer). Unsigned
    // wraparound and a power-of-two scale keep the generator platform independent.
    static std::uint32_t mix(std::uint32_t x) {
        x ^= x >> 16;
        x *= 0x85ebca6bu;
        x ^= x >> 13;
        x *= 0xc2b2ae35u;
        return x ^ (x >> 16);
    }

    double sample(double lo, double hi) {
        state_ = 1664525u * state_ + 1013904223u;
        return lo + (hi - lo) * (state_ / 4294967296.);
    }

    Layout make_layout(const std::string& mode) {
        Layout road;
        const bool random = mode == "random";
        if (random) {
            // Sample road types, not episode outcomes. Replaying a seed with a
            // new profile or traffic density preserves the entire road.
            constexpr std::array modes{"highway", "braking", "merge", "crosswalk",
                                       "city", "city", "city"};
            const int index = static_cast<int>(sample(0., modes.size()));
            road.scenario = modes[index];
            if (index == 5) road.junction = "T-north";
            if (index == 6) road.junction = "T-south";
            road.offset = sample(-18., 18.);
            road.lane = sample(3.2, 3.9);
            road.ramp_start = road.offset + sample(31., 42.);
            road.ramp_end = road.ramp_start + sample(73., 88.);
        } else {
            road.scenario = mode;
        }
        if (road.scenario == "city" || road.scenario == "crosswalk") {
            if (road.scenario == "crosswalk") road.junction = "crosswalk";
            road.start_x = road.offset - (road.scenario == "city" ? 32. : 30.);
            road.start_y = -road.lane / 2;
        } else if (road.scenario == "highway" || road.scenario == "braking" ||
                   road.scenario == "merge") {
            const bool merge = road.scenario == "merge";
            road.junction = merge ? "ramp" : "motorway";
            road.lanes = random && sample(0., 1.) < 0.5 ? 2 : 3;
            road.start_x = road.offset;
            road.start_y = merge ? -2 * road.lane : -road.lane;
        } else {
            throw std::invalid_argument("Unknown road scenario");
        }
        return road;
    }

    void car(std::string id, double x, double y, double speed, double yaw = 0., bool truck = false) {
        actors_.push_back({std::move(id), truck ? "truck" : "car", layout_.offset + x, y, yaw, speed,
                           truck ? 8. : 4.4, truck ? 2.3 : 1.8});
    }

    double arm() const { return layout_.junction == "T-north" ? 1. : -1.; }

    void street(bool city, bool cautious) {
        const double half = layout_.lane / 2;
        const bool through = layout_.junction == "four-way";
        ego_ = {"ego", "ego", layout_.start_x, layout_.start_y, 0., cautious ? 7.6 : 8.6,
                4.5, 1.85};
        goal_ = layout_.offset + (city ? 31. : 30.);
        green_time_ = sample(5.9, 6.25);
        car("opposite", 28., half, 6.5, detail::pi);
        car("behind", layout_.start_x - layout_.offset - 12., -half, 6.7);
        if (through) {
            car("north", half, -10., sample(6.1, 6.7), detail::pi / 2);
            car("south", -half, 12., sample(6.8, 7.3), -detail::pi / 2);
        } else if (city) {
            car("turn", -arm() * half, arm() * 13., sample(3.4, 3.8), -arm() * detail::pi / 2);
        }
        auto walk = [&](std::string id, double px, double py, double speed) {
            actors_.push_back({std::move(id), "person", layout_.offset + px, py,
                               py < 0 ? detail::pi / 2 : -detail::pi / 2,
                               speed, 0.56, 0.56});
        };
        const double crossing = city ? -6. : 0.;
        walk("walker-1", crossing - 0.85, -4.4, sample(1.24, 1.42));
        walk("walker-2", crossing, 4.9, sample(1.03, 1.11));
        walk("walker-3", crossing + 0.85, -5.1, sample(1.11, 1.28));
        // At a T junction the eastern crossing is reserved for turning traffic.
        if (through) walk("walker-4", 6., 4.3, sample(1.22, 1.35));
        if (busy_) {
            car("opposite-2", 40., half, 6.5, detail::pi);
            if (through) {
                car("north-2", half, -23., 6.1, detail::pi / 2);
                car("south-2", -half, 25., 6.8, -detail::pi / 2);
            } else if (city) {
                car("queue", -arm() * half, arm() * 25., 5.8, -arm() * detail::pi / 2);
            }
        }
    }

    void highway(bool cautious) {
        const bool merge = layout_.scenario == "merge", brake = layout_.scenario == "braking";
        const double lane = layout_.lane;
        ego_ = {"ego", "ego", layout_.start_x, layout_.start_y, 0.,
                merge ? 14. : (cautious ? 17.5 : 18.5), 4.5, 1.85};
        goal_ = layout_.offset + (merge ? 245. : (brake ? 230. : 270.));
        if (merge) {
            car("mainline", sample(19., 24.), -lane, 20.5);
            const bool gap = sample(0., 1.) < (busy_ ? 0.15 : 0.4);
            const double neighbor_x = sample(-10., -5.);
            const double neighbor_speed = sample(18.8, 19.6);
            car("neighbor", gap ? -48. : neighbor_x, -lane, neighbor_speed);
            car("rear", gap ? -95. : -78., -lane, 17.5);
        } else {
            const double lead_x = sample(33., 39.);
            const double lead_speed = brake ? sample(18., 19.) : sample(12., 13.);
            car("lead", lead_x, -lane, lead_speed, 0., !brake);
            brake_time_ = sample(2.6, 3.5);
            car("rear", -24., -lane, brake ? 16. : 13.);
        }
        const double passing_x = sample(-10., -5.);
        const double passing_speed = sample(22.5, 23.4);
        car("passing", passing_x, 0., passing_speed);
        car("center", 26., 0., 24.);
        car("center-rear", busy_ ? -53. : -68., 0., sample(17., 18.));
        if (layout_.lanes == 3) {
            car("fast", sample(5., 13.), lane, 25.5);
            car("fast-rear", -25., lane, sample(24., 25.));
            if (layout_.scenario == "highway") car("fast-trailing", -67., lane, 22.5);
        }
        if (busy_) {
            car("center-truck", 47., 0., 24., 0., true);
            if (layout_.lanes == 3) {
                car("fast-2", -45., lane, 23.);
                car("fast-3", 39., lane, 26.);
            }
        }
    }

    std::string signal() const {
        if (layout_.scenario != "city") return "none";
        return tick_ * dt < green_time_ ? "red" : "green";
    }

    double acceleration(const Actor& a) const {
        if (a.kind == "person") {
            const double left = 5.65 - a.y * std::sin(a.yaw);
            if (left < 0.8) return detail::stop_accel(a.speed, left);
        } else if (layout_.scenario == "city" || layout_.scenario == "crosswalk") {
            if (a.id == "queue") return detail::stop_accel(a.speed, arm() * a.y - 11.5);
            if (std::abs(std::sin(a.yaw)) > 0.5) return 0.;
            // An external controller can halt well before the crossing. The
            // follower needs space to brake at 6 m/s² even on a green signal.
            if (a.id == "behind" && ego_.x > a.x && std::abs(ego_.y - a.y) < 2.35) {
                const double reserve = 3. + (a.speed * a.speed - ego_.speed * ego_.speed) / 12.;
                if (detail::gap(a, ego_) < reserve) return -6.;
            }
            const bool waiting = signal() == "red" || detail::occupied(actors_);
            const double line = layout_.scenario == "city" ? detail::city_stop : detail::zebra_stop;
            const double offset = a.id == "opposite" ? 0. : 12.;
            const double left = line - offset - (a.x - layout_.offset) * std::cos(a.yaw);
            if (waiting) return detail::stop_accel(a.speed, left);
            return std::clamp(6.5 - a.speed, 0., 1.7);
        } else if (a.id == "lead" && layout_.scenario == "braking") {
            const double elapsed = tick_ * dt - brake_time_;
            if (elapsed < 0) return 0.;
            if (elapsed < 2.25) return -6.;
            if (elapsed > 3.6) return std::clamp(18.5 - a.speed, 0., 2.3);
        } else if (a.id == "rear" && std::abs(ego_.y - a.y) < 2.35 && ego_.x > a.x) {
            const double safe = ego_.speed + 0.5 * (detail::gap(a, ego_) - 4 - a.speed);
            return std::clamp(1.5 * (safe - a.speed), -6., 0.);
        }
        return 0.;
    }

    // Incoming traffic on the single arm turns east along a tangent quarter
    // circle. Parameterizing by distance keeps both speed and heading continuous.
    void turn(Actor& a, double time) const {
        if (a.yaw == 0.) {
            detail::advance(a, std::clamp(6.5 - a.speed, 0., 1.7), 0., dt / substeps);
            return;
        }
        constexpr double radius = 5.5;
        constexpr double quarter = detail::pi / 2;
        const double side = arm(), half = layout_.lane / 2;
        const double approach = 13. + side * half - radius;
        const double distance = a.speed * time - approach;
        const double angle = std::clamp(distance / radius, 0., quarter);
        a.x = layout_.offset - side * half + radius * (1 - std::cos(angle)) +
              std::max(0., distance - quarter * radius);
        a.y = -half + side * (radius * (1 - std::sin(angle)) + std::max(0., -distance));
        a.yaw = side * (angle - quarter);
    }

    double closest() const {
        double result = std::numeric_limits<double>::max();
        for (const auto& a : actors_) result = std::min(result, detail::clearance(ego_, a));
        return result;
    }

  public:
    Episode(std::string mode, int seed, std::string profile, std::string traffic)
        : state_(mix(static_cast<std::uint32_t>(seed))), layout_(make_layout(mode)),
          driver_(profile == "cautious", layout_), busy_(traffic == "busy") {
        if (seed < 0 || seed > 999999 || (profile != "normal" && profile != "cautious") ||
            (traffic != "standard" && !busy_))
            throw std::invalid_argument("Invalid road experiment settings");
        if (layout_.scenario == "city" || layout_.scenario == "crosswalk")
            street(layout_.scenario == "city", profile == "cautious");
        else
            highway(profile == "cautious");
    }

    const Layout& layout() const { return layout_; }

    // The adapter captures sensors from this instant's immutable state. Its
    // returned command is applied over the next four physics intervals.
    template<class Adapter>
    Frame step_with(Adapter&& adapter) {
        if (finished_) throw std::runtime_error("Road episode already finished");
        double distance = closest();
        if (tick_ > 0) {
            for (int i = 0; i < substeps; ++i) {
                detail::advance(ego_, command_.accel, command_.steering, dt / substeps);
                for (auto& a : actors_) {
                    if (a.id == "turn") turn(a, (tick_ - 1 + (i + 1.) / substeps) * dt);
                    else detail::advance(a, acceleration(a), 0., dt / substeps);
                }
                distance = closest();
                if (distance <= 0.) break;
            }
        }
        const std::string light = signal();
        command_ = std::forward<Adapter>(adapter)(int{tick_}, std::as_const(ego_),
                                                  std::span<const Actor>(actors_),
                                                  std::string_view(light));
        const std::string done = distance <= 0. ? "collision" :
                                 ego_.x >= goal_ ? "goal" : tick_ >= 590 ? "timeout" : "";
        finished_ = !done.empty();
        return {tick_++, done, command_.decision, light, goal_, distance, command_.accel,
                command_.steering, command_.target, ego_, actors_, command_.path};
    }

    // Existing idealized driver, also available for paired oracle runs.
    Frame step() {
        return step_with([&](int, const Actor& ego, std::span<const Actor> traffic,
                             std::string_view light) {
            return driver_.plan(layout_.scenario, {ego, traffic, light});
        });
    }
};
} // namespace robotics_sim::driving
