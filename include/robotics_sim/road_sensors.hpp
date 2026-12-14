#pragma once

#include "driving.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace robotics_sim::driving {

// Both instruments look along ego +X. Columns start behind the left shoulder
// and increase clockwise. All positions returned by the scanner are ego-local.
struct Sensors {
    std::vector<std::array<int, 3>> rgb;       // 512 x 48, row major, RGB8
    std::vector<double> ranges;                // 720 horizontal rays, 0 if missing
    std::vector<std::array<double, 2>> reflectors;
    double speed, yaw;                         // m/s, radians
};

namespace sensor_detail {
using RGB = std::array<int, 3>;
constexpr int width = 512, height = 48, beams = 720;
constexpr double tau = 2. * std::numbers::pi, focal = width / tau;
constexpr double mount = 1.35, limit = 65., pole_radius = 0.15;

// Counter-based draws keep common pixels and beams aligned across occlusions.
inline std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

struct Noise {
    std::uint32_t key;
    double unit(unsigned channel) const {
        return mix(key + channel) / 4294967296.;
    }
    double symmetric(unsigned channel, double bound) const {
        return (2. * unit(channel) - 1.) * bound;
    }
};

struct XY {
    double x, y;
    XY operator+(XY v) const { return {x + v.x, y + v.y}; }
    XY operator-(XY v) const { return {x - v.x, y - v.y}; }
    XY operator*(double scale) const { return {x * scale, y * scale}; }
    double dot(XY v) const { return x * v.x + y * v.y; }
    double cross(XY v) const { return x * v.y - y * v.x; }
    XY left() const { return {-y, x}; }
};

inline XY direction(double angle) { return {std::cos(angle), std::sin(angle)}; }

template<int N>
inline const std::array<XY, N>& directions() {
    static const auto table = [] {
        std::array<XY, N> rays{};
        for (int i = 0; i < N; ++i) rays[i] = direction((.5 - (i + .5) / N) * tau);
        return rays;
    }();
    return table;
}

// Camera and scanner share the physical scene, never samples or measurements.
struct Solid {
    XY center, forward;
    double a, b, radius, top;
    RGB paint;
};

struct Scene {
    std::vector<Solid> solids;
    std::vector<XY> poles;
    XY lamp, across;

    Scene(const Layout& map, const Actor& ego, std::span<const Actor> traffic) {
        const XY forward = direction(ego.yaw);
        auto local = [&](double x, double y) {
            const XY d{x - ego.x, y - ego.y};
            return XY{forward.dot(d), forward.cross(d)};
        };
        lamp = local(map.offset + 8., -map.lane / 2);
        across = {forward.y, forward.x};
        for (const auto& actor : traffic) {
            const XY center = local(actor.x, actor.y);
            const double radius = .5 * std::hypot(actor.length, actor.width);
            if (center.dot(center) > (limit + radius) * (limit + radius)) continue;
            const bool walker = actor.kind == "person", truck = actor.kind == "truck";
            solids.push_back({center, direction(actor.yaw - ego.yaw), actor.length / 2.,
                              actor.width / 2., radius, walker ? 1.75 : truck ? 3.1 : 1.55,
                              walker ? RGB{218, 61, 204} : truck ? RGB{58, 215, 215}
                                                                 : RGB{44, 132, 229}});
        }
        const double nearest = std::round((ego.x - map.offset) / 12.);
        for (int j = -6; j <= 6; ++j) {
            for (double y : {-12., 12.}) {
                const double k = nearest + j;
                // Leave the cross street clear where a side arm exists.
                if (k == 0 && map.scenario == "city" &&
                    (map.junction == "four-way" ||
                     map.junction == (y > 0 ? "T-north" : "T-south")))
                    continue;
                poles.push_back(local(map.offset + 12. * k, y));
            }
        }
    }
};

// Inverse project each downward pixel to z=0. The visible paint is static
// road geometry, independent of the route and any controller decisions.
inline void background(std::vector<RGB>& image, const Layout& map, const Actor& ego) {
    constexpr RGB verge{80, 111, 90}, stripe{223, 220, 197};
    const bool city = map.scenario == "city", urban = city || map.scenario == "crosswalk";
    const bool merge = map.scenario == "merge";
    const XY forward = direction(ego.yaw);
    const double lane = map.lane;
    for (int row = 0; row < height; ++row) {
        const double slope = (row + .5 - height / 2.) / focal;
        if (slope <= 0. || mount / slope > limit) {
            const RGB haze{143 + row, 171 + row, 193 + row};
            std::fill_n(image.begin() + row * width, width, haze);
            continue;
        }
        const RGB asphalt{106 - row, 111 - row, 115 - row};
        for (int col = 0; col < width; ++col) {
            const XY ray = directions<width>()[col] * (mount / slope);
            const XY d = forward * ray.x + forward.left() * ray.y;
            const double x = (ego.x - map.offset) + d.x, y = ego.y + d.y;
            const double ax = std::abs(x), ay = std::abs(y);
            auto& pixel = image[row * width + col];
            if (urban) {
                const bool arm = city && ax <= lane &&
                    (map.junction == "four-way" || map.junction == (y > 0 ? "T-north" : "T-south"));
                const bool zebra = (ay <= lane && std::abs(ax - (city ? 6. : 0.)) <= 1.5 &&
                                      std::fmod(ay, .7) < .35) ||
                                    (arm && std::abs(ay - 6.) <= 1.5 && std::fmod(ax, .7) < .35);
                const bool stop = y < 0. && std::abs(x + (city ? 8.5 : 1.5)) < .15;
                const bool paint = (ay <= lane && (!city || ax > lane) &&
                                    (ay < .08 || ay > lane - .15 || stop)) ||
                                   (arm && ay > lane && (ax < .08 || ax > lane - .15));
                pixel = zebra || paint ? stripe : (arm || ay <= lane) ? asphalt : verge;
            } else {
                const double low = merge ? detail::ramp(x + map.offset, map) - lane / 2 : -1.5 * lane;
                const double high = (map.lanes - 1.5) * lane;
                const bool dashed = (std::abs(ay - lane / 2) < .09 ||
                                     (merge && std::abs(y + 1.5 * lane) < .09)) &&
                                    std::fmod(ax, 6.) < 3.;
                pixel = y < low || y > high ? verge :
                        y < low + .15 || y > high - .15 || dashed ? stripe : asphalt;
            }
        }
    }
}

// Rasterize vertical walls into a cylindrical pinhole image. Intersect the
// column's horizontal half-plane with each edge, then project the height span
// at that depth. A short occluder can hide only the lower part of a tall object.
inline std::vector<RGB> photograph(const Scene& scene, const Layout& map, const Actor& ego,
                                   std::string_view light, Noise noise) {
    std::vector<RGB> image(width * height);
    std::vector<double> depth(image.size(), limit + 1.);
    background(image, map, ego);
    auto wall = [&](XY a, XY b, double bottom, double top, RGB color) {
        const XY edge = b - a;
        const double area = a.cross(edge);
        for (int col = 0; col < width; ++col) {
            const XY ray = directions<width>()[col];
            const double denom = ray.cross(edge);
            if (std::abs(denom) < 1e-12) continue;
            const double u = a.cross(ray) / denom;
            if (u < 0. || u > 1.) continue;
            const double distance = area / denom;
            if (!(distance >= .01 && distance <= limit)) continue;
            const auto row_at = [&](double z) {
                const double row = height / 2. - focal * (z - mount) / distance;
                return static_cast<int>(std::clamp(std::ceil(row - .5), 0., double(height)));
            };
            const int end = row_at(bottom);
            for (int row = row_at(top); row < end; ++row) {
                const int pixel = row * width + col;
                if (distance < depth[pixel]) {
                    depth[pixel] = distance;
                    image[pixel] = color;
                }
            }
        }
    };
    for (const Solid& s : scene.solids) {
        const XY u = s.forward * s.a, v = s.forward.left() * s.b;
        const XY a = s.center - u - v, b = s.center + u - v;
        const XY c = s.center + u + v, d = s.center - u + v;
        wall(a, b, 0., s.top, s.paint);
        wall(b, c, 0., s.top, s.paint);
        wall(c, d, 0., s.top, s.paint);
        wall(d, a, 0., s.top, s.paint);
    }
    for (XY p : scene.poles) {
        const double distance = std::hypot(p.x, p.y);
        if (distance <= pole_radius || distance > limit) continue;
        const XY side = p.left() * (pole_radius / distance);
        wall(p - side, p + side, 0., 2., {154, 154, 154});
    }
    // A single illuminated panel faces the incoming eastbound lane.
    if (light != "none" && scene.lamp.cross(scene.across) > 0.) {
        const XY side = scene.across * .45;
        const RGB color = light == "red" ? RGB{245, 46, 40}
                          : light == "amber" ? RGB{247, 169, 35} : RGB{34, 229, 73};
        wall(scene.lamp - side, scene.lamp + side, 4.05, 4.95, color);
    }
    for (unsigned i = 0; i < image.size(); ++i) {
        const auto n = mix(noise.key + 4096u + i);
        for (int k = 0; k < 3; ++k)
            image[i][k] += static_cast<int>(((n >> (10 * k)) & 1023u) % 9u) - 4;
    }
    return image;
}

// LiDAR uses independent slab intersections in the target's local frame.
inline double hit(XY ray, const Solid& s, double nearest) {
    if (std::abs(ray.cross(s.center)) > s.radius || ray.dot(s.center) < -s.radius)
        return nearest;
    double entry = 0., exit = nearest;
    auto slab = [&](XY axis, double half) {
        const double d = ray.dot(axis), p = s.center.dot(axis);
        if (std::abs(d) < 1e-12) return std::abs(p) <= half;
        const double a = (p - half) / d, b = (p + half) / d;
        entry = std::max(entry, std::min(a, b));
        exit = std::min(exit, std::max(a, b));
        return entry <= exit;
    };
    return slab(s.forward, s.a) && slab(s.forward.left(), s.b) ? entry : nearest;
}

inline void scan(const Scene& scene, Noise noise, Sensors& out) {
    out.ranges.resize(beams);
    std::vector<XY> bright;
    for (int i = 0; i < beams; ++i) {
        const XY ray = directions<beams>()[i];
        double distance = limit + 1.;
        for (const auto& solid : scene.solids) distance = hit(ray, solid, distance);
        bool reflective = false;
        for (XY p : scene.poles) {
            const double along = p.dot(ray), across = p.cross(ray);
            if (along <= 0. || std::abs(across) > pole_radius) continue;
            const double t = along - std::sqrt(pole_radius * pole_radius - across * across);
            if (t > 0. && t < distance) {
                distance = t;
                reflective = true;
            }
        }
        if (distance > limit || noise.unit(2 * i) < .02) continue;
        const double range = std::clamp(distance + noise.symmetric(2 * i + 1, .03), .01, limit);
        if (reflective)
            bright.push_back(ray * range);
        else
            out.ranges[i] = range;
    }
    // Cluster high-intensity hits *after* displacement and dropout. Distances
    // between measured points, not simulated landmark identities, define a pole.
    while (!bright.empty()) {
        const XY anchor = bright.back();
        auto end = std::partition(bright.begin(), bright.end(), [&](XY p) {
            const XY d = p - anchor;
            return d.dot(d) > .4 * .4;
        });
        XY sum{};
        for (auto i = end; i != bright.end(); ++i) sum = sum + *i;
        const XY mean = sum * (1. / (bright.end() - end));
        bright.erase(end, bright.end());
        // Mean depth bias for uniformly sampled chords across a known cylinder.
        const double correction = std::numbers::pi * pole_radius / 4.;
        const XY center = mean * (1. + correction / std::hypot(mean.x, mean.y));
        out.reflectors.push_back({center.x, center.y});
    }
}
} // namespace sensor_detail

class SensorRig {
    std::uint32_t seed_;

  public:
    explicit SensorRig(int seed) : seed_(seed) {
        if (seed < 0 || seed > 999999) throw std::invalid_argument("Invalid road sensor seed");
    }

    Sensors capture(int tick, const Layout& layout, const Actor& ego,
                    std::span<const Actor> actors, std::string_view light) const {
        if (tick < 0 || (light != "red" && light != "green" && light != "amber" && light != "none"))
            throw std::invalid_argument("Invalid sensor tick or light");
        using namespace sensor_detail;
        const Noise noise{mix(seed_ ^ mix(static_cast<std::uint32_t>(tick)))};
        const Scene scene(layout, ego, actors);
        Sensors out;
        out.rgb = photograph(scene, layout, ego, light, noise);
        scan(scene, noise, out);
        out.speed = std::max(0., ego.speed + noise.symmetric(2048, .04));
        out.yaw = ego.yaw + noise.symmetric(2049, .002);
        return out;
    }
};
} // namespace robotics_sim::driving
