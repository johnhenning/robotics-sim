#include <robotics_sim/road_sensors.hpp>

#include <cassert>
#include <iostream>

using namespace robotics_sim::driving;

namespace {
using RGB = std::array<int, 3>;
constexpr RGB car{44, 132, 229}, truck{58, 215, 215}, person{218, 61, 204};
constexpr RGB red{245, 46, 40}, amber{247, 169, 35}, green{34, 229, 73};
const Actor origin{"ego", "ego", 0., 0., 0., 9., 4.5, 1.85};
const SensorRig rig(41);

bool near(RGB actual, RGB expected) {
    for (int k = 0; k < 3; ++k)
        if (std::abs(actual[k] - expected[k]) > 4) return false;
    return true;
}

int count(const Sensors& s, RGB expected) {
    return static_cast<int>(std::count_if(s.rgb.begin(), s.rgb.end(), [&](RGB pixel) {
        return near(pixel, expected);
    }));
}

bool same(const Sensors& a, const Sensors& b) {
    return a.rgb == b.rgb && a.ranges == b.ranges && a.reflectors == b.reflectors &&
           a.speed == b.speed && a.yaw == b.yaw;
}

void calibration() {
    // No traffic, only a west-facing signal and map reflectors.
    Layout city;
    Actor ego = origin;
    ego.y = -city.lane / 2.;
    ego.x = -32.;
    const auto a = rig.capture(0, city, ego, {}, "red");
    const auto b = rig.capture(0, city, ego, {}, "amber");
    const auto c = rig.capture(0, city, ego, {}, "green");
    const auto off = rig.capture(0, city, ego, {}, "none");
    assert(a.rgb.size() == 512 * 48 && a.ranges.size() == 720);
    assert(a.ranges == b.ranges && b.ranges == c.ranges && c.ranges == off.ranges);
    assert(std::ranges::all_of(a.ranges, [](double r) { return r == 0.; }));
    assert(count(off, red) + count(off, amber) + count(off, green) == 0);
    assert(count(a, red) == 2 && count(b, amber) == 2 && count(c, green) == 2);
    assert(near(a.rgb[17 * 512 + 255], red) && near(a.rgb[17 * 512 + 256], red));
    ego.x = -56.;
    const auto far = rig.capture(0, city, ego, {}, "green");
    assert(count(far, green) == 4);
    ego.x = -11.5;
    const auto stop = rig.capture(0, city, ego, {}, "green");
    assert(count(stop, green) > count(c, green));
    ego.x = -32.;
    const std::array blocker{Actor{"truck", "truck", -25., ego.y, 0., 0., 8., 2.3}};
    auto hidden = rig.capture(0, city, ego, blocker, "green");
    assert(count(hidden, green) == 0 && count(hidden, truck) > 0);
    // Translate the map and observer together. Reverse yaw to test the panorama seam.
    city.offset = 24.;
    ego.x += 24.;
    assert(same(a, rig.capture(0, city, ego, {}, "red")));
    ego.yaw = std::numbers::pi;
    auto rear = rig.capture(0, city, ego, {}, "red");
    assert(near(rear.rgb[17 * 512], red) && near(rear.rgb[17 * 512 + 511], red));
}

void projection() {
    Layout map;
    std::array traffic{Actor{"a", "car", 10., 0., 0., 1., 4., 2.}};
    auto scan = [&] { return rig.capture(7, map, origin, traffic, "none"); };
    auto forward = scan();
    assert(near(forward.rgb[24 * 512 + 256], car));
    const double cosine = std::cos(std::numbers::pi / 720.);
    assert(std::abs(forward.ranges[360] - 8. / cosine) <= .03);
    traffic[0].yaw = std::numbers::pi / 2;
    assert(std::abs(scan().ranges[360] - 9. / cosine) <= .03);
    traffic[0].x = 0.;
    traffic[0].y = 10.;
    const auto left = scan();
    assert(near(left.rgb[24 * 512 + 128], car));
    assert(std::abs(left.ranges[180] - 8. / cosine) <= .03);
    traffic[0].y = -10.;
    const auto right = scan();
    assert(near(right.rgb[24 * 512 + 384], car));
    assert(std::abs(right.ranges[540] - 8. / cosine) <= .03);
    traffic[0].x = -10.;
    traffic[0].y = 0.;
    const auto rear = scan();
    assert(near(rear.rgb[24 * 512], car) && near(rear.rgb[24 * 512 + 511], car));
    assert(std::abs(rear.ranges.front() - 9. / cosine) <= .03);
    traffic[0].x = 70.;
    assert(same(scan(), rig.capture(7, map, origin, {}, "none")));
}

void pavement() {
    Layout map;
    map.scenario = map.junction = "crosswalk";
    Actor ego = origin;
    ego.x = -10.;
    // Row 40 meets the ground at 6.67 m. Column 256 looks just right
    // of straight ahead, within the centre stripe when the ego is at y=0.
    const auto middle = rig.capture(0, map, ego, {}, "none");
    assert(near(middle.rgb[40 * 512 + 256], {223, 220, 197}));
    ego.y = -map.lane / 2;
    const auto lane = rig.capture(0, map, ego, {}, "none");
    assert(near(lane.rgb[40 * 512 + 256], {66, 71, 75}));
    assert(near(lane.rgb[40 * 512 + 128], {80, 111, 90}));
    // Lane paint has no horizontal laser return.
    assert(middle.ranges == lane.ranges);
}

void occlusion() {
    Layout map;
    std::array traffic{Actor{"a", "truck", 7., 0., 0., 1., 4., 2.},
                       Actor{"b", "person", 14., 0., 0., 1., .56, .56}};
    auto scan = [&] { return rig.capture(2, map, origin, traffic, "none"); };
    auto blocked = scan();
    const auto front = rig.capture(2, map, origin, std::span(traffic).first(1), "none");
    const auto back = rig.capture(2, map, origin, std::span(traffic).last(1), "none");
    assert(same(front, blocked) && count(blocked, person) == 0 && count(back, person) > 0);
    std::swap(traffic[0], traffic[1]);
    assert(same(blocked, scan()));
    // A car covers the lower part of the truck but leaves its roof line visible.
    traffic[0].kind = "truck";
    traffic[1].kind = "car";
    const auto partial = scan();
    assert(partial.ranges == blocked.ranges);
    assert(count(partial, car) > 0 && count(partial, truck) > 0);
    // Neither target identifiers nor scripted speeds leak into the measurements.
    traffic[0].id = "unrelated";
    traffic[1].speed = 19.;
    assert(same(partial, scan()));
}

bool detects(const Sensors& s, double x, double y) {
    return std::ranges::any_of(s.reflectors, [=](auto point) {
        return std::hypot(point[0] - x, point[1] - y) < .20;
    });
}

void landmarks() {
    Layout map;
    map.scenario = "highway";
    map.junction = "motorway";
    const auto bare = rig.capture(0, map, origin, {}, "none");
    assert(detects(bare, 0., 12.) && detects(bare, 0., -12.));
    assert(std::ranges::all_of(bare.ranges, [](double d) { return d == 0.; }));
    std::array traffic{Actor{"a", "car", 0., 6., 0., 0., 4., 2.}};
    const auto hidden = rig.capture(0, map, origin, traffic, "none");
    assert(!detects(hidden, 0., 12.) && detects(hidden, 0., -12.));
    traffic[0].y = 18.;
    const auto behind = rig.capture(0, map, origin, traffic, "none");
    assert(detects(behind, 0., 12.));
    // The bright return masks a farther vehicle but never becomes a traffic point.
    assert(behind.ranges[179] == 0. && behind.ranges[180] == 0.);
    assert(std::ranges::any_of(behind.ranges, [](double r) { return r > 16.; }));
    Actor ego = origin;
    ego.yaw = std::numbers::pi / 2;
    ego.x = map.offset = 7.;
    auto turned = rig.capture(0, map, ego, {}, "none");
    assert(detects(turned, 12., 0.) && detects(turned, -12., 0.));
    map.scenario = "city";
    map.junction = "T-north";
    turned = rig.capture(0, map, ego, {}, "none");
    assert(!detects(turned, 12., 0.) && detects(turned, -12., 0.));
}

void noise() {
    Layout map;
    const std::array traffic{Actor{"a", "truck", 6., 0., 0., 0., 4., 8.}};
    auto capture = [&](const SensorRig& r, int tick) {
        return r.capture(tick, map, origin, traffic, "none");
    };
    const auto a = capture(rig, 0), b = capture(SensorRig(42), 0), c = capture(rig, 1);
    assert(same(a, capture(rig, 0)));
    for (const auto* other : {&b, &c}) {
        assert(a.rgb != other->rgb && a.ranges != other->ranges);
        assert(a.yaw != other->yaw && a.speed != other->speed && a.reflectors != other->reflectors);
    }
    int dropped = 0;
    for (int tick = 0; tick < 32; ++tick) {
        auto sample = capture(rig, tick);
        assert(std::abs(sample.speed - origin.speed) <= .04 && std::abs(sample.yaw) <= .002);
        for (const auto& rgb : sample.rgb)
            for (int channel : rgb) assert(channel >= 0 && channel <= 255);
        for (int i = 270; i < 450; ++i) {
            if (!sample.ranges[i]) {
                ++dropped;
                continue;
            }
            const double angle = (359.5 - i) * std::numbers::pi / 360.;
            assert(std::abs(sample.ranges[i] - 4. / std::cos(angle)) <= .03);
        }
    }
    assert(dropped > 50 && dropped < 200);
    std::cout << dropped << " dropped of 5760 unoccluded LiDAR beams\n";
}
} // namespace

int main() {
    calibration();
    projection();
    pavement();
    occlusion();
    landmarks();
    noise();
}
