// Run with the installed gymnasium/envs/mujoco/assets directory as argv[1].
#include <robotics_sim/body_metrics.hpp>

#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

using robotics_sim::BodyMetrics;

void check(const std::string& root, const std::string& task, int skip, std::size_t size) {
    char error[512]{};
    const auto path = root + "/" + task + ".xml";
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
        mj_loadXML(path.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
    if (!model) throw std::runtime_error(error);
    std::unique_ptr<mjData, decltype(&mj_deleteData)> state(mj_makeData(model.get()), mj_deleteData);
    auto* m = model.get();
    auto* d = state.get();
    BodyMetrics metrics(task, m);
    assert(metrics.frame_skip() == skip && metrics.dt() == skip * m->opt.timestep);
    mj_forward(m, d);
    const auto first = metrics.observe(d);
    assert(first.size() == size && first[0] == d->qpos[2]);
    const auto before = metrics.progress(d);
    d->ctrl[0] = 0.2;
    for (int i = 0; i < skip; ++i) mj_step(m, d);
    mj_rnePostConstraint(m, d);
    const auto result = metrics.evaluate(d, before);
    assert(!result.terminated && std::isfinite(result.reward));
    assert(result.observation == metrics.observe(d));
    assert(result.observation[m->nq - 2] == d->qvel[0]);

    const double here = metrics.progress(d);
    if (task == "ant") {
        d->qpos[2] = 0.2;
        d->cfrc_ext[6] = 20.;
        assert(metrics.observe(d)[27] == 1.);
        assert(!metrics.evaluate(d, here).terminated);
        d->qpos[2] = 1.;
        assert(!metrics.evaluate(d, here).terminated);
        d->qvel[0] = std::numeric_limits<double>::infinity();
        assert(metrics.evaluate(d, here).terminated);
    } else if (task == "humanoid") {
        d->qpos[2] = 1.;
        d->cfrc_ext[6] = 1e6;
        const auto fallen = metrics.evaluate(d, here);
        assert(fallen.terminated && fallen.observation[270] == 1e6);
        assert(std::abs(fallen.reward + 10.004) < 1e-12);
        d->qpos[2] = 2.;
        assert(metrics.evaluate(d, here).terminated);
    } else {
        assert(std::abs(metrics.evaluate(d, here).reward + 4e-6) < 1e-14);
    }
    m->opt.timestep *= 2;
    try {
        BodyMetrics rejected(task, m);
        assert(false);
    } catch (const std::invalid_argument&) {}
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    check(argv[1], "ant", 5, 105);
    check(argv[1], "swimmer", 4, 8);
    check(argv[1], "humanoid", 5, 348);
}
