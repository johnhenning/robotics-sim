#pragma once

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace robotics_sim {

struct BodyResult {
    std::vector<double> observation;
    double reward;
    bool terminated;
};

// Studio's unmodified Gymnasium v5 benchmarks. The caller owns the model
// and data, performs seeded reset and tracks the independent time limit.
// All methods read existing simulation state without advancing or refreshing it.
class BodyMetrics {
    enum class Task { ant, swimmer, humanoid };
    struct Layout {
        Task task;
        int nq, nv, nu, bodies, skip, observations;
        double timestep;
    };

    static Layout layout(std::string_view task) {
        if (task == "ant") return {Task::ant, 15, 14, 8, 14, 5, 105, 0.01};
        if (task == "swimmer") return {Task::swimmer, 5, 5, 2, 4, 4, 8, 0.01};
        if (task == "humanoid") return {Task::humanoid, 24, 23, 17, 14, 5, 348, 0.003};
        throw std::invalid_argument("Expected ant, swimmer or humanoid");
    }

    Layout spec_;
    const mjModel* model_;
    double mass_ = 0;

    // Match the eight-lane pairwise reduction of short NumPy float64 arrays.
    template<class Value>
    static double sum(int n, Value value) {
        int i = 0;
        double total = 0;
        if (n >= 8) {
            std::array<double, 8> v{};
            for (; i + 8 <= n; i += 8)
                for (int j = 0; j < 8; ++j) v[j] += value(i + j);
            total = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        }
        for (; i < n; ++i) total += value(i);
        return total;
    }

    void check(const mjData* data) const {
        if (!data || data->signature != model_->signature)
            throw std::invalid_argument("Expected MuJoCo data matching the body model");
    }

    bool healthy(const mjData* data) const {
        if (spec_.task == Task::swimmer) return true;
        const double z = data->qpos[2];
        if (spec_.task == Task::humanoid) return z > 1.0 && z < 2.0;
        auto finite = [](double value) { return std::isfinite(value); };
        return z >= 0.2 && z <= 1.0 &&
               std::all_of(data->qpos, data->qpos + spec_.nq, finite) &&
               std::all_of(data->qvel, data->qvel + spec_.nv, finite);
    }

    double force(double value) const {
        return spec_.task == Task::ant ? std::clamp(value, -1., 1.) : value;
    }

public:
    BodyMetrics(std::string_view task, const mjModel* model)
        : spec_(layout(task)), model_(model) {
        if (!model || model->nq != spec_.nq || model->nv != spec_.nv ||
            model->nu != spec_.nu || model->nbody != spec_.bodies ||
            model->opt.timestep != spec_.timestep)
            throw std::invalid_argument("Expected standard Gymnasium v5 model dimensions and timestep");
        if (spec_.task == Task::humanoid) {
            mass_ = sum(spec_.bodies, [model](int i) { return model->body_mass[i]; });
            if (!std::isfinite(mass_) || mass_ <= 0)
                throw std::invalid_argument("Invalid humanoid mass");
        }
    }

    int frame_skip() const { return spec_.skip; }
    double dt() const { return spec_.skip * spec_.timestep; }

    // Gymnasium excludes root X and Y from all three policy observations.
    std::vector<double> observe(const mjData* data) const {
        check(data);
        std::vector<double> obs;
        obs.reserve(spec_.observations);
        obs.insert(obs.end(), data->qpos + 2, data->qpos + spec_.nq);
        obs.insert(obs.end(), data->qvel, data->qvel + spec_.nv);
        if (spec_.task == Task::humanoid) {
            obs.insert(obs.end(), data->cinert + 10, data->cinert + 10 * spec_.bodies);
            obs.insert(obs.end(), data->cvel + 6, data->cvel + 6 * spec_.bodies);
            obs.insert(obs.end(), data->qfrc_actuator + 6, data->qfrc_actuator + spec_.nv);
        }
        if (spec_.task != Task::swimmer)
            for (int i = 6; i < 6 * spec_.bodies; ++i) obs.push_back(force(data->cfrc_ext[i]));
        return obs;
    }

    // Sample before the first physics substep. Humanoid uses the mass
    // centre, Ant uses the torso frame and Swimmer uses the root coordinate.
    double progress(const mjData* data) const {
        check(data);
        if (spec_.task == Task::swimmer) return data->qpos[0];
        if (spec_.task == Task::ant) return data->xpos[3];
        double weighted = 0;
        for (int i = 0; i < spec_.bodies; ++i)
            weighted += model_->body_mass[i] * data->xipos[3 * i];
        return weighted / mass_;
    }

    // Evaluate immediately after frame_skip() steps and mj_rnePostConstraint,
    // before a viewer can refresh derived geometry with mj_forward.
    BodyResult evaluate(const mjData* data, double before) const {
        const double speed = (progress(data) - before) / dt();
        const double controls = sum(spec_.nu, [data](int i) {
            return data->ctrl[i] * data->ctrl[i];
        });
        if (spec_.task == Task::swimmer)
            return {observe(data), speed - 1e-4 * controls, false};

        // The reward includes world-body forces even though observations omit them.
        const double contact = sum(6 * spec_.bodies, [&](int i) {
            const double f = force(data->cfrc_ext[i]);
            return f * f;
        });
        const bool alive = healthy(data);
        if (spec_.task == Task::ant) {
            const double costs = 0.5 * controls + 5e-4 * contact;
            return {observe(data), speed + (alive ? 1. : 0.) - costs, !alive};
        }
        const double costs = 0.1 * controls + std::min(5e-7 * contact, 10.);
        return {observe(data), 1.25 * speed + (alive ? 5. : 0.) - costs, !alive};
    }
};

}  // namespace robotics_sim
