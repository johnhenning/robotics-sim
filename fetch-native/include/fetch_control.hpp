#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <stdexcept>

namespace robotics_sim {
using FetchPoint = std::array<double, 3>;
using FetchAction = std::array<double, 4>;

// Simulated FetchPickAndPlace-v4 only. Keep one controller per episode.
// Without filtering a zero horizon reproduces the scripted carry-and-hold policy.
class FetchController {
    int next_ = 0;
    std::deque<FetchPoint> pending_;
    bool filtered_;
    FetchPoint previous_gripper_{}, previous_relative_{}, assumed_applied_{};

    void filter(int tick, FetchPoint& gripper, FetchPoint& relative) {
        // Predict how the last assumed delivered command moved the gripper.
        // Until lift the block rests on the table, then it follows the grasp.
        if (tick > 0) {
            for (int i = 0; i < 3; ++i) {
                const double move = 0.032 * assumed_applied_[i];
                const double grip_prior = previous_gripper_[i] + move;
                const double rel_prior = previous_relative_[i] - (tick < 23 ? move : 0.);
                gripper[i] = 0.35 * gripper[i] + 0.65 * grip_prior;
                relative[i] = 0.35 * relative[i] + 0.65 * rel_prior;
            }
        }
        previous_gripper_ = gripper;
        previous_relative_ = relative;
    }

public:
    explicit FetchController(int delay_steps, bool filtered = false) : filtered_(filtered) {
        if (delay_steps < 0 || delay_steps > 4)
            throw std::invalid_argument("Expected delay between 0 and 4 ticks");
        pending_.resize(delay_steps);
    }

    FetchAction step(int tick, FetchPoint gripper, FetchPoint relative_block, FetchPoint goal) {
        if (tick != next_ || tick >= 50)
            throw std::invalid_argument("Expected consecutive Fetch ticks 0 through 49");
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(gripper[i]) || !std::isfinite(relative_block[i]) ||
                !std::isfinite(goal[i]))
                throw std::invalid_argument("Expected finite Fetch coordinates");
        }
        if (filtered_) filter(tick, gripper, relative_block);
        FetchAction action{};
        for (int i = 0; i < 3; ++i) {
            double sum = 0;
            for (const auto& queued : pending_) sum += queued[i];
            const double shift = 0.032 * sum;
            double error = 0;
            if (tick < 19) {
                // During approach the table supports the block.
                error = relative_block[i] - shift;
                if (i == 2) error += tick < 8 ? 0.08 : -0.005;
            } else if (tick >= 29) {
                // During carry the grasped block moves with the gripper.
                error = goal[i] - (gripper[i] + (relative_block[i] + shift));
            } else if (tick >= 23 && i == 2) {
                error = 0.025;
            }
            action[i] = std::clamp(16 * error, -1., 1.);
        }
        action[3] = tick < 19 ? 1. : -1.;
        const FetchPoint issued{action[0], action[1], action[2]};
        if (filtered_) assumed_applied_ = pending_.empty() ? issued : pending_.front();
        if (!pending_.empty()) {
            pending_.pop_front();
            pending_.push_back(issued);
        }
        ++next_;
        return action;
    }
};
}  // namespace robotics_sim
