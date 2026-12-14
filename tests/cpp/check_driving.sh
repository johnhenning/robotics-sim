#!/bin/sh
# The road simulator is header-only and has no MuJoCo dependency.
set -eu
mkdir -p reports
for test in driving random_driving road_sensors; do
    "${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude \
        "tests/cpp/$test.cpp" -o "reports/test_$test"
    "reports/test_$test"
done
