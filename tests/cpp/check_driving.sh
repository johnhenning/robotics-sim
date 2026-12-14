#!/bin/sh
# The road simulator is header-only and has no MuJoCo dependency.
set -eu
mkdir -p reports
"${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude \
    tests/cpp/driving.cpp -o reports/test_driving
reports/test_driving
