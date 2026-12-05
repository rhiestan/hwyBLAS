/* The selection of the SIMD target with the environment variable
 * HWYBLAS_TARGET, which the library reads when it is loaded; ctest runs this
 * with different values. (The GoogleTest programs skip their tests where the
 * named target is not selected.)
 *
 *   target_selection_test <name>   that target is the only one
 *   target_selection_test all      no target is selected
 *   target_selection_test any      the same where there may be only one
 *
 * Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.
 */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hwyblas/hwyblas.h"

static int failures = 0;

static void check(int ok, const char* what) {
  if (!ok) {
    printf("FAILED: %s (target %s)\n", what, hwyblas_target_name());
    ++failures;
  }
}

static int same_name(const char* a, const char* b) {
  for (; *a != '\0' && *b != '\0'; ++a, ++b) {
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
  }
  return *a == *b;
}

int main(int argc, char** argv) {
  const int64_t targets = hwyblas_available_targets();
  const int one = targets != 0 && (targets & (targets - 1)) == 0;
  const int64_t last = targets & -targets;
  const char* automatic;
  if (argc != 2) return 2;
  automatic = hwyblas_target_name();
  if (strcmp(argv[1], "any") == 0) {
    check(targets != 0, "targets are available");
  } else if (strcmp(argv[1], "all") != 0) {
    check(one, "one target is available");
    check(same_name(automatic, argv[1]), "the named target is selected");
  } else {
    /* The builds of the supported architectures have a baseline target and
     * at least one better one that the test machines have. */
    check(targets != 0 && !one, "several targets are available");
  }
  hwyblas_force_target(last);
  hwyblas_force_target(0);
  check(strcmp(hwyblas_target_name(), automatic) == 0,
        "0 restores the selection");
  check(hwyblas_available_targets() == targets, "the targets are unchanged");
  return failures != 0;
}
