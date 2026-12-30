// How the benchmark programs talk to Culkan.
//
// The library is preloaded, so it is there in some runs and not in others. That is why the programs are not
// linked with it, but look for its functions by name. The setup of a run is in environment variables only
// (CULKAN_SHARE, CULKAN_QUOTA), so the program is the same in all of them.
#pragma once

#include "culkan/culkan.h"

#include <chrono>
#include <cstdio>
#include <dlfcn.h>
#include <string>

// A function of culkan.h, or null if the library is not there.
#define CULKAN_FUNCTION(name) reinterpret_cast<decltype(&name)>(dlsym(RTLD_DEFAULT, #name))

namespace bench {

inline culkan_status_t culkan_status() {
    culkan_status_t status{};
    if (const auto get = CULKAN_FUNCTION(culkan_get_status)) get(0, &status);
    return status;
}

inline const char *name_of(culkan_state_t state) {
    switch (state) {
    case CULKAN_OFF: return "off";
    case CULKAN_WAITING: return "waiting";
    case CULKAN_ACTIVE: return "active";
    case CULKAN_INACTIVE: return "inactive";
    }
    return "?";
}

inline const char *name_of(culkan_mode_t mode) { return mode == CULKAN_INTRA_SM ? "intra-sm" : "inter-sm"; }

// For the CSV files. These columns say what Culkan did in a run.
constexpr const char *kStatusColumns = "sharing,channels,partition,mode,quota";

inline std::string status_values(const culkan_status_t &status) {
    const bool partitioned = status.partition != CULKAN_OFF;
    return std::string(name_of(status.sharing)) + "," + std::to_string(status.channels) + "," +
           name_of(status.partition) + "," + (partitioned ? name_of(status.mode) : "") + "," +
           (partitioned ? std::to_string(status.quota) : "");
}

inline double unix_time() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// The scripts look for this. They check that CUDA was isolated from graphics during the whole time.
inline void print_measured(double from, double to) { std::printf("  Measured from %.3f to %.3f\n", from, to); }

} // namespace bench
