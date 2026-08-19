#pragma once

#include <span>
#include <string_view>

namespace squeezebench {

struct ScenarioDescriptor {
    std::string_view name;
    std::string_view description;
    bool runnable;
    std::string_view blocked_reason;
};

std::span<const ScenarioDescriptor> scenarios();
const ScenarioDescriptor& find_scenario(std::string_view name);

} // namespace squeezebench
