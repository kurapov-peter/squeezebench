#include "benchmark/runner.hpp"
#include "cli/options.hpp"
#include "scenario/scenario.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        const auto command = squeezebench::parse_cli(argc, argv);
        if (command.list_codecs) {
            squeezebench::print_codecs();
            return 0;
        }
        if (command.list_scenarios) {
            squeezebench::print_scenarios();
            return 0;
        }
        const auto& scenario = squeezebench::find_scenario(command.scenario);
        if (!scenario.runnable) {
            throw std::runtime_error(std::string{scenario.name} + ": " +
                                     std::string{scenario.blocked_reason});
        }
        squeezebench::print_result(
            squeezebench::run_scenario(scenario.name, command.benchmark));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "squeezebench: " << error.what() << '\n';
        return 1;
    }
}
