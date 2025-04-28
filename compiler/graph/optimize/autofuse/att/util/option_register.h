/**
 * 版权所有 (c) 华为技术有限公司 2024
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ATT_OPTION_REGISTER_H_
#define ATT_OPTION_REGISTER_H_

#include <vector>
#include <map>
#include <regex>
#include <unordered_set>
#include "common/checker.h"

namespace att {
    struct OptionInfo {
        std::string name;
        std::string default_value;

        bool (*validate_func)(const std::string &value);
    };

    class OptionRegister {
    public:
        void RegisterOption(const std::string &name, const std::string &default_value,
                            bool (*validate_func)(const std::string &value));

        bool ValidateAndInitInnerOptions(std::map <std::string, std::string> &inner_options,
                                         const std::map <std::string, std::string> &options);

    private:
        std::vector <OptionInfo> registered_options_;
        std::unordered_set <std::string> registered_options_name_;
    };

    bool ValidateBoolOption(const std::string &value);

    bool ValidatePathOption(const std::string &value);

    bool ValidateNotEmptyOption(const std::string &value);

    bool ValidateNotNegativeNumber(const std::string &value);

    bool ValidateIdentifierName(const std::string &value);

    bool ValidateNotValidType(const std::string &value);

    bool ValidateAttScenarioType(const std::string &value);

    bool RegisterOptionsAndInitInnerOptions(std::map <std::string, std::string> &inner_options,
                                            const std::map <std::string, std::string> &options,
                                            const std::string &graphs_name);
}  // namespace att

#endif  // ATT_OPTION_REGISTER_H_