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
#include "option_register.h"

void att::OptionRegister::RegisterOption(const std::string &name, const std::string &default_value, bool (*validate_func)(
        const std::map<std::string, std::string>::iterator iter)) {
    OptionInfo option;
    option.name = name;
    option.default_value = default_value;
    option.validate_func = validate_func;
    registered_options_.push_back(option);
    registered_options_name_.insert(name);
}

bool att::OptionRegister::ValidateOptionAndSetDefaultValue(std::map <std::string, std::string> &options) {
    // 检测是否有未注册的option
    for (const auto &[key, value] : options) {
        if (registered_options_name_.find(key) == registered_options_name_.cend()) {
            ATTLOGE(FAILED, "Option validation failed for option '%s'. It is not registered.", key.c_str());
            return false;
        }
    }
    // 校验并设置默认值
    for (auto const &registered_option : registered_options_) {
        const auto iter = options.find(registered_option.name);
        if (iter != options.cend()) {
            // 开始校验
            if (!registered_option.validate_func(iter)) {
                return false;
            }
        } else if (registered_option.default_value != "") { // ""视为无默认值
            // 设置默认值
            options[registered_option.name] = registered_option.default_value;
            ATTLOGW("setDefaultValue option[%s] = %s", registered_option.name.c_str(),
                    options[registered_option.name].c_str());
        }
    }
    return true;
}

bool att::ValidateBoolOption(const std::map<std::string, std::string>::iterator iter) {
    if (iter->second != "0" && iter->second != "1") {
        ATTLOGW("Invalid option[%s] = %s, set default value[0].", iter->first.c_str(), iter->second.c_str());
        iter->second = "0";
    }
    return true;
}

bool att::ValidatePathOption(const std::map<std::string, std::string>::iterator iter) {
    if (iter->second.empty()) {
        ATTLOGE(FAILED, "Invalid option[%s] is empty", iter->first.c_str());
        return false;
    }
    constexpr char kValidChars[] = "[A-Za-z\\d/_.-]+";
    std::regex e(kValidChars);
    std::smatch sm;
    if (!std::regex_match(iter->second, sm, e)){
        ATTLOGE(FAILED, "Invalid option[%s] = %s.", iter->first.c_str(), iter->second.c_str());
        return false;
    }
    return true;
}

bool att::ValidateNotEmptyOption(const std::map<std::string, std::string>::iterator iter) {
    if (iter->second.empty()) {
        ATTLOGE(FAILED, "Invalid option[%s] = %s.", iter->first.c_str(), iter->second.c_str());
        return false;
    }
    return true;
}

bool att::ValidateNotValidType(const std::map<std::string, std::string>::iterator iter) {
    if (iter->second == "HighPerf") {
        return true;
    } else if (iter->second == "AxesReorder") {
        return true;
    }
    ATTLOGE(FAILED, "Invalid type[%s].", iter->second.c_str());
    return false;
}
