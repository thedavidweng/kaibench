#include "report/json_v1.hpp"
#include "report/detail/json_cursor.hpp"
#include "platform/host_profile.hpp"

#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kaibench::report {

using namespace kaibench::bench;
using namespace kaibench::platform;

#include "detail/json_v1_write.inc"
#include "detail/json_v1_read.inc"

bool deserialize_report_json_v1(std::string_view json_text,
                                BenchmarkReport& out,
                                std::string& error_out) {
    return deserialize_report_json_v1_streaming(json_text, out, error_out);
}

}  // namespace kaibench::report
