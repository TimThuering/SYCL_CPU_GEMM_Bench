#include "bench/stages.hpp"

#include <iomanip>
#include <ostream>

namespace bench {

bool is_valid_variant_name(std::string_view name) {
  if (name.empty() || name.size() > 32) return false;
  for (char ch : name)
    if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_')) return false;
  return true;
}

void print_stage_list(std::ostream& os, const std::vector<StageVariantInfo>& registered) {
  for (const auto& st : stage_names) {
    os << "  " << std::left << std::setw(13) << st.name << st.description << "\n";
    for (const auto& r : registered) {
      if (r.stage != st.name) continue;
      os << "    --variant " << std::setw(16) << r.variant;
      if (r.variant == base_variant)
        os << "(default) apples-to-apples kernel";
      else
        os << r.description << (r.target.empty() ? "" : " [for ") << r.target << (r.target.empty() ? "" : "]");
      os << "\n";
    }
  }
}

} // namespace bench
