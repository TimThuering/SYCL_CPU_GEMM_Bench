#include "bench/config.hpp"

#include <ostream>

namespace bench {

void print_config(std::ostream& os, const Config& cfg) {
  const Problem& p = cfg.problem;
  os << "stage:         " << cfg.stage << " (variant " << cfg.variant << ")\n"
     << "problem:       M=" << p.m << " N=" << p.n << " K=" << p.k
     << " (lda=" << p.lda << " ldb=" << p.ldb << " ldc=" << p.ldc << ")\n"
     << "seed:          " << cfg.seed << "\n"
     << "iterations:    1 cold + " << cfg.warmup << " warmup + " << cfg.reps << " timed\n"
     << "verify:        " << (cfg.verify ? "yes" : "no") << "\n"
     << "output:        " << (cfg.output.empty() ? "stdout" : cfg.output) << "\n";
  if (!cfg.label.empty()) os << "label:         " << cfg.label << "\n";
}

} // namespace bench
