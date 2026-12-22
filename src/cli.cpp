#include "bench/cli.hpp"

#include <cxxopts.hpp>

#include <cstdint>
#include <iostream>
#include <string>

#include "bench/build_info.hpp"
#include "bench/layout.hpp"
#include "bench/stages.hpp"

namespace bench {

namespace {

std::string stage_list_text() {
  std::string s;
  for (const auto& st : stage_names) {
    if (!s.empty()) s += ", ";
    s += st.name;
  }
  return s;
}

std::string join_argv(int argc, char** argv) {
  std::string out;
  for (int i = 0; i < argc; ++i) {
    std::string arg = argv[i];
    if (i > 0) out += ' ';
    if (arg.find_first_of(" \t\"'") != std::string::npos) {
      out += '\'';
      out += arg;
      out += '\'';
    } else {
      out += arg;
    }
  }
  return out;
}

// Upper bound for every dimension incl. padding.
constexpr std::size_t max_dim = 1'000'000;

void validate(Config& cfg) {
  if (cfg.stage.empty())
    throw UsageError("missing --stage (one of: " + stage_list_text() + ")");
  if (!is_stage_name(cfg.stage))
    throw UsageError("unknown stage '" + cfg.stage + "' (one of: " + stage_list_text() + ")");
  // Whether the variant exists is backend-specific (checked by the driver: UNSUPPORTED)
  if (!is_valid_variant_name(cfg.variant))
    throw UsageError("invalid variant name '" + cfg.variant + "' (1..32 characters of a-z, 0-9, _)");

  Problem& p = cfg.problem;
  if (p.m == 0 || p.n == 0 || p.k == 0)
    throw UsageError("matrix dimensions must be >= 1");

  if (p.m > max_dim || p.n > max_dim || p.k > max_dim || cfg.ld_pad > max_dim)
    throw UsageError("matrix dimensions and --ld-pad must be <= " + std::to_string(max_dim));
  if (cfg.arena_offset && (*cfg.arena_offset % arena_offset_step != 0 || *cfg.arena_offset >= arena_page))
    throw UsageError("--arena-offset must be a multiple of " + std::to_string(arena_offset_step) + " below " +
                     std::to_string(arena_page));

  p.lda = p.k + cfg.ld_pad;
  p.ldb = p.n + cfg.ld_pad;
  p.ldc = p.n + cfg.ld_pad;

  if (cfg.reps == 0)
    throw UsageError("--reps must be >= 1");
}

} // namespace

CliResult parse_cli(int argc, char** argv) {
  cxxopts::Options options("gemm_bench",
                           "SYCL CPU GEMM benchmark: C = A * B (double, row-major).\n"
                           "One run = one stage, one problem size; the result is written as JSON.\n");

  const Config def;  // defaults

  // clang-format off
  options.add_options("Kernel")
    ("s,stage", "Kernel stage (see --list-stages)", cxxopts::value<std::string>())
    ("variant", "Kernel variant of the stage (see --list-stages)",
        cxxopts::value<std::string>()->default_value(def.variant));

  options.add_options("Problem")
    ("size", "Sets M = N = K", cxxopts::value<std::size_t>()->default_value("1000"))
    ("m", "Rows of A and C (overrides --size)", cxxopts::value<std::size_t>())
    ("n", "Columns of B and C (overrides --size)", cxxopts::value<std::size_t>())
    ("k", "Columns of A / rows of B (overrides --size)", cxxopts::value<std::size_t>())
    ("ld-pad", "Extra elements per row (lda = K + pad, ldb = ldc = N + pad)",
        cxxopts::value<std::size_t>()->default_value(std::to_string(def.ld_pad)))
    ("seed", "Data generation seed", cxxopts::value<std::uint64_t>()->default_value(std::to_string(def.seed)))
    ("require-alignment", "Abort if the matrices are not page-aligned (default: record it and continue)")
    ("arena-offset", "Start the arena BYTES past a page boundary (multiple of 64, < 4096; one extra page is "
                     "allocated). Default: where the allocation returns it",
        cxxopts::value<std::size_t>(), "BYTES");

  options.add_options("Run")
    ("warmup", "Untimed iterations after the cold one",
        cxxopts::value<std::size_t>()->default_value(std::to_string(def.warmup)))
    ("reps", "Timed iterations", cxxopts::value<std::size_t>()->default_value(std::to_string(def.reps)));

  options.add_options("Verification")
    ("no-verify", "Skip the verification against the host reference");

  options.add_options("Output")
    ("o,output", "JSON output file (default: stdout)", cxxopts::value<std::string>())
    ("label", "Free-form label stored in the result", cxxopts::value<std::string>())
    ("q,quiet", "No human-readable summary on stderr");

  options.add_options("Info")
    ("h,help", "Print help")
    ("version", "Print build information")
    ("list-stages", "List kernel stages")
    ("list-devices", "List visible devices");
  // clang-format on

  CliResult res;
  res.help_text = options.help({"Kernel", "Problem", "Run", "Verification", "Output", "Info"});

  cxxopts::ParseResult r;
  try {
    r = options.parse(argc, argv);
  } catch (const cxxopts::exceptions::exception& e) {
    throw UsageError(e.what());
  }

  if (!r.unmatched().empty()) {
    std::string extra;
    for (const auto& u : r.unmatched()) extra += " " + u;
    throw UsageError("unexpected positional argument(s):" + extra);
  }

  if (r.count("help"))         { res.action = CliAction::help;         return res; }
  if (r.count("version"))      { res.action = CliAction::version;      return res; }
  if (r.count("list-stages"))  { res.action = CliAction::list_stages;  return res; }
  if (r.count("list-devices")) { res.action = CliAction::list_devices; return res; }

  Config& cfg = res.config;
  try {
    if (r.count("stage")) cfg.stage = r["stage"].as<std::string>();
    cfg.variant = r["variant"].as<std::string>();

    const auto size = r["size"].as<std::size_t>();
    cfg.problem.m = r.count("m") ? r["m"].as<std::size_t>() : size;
    cfg.problem.n = r.count("n") ? r["n"].as<std::size_t>() : size;
    cfg.problem.k = r.count("k") ? r["k"].as<std::size_t>() : size;
    cfg.ld_pad = r["ld-pad"].as<std::size_t>();
    cfg.seed = r["seed"].as<std::uint64_t>();
    cfg.require_alignment = r.count("require-alignment") > 0;
    if (r.count("arena-offset")) cfg.arena_offset = r["arena-offset"].as<std::size_t>();

    cfg.warmup = r["warmup"].as<std::size_t>();
    cfg.reps = r["reps"].as<std::size_t>();

    cfg.verify = r.count("no-verify") == 0;

    if (r.count("output")) cfg.output = r["output"].as<std::string>();
    if (r.count("label")) cfg.label = r["label"].as<std::string>();
    cfg.quiet = r.count("quiet") > 0;
  } catch (const cxxopts::exceptions::exception& e) {
    throw UsageError(e.what());
  }

  cfg.command_line = join_argv(argc, argv);
  validate(cfg);
  return res;
}

bool handle_common_action(const CliResult& res) {
  switch (res.action) {
    case CliAction::help:
      std::cout << res.help_text;
      return true;
    case CliAction::version:
      print_build_info(std::cout);
      return true;
    case CliAction::run:
    case CliAction::list_stages:
    case CliAction::list_devices:
      return false;
  }
  return false;
}

} // namespace bench
