// Compare two reviewed kernels on visible device 0.
// --list FILE accepts one whitespace-separated argument list per line.
// Event intervals include possible gaps between launches in a single stream.
#include <acl/acl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
#define CHECK(call) do { \
    const auto err = (call); \
    if (err != ACL_SUCCESS) { \
        const char *msg = aclGetRecentErrMsg(); \
        throw std::runtime_error(std::string(#call) + " failed (" + \
            std::to_string(err) + ") " + (msg ? msg : "")); \
    } \
} while (false)

enum class Reduction { none, sum, maximum, squares, softmax, rms };

struct Operation {
    float (*eval)(float, float);
    float rtol = 0, atol = 0;
    bool positive_x = false;
    Reduction reduction = Reduction::none;
    bool raw_words = false;
};

// Host oracles for the original activation helpers, evaluated in double.
float gelu_tanh(float x, float) {
    double t = x;
    return 0.5*t*(1+std::tanh(0.79788456*t*(1+0.044715*t*t)));
}

float gelu_tanh_grad(float x, float dy) {
    double t = x;
    double h = std::tanh(0.79788456*t*(1+0.044715*t*t));
    return dy*(0.5*t*(1-h*h)*(0.79788456+0.1070322243*t*t)+0.5*(1+h));
}

// The survey's probe_add/sub have alpha=2. probe_plus/minus use alpha=1.
// Dyadic data keep the elementary arithmetic exact. Hardware approximations
// for division and transcendental functions can differ from the host libm.
const std::map<std::string, Operation> operations = {
    {"typed_f32_madd", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_f32_mula", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_roundtrip", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_bf16_roundtrip", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_scatter", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_scatter", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_gather", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_add", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_sub", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_mul", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_madd", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_mula", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_max", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_min", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_abs", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_fp16_select", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_and", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_or", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_xor", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_not", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_eq", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_ne", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_lt", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_le", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_gt", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i16_ge", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_and", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_or", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_xor", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_not", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_eq", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_ne", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_lt", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_le", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_gt", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_ge", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_add", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_sub", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_mul", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_max", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_min", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_abs", {nullptr, 0, 0, false, Reduction::none, true}},
    {"typed_i32_select", {nullptr, 0, 0, false, Reduction::none, true}},
    {"act_sigmoid_forward", {[](float x, float) { return float(1./(1.+std::exp(-double(x)))); }, 1e-5f}},
    {"act_sigmoid_backward_kernel", {[](float dy, float y) { return dy*(1.f-y)*y; }}},
    {"act_tanh_kernel", {[](float x, float) { return std::tanh(x); }, 1e-5f, 2e-6f}},
    {"act_tanh_backward_kernel", {[](float y, float dy) { return dy*(1.f-y*y); }}},
    {"act_relu_backward_func", {[](float x, float dy) { return x<=0.f ? 0.f : dy; }}},
    {"act_rsqrt_backward_func", {[](float grad, float result) {
        return -0.5f*grad*result*result*result; }}},
    {"act_gelu_none", {[](float x, float) {
        return float(0.5*x*(1+std::erf(0.7071067811*x))); }, 2e-5f, 2e-6f}},
    {"act_gelu_backward_none", {[](float x, float dy) {
        double t = 0.7071067811*x;
        return float(dy*(0.3989422803*x*std::exp(-t*t)+0.5*std::erf(t)+0.5)); }, 2e-5f, 4e-6f}},
    {"act_gelu_tanh", {gelu_tanh, 2e-5f, 2e-6f}},
    {"act_gelu_backward_tanh", {gelu_tanh_grad, 2e-5f, 4e-6f}},
    {"act_silu", {[](float x, float) { return float(x/(1.+std::exp(-double(x)))); }, 1e-5f}},
    {"geglu_tanh", {[](float x, float up) {
        double t = x;
        return float(0.5*t*(1+std::tanh(0.7978845608028654*(t+0.044715*t*t*t)))*up);
    }, 2e-5f, 8e-6f}},
    {"round_backward", {nullptr}},
    {"log_backward", {nullptr, 2e-6f}},
    {"log2_backward", {nullptr, 2e-6f}},
    {"rowwise_mul", {nullptr}},
    {"swiglu_backward", {nullptr, 2e-5f, 2e-6f}},
    {"swiglu_fused_backward", {nullptr, 2e-5f, 2e-6f}},
    {"kldiv_backward", {nullptr}},
    {"abs_backward",   {nullptr}},
    {"swigluf",        {nullptr, 1e-5f}},
    {"swiglu_fused",   {nullptr, 1e-5f}},
    {"softmax_backward",{nullptr, 1e-5f, 1e-10f}},
    {"softmax_multi",  {nullptr, 1e-5f}},
    {"softmaxf",       {nullptr, 1e-5f}},
    {"sumf",           {nullptr}},
    {"copy",           {[](float x, float) { return x; }}},
    {"dynamic_copy",      {[](float x, float) { return x; }, 0, 0, false, Reduction::none, true}},
    {"dynamic_abs",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_pop32",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_clz32",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_clz64",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_clzwide",     {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_ctz32",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_ctz64",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_ctzwide",     {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_pop64",       {[](float x, float) { return std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"dynamic_square",    {[](float x, float) { return x*x; }, 0, 0, false, Reduction::none, true}},
    {"dynamic_double",    {[](float x, float) { return x+x; }, 0, 0, false, Reduction::none, true}},
    {"dynamic_absdouble", {[](float x, float) { return std::fabs(x)+std::fabs(x); }, 0, 0, false, Reduction::none, true}},
    {"addf",           {[](float x, float y) { return x+y; }}},
    {"subf",           {[](float x, float y) { return x-y; }}},
    {"mulf",           {[](float x, float y) { return x*y; }}},
    {"divf",           {[](float x, float y) { return x/y; }, 1e-6f}},
    {"maximumf",       {[](float x, float y) { return std::max(x,y); }}},
    {"minimumf",       {[](float x, float y) { return std::min(x,y); }}},
    {"fused",          {[](float x, float y) { return (x+y)*x; }}},
    {"probe_add",      {[](float x, float y) { return x+2*y; }}},
    {"probe_sub",      {[](float x, float y) { return x-2*y; }}},
    {"probe_plus",     {[](float x, float y) { return x+y; }}},
    {"probe_minus",    {[](float x, float y) { return x-y; }}},
    {"probe_div",      {[](float x, float y) { return x/y; }, 1e-6f}},
    {"probe_times",    {[](float x, float y) { return x*y; }}},
    {"probe_fused",    {[](float x, float y) { return (x+y)*x; }}},
    {"probe_reduce_sum", {nullptr, 0, 0, false, Reduction::sum}},
    {"probe_reduce_max", {nullptr, 0, 0, false, Reduction::maximum}},
    {"probe_rsum",       {nullptr, 0, 0, false, Reduction::squares}},
    {"probe_softmax",    {nullptr, 1e-5f, 0, false, Reduction::softmax}},
    {"probe_rms",        {nullptr, 1e-5f, 0, false, Reduction::rms}},
    {"probe_square",   {[](float x, float) { return x*x; }}},
    {"probe_power",    {[](float x, float) { return x*x*x; }}},
    {"probe_maximum",  {[](float x, float y) { return std::max(x,y); }}},
    {"probe_minimum",  {[](float x, float y) { return std::min(x,y); }}},
    // All current probe inputs are exact multiples of 1/8 in [-4,4].
    {"probe_cast",     {[](float x, float) { return x; }}},
    {"probe_select",   {[](float x, float y) { return x>y ? x : y; }}},
    {"probe_compare",  {[](float x, float y) { return x<y ? 1.f : 0.f; }}},
    {"probe_abs",      {[](float x, float) { return std::abs(x); }}},
    {"probe_neg",      {[](float x, float) { return -x; }}},
    {"probe_relu",     {[](float x, float) { return std::max(x,0.f); }}},
    {"probe_ceil",     {[](float x, float) { return std::ceil(x); }}},
    {"probe_floor",    {[](float x, float) { return std::floor(x); }}},
    {"probe_reciprocal", {[](float x, float) { return 1.f/x; }, 2e-6f}},
    {"probe_sqrt",     {[](float x, float) { return std::sqrt(x); }, 2e-6f, 0, true}},
    {"probe_rsqrt",    {[](float x, float) { return 1.f/std::sqrt(x); }, 2e-6f, 0, true}},
    {"probe_log",      {[](float x, float) { return std::log(x); }, 1e-5f, 1e-6f, true}},
    {"probe_log2",     {[](float x, float) { return std::log2(x); }, 1e-5f, 1e-6f, true}},
    {"probe_prefix",   {nullptr}},
    {"probe_sin",      {[](float x, float) { return std::sin(x); }, 1e-5f}},
    {"probe_cos",      {[](float x, float) { return std::cos(x); }, 1e-5f}},
    {"probe_exp",      {[](float x, float) { return std::exp(x); }, 1e-5f}},
    {"probe_exp2",     {[](float x, float) { return std::exp2(x); }, 1e-5f}},
    {"probe_sigmoid",  {[](float x, float) { return 1.f/(1.f+std::exp(-x)); }, 1e-5f}},
    {"probe_swiglu",   {[](float x, float) { return x*(1.f/(1.f+std::exp(-x))); }, 1e-5f}},
    {"probe_logistic", {[](float x, float) { return x/(1.f+std::exp(-x)); }, 1e-5f}},
};

struct Case {
    std::string ref, ours, name, op;
    unsigned n, rounds, iters;
    bool triton;
    float beta;
    unsigned kl_rows;
    bool dynamic_fp32() const { return op.rfind("dynamic_", 0) == 0; }
    bool activation() const { return op.rfind("act_", 0) == 0 || op == "geglu_tanh"; }
    bool log_grad() const { return op == "log_backward" || op == "log2_backward"; }
    bool flat_grad() const { return log_grad() || op == "round_backward"; }
    bool fused_grad() const { return op == "swiglu_fused_backward"; }
    bool gate_grad() const { return fused_grad() || op == "swiglu_backward"; }
    bool inplace() const { return op == "swiglu_backward" || op == "rowwise_mul"; }
    bool extra() const { return flat_grad() || gate_grad() || inplace(); }
    bool kldiv() const { return op == "kldiv_backward"; }
    bool swiglu() const { return op == "swigluf" || fused_gate() || gate_grad(); }
    bool fused_gate() const { return op == "swiglu_fused" || fused_grad(); }
    bool scalar_sum() const { return op == "sumf"; }
    bool multi_softmax() const { return op == "softmax_multi"; }
    bool softmax_backward() const { return op == "softmax_backward"; }
    bool row_softmax() const { return op == "softmaxf" || multi_softmax() || softmax_backward(); }
    unsigned rows() const { return kldiv() ? kl_rows : (swiglu() || activation()) ? n : (row_softmax() || op == "rowwise_mul") ? 3 : 1; }
    bool abs_backward() const { return op == "abs_backward"; }
    unsigned grid_x() const { return abs_backward() || flat_grad() ? (n+63)/64 : rows(); }
    unsigned blocks() const { return std::min(grid_x(), 64u); }
    unsigned cols() const { return fused_grad() ? 128 : (swiglu() || activation()) ? 64 : n; }
    int input_stride() const {
        if (activation() && op != "geglu_tanh") return 64;
        if (kldiv() || row_softmax() || op == "rowwise_mul") return int((n+63)/64*64) + 16;
        return fused_gate() ? 144 : 80;
    }
    static constexpr int probability_stride = 96;
    int output_stride() const {
        if (activation()) return input_stride();
        if (fused_grad() || op == "rowwise_mul") return input_stride();
        if (softmax_backward()) return 112;
        return kldiv() || row_softmax() ? input_stride()+16 : 80;
    }
    bool valid_output(size_t offset) const {
        return rows() == 1 || offset % output_stride() < cols();
    }
    std::string label() const {
        if (!scalar_sum() && !row_softmax() && !swiglu() && !abs_backward() && !kldiv() && !extra() && !activation() && !dynamic_fp32()) return name;
        std::ostringstream tag;
        tag << name << "_n" << n;
        if (kldiv()) tag << "_r" << rows();
        if (op == "swigluf" && beta != 1.375f)
            tag << "_beta" << std::setprecision(9) << beta;
        return tag.str();
    }
};

unsigned positive(const std::string& text, unsigned limit) {
    size_t used;
    const auto n = std::stoul(text, &used);
    if (used != text.size() || !n || n > limit || text[0] == '-')
        throw std::runtime_error("invalid count: " + text);
    return static_cast<unsigned>(n);
}

Case parse(std::vector<std::string> args) {
    bool triton = !args.empty() && args.front() == "--triton";
    if (triton) args.erase(args.begin());
    if (args.size() < 5 || args.size() > 8 || (args.size()==8 && args[3]!="swigluf" && args[3]!="kldiv_backward"))
        throw std::runtime_error("usage: bench_device [--triton] ref.o ours.o name op n "
                                 "[rounds] [iters] [swigluf_beta|kldiv_rows] | bench_device --list FILE");
    if (!operations.count(args[3]))
        throw std::runtime_error("unsupported op: " + args[3]);
    const unsigned n = positive(args[4], 1u<<24);
    // d<operation> and dynamic_<operation> are reserved pairs, even when
    // another valid op would accept the same number of arguments.
    const std::string dynamic_op = args[2].rfind("d",0)==0 ? "dynamic_"+args[2].substr(1) : "";
    if (operations.count(dynamic_op) || args[3].rfind("dynamic_",0)==0) {
        if (((dynamic_op=="dynamic_clz32" || dynamic_op=="dynamic_ctz32") && n>33) ||
            ((dynamic_op=="dynamic_clzwide" || dynamic_op=="dynamic_ctzwide") && n>65) ||
            (dynamic_op=="dynamic_clz64" && (n<33 || n>65)) ||
            (dynamic_op=="dynamic_ctz64" && n>32 && n!=65))
            throw std::runtime_error("invalid zero count for zero-extended argument");
        if ((dynamic_op=="dynamic_pop32" && n>33) ||
            (dynamic_op=="dynamic_pop64" && (n>65 || n==33)))
            throw std::runtime_error("invalid population for sign-extended argument");
        if (triton || dynamic_op!=args[3] || n>8191)
            throw std::runtime_error("expected matching non-Triton dynamic FP32 entry with 1 <= n <= 8191");
    } else if (args[2].rfind("typed_",0)==0 || operations.at(args[3]).raw_words) {
        if (args[2] != args[3] || n != 64)
            throw std::runtime_error("typed entry must match op and use 64 words");
        triton = true;
    }
    const std::string geglu = "_geglu_tanh_forward_kernel";
    if (args[2].rfind("act_",0)==0 || args[3].rfind("act_",0)==0 ||
        args[2]==geglu || args[3]=="geglu_tanh") {
        if (args[2] != (args[3]=="geglu_tanh" ? geglu : args[3]) || n > (1u<<24)/80)
            throw std::runtime_error("invalid activation entry or row count");
        triton = true;
    }
    static const std::map<std::string,std::string> extras = {
        {"round_backward_kernel","round_backward"}, {"log_backward_kernel","log_backward"},
        {"log2_backward_kernel","log2_backward"}, {"rowwise_element_mul_kernel","rowwise_mul"},
        {"_swiglu_backward_kernel","swiglu_backward"},
        {"_swiglu_fused_gate_up_backward_kernel","swiglu_fused_backward"}};
    for (const auto& [name, op] : extras) {
        if (name != args[2] && op != args[3]) continue;
        if (name != args[2] || op != args[3]) throw std::runtime_error("expected "+name+" "+op);
        if ((op == "log_backward" || op == "log2_backward") && n % 64)
            throw std::runtime_error("log gradients require complete tiles");
        if ((op == "rowwise_mul" && n > 4097) ||
            (op.find("swiglu") == 0 && n > (1u<<24)/144))
            throw std::runtime_error("extra input too large");
        triton = true;
    }
    unsigned kl_rows = 129;
    if (args[2] == "_kldiv_kernel_backward" || args[3] == "kldiv_backward") {
        if (args[2] != "_kldiv_kernel_backward" || args[3] != "kldiv_backward" || n > 1025)
            throw std::runtime_error("expected _kldiv_kernel_backward kldiv_backward with 1 <= n <= 1025");
        if (args.size()==8) kl_rows = positive(args[7], (1u<<24)/1120);
        triton = true;
    }
    if (args[2] == "_abs_backward_kernel" || args[3] == "abs_backward") {
        if (args[2] != "_abs_backward_kernel" || args[3] != "abs_backward")
            throw std::runtime_error("expected _abs_backward_kernel abs_backward");
        triton = true;
    }
    const std::string gate = "_swiglu_forward_kernel", fused = "_swiglu_fused_gate_up_forward_kernel";
    float beta = 1.375f;
    if (args[2] == gate || args[2] == fused || args[3] == "swigluf" || args[3] == "swiglu_fused") {
        if (!(args[2] == gate && args[3] == "swigluf") &&
            !(args[2] == fused && args[3] == "swiglu_fused"))
            throw std::runtime_error("wrong SwiGLU entry point for " + args[3]);
        if (n > (1u<<24)/144) throw std::runtime_error("SwiGLU input too large");
        if (args.size() == 8) {
            size_t used;
            beta = std::stof(args[7], &used);
            if (used != args[7].size() || !std::isfinite(beta))
                throw std::runtime_error("invalid gate multiplier");
        }
        triton = true;
    }
    const std::string backward = "_softmax_single_block_backward_kernel";
    if (args[2] == backward || args[3] == "softmax_backward") {
        if (args[2] != backward || args[3] != "softmax_backward" || n > 64)
            throw std::runtime_error("expected " + backward + " softmax_backward with 1 <= n <= 64");
        triton = true;
    }
    const std::string multi = "_softmax_multi_block_forward_kernel";
    if (args[2] == multi || args[3] == "softmax_multi") {
        if (args[2] != multi || args[3] != "softmax_multi" || n > 4097)
            throw std::runtime_error("expected " + multi + " softmax_multi with 1 <= n <= 4097");
        triton = true;
    }
    const std::string liger = "_softmax_single_block_forward_kernel";
    if (args[2] == liger || args[3] == "softmaxf") {
        if (args[2] != liger || args[3] != "softmaxf" || n > 64)
            throw std::runtime_error("expected " + liger + " softmaxf with 1 <= n <= 64");
        triton = true;
    }
    if (args[2] == "sum_kernel_2" || args[3] == "sumf") {
        if (args[2] != "sum_kernel_2" || args[3] != "sumf" || n > 64)
            throw std::runtime_error("expected sum_kernel_2 sumf with 1 <= n <= 64");
        triton = true;
    }
    if (args[3].rfind("probe_", 0) == 0) {
        if (n != 64) throw std::runtime_error("survey probes require n=64");
        triton = true;
    }
    return {args[0], args[1], args[2], args[3], n,
            args.size() > 5 ? positive(args[5], 10000) : 20,
            args.size() > 6 ? positive(args[6], 1000000) : 1000, triton, beta, kl_rows};
}

struct Runtime {
    bool initialized = false, active = false;
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, stop = nullptr;

    void open() {
        CHECK(aclInit(nullptr));
        initialized = true;
        CHECK(aclrtSetDevice(0));
        active = true;
        CHECK(aclrtCreateStream(&stream));
        CHECK(aclrtCreateEvent(&start));
        CHECK(aclrtCreateEvent(&stop));
    }

    ~Runtime() {
        if (stop) aclrtDestroyEvent(stop);
        if (start) aclrtDestroyEvent(start);
        if (stream) aclrtDestroyStream(stream);
        if (active) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

struct Kernel {
    std::vector<char> image;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle func = nullptr;

    void load(const std::string& path, const std::string& name) {
        std::ifstream file(path, std::ios::binary);
        image.assign(std::istreambuf_iterator<char>(file), {});
        if (file.bad() || image.empty()) throw std::runtime_error("cannot read ELF: " + path);
        aclrtBinaryLoadOption magic{};
        magic.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        magic.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&magic, 1};
        CHECK(aclrtBinaryLoadFromData(image.data(), image.size(), &options, &binary));
        CHECK(aclrtBinaryGetFunction(binary, name.c_str(), &func));
    }
    ~Kernel() { if (binary) aclrtBinaryUnLoad(binary); }
};

constexpr size_t pad = 512 / sizeof(float);
using Host = std::vector<float>;

// Whole-tile FP64 oracle for the expressions in tools/triton_cases.py.
// Inputs are dyadic so sums, sums of squares, and their scaled outputs are
// representable in FP32. Only exp/division and rsqrt require a tolerance.
void reduction_case(Reduction kind, Host& a, Host& b, Host& out) {
    const size_t end = a.size() - pad;
    double sum = 0, squares = 0;
    for (size_t i = pad; i < end; ++i) {
        const int j = static_cast<int>(i - pad);
        // Break the elementwise probes' opposite-pair symmetry. Use a unique,
        // negative, non-leading maximum to expose zero-seeded max reductions.
        const int perm = (37*j + 13) % 64;
        a[i] = (kind == Reduction::maximum ? -perm-1 : perm-27) / 16.f;
        b[i] = (2*((19*j + 7) % 64)-63) / 16.f;
        const double x = a[i];
        sum += x;
        squares += x*x;
    }
    const double peak = *std::max_element(a.begin()+pad, a.begin()+end);
    const double norm = std::sqrt(squares / (end-pad) + 1e-5);
    double denom = 0;
    if (kind == Reduction::softmax)
        for (size_t i = pad; i < end; ++i) denom += std::exp(a[i] - peak);
    for (size_t i = pad; i < end; ++i) {
        switch (kind) {
        case Reduction::sum:     out[i] = sum + b[i]; break;
        case Reduction::maximum: out[i] = peak + b[i]; break;
        case Reduction::squares: out[i] = squares * b[i]; break;
        case Reduction::softmax: out[i] = std::exp(a[i] - peak) / denom; break;
        case Reduction::rms:     out[i] = a[i] / norm * b[i]; break;
        case Reduction::none:    throw std::logic_error("expected reduction probe");
        }
    }
}

// Exact conversion only. The test data and their products are small dyadics
// with at most ten significant bits, all normal in binary16 apart from zero.
uint16_t exact_half(float value) {
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    const int exponent = int((bits >> 23) & 255) - 127 + 15;
    if (value == 0.f) return uint16_t((bits >> 16) & 0x8000);
    if (exponent <= 0 || exponent >= 31 || (bits & 0x1fff))
        throw std::logic_error("inexact FP16 oracle input");
    return uint16_t(((bits >> 16) & 0x8000) | (exponent << 10) | ((bits >> 13) & 1023));
}

template<class T> T typed_value(const std::string& op, T x, T y) {
    if (op == "add") return x+y;
    if (op == "sub") return x-y;
    if (op == "mul") return x*y;
    if (op == "min") return std::min(x,y);
    if (op == "max") return std::max(x,y);
    if (op == "abs") return std::abs(x);
    if (op == "select") return x <= y ? x : y;
    throw std::logic_error("unsupported typed operation");
}

void prepare_typed(const Case& c, Host& a, Host& b, Host& out) {
    const bool half = c.op.rfind("typed_fp16_", 0) == 0;
    const std::string op = c.op.substr(c.op.rfind('_')+1);
    // Treat vector<float> as storage only. Some integer bit patterns are NaNs.
    auto store = [](Host& h, size_t lane, auto value) {
        auto* base = reinterpret_cast<unsigned char*>(h.data()+pad);
        std::memcpy(base+lane*sizeof(value), &value, sizeof(value));
    };
    if (op == "and" || op == "or" || op == "xor" || op == "not" ||
        op == "eq" || op == "ne" || op == "lt" || op == "le" || op == "gt" || op == "ge") {
        auto fill = [&](auto sample) {
            using T = decltype(sample);
            constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
            const T edges[] = {lo, hi, -1, 0, 1, lo, hi, 0};
            std::mt19937 rng(0x950);
            for (unsigned i = 0; i < 256 / sizeof(T); ++i) {
                T x = i < 8 ? edges[i] : T(rng());
                T y = i < 8 ? edges[(i+1)%8] : i%5 == 0 ? x : T(rng());
                T result;
                if (op == "and") result = x & y;
                else if (op == "or") result = x | y;
                else if (op == "xor") result = x ^ y;
                else if (op == "not") result = ~x;
                else {
                    bool pick = op == "eq" ? x == y : op == "ne" ? x != y :
                                op == "lt" ? x < y : op == "le" ? x <= y :
                                op == "gt" ? x > y : x >= y;
                    result = pick ? x : T(~y);
                }
                store(a,i,x);
                store(b,i,y);
                store(out,i,result);
            }
        };
        if (c.op.rfind("typed_i16_",0) == 0) fill(int16_t{});
        else fill(int32_t{});
        return;
    }
    if (c.op == "typed_f32_madd" || c.op == "typed_f32_mula") {
        // Dyadic values keep every intermediate exactly representable.
        for (int i=0; i<64; ++i) {
            float x = (2*i-63)/16.f, y = (2*((i*23+5)%64)-63)/8.f;
            float sum = x+y;
            store(a, i, x);
            store(b, i, y);
            store(out, i, x * (op == "madd" ? x*y+sum : x+y*sum));
        }
        return;
    }
    if (c.op == "typed_i32_roundtrip") {
        // Exercise both signs, ties with either parity, and nearby quarters.
        for (unsigned i=0; i<64; ++i) {
            int whole = int(i/4)*117 + 2;
            int quarter = i%4;
            int sign = (i/2)%2 == (i/8)%2 ? 1 : -1;
            int rounded = whole + (quarter > 2 || (quarter == 2 && (whole & 1)));
            store(a, i, sign * (whole + 0.25f*quarter));
            store(b, i, 0u);
            store(out, i, float(sign * rounded));
        }
        return;
    }
    if (c.op == "typed_bf16_roundtrip") {
        // Both signs and both retained parities at and around halfway.
        constexpr uint32_t tails[] = {0, 0x7fff, 0x8000, 0x8001};
        for (uint32_t i=0; i<64; ++i) {
            uint32_t bits = ((i & 32u) << 26) | ((0x3e81u + 13u*(i%32)) << 16)
                          | tails[(i/2)%4];
            store(a, i, bits);
            store(b, i, 0u);
            store(out, i, (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
        }
        return;
    }
    if (op == "scatter") {
        // An odd stride permutes every lane exactly once. The raw indices
        // have high bits set to ensure that the mask cannot be skipped.
        const unsigned lanes = half ? 128 : 64;
        for (unsigned i=0; i<lanes; ++i) {
            unsigned j = (73*i + 47) % lanes;
            if (half) {
                store(a, i, uint16_t(0x3400 + i));
                store(b, i, uint16_t(0xa580 | j));
                store(out, j, uint16_t(0x3400 + i));
            } else {
                store(a, i, uint32_t(0x81900000 + i));
                store(b, i, uint32_t(0xa5800000 | j));
                store(out, j, uint32_t(0x81900000 + i));
            }
        }
        return;
    }
    if (c.op == "typed_fp16_gather") {
        // 128 distinct binary16 payloads and a permutation with high index bits set.
        for (unsigned i=0; i<128; ++i) {
            unsigned j = (i*73 + 47) % 128;
            store(a, i, uint16_t(0x3400 + i));
            store(b, i, uint16_t(0xa580 | j));
            store(out, i, uint16_t(0x3400 + j));
        }
        return;
    }
    std::mt19937 rng(0x950);
    for (size_t i = 0; i < (half ? 128u : 64u); ++i) {
        if (half) {
            const float x = (2*int(rng()%32)-31)/8.f;
            const float y = i%13 == 0 ? x : (2*int(rng()%32)-31)/8.f;
            store(a, i, exact_half(x));
            store(b, i, exact_half(y));
            // The MAC wrappers keep x live across the destructive update.
            const float result = op == "madd" ? (x*y+y)+x :
                                 op == "mula" ? (x+y*y)+x : typed_value(op, x, y);
            store(out, i, exact_half(result));
        } else {
            // |x| <= 60000, |y| <= 32000 including ties. Products fit i32.
            const int32_t y = int32_t(rng()%64001)-32000;
            const int32_t x = i%13 == 0 ? y : int32_t(rng()%120001)-60000;
            store(a, i, x);
            store(b, i, y);
            store(out, i, typed_value(op, x, y));
        }
    }
}

void prepare_inputs(const Case& c, const Operation& op, Host& a, Host& b, Host& out) {
    if (c.dynamic_fp32()) {
        // Unique finite, nonzero FP32 values across the entire tile. The odd
        // multiplier permutes low mantissa bits, exposing shifted reads.
        static_assert(sizeof(float)==sizeof(uint32_t));
        for (unsigned i=0; i<c.n; ++i) {
            const uint32_t bits = ((i&1) ? 0x3f800000u : 0xbf800000u) |
                                  (((i+1)*2654435761u) & 0x007fffffu);
            std::memcpy(&a[pad+i], &bits, sizeof(bits));
            out[pad+i] = op.eval(a[pad+i], 0.f);
        }
        return;
    }
    if (op.raw_words) return prepare_typed(c, a, b, out);
    if (c.activation()) {
        // Each row is a different 64-lane tile. Include zero and both signs.
        std::mt19937 rng(0x950);
        for (unsigned r = 0; r < c.rows(); ++r) {
            for (unsigned j = 0; j < 64; ++j) {
                auto i = pad+r*c.input_stride()+j;
                a[i] = j == 0 ? 0.f : (int(rng()%129)-64)/16.f;
                b[i] = (2*int(rng()%64)-63)/16.f;
                if (c.op == "act_sigmoid_backward_kernel") b[i] = float((j+3*r)%65)/64.f;
                if (c.op == "act_tanh_backward_kernel") a[i] /= 4.f;
                if (c.op == "act_rsqrt_backward_func") b[i] = std::abs(b[i]);
                out[i] = op.eval(a[i], b[i]);
            }
        }
        return;
    }
    if (c.flat_grad()) {
        for (unsigned j = 0; j < c.n; ++j) {
            size_t i = pad+j;
            a[i] = (2*int((j*37+3)%4096)-4095)/256.f;
            b[i] = (1+(j*13)%251)/32.f;
            out[i] = c.log_grad() ? a[i]/(b[i]*(c.op == "log_backward" ? 1.f : std::log(2.f))) : 0.f;
        }
        return;
    }
    if (c.kldiv()) {
        // A permutation modulo 2^24 gives each valid cell a unique FP32 target.
        for (unsigned r = 0; r < c.rows(); ++r) {
            for (unsigned j = 0; j < c.n; ++j) {
                const unsigned code = ((r*c.n+j)*2654435761u + 17u) & 0xffffffu;
                const float target = (code+1) / 16777216.f;
                a[pad+r*c.input_stride()+j] = target;
                out[pad+r*c.output_stride()+j] = -target;
            }
        }
        return;
    }
    if (c.abs_backward()) {
        std::mt19937 rng(0x950);
        for (unsigned j = 0; j < c.n; ++j) {
            const size_t i = pad+j;
            a[i] = (2*int(rng()%4096)-4095)/128.f; // nonzero upstream gradient
            b[i] = (2*int(rng()%256)-255)/32.f;
            if (j%11 == 2) b[i] = j%2 ? -0.f : 0.f;
            out[i] = a[i]*float((b[i]>0) - (b[i]<0));
        }
        return;
    }
    if (c.swiglu() && !c.gate_grad()) {
        // Distinguish rows even across the grid-stride loop at row 64.
        std::mt19937 rng(0x950);
        for (unsigned r = 0; r < c.n; ++r) {
            auto gate = a.begin() + pad + r*c.input_stride();
            auto up = c.fused_gate() ? gate + 64 : b.begin() + pad + r*c.input_stride();
            auto z = out.begin() + pad + r*c.output_stride();
            for (unsigned j = 0; j < 64; ++j) {
                gate[j] = (2*int(rng()%256)-255) / 64.f;
                up[j] = (2*int(rng()%128)-127) / 32.f;
                const double t = gate[j] * (c.fused_gate() ? 1.f : c.beta);
                z[j] = t / (1.0 + std::exp(-t)) * up[j];
            }
        }
        return;
    }
    if (c.softmax_backward()) {
        for (unsigned r = 0; r < c.rows(); ++r) {
            auto dy = a.begin()+pad+r*c.input_stride();
            auto y = b.begin()+pad+r*c.probability_stride;
            auto dx = out.begin()+pad+r*c.output_stride();
            // First, last and interior maxima. The sharply peaked third row
            // exposes cancellation if the special argmax path is omitted.
            const unsigned k = r == 0 ? 0 : r == 1 ? c.n-1 : c.n/2;
            double total = 0;
            for (unsigned j = 0; j < c.n; ++j) {
                dy[j] = j == k ? 3.f : -float(64+(19*j+7*r)%31)/128.f;
                y[j] = j == k ? (r == 2 ? 1.e9f : 64.f) : 1+(37*j+13*r)%31;
                total += y[j];
            }
            double dot = 0, corrected = 0;
            for (unsigned j = 0; j < c.n; ++j) {
                y[j] = y[j]/total;
                dot += double(y[j])*dy[j];
                if (j != k) corrected += double(y[j])*(dy[k]-dy[j]);
            }
            for (unsigned j = 0; j < c.n; ++j)
                dx[j] = y[j]*(j == k ? corrected : dy[j]-dot);
        }
        return;
    }
    if (c.row_softmax()) {
        for (unsigned row = 0; row < c.blocks(); ++row) {
            auto x = a.begin() + pad + row*c.input_stride();
            auto z = out.begin() + pad + row*c.output_stride();
            // Distinct permutations and large shifts exercise stable softmax.
            if (!c.multi_softmax()) {
                for (unsigned j = 0; j < c.n; ++j)
                    x[j] = (int(row)-1)*100.f + ((37+6*row)*j+13*row)%64 / 8.f;
            } else {
                // Tile maxima rise, fall, or peak in the middle. Force one
                // exact maximum per tile even for a one-element tail.
                const int last = int((c.n-1)/64);
                for (int t = 0; t <= last; ++t) {
                    const int level = row == 0 ? t : row == 1 ? last-t : last-std::abs(t-last/2);
                    const unsigned start = 64*t, len = std::min(64u,c.n-start);
                    const unsigned peak_lane = (17*t + 23*row + 7)%len;
                    const float peak = (int(row)-1)*100.f + level/8.f;
                    for (unsigned k = 0; k < len; ++k) {
                        const unsigned delta = 1+(37*k+11*t+13*row)%64;
                        x[start+k] = k == peak_lane ? peak : peak-delta/16.f;
                    }
                }
            }
            const double peak = *std::max_element(x, x+c.n);
            double sum = 0;
            for (unsigned j = 0; j < c.n; ++j) sum += std::exp(x[j]-peak);
            for (unsigned j = 0; j < c.n; ++j) z[j] = std::exp(x[j]-peak)/sum;
        }
        return;
    }
    if (c.scalar_sum()) {
        // Each numerator is 1 mod 129, so all 64 prefix sums are distinct
        // and nonzero. Their absolute sum is small enough for exact FP32.
        int total = 0;
        for (int j = 0; j < static_cast<int>(c.n); ++j) {
            const int value = 129 * ((37*j + 13) % 64 - 31) + 1;
            a[pad+j] = value / 2048.f;
            total += value;
        }
        out[pad] = total / 2048.f;
        return;
    }
    if (c.op=="probe_prefix") {
        int sum = 0;
        for (unsigned j=0; j<c.n; ++j) {
            const int v = 129 * (int((37*j+13)%64)-31) + 1;
            a[pad+j] = v/2048.f;
            sum += v;
            out[pad+j] = sum/2048.f;
        }
        return;
    }
    if (op.reduction != Reduction::none) {
        reduction_case(op.reduction, a, b, out);
        return;
    }
    std::mt19937 rng(0x950);
    std::uniform_int_distribution<int> dist(-7000, 7000);
    const bool probe = c.op.rfind("probe_", 0) == 0;
    for (size_t i = pad; i < pad+c.n; ++i) {
        a[i] = dist(rng) / 32.f;
        b[i] = dist(rng) / 64.f;
        if (!b[i]) b[i] = 1.f;
        if (probe) {
            // Deterministic dyadic magnitudes [1/8, 4], both signs and ties.
            // No zero divisors or large exp inputs. Logs and roots stay positive.
            const unsigned j = i-pad;
            const float magnitude = (1+(j*13)%32) / 8.f;
            a[i] = op.positive_x || j<32 ? magnitude : -magnitude;
            b[i] = (1+static_cast<int>((j*7)%32)) / (j%3 ? 8.f : -8.f);
            if (j%17 == 0) b[i] = a[i];
        }
        out[i] = op.eval(a[i], b[i]);
    }
}

// In-place inputs must be re-uploaded before each independent execution.
// For separate gate/up buffers the expected gate gradient is returned in da.
void prepare_grad(const Case& c, Host& a, Host& b, Host& init, Host& out, Host& da) {
    std::mt19937 rng(0x950);
    for (unsigned r = 0; r < c.rows(); ++r) {
        size_t base = pad+r*c.input_stride();
        if (c.op == "rowwise_mul") {
            const float scale = b[pad+16*r] = (2*int(r)-3)/4.f;
            for (unsigned j = 0; j < c.n; ++j) {
                init[base+j] = (2*int(rng()%4096)-4095)/128.f;
                out[base+j] = init[base+j]*scale;
            }
            continue;
        }
        for (unsigned j = 0; j < 64; ++j) {
            const size_t i = base+j;
            const float gate = (2*int(rng()%256)-255)/64.f;
            const float up = (2*int(rng()%128)-127)/32.f;
            const float dc = (2*int(rng()%128)-127)/64.f;
            const double m = c.fused_grad() ? 1. : c.beta;
            const double t = gate*m, sig = 1./(1.+std::exp(-t));
            const float dg = dc*(t*sig*(1.-sig)+sig)*up*m;
            const float du = dc*t*sig;
            if (c.fused_grad()) {
                a[i] = gate;
                a[i+64] = up;
                b[pad+80*r+j] = dc;
                out[i] = dg;
                out[i+64] = du;
            } else {
                a[i] = dc;
                b[i] = gate;
                init[i] = up;
                da[i] = dg;
                out[i] = du;
            }
        }
    }
}

struct Buffer {
    void *base = nullptr;
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count * sizeof(float)) {
        CHECK(aclrtMalloc(&base, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { aclrtFree(base); }
    uintptr_t data() const { return reinterpret_cast<uintptr_t>(base) + 512; }
    void upload(const Host& host) {
        CHECK(aclrtMemcpy(base, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    Host download_checked(const Host& expected, const std::string& label, const Case* output = nullptr) const {
        Host got(expected.size());
        CHECK(aclrtMemcpy(got.data(), bytes, base, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < got.size(); ++i) {
            if (output && i >= pad && i < got.size()-pad &&
                output->valid_output(i-pad)) continue;
            if (std::memcmp(&got[i], &expected[i], sizeof(float)) == 0) continue;
            std::cerr << label << '[' << static_cast<int64_t>(i)-static_cast<int64_t>(pad)
                      << "] got " << got[i] << " expected " << expected[i] << '\n';
            throw std::runtime_error("input or guard corruption");
        }
        return got;
    }
};

struct NumericMismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void compare(const Operation& op, const Host& expected, const Host& ref, const Host& ours) {
    for (size_t i = pad; i < expected.size()-pad; ++i) {
        if (op.raw_words) {
            auto word = [i](const Host& h) {
                uint32_t bits;
                std::memcpy(&bits, &h[i], sizeof(bits));
                return bits;
            };
            const uint32_t cpu = word(expected), r = word(ref), o = word(ours);
            if (cpu == r && cpu == o) continue;
            std::ostringstream msg;
            msg << "word=" << i-pad << std::hex << " cpu=0x" << cpu
                << " ref=0x" << r << " ours=0x" << o << " bitwise_equal=" << (r == o);
            throw NumericMismatch(msg.str());
        }
        const float tol = op.atol + op.rtol * std::abs(expected[i]);
        auto close = [&](float v) {
            return std::isfinite(v) && std::abs(v-expected[i]) <= tol;
        };
        // Both compilers target the same device instructions. Require identical
        // device bits even when a CPU approximation tolerance is allowed.
        const bool same = std::memcmp(&ref[i], &ours[i], sizeof(float)) == 0;
        if (close(ref[i]) && close(ours[i]) && same) continue;
        std::ostringstream msg;
        msg << std::setprecision(9) << "index=" << i-pad << " cpu=" << expected[i]
            << " ref=" << ref[i] << " ours=" << ours[i] << " tol=" << tol
            << " ref_ok=" << close(ref[i]) << " ours_ok=" << close(ours[i])
            << " bitwise_equal=" << same;
        throw NumericMismatch(msg.str());
    }
}

double median(std::vector<double> data) {
    std::sort(data.begin(), data.end());
    return (data[(data.size()-1)/2] + data[data.size()/2]) / 2;
}

void run(Runtime& rt, const Case& c) {
    std::cout << "CASE name=" << c.label() << " op=" << c.op << " n=" << c.n
              << " triton=" << c.triton << " rounds=" << c.rounds << " iters=" << c.iters
              << " ref=" << c.ref << " ours=" << c.ours << std::endl;
    if (c.swiglu())
        std::cout << "SWIGLU rows=" << c.n << " cols=64 blocks=" << c.blocks()
                  << " beta=" << (c.fused_gate() ? 1.f : c.beta) << std::endl;
    Kernel ref, ours;
    ref.load(c.ref, c.name);
    ours.load(c.ours, c.name);
    // For sum_kernel_2 the output guard starts immediately after one FP32.
    const size_t inputs = (c.rows()-1)*c.input_stride() + (c.fused_gate() ? 128 : c.cols());
    const size_t outputs = c.scalar_sum() ? 1 : (c.rows()-1)*c.output_stride() + c.cols();
    const size_t second_inputs = c.softmax_backward() ? (c.rows()-1)*c.probability_stride+c.n : inputs;
    Host a(inputs+2*pad, -1811), b(second_inputs+2*pad, -1721), init(outputs+2*pad, -29001), out(init);
    const Operation& op = operations.at(c.op);
    Host da;
    if (c.op == "swiglu_backward") da = b;
    if (c.gate_grad() || c.inplace()) prepare_grad(c, a, b, init, out, da);
    else prepare_inputs(c, op, a, b, out);
    if (c.dynamic_fp32()) {
        // Every byte must be overwritten on a fresh launch and on graph replay.
        // Keep both external guards unchanged for download_checked().
        auto* dst = reinterpret_cast<unsigned char*>(init.data()+pad);
        const auto* src = reinterpret_cast<const unsigned char*>(out.data()+pad);
        for (size_t i=0; i<c.n*sizeof(float); ++i) dst[i] = static_cast<unsigned char>(~src[i]);
    }
    Buffer x(a.size()), y(b.size()), z(out.size());
    x.upload(a);
    y.upload(b);
    static_assert(sizeof(uintptr_t) == 8);
    uintptr_t regular[] = {x.data(), c.op == "copy" ? z.data() : y.data(), z.data()};
    struct TritonArgs {
        uintptr_t reserved[2], x, y, z;
        int32_t grid[3], padding;
    } triton{{0,0}, x.data(), y.data(), z.data(), {1,1,1}, 0};
    static_assert(sizeof(TritonArgs) == 56);
    if (c.activation()) triton.grid[0] = int32_t(c.rows());
    void *args = c.triton ? static_cast<void*>(&triton) : static_cast<void*>(regular);
    // FlagGems tile helper takes N and block before the three grid sizes.
    struct TileArgs {
        uintptr_t reserved[2], x, y, z;
        int32_t n, block, grid[3], padding;
    } tile{{0,0},x.data(),y.data(),z.data(),64,0,{1,1,1},0};
    static_assert(sizeof(TileArgs)==64);
    const bool tile_case = c.name == "_mul_contiguous_tile";
    if (tile_case) {
        if (!c.triton || c.n!=64 || c.op!="mulf")
            throw std::runtime_error("expected --triton _mul_contiguous_tile mulf 64");
        args = &tile;
    }
    // FlagGems sum_kernel_2(mid, out, mid_size, BLOCK_MID=64).
    struct SumArgs {
        uintptr_t reserved[2], mid, out;
        int32_t mid_size, grid[3];
    } sum{{0,0},x.data(),z.data(),static_cast<int32_t>(c.n),{1,1,1}};
    static_assert(sizeof(SumArgs) == 48);
    if (c.scalar_sum()) args = &sum;
    uint32_t bytes = c.scalar_sum() ? sizeof(sum) : tile_case ? sizeof(tile) : c.triton ? sizeof(triton) :
        (c.op == "copy" ? 2*sizeof(uintptr_t) : sizeof(regular));

    struct DynamicFP32Args {
        uintptr_t x, z;
        int32_t n, padding;
    } dynamic_args{x.data(), z.data(), int32_t(c.n), 0};
    static_assert(sizeof(DynamicFP32Args)==24 && offsetof(DynamicFP32Args,n)==16);
    struct WideArgs {
        uintptr_t x, z;
        uint64_t mask;
    } wide{x.data(), z.data(), 0};
    static_assert(sizeof(WideArgs)==24 && offsetof(WideArgs,mask)==16);
    if (c.op=="dynamic_clzwide" || c.op=="dynamic_ctzwide") {
        // n = 1 + zero count. Avoid shifting by 64 for the all-zero case.
        if (c.n <= 64)
            wide.mask = c.op=="dynamic_clzwide" ? UINT64_MAX >> (c.n-1) : UINT64_MAX << (c.n-1);
        args = &wide;
        bytes = sizeof(wide);
    } else if (c.dynamic_fp32()) {
        if (c.op == "dynamic_clz32" || c.op == "dynamic_clz64" ||
            c.op == "dynamic_ctz32" || c.op == "dynamic_ctz64") {
            unsigned width = c.op.substr(c.op.size()-2) == "32" ? 32 : 64;
            uint32_t mask = 0;
            if (c.n <= width) {
                unsigned pos = c.op.rfind("dynamic_clz",0)==0 ? width-c.n : c.n-1;
                mask = uint32_t(1) << pos;
            }
            std::memcpy(&dynamic_args.n, &mask, sizeof(mask));
        } else if (c.op == "dynamic_pop32" || c.op == "dynamic_pop64") {
            // Device computes 1 + popcount(mask). For i64, a set sign bit
            // contributes another 32 ones after sign extension.
            unsigned count = c.n - 1;
            if (c.op == "dynamic_pop64" && count > 32) count -= 32;
            uint32_t mask = count == 32 ? UINT32_MAX : (uint32_t(1) << count) - 1;
            if (c.op == "dynamic_pop64" && c.n > 33)
                mask = (mask >> 1) | 0x80000000u;
            std::memcpy(&dynamic_args.n, &mask, sizeof(mask));
        }
        args = &dynamic_args;
        bytes = sizeof(dynamic_args);
    }

    // GEGLU has one additional runtime stride before grid dimensions.
    struct GeGLUArgs {
        uintptr_t reserved[2], gate, up, out;
        int32_t stride, grid[3];
    } geglu{{0,0},x.data(),y.data(),z.data(),c.input_stride(),{int32_t(c.rows()),1,1}};
    static_assert(sizeof(GeGLUArgs)==56 && offsetof(GeGLUArgs,grid)==44);
    if (c.op == "geglu_tanh") {
        args = &geglu;
        bytes = sizeof(geglu);
    }

    // Liger uses output first for softmax and input first for KLDiv.
    struct StridedArgs {
        uintptr_t reserved[2], first;
        int32_t first_stride, padding;
        uintptr_t second;
        int32_t second_stride, n, grid[3], tail;
    } strided{{0,0},c.kldiv() ? x.data() : z.data(),c.kldiv() ? c.input_stride() : c.output_stride(),0,
              c.kldiv() ? z.data() : x.data(),c.kldiv() ? c.output_stride() : c.input_stride(),
              int32_t(c.n),{int32_t(c.grid_x()),1,1},0};
    static_assert(sizeof(StridedArgs)==64 && offsetof(StridedArgs,second)==32);
    if (c.row_softmax() || c.kldiv()) {
        args = &strided;
        bytes = sizeof(strided);
    }

    if (c.op == "rowwise_mul") {
        strided.first = z.data();
        strided.first_stride = c.input_stride();
        strided.second = y.data();
        strided.second_stride = 16;
        args = &strided;
        bytes = sizeof(strided);
    }

    struct SoftmaxBackwardArgs {
        uintptr_t reserved[2], dy;
        int32_t dy_stride, pad0;
        uintptr_t y;
        int32_t y_stride, pad1;
        uintptr_t dx;
        int32_t dx_stride, cols, grid[3], tail;
    } grad{{0,0},x.data(),c.input_stride(),0,y.data(),c.probability_stride,0,
           z.data(),c.output_stride(),int32_t(c.n),{int32_t(c.grid_x()),1,1},0};
    static_assert(sizeof(SoftmaxBackwardArgs)==80 && offsetof(SoftmaxBackwardArgs,grid)==64);
    if (c.softmax_backward()) {
        args = &grad;
        bytes = sizeof(grad);
    }

    // Liger dispatches min(rows,64) blocks but the kernel uses grid.x
    // for the total row count, advancing each block by 64 rows per trip.
    struct SwiGLUArgs {
        uintptr_t reserved[2], gate, up, out;
        int32_t stride;
        float beta;
        int32_t grid[3], tail;
    } sw{{0,0},x.data(),y.data(),z.data(),c.input_stride(),c.beta,{int32_t(c.n),1,1},0};
    static_assert(sizeof(SwiGLUArgs)==64 && offsetof(SwiGLUArgs,beta)==44);
    struct FusedGateArgs {
        uintptr_t reserved[2], gate_up, out;
        int32_t in_stride, out_stride, grid[3], tail;
    } fused{{0,0},x.data(),z.data(),c.input_stride(),c.output_stride(),{int32_t(c.n),1,1},0};
    static_assert(sizeof(FusedGateArgs)==56 && offsetof(FusedGateArgs,grid)==40);
    // The fused backward entry stores both gradients in a single padded row.
    struct FusedGradArgs {
        uintptr_t reserved[2], dc, gate_up, dy;
        int32_t in_stride, out_stride, grid[3], tail;
    } fused_grad{{0,0},y.data(),x.data(),z.data(),c.input_stride(),80,{int32_t(c.n),1,1},0};
    static_assert(sizeof(FusedGradArgs)==64 && offsetof(FusedGradArgs,grid)==48);
    if (c.fused_grad()) {
        args = &fused_grad;
        bytes = sizeof(fused_grad);
    } else if (c.fused_gate()) {
        args = &fused;
        bytes = sizeof(fused);
    } else if (c.swiglu()) {
        args = &sw;
        bytes = sizeof(sw);
    }

    // _abs_backward_kernel receives the element count before the tile grid.
    struct AbsArgs {
        uintptr_t reserved[2], grad_output, input, grad_input;
        int32_t n, grid[3];
    } abs_args{{0,0},x.data(),y.data(),z.data(),int32_t(c.n),{int32_t(c.grid_x()),1,1}};
    static_assert(sizeof(AbsArgs)==56 && offsetof(AbsArgs,n)==40);
    struct RoundArgs {
        uintptr_t reserved[2], out;
        int32_t n, grid[3];
    } round_args{{0,0}, z.data(), int32_t(c.n), {int32_t(c.grid_x()),1,1}};
    static_assert(sizeof(RoundArgs)==40);
    if (c.op == "round_backward") {
        args = &round_args;
        bytes = sizeof(round_args);
    } else if (c.abs_backward() || c.log_grad()) {
        args = &abs_args;
        bytes = sizeof(abs_args);
    }

    struct Graph {
        aclmdlRI handle = nullptr;
        ~Graph() { if (handle) aclmdlRIDestroy(handle); }
    } rg, cg;
    const bool graph = !c.inplace() && std::getenv("ACC_CAPTURE") != nullptr;
    const unsigned width = graph ? std::min(c.iters, 100u) : 1u;
    if (c.iters % width) throw std::runtime_error("batch must be a multiple of capture width");
    auto launch = [&](const Kernel& kernel) {
        CHECK(aclrtLaunchKernelWithHostArgs(kernel.func, c.blocks(), rt.stream, nullptr,
                                            args, bytes, nullptr, 0));
    };
    auto capture = [&](const Kernel& kernel, Graph& g) {
        CHECK(aclmdlRICaptureBegin(rt.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL));
        try {
            for (unsigned i = 0; i < width; ++i) launch(kernel);
        } catch (...) {
            aclmdlRICaptureEnd(rt.stream, &g.handle);
            throw;
        }
        CHECK(aclmdlRICaptureEnd(rt.stream, &g.handle));
    };
    auto batch = [&](const Kernel& kernel, unsigned count, bool timed) {
        try {
            if (timed) CHECK(aclrtRecordEvent(rt.start, rt.stream));
            if (graph && timed) {
                for (unsigned i = 0; i < count/width; ++i)
                    CHECK(aclmdlRIExecuteAsync((&kernel == &ref ? rg : cg).handle, rt.stream));
            } else {
                for (unsigned i = 0; i < count; ++i) launch(kernel);
            }
            if (timed) CHECK(aclrtRecordEvent(rt.stop, rt.stream));
            CHECK(aclrtSynchronizeStream(rt.stream));
        } catch (...) {
            aclrtSynchronizeStream(rt.stream);
            throw;
        }
        if (!timed) return 0.0;
        float ms = 0;
        CHECK(aclrtEventElapsedTime(&ms, rt.start, rt.stop));
        if (!(ms > 0) || !std::isfinite(ms))
            throw std::runtime_error("invalid event duration, try a larger batch");
        return 1000.0 * ms / count;
    };
    if (c.inplace()) {
        auto once = [&](const Kernel& kernel, const std::string& label) {
            y.upload(b);
            z.upload(init);
            batch(kernel, 1, false);
            x.download_checked(a, label+".dc");
            Host first = y.download_checked(da.empty() ? b : da, label+".gate", da.empty() ? nullptr : &c);
            return std::make_pair(std::move(first), z.download_checked(out, label+".out", &c));
        };
        auto expected = once(ref, "ref");
        auto actual = once(ours, "ours");
        if (!da.empty()) compare(op, da, expected.first, actual.first);
        compare(op, out, expected.second, actual.second);
        std::cout << "PASS name=" << c.label()
                  << " guards=512B correctness_only=1 bitwise_equal=1" << std::endl;
        return;
    }
    auto verify = [&](const Kernel& kernel, const std::string& label) {
        z.upload(init);
        batch(kernel, 1, false);
        x.download_checked(a, label+".x");
        y.download_checked(b, label+".y");
        return z.download_checked(out, label+".out", &c);
    };
    const Host reference = verify(ref, "ref");
    compare(op, out, reference, verify(ours, "ours"));
    std::cout << "PASS name=" << c.label() << " guards=512B warmup=100 bitwise_equal=1"
              << " rtol=" << op.rtol << " atol=" << op.atol << std::endl;
    batch(ref, 100, false);
    batch(ours, 100, false);

    if (graph) {
        capture(ref,rg);
        capture(ours,cg);
        auto replay = [&](const Kernel& k) {
            z.upload(init);
            batch(k,width,true);
            x.download_checked(a, "replay.x");
            y.download_checked(b, "replay.y");
            return z.download_checked(out, "replay.z", &c);
        };
        compare(op, out, reference, replay(ref));
        compare(op, out, reference, replay(ours));
        std::cout << "CAPTURE width=" << width << " verified=1" << std::endl;
    }
    std::vector<double> refs, candidates, ratios;
    for (unsigned i = 0; i < c.rounds; ++i) {
        const bool reverse = i % 2;
        double first = batch(reverse ? ours : ref, c.iters, true);
        double second = batch(reverse ? ref : ours, c.iters, true);
        const double r = reverse ? second : first, o = reverse ? first : second;
        refs.push_back(r);
        candidates.push_back(o);
        ratios.push_back(o/r);
        std::cout << "ROUND name=" << c.label() << " round=" << i+1
                  << " order=" << (reverse ? "BA" : "AB") << " ref_us=" << r
                  << " ours_us=" << o << " ratio=" << o/r << '\n';
    }
    if (c.scalar_sum() || c.row_softmax() || c.swiglu() || c.abs_backward() || c.kldiv() || c.flat_grad() || c.activation() || op.raw_words) {
        if (c.swiglu() || c.abs_backward() || c.softmax_backward() || c.flat_grad() || c.activation() || op.raw_words) y.download_checked(b, "final.y");
        x.download_checked(a, "final.x");
        compare(op, out, reference, z.download_checked(out, "final.out", &c));
    }
    const double r = median(refs), o = median(candidates);
    std::cout << "SUMMARY name=" << c.label() << " op=" << c.op << " n=" << c.n
              << " ref_p50_us=" << r << " ours_p50_us=" << o
              << " ratio=" << o/r << " paired_p50_ratio=" << median(ratios) << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    std::vector<Case> cases;
    if (argc == 3 && std::string(argv[1]) == "--list") {
        std::ifstream list(argv[2]);
        std::string line;
        while (std::getline(list, line)) {
            std::istringstream row(line.substr(0, line.find('#')));
            std::vector<std::string> args(std::istream_iterator<std::string>{row}, {});
            if (!args.empty()) cases.push_back(parse(args));
        }
        if (list.bad() || cases.empty()) throw std::runtime_error("unreadable or empty case list");
    } else {
        cases.push_back(parse(std::vector<std::string>(argv+1, argv+argc)));
    }
    std::cout << std::fixed << std::setprecision(6);
    Runtime rt;
    rt.open();
    unsigned failed = 0;
    for (const auto& c : cases) {
        try {
            run(rt, c);
        } catch (const NumericMismatch& e) {
            ++failed;
            std::cout << "MISMATCH name=" << c.label() << " op=" << c.op << ' '
                      << e.what() << std::endl;
        }
    }
    return failed ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
