// g++ -std=c++17 -O2 -I"$ASCEND_HOME_PATH/include" tools/run_device.cpp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o run_device
#include <acl/acl.h>

#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <type_traits>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(call) do { \
    if (std::getenv("ACC_TRACE")) std::cerr << #call << std::endl; \
    const auto err = (call); \
    if (err != ACL_SUCCESS) { \
        const char *msg = aclGetRecentErrMsg(); \
        throw std::runtime_error(std::string(#call) + " failed (" + \
            std::to_string(err) + ") " + (msg ? msg : "")); \
    } \
} while (false)

struct Runtime {
    bool initialized = false, active = false;
    aclrtStream stream = nullptr;
    std::vector<char> image;
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle func = nullptr;

    void open(const char *path, const char *name) {
        CHECK(aclInit(nullptr));
        initialized = true;
        CHECK(aclrtSetDevice(0));
        active = true;
        CHECK(aclrtCreateStream(&stream));
        aclrtBinaryLoadOption magic{};
        magic.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        magic.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&magic, 1};
        std::ifstream file(path, std::ios::binary);
        image.assign(std::istreambuf_iterator<char>(file), {});
        if (image.empty()) throw std::runtime_error("cannot read ELF");
        CHECK(aclrtBinaryLoadFromData(image.data(), image.size(), &options, &binary));
        CHECK(aclrtBinaryGetFunction(binary, name, &func));
    }

    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (binary) aclrtBinaryUnLoad(binary);
        if (active) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

struct Buffer {
    void *base = nullptr;
    size_t size;
    Buffer(const void *host, size_t bytes) : size(bytes) {
        CHECK(aclrtMalloc(&base, size, ACL_MEM_MALLOC_NORMAL_ONLY));
        try {
            CHECK(aclrtMemcpy(base, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE));
        } catch (...) {
            aclrtFree(base);
            throw;
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer &operator=(const Buffer&) = delete;
    ~Buffer() { aclrtFree(base); }
    uintptr_t data() const { return reinterpret_cast<uintptr_t>(base) + 512; }

    template<class T>
    void verify(const std::vector<T>& expected, const char *label) const {
        std::vector<T> got(expected.size());
        CHECK(aclrtMemcpy(got.data(), got.size()*sizeof(T), base, size, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expected[i]) {
                std::cerr << label << "[" << static_cast<int64_t>(i)-static_cast<int64_t>(512/sizeof(T))
                          << "] got " << got[i] << " expected " << expected[i] << "\n";
                throw std::runtime_error("mismatch in payload or guard");
            }
        }
    }
};

template<class T>
void run(Runtime& rt, const std::string& op, uint32_t n) {
    const bool probe = op=="probe", copy = op=="copy";
    static_assert(sizeof(uintptr_t)==8);
    constexpr size_t pad = 512 / sizeof(T);
    constexpr int k = 73;
    std::vector<T> a(n+2*pad, -1811), b(n+2*pad, -1721), c(n+2*pad, -29001);
    std::mt19937 rng(0x950);
    std::uniform_int_distribution<int> dist(-7000,7000);
    for (size_t i=pad; i<pad+n; ++i) {
        a[i] = static_cast<T>(dist(rng));
        b[i] = static_cast<T>(dist(rng));
        if constexpr (std::is_same<T,float>::value) {
            a[i] /= 32;
            b[i] /= 64;
        }
    }
    size_t bytes = c.size()*sizeof(T);
    Buffer x(a.data(), bytes), y(b.data(), bytes), z(c.data(), bytes);
    uintptr_t args[] = {x.data(), (copy || probe) ? z.data() : y.data(), probe ? k : z.data()};
    const uint32_t blocks = probe ? n : 1;
    CHECK(aclrtLaunchKernelWithHostArgs(rt.func, blocks, rt.stream, nullptr,
                                      args, copy ? 2*sizeof(uintptr_t) : sizeof(args), nullptr, 0));
    CHECK(aclrtSynchronizeStream(rt.stream));
    for (size_t i=pad; i<pad+n; ++i)
        if (copy) c[i] = a[i];
        else if (op=="mulf") c[i] = static_cast<T>(a[i] * b[i]);
        else if (op=="subf") c[i] = static_cast<T>(a[i] - b[i]);
        else c[i] = static_cast<T>(a[i] + (probe ? static_cast<T>(k) : b[i]));
    x.verify(a, "a");
    y.verify(b, "b");
    z.verify(c, "out");
    std::cout << "PASS n=" << n << " blocks=" << blocks << " seed=0x950 guards=512B"
              << " first=" << c[pad] << " last=" << c[pad+n-1] << "\n";
}

int main(int argc, char **argv) try {
    if (argc < 4 || argc > 5)
        throw std::runtime_error("usage: run_device file.o name probe|add16|addf|subf|mulf|copy [n]");
    const std::string op(argv[3]);
    if (op!="probe" && op!="copy" && op!="add16" && op!="addf" && op!="subf" && op!="mulf")
        throw std::runtime_error("unsupported operation");
    const std::string length = argc==5 ? argv[4] :
        (op=="probe" ? "8" : op=="add16" ? "16" : "64");
    size_t pos;
    unsigned long n=std::stoul(length, &pos);
    if (pos!=length.size() || !n || n>(1u<<24) ||
        (op=="add16" && n!=16) || (op=="probe" && n>64))
        throw std::runtime_error("invalid size for " + op);
    Runtime rt;
    rt.open(argv[1], argv[2]);
    if (op=="probe") run<int32_t>(rt,op,n);
    else if (op=="add16") run<int16_t>(rt,op,n);
    else run<float>(rt,op,n);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
}
