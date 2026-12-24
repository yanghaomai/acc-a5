#include "UBLayout.h"
#include "Elf.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace a5 {
namespace {

using Bytes = std::vector<uint8_t>;
constexpr unsigned Ehdr = 64, Phdr = 56, Shdr = 64, Sym = 24;
constexpr unsigned Progbits = 1, Symtab = 2, Strtab = 3, Note = 7;
constexpr char Policy[] = "__CCE_Mix_Kernel_Policy";

uint32_t checked32(uint64_t n) {
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("device ELF field exceeds 32 bits");
    return static_cast<uint32_t>(n);
}

// Serialize explicitly in little-endian order, independent of host ELF headers.
struct Writer {
    Bytes data;
    explicit Writer(size_t zeros = 0) : data(zeros) {}
    void u16(uint16_t v) {
        data.push_back(static_cast<uint8_t>(v));
        data.push_back(static_cast<uint8_t>(v >> 8));
    }
    void u32(uint32_t v) { u16(uint16_t(v)); u16(uint16_t(v >> 16)); }
    void u64(uint64_t v) { u32(uint32_t(v)); u32(uint32_t(v >> 32)); }
    void append(const Bytes& b) { data.insert(data.end(), b.begin(), b.end()); }
    void align(size_t n) { data.resize((data.size() + n - 1) & ~(n - 1)); }
    void alignCode(size_t n) {
        while (data.size() % n) u32(0x41400000);
    }
    uint32_t string(const std::string& s) {
        if (s.empty()) return 0;
        auto offset = checked32(data.size());
        data.insert(data.end(), s.begin(), s.end());
        data.push_back(0);
        return offset;
    }
    // Ascend notes use a TLV stream rather than namesz/descsz.
    void note(uint16_t tag, std::initializer_list<uint32_t> fields) {
        u16(tag);
        u16(uint16_t(fields.size() * 4));
        for (auto value : fields) u32(value);
    }
};

struct Parameter {
    unsigned offset, width, kind;
};

std::vector<Parameter> layout(const std::vector<std::string>& types) {
    std::vector<Parameter> result;
    uint64_t offset = 0;
    constexpr std::string_view prefix = "ptr addrspace(";
    for (std::string_view t : types) {
        unsigned width = 0, kind = 1;
        if (t == "ptr" || (t.size() > prefix.size()+1 && t.substr(0, prefix.size()) == prefix &&
            t.find_first_not_of("0123456789", prefix.size()) == t.size()-1 && t.back() == ')')) {
            width = 8;
            kind = 2;
        } else if (t == "float") {
            width = 4;
        } else if (!t.empty() && (t.front() == 'i' || t.front() == 'u' || t.front() == 'f')) {
            auto bits = t.substr(1);
            if (bits == "8") width = 1;
            if (bits == "16") width = 2;
            if (bits == "32") width = 4;
            if (bits == "64") width = 8;
        }
        if (!width) throw std::invalid_argument("unsupported device argument type " + std::string(t));
        offset = (offset + width - 1) & ~(uint64_t(width) - 1);
        result.push_back({checked32(offset), width, kind});
        offset += width;
    }
    return result;
}

void validateFunction(const std::string& name, const Bytes& code) {
    if (name.empty() || name.find_first_not_of(
        "-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.$") != std::string::npos)
        throw std::invalid_argument("invalid device function symbol");
    if (code.empty() || code.size() % 4)
        throw std::invalid_argument("device code must consist of complete 32-bit words");
}

struct Section {
    std::string name;
    uint32_t kind;
    Bytes data;
    uint32_t align, flags = 0, link = 0, info = 0, entsize = 0;
};

struct Object {
    std::vector<Section> sections;
    Writer strings{1}, symbols{Sym};

    uint16_t add(Section s) {
        sections.push_back(std::move(s));
        return uint16_t(sections.size());
    }
    void symbol(const std::string& name, uint16_t info, uint16_t section,
                uint64_t value = 0, uint64_t size = 0) {
        symbols.u32(strings.string(name));
        symbols.u16(info); // st_info followed by zero st_other.
        symbols.u16(section);
        symbols.u64(value);
        symbols.u64(size);
    }
    Bytes build(bool relocatable, uint32_t firstGlobal, bool cube) {
        const auto strtab = checked32(sections.size()+3);
        add({".symtab", Symtab, std::move(symbols.data), 8, 0, strtab, firstGlobal, Sym});
        add({".shstrtab", Strtab, {}, 1});
        add({".strtab", Strtab, std::move(strings.data), 1});
        Writer names(1);
        for (const auto& section : sections) names.string(section.name);
        sections[sections.size()-2].data = std::move(names.data);

        Writer header, table(Shdr);
        const unsigned phCount = relocatable ? 0 : 2;
        Writer body(Ehdr + phCount*Phdr);
        uint32_t nameOffset = 1;
        for (const auto& s : sections) {
            // In ET_EXEC the device address (zero) is aligned, while the
            // file bytes immediately follow the two program headers.
            if (relocatable || s.name != ".text") body.align(s.align);
            table.u32(nameOffset); table.u32(s.kind);
            table.u64(s.flags); table.u64(0);
            table.u64(body.data.size()); table.u64(s.data.size());
            table.u32(s.link); table.u32(s.info);
            table.u64(s.align); table.u64(s.entsize);
            body.append(s.data);
            nameOffset = checked32(nameOffset + s.name.size()+1);
        }
        body.align(8);
        header.data = {0x7f, 'E', 'L', 'F', 2, 1, 1};
        header.data.resize(16);
        header.u16(relocatable ? 1 : 2); header.u16(0x1029); header.u32(1);
        header.u64(0); header.u64(relocatable ? 0 : Ehdr); header.u64(body.data.size());
        header.u32((relocatable || cube) ? 0x9a0000 : 0x990000);
        header.u16(Ehdr); header.u16(relocatable ? 0 : Phdr); header.u16(phCount);
        header.u16(Shdr); header.u16(uint16_t(sections.size()+1));
        header.u16(uint16_t(sections.size()-1));
        if (!relocatable) {
            const size_t size = sections.front().data.size();
            header.u32(1); header.u32(5); // PT_LOAD, RX
            header.u64(Ehdr+2*Phdr); header.u64(0); header.u64(0);
            header.u64(size); header.u64(size); header.u64(4096);
            header.u32(0x6474e551); header.u32(6); // PT_GNU_STACK, RW
            header.data.resize(Ehdr+2*Phdr);
        }
        std::copy(header.data.begin(), header.data.end(), body.data.begin());
        body.append(table.data);
        return std::move(body.data);
    }
};

} // namespace

std::vector<unsigned> argumentOffsets(const std::vector<std::string>& argTypes) {
    std::vector<unsigned> offsets;
    for (auto p : layout(argTypes)) offsets.push_back(p.offset);
    return offsets;
}

static Bytes singleElf(const std::string& name, const Bytes& code,
    const std::vector<std::string>& argTypes,
    const std::vector<std::pair<std::string, Bytes>>& helpers, bool relocatable, const Bytes& pool, bool cube, uint32_t argSize, uint32_t stackSize = 0, uint32_t schedMode = 0) {
    validateFunction(name, code);
    if (cube && !helpers.empty())
        throw std::invalid_argument("cube-only kernels cannot contain vector helpers");
    if (name == Policy) throw std::invalid_argument("kernel name collides with device policy symbol");
    auto params = layout(argTypes);
    if (!params.empty()) {
        auto last = params.back();
        argSize = checked32((uint64_t(last.offset) + last.width + 7) & ~uint64_t(7));
    }
    Writer meta, sizes, config, policy;
    sizes.u32(argSize);
    if (relocatable) {
        config.note(0, {1}); config.note(0, {1});
        policy.u32(1);
        meta.note(2, {0}); meta.note(1, {3});
        meta.note(16, {checked32(params.size()), argSize, 0});
        for (uint32_t i = 0; i < params.size(); ++i) {
            auto p = params[i];
            meta.note(17, {0, i, p.offset, p.width, p.width | (p.kind << 16), 0, 0, 0, 0});
        }
    }
    const auto resourceOffset = meta.data.size();
    meta.note(12, {helpers.empty() ? 1u : 2u});
    meta.note(7, {helpers.empty() ? 0u : ubReservedBytes});
    // dav-c310 Cube references reserve 384 bytes of scalar stack.
    meta.note(8, {std::max(cube ? 384u : 0u, stackSize)}); meta.note(9, {0}); meta.note(10, {0});
    if (schedMode != 0) meta.note(18, {schedMode});

    struct Function { std::string name; size_t offset, size; };
    std::vector<Function> functions;
    std::set<std::string> names{name};
    Writer image;
    image.append(code);
    for (const auto& [base, bytes] : helpers) {
        validateFunction(base, bytes);
        constexpr std::string_view suffix = ".vector.thread";
        std::string symbol = base;
        if (symbol.size() < suffix.size() || symbol.compare(symbol.size()-suffix.size(), suffix.size(), suffix))
            symbol += suffix;
        if (!names.insert(symbol).second) throw std::invalid_argument("duplicate symbol " + symbol);
        image.alignCode(256);
        functions.push_back({symbol, image.data.size(), bytes.size()});
        image.append(bytes);
    }
    size_t poolOffset = 0;
    if (!pool.empty()) {
        if (pool.size() % 32) throw std::invalid_argument("unaligned constant data");
        image.alignCode(32);
        poolOffset = image.data.size();
        image.append(pool);
    }
    image.alignCode(helpers.empty() ? 8 : 16);

    Object obj;
    auto text = obj.add({".text", Progbits, std::move(image.data), helpers.empty() ? (pool.empty() ? 4u : 32u) : 256u, 6});
    uint16_t configId = 0, policyId = 0;
    if (relocatable) configId = obj.add({".ascend.meta", Note, std::move(config.data), 4});
    auto sizeId = obj.add({"__CCE_KernelArgSize", Note, std::move(sizes.data), 4});
    if (relocatable) policyId = obj.add({"__CCE_KernelMetaData", Note, std::move(policy.data), 4});
    auto metadata = obj.add({".ascend.meta."+name, Note, std::move(meta.data), 4});
    if (relocatable) obj.add({".note.GNU-stack", Progbits, {}, 1});
    for (uint16_t i = text; i <= metadata; ++i) obj.symbol("", 3, i);
    obj.symbol(name+"$local", 0, text);
    obj.symbol("$x.0", 0, text);
    unsigned index = 1;
    for (const auto& f : functions) {
        obj.symbol(f.name, 2, text, f.offset, f.size);
        obj.symbol("$k."+std::to_string(index++), 0, text, f.offset);
    }
    if (!pool.empty()) {
        obj.symbol("$d."+std::to_string(index++), 0, text, poolOffset);
        obj.symbol(".Lacc_a5_constants", 1, text, poolOffset, pool.size());
    }
    obj.symbol("$d."+std::to_string(index++), 0, sizeId);
    obj.symbol("$d."+std::to_string(index), 0, metadata);
    if (relocatable) {
        for (auto offset : {0, 8}) obj.symbol(".ascend.meta.elf", 1, configId, offset, 8);
        obj.symbol(".CrossCoreSync_"+name, 1, metadata, 0, 8);
        obj.symbol(".Kernel_Type_"+name, 1, metadata, 8, 8);
        obj.symbol(".ParamSummary_"+name, 1, metadata, 16, 16);
        for (size_t i = 0; i < params.size(); ++i)
            obj.symbol(".ParamInfo_"+name+"_"+std::to_string(i), 1, metadata, 32+i*40, 40);
    }
    // The dav-c310 ABI uses this spelling even on cube-only kernels.
    obj.symbol(".AIV_Kernel_Type_"+name, 1, metadata, resourceOffset, 40);
    const auto firstGlobal = checked32(obj.symbols.data.size()/Sym);
    obj.symbol(name, 0x12, text, 0, code.size());
    obj.symbol(name+"__", 0x21, sizeId, 0, 4);
    if (relocatable) obj.symbol(Policy, 0x21, policyId, 0, 4);
    return obj.build(relocatable, firstGlobal, cube);
}

Bytes emitElf(const std::string& name, const Bytes& code, const std::vector<std::string>& argTypes,
              const std::vector<std::pair<std::string, Bytes>>& helpers, bool relocatable,
              const Bytes& pool, bool cube, uint32_t stackSize, uint32_t schedMode) {
    return singleElf(name,code,argTypes,helpers,relocatable,pool,cube,0,stackSize,schedMode);
}

namespace {
struct Part {
    std::string name;
    Bytes text, meta;
    uint32_t args;
    uint64_t size;
    struct Local { std::string name; uint64_t offset, size; };
    std::vector<Local> locals;
};

// Accept only our own canonical, relocation-free, single-kernel images.
// Rebuilding from the decoded components also checks ELF headers, metadata,
// padding, mapping symbols and the complete section layout.
Part readPart(const Bytes& b, const std::string& name, bool cube) {
    auto check = [](bool valid) {
        if (!valid) throw std::invalid_argument("invalid native mixed-kernel input");
    };
    auto field = [&](size_t pos, unsigned width) {
        check(pos<=b.size() && width<=b.size()-pos);
        uint64_t n=0;
        for (unsigned i=0; i<width; ++i) n |= uint64_t(b[pos+i]) << (8*i);
        return n;
    };
    const auto table=field(40,8);
    check(table<=b.size() && b.size()-table==7*Shdr && field(16,2)==2);
    auto section = [&](unsigned id) {
        auto h=table+id*Shdr;
        auto off=field(h+24,8), len=field(h+32,8);
        check(off<=table && len<=table-off);
        return std::make_pair(off,len);
    };
    auto [text,span]=section(1);
    auto [arg,alen]=section(2);
    auto [meta,mlen]=section(3);
    auto [syms,slen]=section(4);
    auto [str,strlen]=section(6);
    check(span && !(span%8) && alen==4 && (mlen==40 || mlen==48) && slen>=3*Sym && !(slen%Sym));
    const auto args=checked32(field(arg,4));
    check(!(args%8));
    auto size=field(syms+slen-2*Sym+16,8);
    check(size && !(size%4) && size<=span);
    auto slice = [&](size_t off, size_t len) { return Bytes(b.begin()+off,b.begin()+off+len); };
    Part part{name,slice(text,span),slice(meta,mlen),args,size,{}};
    std::vector<std::pair<std::string,Bytes>> helpers;
    Bytes pool;
    uint64_t end=size;
    for (size_t pos=syms; pos<syms+slen-2*Sym; pos+=Sym) {
        auto info=field(pos+4,1);
        if (field(pos+6,2)!=1 || (info!=1 && info!=2)) continue;
        auto off=field(pos+8,8), len=field(pos+16,8), index=field(pos,4);
        check(index<strlen && off>=end && off<=span && len && len<=span-off);
        auto begin=b.begin()+str+index, limit=b.begin()+str+strlen;
        auto stop=std::find(begin,limit,0);
        check(stop!=limit);
        std::string local(begin,stop);
        if (info==2) helpers.emplace_back(local,slice(text+off,len));
        else pool=slice(text+off,len);
        part.locals.push_back({local,off,len});
        end=off+len;
    }
    const auto stackSize = checked32(field(meta + 20, 4));
    uint32_t schedMode = 0;
    if (mlen == 48) {
        check(field(meta + 40, 4) == 0x00040012u);
        schedMode = checked32(field(meta + 44, 4));
        check(schedMode != 0);
    }
    check(singleElf(name,slice(text,size),{},helpers,false,pool,cube,args,stackSize,schedMode)==b);
    return part;
}
} // namespace

Bytes emitMixedElf(const std::string& base, const Bytes& aicElf, const Bytes& aivElf) {
    if (base.empty()) throw std::invalid_argument("missing mixed kernel name");
    auto c=readPart(aicElf,base+"_mix_aic",true);
    auto v=readPart(aivElf,base+"_mix_aiv",false);
    if (c.args!=v.args) throw std::invalid_argument("mixed argument sizes differ");
    Writer image, args, policy;
    image.append(c.text);
    image.alignCode(256);
    const auto vbase=image.data.size();
    image.append(v.text);
    args.u32(c.args); args.u32(v.args);
    policy.u32(1); policy.u32(1);
    Object obj;
    auto text=obj.add({".text",Progbits,std::move(image.data),256,6});
    auto sizes=obj.add({"__CCE_KernelArgSize",Note,std::move(args.data),4});
    auto mix=obj.add({"__CCE_KernelMetaData",Note,std::move(policy.data),4});
    unsigned id=0;
    auto local = [&](const Part& part, size_t offset) {
        Writer meta;
        meta.note(1,{4}); meta.note(3,{0x20001}); // One Cube and two vector cores.
        meta.append(part.meta);
        auto sec=obj.add({".ascend.meta."+part.name,Note,std::move(meta.data),4});
        obj.symbol(part.name+"$local",0,text,offset);
        obj.symbol("$x.0",0,text,offset);
        for (const auto& f : part.locals) {
            bool pool=f.name==".Lacc_a5_constants";
            obj.symbol(f.name,pool ? 1 : 2,text,offset+f.offset,f.size);
            obj.symbol(std::string(pool ? "$d." : "$k.")+std::to_string(++id),0,text,offset+f.offset);
        }
        obj.symbol(".Mix_Kernel_Type_"+part.name,1,sec,0,16);
        obj.symbol(".AIV_Kernel_Type_"+part.name,1,sec,16,40);
    };
    local(c,0); local(v,vbase);
    const auto first=checked32(obj.symbols.data.size()/Sym);
    obj.symbol(c.name,0x12,text,0,c.size);
    obj.symbol(c.name+"__",0x21,sizes,0,4);
    obj.symbol(Policy,0x21,mix,0,4);
    obj.symbol(v.name,0x12,text,vbase,v.size);
    obj.symbol(v.name+"__",0x21,sizes,4,4);
    return obj.build(false,first,true);
}

} // namespace a5
