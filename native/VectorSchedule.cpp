#include "VectorSchedule.h"
#include "Isa.h"
#include <algorithm>
#include <stdexcept>

namespace a5 {
namespace {
enum class Kind { Setup, Load, Integer, Divide, Data, Barrier };
struct Word {
  size_t offset;
  Kind kind = Kind::Barrier;
  uint64_t read = 0, write = 0;
};

Word effects(size_t offset, const Decoded& op) {
  const auto& a = op.operands;
  const auto& s = op.opcode;
  auto v = [&](unsigned i) { return uint64_t{1} << a[i]; };
  auto p = [&](unsigned i) { return uint64_t{1} << (32+a[i]); };
  // No scalar register writes within these regions. Post-increment loads
  // and every store are barriers, so memory accesses retain program order.
  if (s=="VLDI" && (a[3]==0 || a[3]==3) && !a[4])
    return {offset,Kind::Load,0,v(0)};
  if (s=="PSET" && (a[2]==1 || a[2]==2)) return {offset,Kind::Setup,0,p(0)};
  if ((s=="VDUPS" || s=="VDUPS_B16") && a[3]==1) return {offset,Kind::Setup,p(2),v(0)};
  if (s=="VAND" || s=="VSEL" || s=="VAND_B16" || s=="VSEL_B16")
    return {offset,Kind::Integer,v(1)|v(2)|p(3),v(0)};
  if (s=="VADDS_I32" || s=="VMINS_I32" || s=="VMAXS_I32" ||
      s=="VADDS_I16" || s=="VMINS_I16" || s=="VMAXS_I16")
    return {offset,Kind::Integer,v(1)|p(3),v(0)};
  if (s=="VCMP_NE_I32" || s=="VCMP_NE_I16")
    return {offset,Kind::Integer,v(1)|v(2)|p(3),p(0)};
  // Only a pure vector divide is allowed to pass these instructions.
  // It neither reads nor updates scalar cursors, so post-increments and
  // all UB accesses remain in their original order.
  if (s=="VDIV") return {offset,Kind::Divide,v(1)|v(2)|p(3),v(0)};
  if (s=="VMUL" || s=="VADD")
    return {offset,Kind::Data,v(1)|v(2)|p(3),v(0)};
  if (s=="VMULS" || s=="VADDS")
    return {offset,Kind::Data,v(1)|p(3),v(0)};
  if (s=="VCVT_BF16_F32" || (s=="VCVT_F32_BF16" && !a[3]))
    return {offset,Kind::Data,v(1)|p(2),v(0)};
  if (s=="VLDI" && (a[3]==0 || a[3]==14))
    return {offset,Kind::Data,0,v(0)};
  if (s=="VSTI" && (a[4]==2 || a[4]==7))
    return {offset,Kind::Data,v(0)|p(3),0};
  return {offset};
}

bool conflict(const Word& a, const Word& b) {
  return (a.write & (b.read|b.write)) || (a.read & b.write);
}

// Issue independent divisions together, leaving the first result's
// consumer chain to fill the latency of the later divisions. Never move
// the first divide earlier towards its own producer. Bound a search by
// the preceding divide and preserve RAW, WAR and WAW dependencies.
void groupDivides(std::vector<Word>& words, size_t begin, size_t end) {
  for (size_t i=begin; i<end; ++i) {
    if (words[i].kind!=Kind::Divide) continue;
    size_t j=i;
    while (j>begin) {
      auto& prev=words[j-1];
      if (prev.kind==Kind::Divide) {
        // The final divide may overwrite an earlier source: it stays
        // after the whole group. Only crossed instructions need WAR checks.
        uint64_t produced=prev.write;
        for (size_t k=j-1; k>begin && words[k-1].kind==Kind::Divide; --k)
          produced|=words[k-1].write;
        if (j<i && (produced & words[j].read) &&
            !(produced & (words[i].read|words[i].write)))
          std::rotate(words.begin()+j,words.begin()+i,words.begin()+i+1);
        break;
      }
      if (prev.kind==Kind::Barrier || conflict(prev,words[i])) break;
      --j;
    }
  }
}

// Keep the existing order unless an independent instruction can separate
// a producer and its immediate consumer. Never speculate across a barrier.
void interleave(std::vector<Word>& words, size_t begin, size_t end) {
  for (size_t i = begin+1; i < end; ++i) {
    if (!(words[i-1].write & words[i].read)) continue;
    for (size_t j = i+1; j < end; ++j) {
      if (words[i-1].write & words[j].read) continue;
      bool ready = true;
      for (size_t k = i; k < j; ++k)
        if (conflict(words[k],words[j])) { ready = false; break; }
      if (!ready) continue;
      std::rotate(words.begin()+i,words.begin()+j,words.begin()+j+1);
      break;
    }
  }
}
} // namespace

void scheduleVector(std::vector<uint8_t>& code) {
  if (code.empty() || code.size()%4) return;
  std::vector<Word> words;
  std::vector<std::pair<size_t,size_t>> loops;
  words.reserve(code.size()/4);
  try {
    for (size_t i = 0; i < code.size(); i+=4) {
      auto op = decode({code.begin()+i,code.begin()+i+4}, Domain::Vector);
      if (op.opcode=="VLOOPV2") {
        // Only single-level, explicitly sized bodies. Leave malformed
        // spans, enclosing loops and partial last iterations untouched.
        auto& a=op.operands;
        size_t begin=words.size()+1;
        if (a[2]!=1 || a[3]!=1 || a[1]<=0 ||
            (!loops.empty() && words.size()<loops.back().second) ||
            begin+size_t(a[1])>=code.size()/4) return;
        loops.emplace_back(begin,begin+size_t(a[1]));
      }
      if ((op.opcode=="SEND") != (i+4==code.size())) return;
      words.push_back(effects(i,op));
    }
  } catch (const std::invalid_argument&) {
    return; // Unrecognized encodings might be wider than one word.
  }
  for (auto [begin,end]:loops) groupDivides(words,begin,end);
  for (size_t i = 0; loops.empty() && i < words.size();) {
    if (words[i].kind == Kind::Integer) {
      size_t begin = i++;
      while (i<words.size() && i-begin<32 && words[i].kind==Kind::Integer) ++i;
      interleave(words,begin,i);
      continue;
    }
    if (words[i].kind == Kind::Load) {
      // Hide UB load latency behind independent mask/constant setup.
      size_t j = i;
      while (j>0 && words[j-1].kind==Kind::Setup && !conflict(words[j-1],words[j])) {
        std::swap(words[j-1],words[j]);
        --j;
      }
    }
    ++i;
  }
  const auto original = code;
  for (size_t i = 0; i < words.size(); ++i)
    std::copy_n(original.begin()+words[i].offset,4,code.begin()+4*i);
}
} // namespace a5
