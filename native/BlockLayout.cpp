#include "BlockLayout.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace a5 {
namespace {

enum class TermKind { Fallthrough, Uncond, Cond, End };

struct BasicBlock {
  std::vector<int64_t> labels;
  std::vector<Instruction> insns; // excludes leading LABELs
  TermKind term = TermKind::Fallthrough;
  int taken = -1;
  int fall = -1;
  std::vector<int> succs;
  std::vector<int> preds;
};

struct NaturalLoop {
  int header = -1;
  std::vector<int> blocks; // sorted unique block IDs
  std::unordered_set<int> blockSet;
  int depth = 0;
  int parent = -1;
  std::vector<int> children;
};

bool isCondWriter(const Instruction& ins) {
  if (ins.helper >= 0) return true;
  const auto& op = ins.opcode;
  return op == "CMP" || op == "CMPI" || op == "CMPN" || op == "VF";
}

bool isCondReader(const Instruction& ins) {
  const auto& op = ins.opcode;
  return op == "SEL" || op == "JUMPCI" || op == "JUMPC";
}

int invertCmpiCond(int cond) {
  switch (cond) {
    case 0: return 1; // EQ <-> NE
    case 1: return 0;
    case 2: return 4; // LT <-> GE
    case 4: return 2;
    case 3: return 5; // GT <-> LE
    case 5: return 3;
    default: return -1;
  }
}

int invertIntCmpCond(int cond) {
  // Only LT (2) <-> GE (4) are guaranteed safe on dav-c310 scalar CMP.
  if (cond == 2) return 4;
  if (cond == 4) return 2;
  return -1;
}

// Compute exact byte offset of each instruction matching assemble().
size_t computeOffsets(const std::vector<Instruction>& body,
                      std::vector<size_t>& pcs) {
  pcs.resize(body.size());
  size_t cur = 0;
  for (size_t i = 0; i < body.size(); ++i) {
    const auto& ins = body[i];
    pcs[i] = cur;
    if (ins.opcode == "LABEL") continue;
    if (ins.symbolic) {
      cur += 4;
      continue;
    }
    if (ins.opcode == "PC_TABLE") {
      cur += 8;
      continue;
    }
    if (ins.helper >= 0 && (cur % 8)) cur += 4;
    pcs[i] = cur;
    cur += (ins.opcode == "VF") ? 8 : 4;
  }
  return cur;
}

// Advance byte PC through a single block's instructions (excluding LABELs).
size_t advanceBlockPc(size_t cur, const std::vector<Instruction>& insns) {
  for (const auto& ins : insns) {
    if (ins.opcode == "LABEL") continue;
    if (ins.symbolic) {
      cur += 4;
      continue;
    }
    if (ins.opcode == "PC_TABLE") {
      cur += 8;
      continue;
    }
    if (ins.helper >= 0 && (cur % 8)) cur += 4;
    cur += (ins.opcode == "VF") ? 8 : 4;
  }
  return cur;
}

// Check whether COND can be read before being written starting at block startB.
bool isCondLiveIn(int startB, const std::vector<BasicBlock>& blocks) {
  if (startB < 0) return false;
  std::vector<bool> visited(blocks.size(), false);
  std::queue<int> q;
  visited[startB] = true;
  q.push(startB);
  while (!q.empty()) {
    int b = q.front();
    q.pop();
    bool decided = false;
    for (const auto& ins : blocks[b].insns) {
      if (isCondReader(ins)) return true;
      if (isCondWriter(ins)) {
        decided = true;
        break;
      }
    }
    if (!decided) {
      for (int s : blocks[b].succs) {
        if (s >= 0 && !visited[s]) {
          visited[s] = true;
          q.push(s);
        }
      }
    }
  }
  return false;
}

// Find the index of the CMPI/CMP that defines COND for the trailing JUMPCI in b.
int findCondProducerInBlock(const BasicBlock& blk) {
  if (blk.insns.size() < 2 || blk.insns.back().opcode != "JUMPCI") return -1;
  for (int i = static_cast<int>(blk.insns.size()) - 2; i >= 0; --i) {
    const auto& ins = blk.insns[i];
    if (isCondReader(ins)) return -1; // e.g., SEL shares COND with JUMPCI
    if (ins.opcode == "CMPI" || ins.opcode == "CMP") return i;
    if (isCondWriter(ins)) return -1;
  }
  return -1;
}

bool checkPcTableAndShortCallsSafe(const std::vector<Instruction>& body,
                                   const MachineFunction& fn) {
  std::vector<size_t> pcs;
  size_t end = computeOffsets(body, pcs);
  std::vector<size_t> helperOffsets;
  helperOffsets.reserve(fn.helpers.size());
  for (const auto& h : fn.helpers) {
    end = (end + 255) & ~size_t(255);
    helperOffsets.push_back(end);
    end += h.second.size();
  }
  size_t poolOff = (end + 31) & ~size_t(31);
  for (size_t i = 0; i < body.size(); ++i) {
    const auto& ins = body[i];
    if (ins.opcode == "PC_TABLE") {
      if (fn.pool.empty() || poolOff < pcs[i] || (poolOff - pcs[i]) > 4095)
        return false;
    }
    if (ins.helper >= 0) {
      if (i + 1 >= body.size()) return false;
      const auto& fix = body[i + 1];
      if (fix.opcode == "ADDI") {
        if (static_cast<size_t>(ins.helper) >= helperOffsets.size()) return false;
        int64_t delta = static_cast<int64_t>(helperOffsets[ins.helper]) -
                        static_cast<int64_t>(pcs[i]);
        if (delta < 0 || delta > 4095) return false;
      }
    }
  }
  return true;
}

} // namespace

BlockLayoutStats layoutBlocks(MachineFunction& fn,
                              const std::vector<unsigned>& /*regs*/,
                              const BlockLayoutOptions& opts) {
  BlockLayoutStats stats;
  const auto& body = fn.body;
  if (body.empty()) return stats;

  // 1. Validate that all control flow is well-formed symbolic JUMPI/JUMPCI/END
  //    and no VF call sequence straddles a block boundary.
  //    midCall[i] is true iff index i is strictly inside a [helper>=0 .. VF]
  //    sequence (so i cannot start a new basic block).
  std::vector<bool> midCall(body.size(), false);
  bool call = false;
  int64_t maxLabelId = 0;
  for (size_t i = 0; i < body.size(); ++i) {
    const auto& ins = body[i];
    midCall[i] = call;
    if (ins.helper >= 0) call = true;
    if (ins.opcode == "VF") call = false;

    if (!ins.symbolic && ins.opcode.rfind("JUMP", 0) == 0) return stats;
    if (ins.symbolic && ins.opcode != "JUMPI" && ins.opcode != "JUMPCI")
      return stats;
    if (ins.opcode == "LABEL") {
      if (ins.args.empty()) return stats;
      if (ins.args[0].value > maxLabelId) maxLabelId = ins.args[0].value;
    }
  }

  // 2. Partition fn.body into basic blocks.
  std::vector<size_t> starts;
  starts.push_back(0);
  for (size_t i = 1; i < body.size(); ++i) {
    const auto& prev = body[i - 1];
    const auto& cur = body[i];
    bool isStart = false;
    if (cur.opcode == "LABEL") {
      if (prev.opcode != "LABEL") isStart = true;
    } else if (prev.opcode == "JUMPI" || prev.opcode == "JUMPCI" ||
               prev.opcode == "END") {
      isStart = true;
    }
    if (isStart) {
      if (midCall[i]) return stats;
      starts.push_back(i);
    }
  }

  const int numBlocks = static_cast<int>(starts.size());
  stats.totalBlocks = static_cast<unsigned>(numBlocks);
  if (numBlocks <= 1) return stats;

  std::vector<BasicBlock> blocks(numBlocks);
  std::unordered_map<int64_t, int> labelToBlock;
  for (int b = 0; b < numBlocks; ++b) {
    size_t s = starts[b];
    size_t e = (b + 1 < numBlocks) ? starts[b + 1] : body.size();
    size_t k = s;
    while (k < e && body[k].opcode == "LABEL") {
      int64_t lid = body[k].args[0].value;
      if (!labelToBlock.emplace(lid, b).second) return stats; // duplicate label
      blocks[b].labels.push_back(lid);
      ++k;
    }
    for (; k < e; ++k) {
      if (body[k].opcode == "LABEL") return stats; // unexpected mid-block label
      blocks[b].insns.push_back(body[k]);
    }
  }

  // Build CFG edges.
  for (int b = 0; b < numBlocks; ++b) {
    auto& blk = blocks[b];
    if (!blk.insns.empty()) {
      const auto& last = blk.insns.back();
      if (last.opcode == "JUMPI" && last.symbolic) {
        auto it = labelToBlock.find(last.args.at(0).value);
        if (it == labelToBlock.end()) return stats;
        blk.term = TermKind::Uncond;
        blk.taken = it->second;
        blk.fall = -1;
        blk.succs.push_back(blk.taken);
      } else if (last.opcode == "JUMPCI" && last.symbolic) {
        auto it = labelToBlock.find(last.args.at(0).value);
        if (it == labelToBlock.end()) return stats;
        blk.term = TermKind::Cond;
        blk.taken = it->second;
        blk.fall = (b + 1 < numBlocks) ? (b + 1) : -1;
        blk.succs.push_back(blk.taken);
        if (blk.fall >= 0 && blk.fall != blk.taken)
          blk.succs.push_back(blk.fall);
      } else if (last.opcode == "END") {
        blk.term = TermKind::End;
        blk.taken = -1;
        blk.fall = -1;
      } else {
        blk.term = TermKind::Fallthrough;
        blk.taken = -1;
        blk.fall = (b + 1 < numBlocks) ? (b + 1) : -1;
        if (blk.fall >= 0) blk.succs.push_back(blk.fall);
      }
    } else {
      // Empty block (labels only): falls through to b + 1.
      blk.term = TermKind::Fallthrough;
      blk.taken = -1;
      blk.fall = (b + 1 < numBlocks) ? (b + 1) : -1;
      if (blk.fall >= 0) blk.succs.push_back(blk.fall);
    }
    for (int s : blk.succs) blocks[s].preds.push_back(b);
  }

  // 3. Reachability & Reverse Post-Order (RPO) from block 0.
  std::vector<bool> reachable(numBlocks, false);
  std::vector<int> postOrder;
  postOrder.reserve(numBlocks);
  {
    std::vector<std::pair<int, size_t>> stk;
    reachable[0] = true;
    stk.push_back({0, 0});
    while (!stk.empty()) {
      auto& top = stk.back();
      int u = top.first;
      if (top.second < blocks[u].succs.size()) {
        int v = blocks[u].succs[top.second++];
        if (!reachable[v]) {
          reachable[v] = true;
          stk.push_back({v, 0});
        }
      } else {
        postOrder.push_back(u);
        stk.pop_back();
      }
    }
  }
  std::vector<int> rpoOrder(postOrder.rbegin(), postOrder.rend());
  std::vector<int> rpoNum(numBlocks, numBlocks);
  for (size_t i = 0; i < rpoOrder.size(); ++i)
    rpoNum[rpoOrder[i]] = static_cast<int>(i);

  // 4. Dominator tree (Cooper-Harvey-Kennedy iterative algorithm).
  std::vector<int> idom(numBlocks, -1);
  idom[0] = 0;
  auto intersectDom = [&](int b1, int b2) {
    int f1 = b1, f2 = b2;
    while (f1 != f2) {
      while (rpoNum[f1] > rpoNum[f2]) f1 = idom[f1];
      while (rpoNum[f2] > rpoNum[f1]) f2 = idom[f2];
    }
    return f1;
  };
  bool domChanged = true;
  while (domChanged) {
    domChanged = false;
    for (int b : rpoOrder) {
      if (b == 0) continue;
      int newIdom = -1;
      for (int p : blocks[b].preds) {
        if (idom[p] == -1) continue;
        if (newIdom == -1) newIdom = p;
        else newIdom = intersectDom(p, newIdom);
      }
      if (newIdom != -1 && idom[b] != newIdom) {
        idom[b] = newIdom;
        domChanged = true;
      }
    }
  }
  auto dominates = [&](int a, int b) -> bool {
    if (!reachable[a] || !reachable[b]) return false;
    int cur = b;
    while (cur != a && cur != 0) cur = idom[cur];
    return cur == a;
  };

  // 5. Natural loop discovery.
  std::map<int, std::set<int>> loopBodyMap;
  for (int u : rpoOrder) {
    for (int h : blocks[u].succs) {
      if (dominates(h, u)) {
        auto& bodySet = loopBodyMap[h];
        bodySet.insert(h);
        if (bodySet.insert(u).second) {
          std::vector<int> work = {u};
          while (!work.empty()) {
            int x = work.back();
            work.pop_back();
            for (int p : blocks[x].preds) {
              if (reachable[p] && bodySet.insert(p).second) work.push_back(p);
            }
          }
        }
      }
    }
  }

  std::vector<NaturalLoop> loops;
  loops.reserve(loopBodyMap.size());
  std::vector<int> headerToLoop(numBlocks, -1);
  for (auto& [h, bset] : loopBodyMap) {
    NaturalLoop lp;
    lp.header = h;
    lp.blocks.assign(bset.begin(), bset.end());
    lp.blockSet.insert(bset.begin(), bset.end());
    headerToLoop[h] = static_cast<int>(loops.size());
    loops.push_back(std::move(lp));
  }
  stats.loopCount = static_cast<unsigned>(loops.size());

  std::vector<int> loopDepth(numBlocks, 0);
  std::vector<int> innermostLoop(numBlocks, -1);
  for (int li = 0; li < static_cast<int>(loops.size()); ++li) {
    for (int b : loops[li].blocks) {
      loopDepth[b]++;
      if (innermostLoop[b] == -1 ||
          loops[li].blocks.size() < loops[innermostLoop[b]].blocks.size()) {
        innermostLoop[b] = li;
      }
    }
  }
  for (int li = 0; li < static_cast<int>(loops.size()); ++li) {
    loops[li].depth = loopDepth[loops[li].header];
    int bestParent = -1;
    for (int pj = 0; pj < static_cast<int>(loops.size()); ++pj) {
      if (pj == li) continue;
      if (loops[pj].blockSet.count(loops[li].header)) {
        if (bestParent == -1 ||
            loops[pj].blocks.size() < loops[bestParent].blocks.size()) {
          bestParent = pj;
        }
      }
    }
    loops[li].parent = bestParent;
    if (bestParent >= 0) loops[bestParent].children.push_back(li);
  }

  // 6. Hot / Cold classification.
  //    (a) Unreachable blocks -> cold.
  //    (b) Exit / epilogue / early-return tails: b != 0 && loopDepth[b] == 0 && !reachesLoop[b].
  std::vector<bool> reachesLoop(numBlocks, false);
  {
    std::queue<int> q;
    for (int b = 0; b < numBlocks; ++b) {
      if (reachable[b] && loopDepth[b] > 0) {
        reachesLoop[b] = true;
        q.push(b);
      }
    }
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      for (int p : blocks[u].preds) {
        if (reachable[p] && !reachesLoop[p]) {
          reachesLoop[p] = true;
          q.push(p);
        }
      }
    }
  }

  std::vector<bool> isCold(numBlocks, false);
  std::vector<bool> isColdInLoop(numBlocks, false);
  for (int b = 0; b < numBlocks; ++b) {
    if (!reachable[b]) {
      isCold[b] = true;
    } else if (b != 0 && loopDepth[b] == 0 && !reachesLoop[b] &&
               !loops.empty()) {
      // Only partition exit/epilogue blocks if the function actually has loops
      // OR if b is a small early-return tail.
      isCold[b] = true;
    }
  }

  // Even in loop-free functions, detect early-return tails guarded by a branch
  // whose other path continues to larger work (e.g. `if (keep == 0) return;`).
  if (loops.empty()) {
    for (int b = 1; b < numBlocks; ++b) {
      if (!reachable[b]) continue;
      if (blocks[b].term == TermKind::End && blocks[b].insns.size() <= 4) {
        // Check if any predecessor is a conditional branch whose other
        // successor does NOT immediately END.
        bool isEarlyExit = false;
        for (int p : blocks[b].preds) {
          if (blocks[p].term == TermKind::Cond) {
            int other = (blocks[p].taken == b) ? blocks[p].fall : blocks[p].taken;
            if (other >= 0 && other != b && blocks[other].term != TermKind::End) {
              isEarlyExit = true;
              break;
            }
          }
        }
        if (isEarlyExit) isCold[b] = true;
      }
    }
  }

  // (c) Cold rare single-constant-equality side-branches inside a loop
  //     (e.g., `if (layer == 14) { ... }`).
  if (opts.sinkColdLoopBranches) {
    for (int p : rpoOrder) {
      if (loopDepth[p] == 0 || blocks[p].term != TermKind::Cond) continue;
      if (blocks[p].taken < 0 || blocks[p].fall < 0 ||
          blocks[p].taken == blocks[p].fall)
        continue;
      int cmpIdx = findCondProducerInBlock(blocks[p]);
      if (cmpIdx < 0) continue;
      const auto& cmp = blocks[p].insns[cmpIdx];
      if (cmp.opcode != "CMPI" || cmp.args.size() < 3) continue;
      int64_t imm = cmp.args[1].value;
      int cond = static_cast<int>(cmp.args[2].value);
      if (cond != 0 && cond != 1) continue;
      // Only treat equality to a non-boolean constant (imm != 0 && imm != 1)
      // as a rare 1-in-N special case inside a loop.
      if (imm == 0 || imm == 1) continue;

      int eqSucc = (cond == 0) ? blocks[p].taken : blocks[p].fall;
      int neSucc = (cond == 0) ? blocks[p].fall : blocks[p].taken;
      int lpIdx = innermostLoop[p];
      if (lpIdx < 0) continue;
      if (eqSucc == loops[lpIdx].header || eqSucc == p) continue;
      if (!loops[lpIdx].blockSet.count(eqSucc)) continue;
      if (loopDepth[eqSucc] > loopDepth[p]) continue; // contains inner loop

      // Collect single-entry region strictly dominated by eqSucc (excluding neSucc)
      // that does not contain any loop header or inner loop.
      if (!dominates(p, eqSucc) || blocks[eqSucc].preds.size() != 1) continue;
      std::vector<int> region;
      std::unordered_set<int> regSet;
      std::queue<int> q;
      regSet.insert(eqSucc);
      q.push(eqSucc);
      bool ok = true;
      while (!q.empty() && ok) {
        int u = q.front();
        q.pop();
        region.push_back(u);
        if (headerToLoop[u] >= 0 || loopDepth[u] > loopDepth[p]) {
          ok = false;
          break;
        }
        for (int s : blocks[u].succs) {
          if (s == neSucc) continue; // rejoins hot path
          if (!loops[lpIdx].blockSet.count(s)) continue; // exits loop
          if (s == loops[lpIdx].header) {
            // Side branch goes directly to backedge without rejoining neSucc;
            // still fine as long as it's strictly dominated by eqSucc.
            continue;
          }
          if (dominates(eqSucc, s)) {
            if (regSet.insert(s).second) q.push(s);
          }
        }
      }
      if (ok && !region.empty()) {
        for (int u : region) {
          isCold[u] = true;
          isColdInLoop[u] = true;
        }
      }
    }
  }

  // Compute hot-loop span BEFORE reordering.
  std::vector<size_t> origBlockStart(numBlocks, 0), origBlockEnd(numBlocks, 0);
  {
    size_t cur = 0;
    for (int b = 0; b < numBlocks; ++b) {
      origBlockStart[b] = cur;
      cur = advanceBlockPc(cur, blocks[b].insns);
      origBlockEnd[b] = cur;
    }
    stats.totalBytesBefore = cur;
    size_t spanSum = 0;
    for (const auto& lp : loops) {
      if (lp.parent != -1) continue; // measure top-level loops to avoid double-counting
      size_t lo = std::numeric_limits<size_t>::max();
      size_t hi = 0;
      for (int b : lp.blocks) {
        if (isCold[b]) continue;
        lo = std::min(lo, origBlockStart[b]);
        hi = std::max(hi, origBlockEnd[b]);
      }
      if (hi > lo) spanSum += (hi - lo);
    }
    stats.hotSpanBeforeBytes = spanSum;
  }

  // 7. Compute new block ordering:
  //    - Block 0 first
  //    - Every hot loop laid out as a single contiguous region starting at its header
  //    - Inner loops laid out contiguously inside their parent loop
  //    - Within each region, preserve original ascending block order (and
  //      fallthrough chains) so we never churn hot fallthroughs or insert
  //      unnecessary JUMPIs, while removing every cold block splitting a loop!
  //    - Cold blocks sunk to the function tail
  std::vector<int> order;
  order.reserve(numBlocks);
  std::vector<bool> placed(numBlocks, false);

  auto findDirectChildLoop = [&](int parentLoop, int blk) -> int {
    int li = innermostLoop[blk];
    if (li < 0 || li == parentLoop) return -1;
    while (li >= 0 && loops[li].parent != parentLoop) li = loops[li].parent;
    return li;
  };

  std::function<void(int)> placeLoop = [&](int li) {
    const auto& lp = loops[li];
    if (placed[lp.header]) return;

    // Collect hot blocks of this loop in original ascending order, with
    // lp.header first to guarantee the loop starts cleanly at its header.
    std::vector<int> hotInLoop;
    hotInLoop.reserve(lp.blocks.size());
    hotInLoop.push_back(lp.header);
    for (int b : lp.blocks) { // lp.blocks is already sorted ascending!
      if (b != lp.header && !isCold[b]) hotInLoop.push_back(b);
    }

    for (int b : hotInLoop) {
      if (placed[b]) continue;
      int childLi = findDirectChildLoop(li, b);
      if (childLi >= 0) {
        if (loops[childLi].header == b) {
          placeLoop(childLi);
        } else if (!placed[loops[childLi].header]) {
          // Defer non-header blocks of a child loop until its header is placed.
          continue;
        } else {
          placed[b] = true;
          order.push_back(b);
        }
      } else {
        placed[b] = true;
        order.push_back(b);
      }
    }
    // Any remaining unplaced hot blocks in this loop (e.g. irreducible/reordered).
    for (int b : hotInLoop) {
      if (!placed[b]) {
        int childLi = findDirectChildLoop(li, b);
        if (childLi >= 0 && !placed[loops[childLi].header]) {
          placeLoop(childLi);
        }
        if (!placed[b]) {
          placed[b] = true;
          order.push_back(b);
        }
      }
    }
  };

  // Top-level hot placement starting at Block 0 in original ascending order.
  for (int b = 0; b < numBlocks; ++b) {
    if (!reachable[b] || isCold[b] || placed[b]) continue;
    int topLi = findDirectChildLoop(-1, b);
    if (topLi >= 0) {
      if (loops[topLi].header == b) {
        placeLoop(topLi);
      } else if (!placed[loops[topLi].header]) {
        continue;
      } else {
        placed[b] = true;
        order.push_back(b);
      }
    } else {
      placed[b] = true;
      order.push_back(b);
    }
  }
  for (int b = 0; b < numBlocks; ++b) {
    if (!reachable[b] || isCold[b] || placed[b]) continue;
    int topLi = findDirectChildLoop(-1, b);
    if (topLi >= 0 && !placed[loops[topLi].header]) placeLoop(topLi);
    if (!placed[b]) {
      placed[b] = true;
      order.push_back(b);
    }
  }

  stats.hotBlocks = static_cast<unsigned>(order.size());

  // Append cold blocks at the function tail:
  // 1) coldInLoop blocks (RPO order, chaining fallthroughs)
  // 2) reachable cold exit/epilogue blocks (RPO order, chaining fallthroughs)
  // 3) unreachable blocks (original order)
  auto placeColdSubset = [&](const std::vector<int>& subset) {
    std::unordered_set<int> subSet(subset.begin(), subset.end());
    for (int seed : subset) {
      int cur = seed;
      while (cur != -1 && !placed[cur]) {
        placed[cur] = true;
        order.push_back(cur);
        int next = -1;
        if (blocks[cur].fall >= 0 && !placed[blocks[cur].fall] &&
            subSet.count(blocks[cur].fall)) {
          next = blocks[cur].fall;
        } else {
          for (int s : blocks[cur].succs) {
            if (!placed[s] && subSet.count(s)) {
              next = s;
              break;
            }
          }
        }
        cur = next;
      }
    }
  };

  std::vector<int> coldLoopList, coldExitList, unreachList;
  for (int b : rpoOrder) {
    if (placed[b]) continue;
    if (isColdInLoop[b]) coldLoopList.push_back(b);
    else if (isCold[b]) coldExitList.push_back(b);
  }
  for (int b = 0; b < numBlocks; ++b) {
    if (!reachable[b] && !placed[b]) unreachList.push_back(b);
  }
  placeColdSubset(coldLoopList);
  placeColdSubset(coldExitList);
  placeColdSubset(unreachList);

  if (static_cast<int>(order.size()) != numBlocks) return stats;
  stats.coldBlocks = stats.totalBlocks - stats.hotBlocks;

  // 8. Rewrite terminators & allocate labels as needed to preserve exact semantics.
  int64_t nextLabelId = maxLabelId + 1;
  auto ensureLabel = [&](int b) -> int64_t {
    if (blocks[b].labels.empty()) {
      blocks[b].labels.push_back(nextLabelId++);
    }
    return blocks[b].labels.front();
  };

  std::vector<std::vector<Instruction>> rewritten(numBlocks);
  for (int pos = 0; pos < numBlocks; ++pos) {
    int b = order[pos];
    int nextB = (pos + 1 < numBlocks) ? order[pos + 1] : -1;
    auto insns = blocks[b].insns;

    switch (blocks[b].term) {
      case TermKind::End:
        break;
      case TermKind::Fallthrough: {
        int F = blocks[b].fall;
        if (F >= 0 && F != nextB) {
          int64_t lbl = ensureLabel(F);
          insns.push_back({"JUMPI", {Operand(lbl)}, 0, -1, true});
          stats.insertedJumps++;
        }
        break;
      }
      case TermKind::Uncond: {
        int T = blocks[b].taken;
        if (T == nextB) {
          // Redundant jump to immediately following block: delete it!
          insns.pop_back();
          stats.eliminatedJumps++;
        } else {
          // Ensure target label is preserved.
          insns.back().args[0] = Operand(ensureLabel(T));
        }
        break;
      }
      case TermKind::Cond: {
        int T = blocks[b].taken;
        int F = blocks[b].fall;
        if (F == nextB) {
          // Fallthrough already matches!
          if (T == nextB) {
            // Both taken and fallthrough go to nextB; JUMPCI is a no-op.
            insns.pop_back();
            stats.eliminatedJumps++;
          } else {
            insns.back().args[0] = Operand(ensureLabel(T));
          }
        } else if (T == nextB && F >= 0) {
          // Taken target is immediately next: try inverting CMPI/CMP + JUMPCI
          // so the hot taken path becomes a zero-overhead fallthrough!
          bool inverted = false;
          if (opts.invertCondBranches) {
            int cmpIdx = findCondProducerInBlock(blocks[b]);
            if (cmpIdx >= 0 && !isCondLiveIn(T, blocks) &&
                !isCondLiveIn(F, blocks)) {
              auto& cmp = insns[cmpIdx];
              if (cmp.opcode == "CMPI" && cmp.args.size() >= 3) {
                int inv = invertCmpiCond(static_cast<int>(cmp.args[2].value));
                if (inv >= 0) {
                  cmp.args[2] = Operand(inv);
                  insns.back().args[0] = Operand(ensureLabel(F));
                  inverted = true;
                  stats.invertedBranches++;
                }
              } else if (cmp.opcode == "CMP" && cmp.args.size() >= 4) {
                int64_t ty = cmp.args[3].value;
                int inv = (ty == 0 || ty == 1)
                              ? invertIntCmpCond(static_cast<int>(cmp.args[2].value))
                              : -1;
                if (inv >= 0) {
                  cmp.args[2] = Operand(inv);
                  insns.back().args[0] = Operand(ensureLabel(F));
                  inverted = true;
                  stats.invertedBranches++;
                }
              }
            }
          }
          if (!inverted) {
            insns.back().args[0] = Operand(ensureLabel(T));
            int64_t lblF = ensureLabel(F);
            insns.push_back({"JUMPI", {Operand(lblF)}, 0, -1, true});
            stats.insertedJumps++;
          }
        } else {
          // Neither T nor F is nextB.
          insns.back().args[0] = Operand(ensureLabel(T));
          if (F >= 0) {
            int64_t lblF = ensureLabel(F);
            insns.push_back({"JUMPI", {Operand(lblF)}, 0, -1, true});
            stats.insertedJumps++;
          }
        }
        break;
      }
    }
    rewritten[b] = std::move(insns);
  }

  // 9. Emit reordered instruction stream with optional 64-byte ICache alignment
  //    for hot loop headers (NOP padding placed BEFORE the loop header LABEL).
  std::vector<Instruction> newBody;
  newBody.reserve(body.size() + 64);
  std::vector<size_t> newBlockStart(numBlocks, 0), newBlockEnd(numBlocks, 0);
  size_t curPc = 0;

  bool doAlign = opts.alignHotLoopHeaders &&
                 (stats.totalBytesBefore <= opts.alignMaxCodeBytes);
  for (int pos = 0; pos < numBlocks; ++pos) {
    int b = order[pos];
    bool isHotHeader =
        (headerToLoop[b] >= 0) && !isCold[b] && (pos > 0);
    if (doAlign && isHotHeader) {
      size_t rem = curPc % 64;
      if (rem != 0) {
        size_t pad = 64 - rem;
        if (pad <= opts.maxAlignPadBytes && (pad % 4 == 0)) {
          unsigned nops = static_cast<unsigned>(pad / 4);
          for (unsigned n = 0; n < nops; ++n) {
            newBody.push_back({"NOP", {}, 0, -1, false});
          }
          curPc += pad;
          stats.alignedHeaders++;
          stats.paddingNops += nops;
        }
      }
    }

    newBlockStart[b] = curPc;
    for (int64_t lid : blocks[b].labels) {
      newBody.push_back({"LABEL", {Operand(lid)}, 0, -1, false});
    }
    for (const auto& ins : rewritten[b]) {
      newBody.push_back(ins);
    }
    curPc = advanceBlockPc(curPc, rewritten[b]);
    newBlockEnd[b] = curPc;
  }

  // 10. Safety check: ensure PC_TABLE and short VF ADDI offsets remain in range.
  if (!checkPcTableAndShortCallsSafe(newBody, fn)) {
    return stats;
  }

  // Compute hot-loop span AFTER reordering.
  stats.totalBytesAfter = curPc;
  {
    size_t spanSum = 0;
    for (const auto& lp : loops) {
      if (lp.parent != -1) continue;
      size_t lo = std::numeric_limits<size_t>::max();
      size_t hi = 0;
      for (int b : lp.blocks) {
        if (isCold[b]) continue;
        lo = std::min(lo, newBlockStart[b]);
        hi = std::max(hi, newBlockEnd[b]);
      }
      if (hi > lo) spanSum += (hi - lo);
    }
    stats.hotSpanAfterBytes = spanSum;
  }

  fn.body = std::move(newBody);
  stats.applied = true;

  if (opts.emitStats || std::getenv("A5_BLOCK_LAYOUT_STATS") != nullptr) {
    std::cerr << "[BlockLayout] blocks=" << stats.totalBlocks
              << " (hot=" << stats.hotBlocks << " cold=" << stats.coldBlocks << ")"
              << " loops=" << stats.loopCount
              << " aligned_hdrs=" << stats.alignedHeaders
              << " pad_nops=" << stats.paddingNops
              << " inv_br=" << stats.invertedBranches
              << " elim_jmp=" << stats.eliminatedJumps
              << " ins_jmp=" << stats.insertedJumps
              << " hot_span=" << stats.hotSpanBeforeBytes << "B->"
              << stats.hotSpanAfterBytes << "B"
              << " total=" << stats.totalBytesBefore << "B->"
              << stats.totalBytesAfter << "B\n";
  }

  return stats;
}

} // namespace a5
