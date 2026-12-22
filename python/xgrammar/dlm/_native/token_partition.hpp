#pragma once

#include <cstdint>
#include <vector>

// A token's class is its exact set of group memberships. The compiler and
// CUDA packer both consume groups in order and number classes by token ID.
class TokenPartition {
  using Id = std::uint32_t;
  struct Node {
    Id parent, group, child;
  };
  std::vector<Node> nodes{{0, UINT32_MAX, 0}};
  std::vector<Id> owners;

 public:
  explicit TokenPartition(Id vocab) : owners(vocab) {}
  void add(Id token, Id group) {
    const Id previous = owners[token];
    if (nodes[previous].group == group) return;
    Id child = nodes[previous].child;
    if (nodes[child].group != group) {
      child = nodes.size();
      nodes.push_back({previous, group, 0});
      nodes[previous].child = child;
    }
    owners[token] = child;
  }
  template <class Group, class Token>
  void visit(Group member, Token token) const {
    std::vector<Id> ids(nodes.size(), UINT32_MAX);
    Id count = 0;
    for (Id i = 0; i < owners.size(); ++i) {
      Id node = owners[i];
      if (!node) continue;
      Id& id = ids[node];
      if (id == UINT32_MAX) {
        id = count++;
        for (Id j = node; j; j = nodes[j].parent) member(id, nodes[j].group);
      }
      token(id, i);
    }
  }
};
