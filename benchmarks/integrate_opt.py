#!/usr/bin/env python3
"""Integrate final suffix matching optimization into branch (clean LF)."""
from pathlib import Path
import re
import subprocess

REPO = Path("/src/ArcticInference")

def git_show(path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"HEAD:{path}"],
        text=True,
    ).replace("\r\n", "\n").replace("\r", "\n")

# --- header ---
h = git_show("csrc/suffix_decoding/suffix_tree.h")
h = h.replace(
    """    struct MatchCursor {
        Node* node = nullptr;
        int idx = 0;
        const int32_t* ref_data = nullptr;
    };

    bool _extend_match(MatchCursor& cursor, int32_t token);

    std::pair<Node*, int> _match_context(std::span<const int32_t> context);

    // Match all suffixes of context ending at the last token in one forward
    // scan. Result[i] holds the match for suffix length i + 1, or {nullptr, -1}
    // if that suffix is not present in the tree.
    std::vector<std::pair<Node*, int>> _match_all_suffixes(
        std::span<const int32_t> context);""",
    """    std::pair<Node*, int> _match_context(std::span<const int32_t> context);

    std::pair<Node*, int> _match_context_ptr(const int32_t* tokens, int len);""",
)
(REPO / "csrc/suffix_decoding/suffix_tree.h").write_text(h, newline="\n")

# --- cc ---
cc = git_show("csrc/suffix_decoding/suffix_tree.cc")
cc = re.sub(
    r"Draft SuffixTree::speculate\([\s\S]*?\n    return best_draft;\n\}",
    """Draft SuffixTree::speculate(std::span<const int32_t> context,
                            int max_spec_tokens,
                            float max_spec_factor,
                            float max_spec_offset,
                            float min_token_prob,
                            bool use_tree_spec) {
    Draft best_draft;
    const int n = static_cast<int>(context.size());
    if (n <= 1) {
        return best_draft;
    }

    const int max_try = std::min(n - 1, _max_depth);
    const int32_t* ctx = context.data();

    for (int match_len = 1; match_len <= max_try; ++match_len) {
        auto [node, idx] = _match_context_ptr(ctx + n - match_len, match_len);
        if (node == nullptr) {
            break;
        }
        int max_tokens = std::min(max_spec_tokens,
                                  static_cast<int>(match_len * max_spec_factor
                                                   + max_spec_offset + 1e-6));
        max_tokens = std::max(max_tokens, 0);
        Draft draft;
        if (use_tree_spec) {
            draft = _speculate_tree(node, idx, max_tokens, min_token_prob);
        } else {
            draft = _speculate_path(node, idx, max_tokens, min_token_prob);
        }
        if (draft.score >= best_draft.score) {
            best_draft = std::move(draft);
            best_draft.match_len = match_len;
        }
    }
    return best_draft;
}""",
    cc,
    count=1,
)
cc = re.sub(
    r"bool SuffixTree::_extend_match\([\s\S]*?\n\}\n\n"
    r"std::pair<Node\*, int> SuffixTree::_match_context\([\s\S]*?\n\}\n\n"
    r"std::vector<std::pair<Node\*, int>> SuffixTree::_match_all_suffixes\([\s\S]*?\n\}\n",
    """std::pair<Node*, int> SuffixTree::_match_context_ptr(const int32_t* tokens,
                                                      int len) {
    Node* node = _root.get();
    int idx = 0;
    const int32_t* ref_data = nullptr;
    for (int i = 0; i < len; ++i) {
        const int32_t token = tokens[i];
        if (idx >= node->length) {
            auto it = node->children.find(token);
            if (it == node->children.end()) {
                return {nullptr, -1};
            }
            node = it->second.get();
            ref_data = _seqs[node->ref_seq].data() + node->ref_idx;
            idx = 0;
        }
        if (ref_data[idx] != token) {
            return {nullptr, -1};
        }
        idx++;
    }
    return {node, idx};
}

std::pair<Node*, int> SuffixTree::_match_context(
        std::span<const int32_t> context) {
    return _match_context_ptr(context.data(),
                              static_cast<int>(context.size()));
}
""",
    cc,
    count=1,
)
(REPO / "csrc/suffix_decoding/suffix_tree.cc").write_text(cc, newline="\n")
print("integrated cleanly")
