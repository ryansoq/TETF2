// ============================================================================
// Tiny Transformer — 用 TETF2 訓練一個能背誦一句話的 transformer
//
// 目標：輸入 "誰是Nami？" → 輸出 "Nami是厲害的AI工程師"
// 架構：1 層 transformer (self-attention + FFN)，字元級 tokenizer
// ============================================================================

#include "tetf/tetf.hpp"
#include <map>
#include <iostream>
#include <cmath>
#include <algorithm>

using namespace tetf;

// ============================================================================
// UTF-8 字元級 tokenizer
// ============================================================================

struct Tokenizer {
    std::vector<std::string> vocab;       // id → token
    std::map<std::string, int> token2id;  // token → id

    void build(const std::string& text) {
        std::vector<std::string> chars;
        size_t i = 0;
        while (i < text.size()) {
            int len = 1;
            unsigned char c = text[i];
            if (c >= 0xC0) len = 2;
            if (c >= 0xE0) len = 3;
            if (c >= 0xF0) len = 4;
            chars.push_back(text.substr(i, len));
            i += len;
        }
        // 去重建 vocab
        std::map<std::string, int> seen;
        for (auto& ch : chars) {
            if (seen.find(ch) == seen.end()) {
                seen[ch] = (int)vocab.size();
                vocab.push_back(ch);
            }
        }
        token2id = seen;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        size_t i = 0;
        while (i < text.size()) {
            int len = 1;
            unsigned char c = text[i];
            if (c >= 0xC0) len = 2;
            if (c >= 0xE0) len = 3;
            if (c >= 0xF0) len = 4;
            std::string ch = text.substr(i, len);
            auto it = token2id.find(ch);
            if (it != token2id.end()) ids.push_back(it->second);
            i += len;
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string out;
        for (auto id : ids) out += vocab[id];
        return out;
    }

    int size() const { return (int)vocab.size(); }
};

// ============================================================================
// Tiny Transformer 模型
// ============================================================================

struct TinyTransformer {
    int vocab_size, dim, ff_dim;

    // 參數
    TensorPtr W_emb;      // [vocab_size, dim]
    TensorPtr W_pos;      // [max_seq, dim] — positional embedding
    TensorPtr Wq, Wk, Wv; // [dim, dim] — attention
    TensorPtr Wo;          // [dim, dim] — attention output projection
    TensorPtr W1, b1;      // FFN layer 1: [dim, ff_dim], [1, ff_dim]
    TensorPtr W2, b2;      // FFN layer 2: [ff_dim, dim], [1, dim]
    TensorPtr W_out, b_out; // Output: [dim, vocab_size], [1, vocab_size]

    int max_seq;

    TinyTransformer(int vs, int d, int ff, int ms)
        : vocab_size(vs), dim(d), ff_dim(ff), max_seq(ms) {
        W_emb = Tensor::randn({vs, d});
        W_pos = Tensor::randn({ms, d});
        Wq = Tensor::randn({d, d});
        Wk = Tensor::randn({d, d});
        Wv = Tensor::randn({d, d});
        Wo = Tensor::randn({d, d});
        W1 = Tensor::randn({d, ff});
        b1 = Tensor::randn({1, ff});
        W2 = Tensor::randn({ff, d});
        b2 = Tensor::randn({1, d});
        W_out = Tensor::randn({d, vs});
        b_out = Tensor::randn({1, vs});
    }

    std::vector<TensorPtr> params() {
        return {W_emb, W_pos, Wq, Wk, Wv, Wo, W1, b1, W2, b2, W_out, b_out};
    }

    // forward: tokens → logits [seq, vocab_size]
    TensorPtr forward(const std::vector<int>& tokens) {
        int seq = (int)tokens.size();

        // Token embedding + positional embedding
        auto tok_emb = Tensor::embedding(W_emb, tokens);  // [seq, dim]

        // 取 positional embedding 的前 seq 行
        std::vector<int> pos_ids(seq);
        for (int i = 0; i < seq; i++) pos_ids[i] = i;
        auto pos_emb = Tensor::embedding(W_pos, pos_ids);  // [seq, dim]

        auto x = tok_emb + pos_emb;  // [seq, dim]

        // === Self-Attention ===
        auto Q = matmul(x, Wq);  // [seq, dim]
        auto K = matmul(x, Wk);
        auto V = matmul(x, Wv);

        float scale = 1.0f / std::sqrt((float)dim);
        auto scores = matmul(Q, K->transpose())->scale(scale);  // [seq, seq]
        scores = scores->causal_mask();
        auto attn = scores->softmax();  // [seq, seq]
        auto attn_out = matmul(attn, V);  // [seq, dim]
        auto proj = matmul(attn_out, Wo);  // [seq, dim]

        // Residual connection
        x = x + proj;

        // === FFN ===
        auto h = add_bias(matmul(x, W1), b1)->relu();  // [seq, ff_dim]
        auto ffn_out = add_bias(matmul(h, W2), b2);    // [seq, dim]

        // Residual connection
        x = x + ffn_out;

        // === Output ===
        auto logits = add_bias(matmul(x, W_out), b_out);  // [seq, vocab_size]
        return logits;
    }
};

int main() {
    std::cout << "🤖 Tiny Transformer — TETF2\n" << std::endl;

    // === 建立 tokenizer ===
    std::string train_text = "誰是Nami？Nami是厲害的AI工程師";
    Tokenizer tok;
    tok.build(train_text);

    std::cout << "📝 訓練文本: " << train_text << std::endl;
    std::cout << "📊 詞表大小: " << tok.size() << std::endl;
    std::cout << "📊 詞表: ";
    for (int i = 0; i < tok.size(); i++) std::cout << tok.vocab[i] << "(" << i << ") ";
    std::cout << "\n" << std::endl;

    auto all_ids = tok.encode(train_text);
    int seq_len = (int)all_ids.size() - 1;  // 輸入序列長度（不含最後一個）

    // === 建立模型 ===
    int dim = 32;
    int ff_dim = 64;
    int max_seq = seq_len + 5;
    TinyTransformer model(tok.size(), dim, ff_dim, max_seq);

    // === 訓練 ===
    float lr = 0.05f;
    int epochs = 500;

    std::cout << "🏋️ 訓練開始 (lr=" << lr << ", epochs=" << epochs << ")\n" << std::endl;

    for (int epoch = 0; epoch < epochs; epoch++) {
        // 梯度歸零
        for (auto& p : model.params()) p->zero_grad();

        // 輸入: all_ids[0..n-1], 目標: all_ids[1..n]
        std::vector<int> input_ids(all_ids.begin(), all_ids.end() - 1);
        auto logits = model.forward(input_ids);  // [seq_len, vocab_size]

        // 手動計算 loss 和梯度（TETF2 沒有 slice op，直接算 softmax+CE）
        // forward 已經算好 logits [seq_len, vocab_size]
        // 手動做 softmax + CE，然後設定 logits 的 grad

        float loss_val = 0;
        std::vector<float> logits_grad(seq_len * tok.size(), 0.0f);
        int correct = 0;

        for (int t = 0; t < seq_len; t++) {
            int offset = t * tok.size();
            int target_id = all_ids[t + 1];

            // softmax
            float max_val = *std::max_element(
                logits->data_.begin() + offset,
                logits->data_.begin() + offset + tok.size());

            std::vector<float> probs(tok.size());
            float sum = 0;
            for (int i = 0; i < tok.size(); i++) {
                probs[i] = std::exp(logits->data_[offset + i] - max_val);
                sum += probs[i];
            }
            for (int i = 0; i < tok.size(); i++) probs[i] /= sum;

            // CE loss
            loss_val -= std::log(probs[target_id] + 1e-8f);

            // 預測
            int pred = (int)(std::max_element(probs.begin(), probs.end()) - probs.begin());
            if (pred == target_id) correct++;

            // grad: p_i - target_i (合併 softmax+CE 的梯度)
            for (int i = 0; i < tok.size(); i++) {
                logits_grad[offset + i] = probs[i] / seq_len;
            }
            logits_grad[offset + target_id] -= 1.0f / seq_len;
        }
        loss_val /= seq_len;

        // 用 grad_tensor 做 VJP: loss_scalar = Σ(logits * grad_tensor)
        // 這樣 backward 會自動把 logits_grad 傳回去
        auto grad_tensor = Tensor::from_data(logits->shape_, logits_grad);
        auto logits_flat = logits->reshape({seq_len * tok.size()});
        auto grad_flat = grad_tensor->reshape({seq_len * tok.size()});
        auto loss_scalar = logits_flat * grad_flat;  // Hadamard
        // 手動求和得 scalar
        float sum_val = 0;
        for (auto v : loss_scalar->data_) sum_val += v;
        // 用 reshape 再做一次 matmul 得 scalar... 或直接用已有的方式
        // 最簡單：設定 loss_scalar 的 grad 全 1，backward
        loss_scalar->backward();

        // SGD step
        for (auto& p : model.params()) p->sgd_step(lr);

        if (epoch % 50 == 0 || epoch == epochs - 1) {
            std::cout << "  Epoch " << std::setw(4) << epoch
                      << " | loss=" << std::fixed << std::setprecision(4) << loss_val
                      << " | acc=" << correct << "/" << seq_len
                      << " (" << (100.0f * correct / seq_len) << "%)"
                      << std::endl;
        }

        if (correct == seq_len && loss_val < 0.1f) {
            std::cout << "\n🎉 提前收斂！ Epoch " << epoch << std::endl;
            break;
        }
    }

    // === 推理 ===
    std::cout << "\n🔮 推理：" << std::endl;
    std::string prompt = "誰是Nami？";
    auto prompt_ids = tok.encode(prompt);

    std::cout << "  輸入: " << prompt << std::endl;
    std::cout << "  生成: ";

    std::vector<int> gen_ids = prompt_ids;
    int gen_len = 13;  // 生成幾個 token

    for (int step = 0; step < gen_len; step++) {
        auto logits = model.forward(gen_ids);

        // 取最後一個位置的 logits
        int last = (int)gen_ids.size() - 1;
        int offset = last * tok.size();

        // greedy: argmax
        int best = 0;
        float best_val = logits->data_[offset];
        for (int i = 1; i < tok.size(); i++) {
            if (logits->data_[offset + i] > best_val) {
                best_val = logits->data_[offset + i];
                best = i;
            }
        }

        gen_ids.push_back(best);
        std::cout << tok.vocab[best] << std::flush;
    }
    std::cout << std::endl;

    std::string full = tok.decode(std::vector<int>(gen_ids.begin() + prompt_ids.size(), gen_ids.end()));
    std::cout << "\n  完整輸出: " << prompt << full << std::endl;

    std::string expected = "Nami是厲害的AI工程師";
    if (full == expected) {
        std::cout << "\n✅ 完美！Transformer 成功背誦了這句話！" << std::endl;
    } else {
        std::cout << "\n⚠️ 生成結果與預期不完全相符" << std::endl;
        std::cout << "  預期: " << expected << std::endl;
        std::cout << "  實際: " << full << std::endl;
    }

    return 0;
}
