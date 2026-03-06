// ============================================================================
// TETF2 — Tiny Embedded Training Framework v2
// 從零手刻的深度學習訓練框架，現代 C++17，中文註解
//
// Authors: Ryan & Nami
// 老靈魂，AI 新傳承。
//
// 架構：
//   Tensor（值 + 梯度 + shape）
//     ↕ 自動建圖
//   Op（forward + backward）— 每個運算自動記錄到計算圖
//     ↕ backward()
//   拓撲排序 + 鏈式法則 → 所有參數的梯度
//
// 設計原則：
//   - 零裸指標（shared_ptr 管理記憶體）
//   - 值和梯度用連續 vector<float>（CPU cache 友善）
//   - 每個 op 的數學公式寫在註解裡
//   - define-by-run 自動建圖（不用手動 AddLayer）
// ============================================================================

#pragma once

#include <memory>
#include <vector>
#include <functional>
#include <unordered_set>
#include <string>
#include <cmath>
#include <iostream>
#include <sstream>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <random>
#include <cassert>

namespace tetf {

// ============================================================================
// Tensor — 張量（計算圖的節點）
//
// 每個 Tensor 儲存：
//   - data_:  前向值（連續 float 陣列）
//   - grad_:  反向梯度 ∂L/∂self（同樣大小的陣列）
//   - shape_: 維度資訊
//   - prev_:  上游節點（計算圖的邊）
//   - backward_fn_: 反向傳播閉包
//
// 跟 TETF v1 的差異：
//   v1: vector<node>，每個 node 有 val + diff + diffs 邊
//   v2: vector<float> 值和梯度分離，對 cache 友善，速度更快
// ============================================================================

class Tensor : public std::enable_shared_from_this<Tensor> {
public:
    using Ptr = std::shared_ptr<Tensor>;

    std::vector<float> data_;      // 前向值
    std::vector<float> grad_;      // 反向梯度
    std::vector<int> shape_;       // 維度 (e.g., {batch, channel, height, width})
    bool requires_grad_ = false;   // 是否需要計算梯度（權重 = true）

private:
    std::vector<Ptr> prev_;                 // 上游節點
    std::function<void()> backward_fn_;     // 反向傳播閉包
    std::string op_;                        // 運算標籤
    std::string label_;                     // 節點標籤（debug/graphviz 用）

    // 私有建構子 — 強制用工廠函數
    Tensor() = default;

public:
    // ========================================================================
    // 工廠函數
    // ========================================================================

    /// 建立指定 shape 的零張量
    static Ptr zeros(std::vector<int> shape) {
        auto t = Ptr(new Tensor());
        t->shape_ = shape;
        int size = 1;
        for (auto s : shape) size *= s;
        t->data_.resize(size, 0.0f);
        t->grad_.resize(size, 0.0f);
        return t;
    }

    /// 建立指定 shape 的隨機張量（Xavier 初始化，適合權重）
    static Ptr randn(std::vector<int> shape) {
        auto t = zeros(shape);
        t->requires_grad_ = true;

        // Xavier uniform 初始化
        // limit = sqrt(6 / (fan_in + fan_out))
        int fan_in = t->size() / shape[0];
        int fan_out = t->size() / shape.back();
        float limit = std::sqrt(6.0f / (fan_in + fan_out));

        static std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-limit, limit);
        for (auto& v : t->data_) v = dist(gen);

        return t;
    }

    /// 從現有資料建立張量
    static Ptr from_data(std::vector<int> shape, const std::vector<float>& data) {
        auto t = zeros(shape);
        assert(data.size() == t->data_.size());
        t->data_ = data;
        return t;
    }

    /// 建立 scalar 張量
    static Ptr scalar(float val) {
        auto t = zeros({1});
        t->data_[0] = val;
        return t;
    }

    // ========================================================================
    // 基本屬性
    // ========================================================================

    int size() const { return static_cast<int>(data_.size()); }
    int ndim() const { return static_cast<int>(shape_.size()); }

    /// 設定標籤
    Ptr label(const std::string& name) {
        label_ = name;
        return shared_from_this();
    }

    /// 梯度歸零
    void zero_grad() {
        std::fill(grad_.begin(), grad_.end(), 0.0f);
    }

    // ========================================================================
    // 前向運算 — 每個 op 自動建立計算圖
    // ========================================================================

    // ------------------------------------------------------------
    // 元素級加法: C = A + B
    // forward: c_i = a_i + b_i
    // backward: ∂L/∂a_i = ∂L/∂c_i    （加法梯度直傳）
    //           ∂L/∂b_i = ∂L/∂c_i
    // ------------------------------------------------------------
    friend Ptr operator+(const Ptr& a, const Ptr& b) {
        assert(a->size() == b->size() && "add: shape mismatch");
        auto out = zeros(a->shape_);
        out->op_ = "+";
        out->prev_ = {a, b};

        for (int i = 0; i < a->size(); i++)
            out->data_[i] = a->data_[i] + b->data_[i];

        out->backward_fn_ = [a, b, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < a->size(); i++) {
                    a->grad_[i] += out->grad_[i];   // ∂L/∂a = ∂L/∂c
                    b->grad_[i] += out->grad_[i];   // ∂L/∂b = ∂L/∂c
                }
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // 元素級減法: C = A - B
    // forward: c_i = a_i - b_i
    // backward: ∂L/∂a_i = ∂L/∂c_i
    //           ∂L/∂b_i = -∂L/∂c_i
    // ------------------------------------------------------------
    friend Ptr operator-(const Ptr& a, const Ptr& b) {
        assert(a->size() == b->size() && "sub: shape mismatch");
        auto out = zeros(a->shape_);
        out->op_ = "-";
        out->prev_ = {a, b};

        for (int i = 0; i < a->size(); i++)
            out->data_[i] = a->data_[i] - b->data_[i];

        out->backward_fn_ = [a, b, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < a->size(); i++) {
                    a->grad_[i] += out->grad_[i];    // ∂L/∂a = ∂L/∂c
                    b->grad_[i] -= out->grad_[i];    // ∂L/∂b = -∂L/∂c
                }
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // 元素級乘法（Hadamard product）: C = A ⊙ B
    // forward: c_i = a_i × b_i
    // backward: ∂L/∂a_i = b_i × ∂L/∂c_i
    //           ∂L/∂b_i = a_i × ∂L/∂c_i
    // ------------------------------------------------------------
    friend Ptr operator*(const Ptr& a, const Ptr& b) {
        assert(a->size() == b->size() && "mul: shape mismatch");
        auto out = zeros(a->shape_);
        out->op_ = "⊙";
        out->prev_ = {a, b};

        // 快取前向值（backward 時需要）
        std::vector<float> a_data = a->data_;
        std::vector<float> b_data = b->data_;

        for (int i = 0; i < a->size(); i++)
            out->data_[i] = a->data_[i] * b->data_[i];

        out->backward_fn_ = [a, b, a_data, b_data, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < a->size(); i++) {
                    a->grad_[i] += b_data[i] * out->grad_[i];  // ∂(ab)/∂a = b
                    b->grad_[i] += a_data[i] * out->grad_[i];  // ∂(ab)/∂b = a
                }
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // 矩陣乘法: C = A × B
    // A: [M, K], B: [K, N] → C: [M, N]
    //
    // forward: C[i][j] = Σ_k A[i][k] × B[k][j]
    //
    // backward（矩陣微積分的核心！）：
    //   ∂L/∂A = ∂L/∂C × Bᵀ     （[M,N] × [N,K] = [M,K]）
    //   ∂L/∂B = Aᵀ × ∂L/∂C     （[K,M] × [M,N] = [K,N]）
    //
    // 這是深度學習最重要的 op — FC layer 的核心
    // ------------------------------------------------------------
    static Ptr matmul(const Ptr& a, const Ptr& b) {
        assert(a->ndim() == 2 && b->ndim() == 2 && "matmul: need 2D tensors");
        int M = a->shape_[0], K = a->shape_[1];
        int K2 = b->shape_[0], N = b->shape_[1];
        assert(K == K2 && "matmul: inner dims mismatch");

        auto out = zeros({M, N});
        out->op_ = "matmul";
        out->prev_ = {a, b};

        // forward: C[i][j] = Σ_k A[i][k] * B[k][j]
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                for (int k = 0; k < K; k++)
                    out->data_[i * N + j] += a->data_[i * K + k] * b->data_[k * N + j];

        std::vector<float> a_data = a->data_;
        std::vector<float> b_data = b->data_;

        out->backward_fn_ = [a, b, a_data, b_data, M, K, N, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                // ∂L/∂A = ∂L/∂C × Bᵀ
                for (int i = 0; i < M; i++)
                    for (int k = 0; k < K; k++)
                        for (int j = 0; j < N; j++)
                            a->grad_[i * K + k] += out->grad_[i * N + j] * b_data[k * N + j];

                // ∂L/∂B = Aᵀ × ∂L/∂C
                for (int k = 0; k < K; k++)
                    for (int j = 0; j < N; j++)
                        for (int i = 0; i < M; i++)
                            b->grad_[k * N + j] += a_data[i * K + k] * out->grad_[i * N + j];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // ReLU 激活函數
    // forward: y_i = max(0, x_i)
    // backward: ∂L/∂x_i = (x_i > 0) ? ∂L/∂y_i : 0
    // ------------------------------------------------------------
    Ptr relu() {
        auto self = shared_from_this();
        auto out = zeros(shape_);
        out->op_ = "relu";
        out->prev_ = {self};

        for (int i = 0; i < size(); i++)
            out->data_[i] = data_[i] > 0 ? data_[i] : 0.0f;

        std::vector<float> self_data = data_;
        out->backward_fn_ = [self, self_data, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < self->size(); i++)
                    self->grad_[i] += (self_data[i] > 0 ? 1.0f : 0.0f) * out->grad_[i];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Sigmoid 激活函數
    // forward: y_i = 1 / (1 + e^(-x_i))
    // backward: ∂L/∂x_i = y_i × (1 - y_i) × ∂L/∂y_i
    // ------------------------------------------------------------
    Ptr sigmoid() {
        auto self = shared_from_this();
        auto out = zeros(shape_);
        out->op_ = "sigmoid";
        out->prev_ = {self};

        for (int i = 0; i < size(); i++)
            out->data_[i] = 1.0f / (1.0f + std::exp(-data_[i]));

        std::vector<float> out_data = out->data_;
        out->backward_fn_ = [self, out_data, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < self->size(); i++)
                    // ∂σ/∂x = σ(x)(1 - σ(x))
                    self->grad_[i] += out_data[i] * (1.0f - out_data[i]) * out->grad_[i];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Softmax + Cross-Entropy Loss（合併計算，數值穩定）
    // 
    // forward:
    //   softmax: p_i = e^(x_i - max(x)) / Σ e^(x_j - max(x))
    //   loss = -Σ target_i × log(p_i)
    //
    // backward（合併後超簡潔！）：
    //   ∂L/∂x_i = p_i - target_i
    //
    // 這是分類問題的標準 loss function
    // ------------------------------------------------------------
    static Ptr cross_entropy(const Ptr& logits, const Ptr& target) {
        assert(logits->size() == target->size());
        int n = logits->size();

        // Softmax（減去 max 防溢位）
        float max_val = *std::max_element(logits->data_.begin(), logits->data_.end());
        std::vector<float> probs(n);
        float sum = 0;
        for (int i = 0; i < n; i++) {
            probs[i] = std::exp(logits->data_[i] - max_val);
            sum += probs[i];
        }
        for (int i = 0; i < n; i++) probs[i] /= sum;

        // Cross-entropy loss
        float loss = 0;
        for (int i = 0; i < n; i++)
            loss -= target->data_[i] * std::log(probs[i] + 1e-8f);

        auto out = scalar(loss);
        out->op_ = "ce_loss";
        out->prev_ = {logits};

        out->backward_fn_ = [logits, probs, target, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                // ∂L/∂x_i = p_i - target_i（超簡潔！）
                for (int i = 0; i < logits->size(); i++)
                    logits->grad_[i] += (probs[i] - target->data_[i]) * out->grad_[0];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // MSE Loss: L = (1/n) Σ (pred_i - target_i)²
    // backward: ∂L/∂pred_i = 2(pred_i - target_i) / n
    // ------------------------------------------------------------
    static Ptr mse_loss(const Ptr& pred, const Ptr& target) {
        assert(pred->size() == target->size());
        int n = pred->size();

        float loss = 0;
        std::vector<float> diff(n);
        for (int i = 0; i < n; i++) {
            diff[i] = pred->data_[i] - target->data_[i];
            loss += diff[i] * diff[i];
        }
        loss /= n;

        auto out = scalar(loss);
        out->op_ = "mse";
        out->prev_ = {pred};

        out->backward_fn_ = [pred, diff, n, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < pred->size(); i++)
                    pred->grad_[i] += 2.0f * diff[i] / n * out->grad_[0];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Reshape — 改變維度（不改資料）
    // backward: 梯度直傳（shape 不影響梯度）
    // ------------------------------------------------------------
    Ptr reshape(std::vector<int> new_shape) {
        auto self = shared_from_this();
        auto out = zeros(new_shape);
        out->op_ = "reshape";
        out->prev_ = {self};
        out->data_ = data_;  // 共用資料

        out->backward_fn_ = [self, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < self->size(); i++)
                    self->grad_[i] += out->grad_[i];
            }
        };
        return out;
    }

    // ========================================================================
    // Broadcast 加法（bias add）
    // A: [M, N] + B: [1, N] → C: [M, N]
    // backward: ∂L/∂B = Σ_rows ∂L/∂C （沿 batch 維度加總）
    // ========================================================================
    static Ptr add_bias(const Ptr& a, const Ptr& bias) {
        assert(a->ndim() == 2 && bias->ndim() == 2);
        int M = a->shape_[0], N = a->shape_[1];
        assert(bias->shape_[0] == 1 && bias->shape_[1] == N);

        auto out = zeros(a->shape_);
        out->op_ = "+bias";
        out->prev_ = {a, bias};

        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                out->data_[i * N + j] = a->data_[i * N + j] + bias->data_[j];

        out->backward_fn_ = [a, bias, M, N, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++) {
                        a->grad_[i * N + j] += out->grad_[i * N + j];
                        bias->grad_[j] += out->grad_[i * N + j];  // 沿 batch 加總
                    }
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Softmax（獨立版，attention 需要）
    // forward: p_i = e^(x_i - max) / Σ e^(x_j - max)  （每 row 獨立）
    // backward: ∂L/∂x_i = p_i (∂L/∂p_i - Σ_j p_j ∂L/∂p_j)
    // ------------------------------------------------------------
    Ptr softmax() {
        auto self = shared_from_this();
        assert(ndim() == 2 && "softmax: need 2D tensor");
        int M = shape_[0], N = shape_[1];
        auto out = zeros(shape_);
        out->op_ = "softmax";
        out->prev_ = {self};

        for (int i = 0; i < M; i++) {
            float max_val = *std::max_element(data_.begin() + i * N, data_.begin() + (i + 1) * N);
            float sum = 0;
            for (int j = 0; j < N; j++) {
                out->data_[i * N + j] = std::exp(data_[i * N + j] - max_val);
                sum += out->data_[i * N + j];
            }
            for (int j = 0; j < N; j++)
                out->data_[i * N + j] /= sum;
        }

        std::vector<float> out_data = out->data_;
        out->backward_fn_ = [self, out_data, M, N, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < M; i++) {
                    float dot = 0;
                    for (int j = 0; j < N; j++)
                        dot += out_data[i * N + j] * out->grad_[i * N + j];
                    for (int j = 0; j < N; j++)
                        self->grad_[i * N + j] += out_data[i * N + j] * (out->grad_[i * N + j] - dot);
                }
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Embedding lookup
    // weight: [vocab_size, dim], indices → 輸出 [seq_len, dim]
    // backward: 梯度累加回 weight 對應 rows
    // ------------------------------------------------------------
    static Ptr embedding(const Ptr& weight, const std::vector<int>& indices) {
        assert(weight->ndim() == 2);
        int dim = weight->shape_[1];
        int seq_len = static_cast<int>(indices.size());
        auto out = zeros({seq_len, dim});
        out->op_ = "embed";
        out->prev_ = {weight};

        for (int i = 0; i < seq_len; i++)
            for (int j = 0; j < dim; j++)
                out->data_[i * dim + j] = weight->data_[indices[i] * dim + j];

        out->backward_fn_ = [weight, indices, dim, seq_len, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < seq_len; i++)
                    for (int j = 0; j < dim; j++)
                        weight->grad_[indices[i] * dim + j] += out->grad_[i * dim + j];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Transpose — 2D 矩陣轉置
    // [M, N] → [N, M]
    // backward: 轉置回去
    // ------------------------------------------------------------
    Ptr transpose() {
        auto self = shared_from_this();
        assert(ndim() == 2 && "transpose: need 2D tensor");
        int M = shape_[0], N = shape_[1];
        auto out = zeros({N, M});
        out->op_ = "T";
        out->prev_ = {self};

        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++)
                out->data_[j * M + i] = data_[i * N + j];

        out->backward_fn_ = [self, M, N, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++)
                        self->grad_[i * N + j] += out->grad_[j * M + i];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Scalar multiply: element-wise 乘以常數
    // backward: ∂L/∂x = scalar × ∂L/∂out
    // ------------------------------------------------------------
    Ptr scale(float s) {
        auto self = shared_from_this();
        auto out = zeros(shape_);
        out->op_ = "scale";
        out->prev_ = {self};

        for (int i = 0; i < size(); i++)
            out->data_[i] = data_[i] * s;

        out->backward_fn_ = [self, s, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < self->size(); i++)
                    self->grad_[i] += s * out->grad_[i];
            }
        };
        return out;
    }

    // ------------------------------------------------------------
    // Causal mask — 上三角設為 -1e9（未來位置不可看）
    // backward: mask 位置梯度為 0
    // ------------------------------------------------------------
    Ptr causal_mask() {
        auto self = shared_from_this();
        assert(ndim() == 2 && shape_[0] == shape_[1] && "causal_mask: need square 2D");
        int S = shape_[0];
        auto out = zeros(shape_);
        out->op_ = "mask";
        out->prev_ = {self};

        for (int i = 0; i < S; i++)
            for (int j = 0; j < S; j++)
                out->data_[i * S + j] = (j > i) ? -1e9f : data_[i * S + j];

        out->backward_fn_ = [self, S, w = std::weak_ptr<Tensor>(out)] {
            if (auto out = w.lock()) {
                for (int i = 0; i < S; i++)
                    for (int j = 0; j < S; j++)
                        if (j <= i) self->grad_[i * S + j] += out->grad_[i * S + j];
            }
        };
        return out;
    }

    // ========================================================================
    // 反向傳播
    // ========================================================================

    /// 從這個節點出發，計算所有上游節點的梯度
    void backward() {
        std::vector<Ptr> topo;
        std::unordered_set<Tensor*> visited;

        // 拓撲排序（DFS）
        std::function<void(const Ptr&)> build_topo = [&](const Ptr& v) {
            if (visited.count(v.get())) return;
            visited.insert(v.get());
            for (auto& child : v->prev_) build_topo(child);
            topo.push_back(v);
        };

        build_topo(shared_from_this());

        // ∂L/∂L = 1
        std::fill(grad_.begin(), grad_.end(), 1.0f);

        // 逆序走，鏈式法則
        for (auto it = topo.rbegin(); it != topo.rend(); ++it)
            if ((*it)->backward_fn_) (*it)->backward_fn_();
    }

    // ========================================================================
    // SGD 優化器（直接內建，簡單版）
    // w = w - lr × ∂L/∂w
    // ========================================================================
    void sgd_step(float lr) {
        if (!requires_grad_) return;
        for (int i = 0; i < size(); i++)
            data_[i] -= lr * grad_[i];
    }

    // ========================================================================
    // Graphviz 視覺化
    // ========================================================================

    std::string to_dot() const {
        std::ostringstream dot;
        dot << "digraph {\n  rankdir=LR;\n  node [shape=record];\n\n";
        std::unordered_set<const Tensor*> visited;

        std::function<void(const Tensor*)> trace = [&](const Tensor* v) {
            if (visited.count(v)) return;
            visited.insert(v);

            auto uid = reinterpret_cast<uintptr_t>(v);
            std::string shape_str;
            for (size_t i = 0; i < v->shape_.size(); i++) {
                if (i) shape_str += "×";
                shape_str += std::to_string(v->shape_[i]);
            }

            dot << "  \"" << uid << "\" [label=\"{";
            if (!v->label_.empty()) dot << v->label_ << " | ";
            dot << "[" << shape_str << "]";
            if (v->size() == 1) dot << std::fixed << std::setprecision(4) << " = " << v->data_[0];
            dot << "}\"];\n";

            if (!v->op_.empty()) {
                auto op_uid = std::to_string(uid) + "_op";
                dot << "  \"" << op_uid << "\" [label=\"" << v->op_ << "\", shape=circle];\n";
                dot << "  \"" << op_uid << "\" -> \"" << uid << "\";\n";
                for (auto& child : v->prev_) {
                    dot << "  \"" << reinterpret_cast<uintptr_t>(child.get())
                        << "\" -> \"" << op_uid << "\";\n";
                    trace(child.get());
                }
            }
        };

        trace(this);
        dot << "}\n";
        return dot.str();
    }

    void draw_dot(const std::string& filename = "graph") const {
        std::ofstream(filename + ".dot") << to_dot();
        if (system(("dot -Tpng " + filename + ".dot -o " + filename + ".png 2>/dev/null").c_str()) == 0)
            std::cout << "📊 " << filename << ".png" << std::endl;
        if (system(("dot -Tsvg " + filename + ".dot -o " + filename + ".svg 2>/dev/null").c_str()) == 0)
            std::cout << "📊 " << filename << ".svg" << std::endl;
    }

    // ========================================================================
    // Display
    // ========================================================================

    friend std::ostream& operator<<(std::ostream& os, const Tensor& t) {
        os << "Tensor(shape=[";
        for (size_t i = 0; i < t.shape_.size(); i++) {
            if (i) os << ",";
            os << t.shape_[i];
        }
        os << "], size=" << t.size() << ")";
        return os;
    }
};

// ============================================================================
// 便利別名
// ============================================================================
using TensorPtr = Tensor::Ptr;

// matmul 全域函數
inline TensorPtr matmul(const TensorPtr& a, const TensorPtr& b) {
    return Tensor::matmul(a, b);
}

// cross_entropy 全域函數
inline TensorPtr cross_entropy(const TensorPtr& logits, const TensorPtr& target) {
    return Tensor::cross_entropy(logits, target);
}

// mse_loss 全域函數
inline TensorPtr mse_loss(const TensorPtr& pred, const TensorPtr& target) {
    return Tensor::mse_loss(pred, target);
}

// add_bias 全域函數
inline TensorPtr add_bias(const TensorPtr& a, const TensorPtr& bias) {
    return Tensor::add_bias(a, bias);
}

// embedding 全域函數
inline TensorPtr embedding(const TensorPtr& weight, const std::vector<int>& indices) {
    return Tensor::embedding(weight, indices);
}

} // namespace tetf
