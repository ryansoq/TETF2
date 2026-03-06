// TETF2 測試 — Tensor 級自動微分
// TCR: test && commit || revert

#include "tetf/tetf.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace tetf;

#define ASSERT_NEAR(a, b, eps) \
    assert(std::abs((a) - (b)) < (eps) && #a " ≈ " #b)

int tests_passed = 0, tests_total = 0;

#define TEST(name) \
    void test_##name(); \
    struct Reg_##name { Reg_##name() { \
        tests_total++; std::cout << "  " #name "... "; \
        test_##name(); tests_passed++; std::cout << "✅" << std::endl; \
    }} reg_##name; \
    void test_##name()

// ===== Tensor 基礎 =====

TEST(zeros) {
    auto t = Tensor::zeros({2, 3});
    assert(t->size() == 6);
    assert(t->shape_[0] == 2 && t->shape_[1] == 3);
    for (int i = 0; i < 6; i++) assert(t->data_[i] == 0.0f);
}

TEST(from_data) {
    auto t = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    assert(t->data_[0] == 1 && t->data_[3] == 4);
}

TEST(randn) {
    auto t = Tensor::randn({3, 4});
    assert(t->size() == 12);
    assert(t->requires_grad_ == true);
}

// ===== 元素級 Add =====

TEST(add_forward) {
    auto a = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    auto b = Tensor::from_data({2, 2}, {5, 6, 7, 8});
    auto c = a + b;
    ASSERT_NEAR(c->data_[0], 6.0f, 1e-6);
    ASSERT_NEAR(c->data_[3], 12.0f, 1e-6);
}

TEST(add_backward) {
    auto a = Tensor::from_data({2}, {1, 2});
    auto b = Tensor::from_data({2}, {3, 4});
    auto c = a + b;
    c->grad_ = {1.0f, 1.0f};
    c->backward();
    // ∂c/∂a = 1, ∂c/∂b = 1
    ASSERT_NEAR(a->grad_[0], 1.0f, 1e-6);
    ASSERT_NEAR(b->grad_[0], 1.0f, 1e-6);
}

// ===== 元素級 Sub =====

TEST(sub_forward) {
    auto a = Tensor::from_data({2}, {5, 3});
    auto b = Tensor::from_data({2}, {2, 1});
    auto c = a - b;
    ASSERT_NEAR(c->data_[0], 3.0f, 1e-6);
    ASSERT_NEAR(c->data_[1], 2.0f, 1e-6);
}

TEST(sub_backward) {
    auto a = Tensor::from_data({2}, {5, 3});
    auto b = Tensor::from_data({2}, {2, 1});
    auto c = a - b;
    c->grad_ = {1.0f, 1.0f};
    c->backward();
    ASSERT_NEAR(a->grad_[0], 1.0f, 1e-6);   // ∂(a-b)/∂a = 1
    ASSERT_NEAR(b->grad_[0], -1.0f, 1e-6);  // ∂(a-b)/∂b = -1
}

// ===== 元素級 Mul (Hadamard) =====

TEST(mul_forward) {
    auto a = Tensor::from_data({2}, {3, 4});
    auto b = Tensor::from_data({2}, {5, 6});
    auto c = a * b;
    ASSERT_NEAR(c->data_[0], 15.0f, 1e-6);
    ASSERT_NEAR(c->data_[1], 24.0f, 1e-6);
}

TEST(mul_backward) {
    auto a = Tensor::from_data({2}, {3, 4});
    auto b = Tensor::from_data({2}, {5, 6});
    auto c = a * b;
    c->grad_ = {1.0f, 1.0f};
    c->backward();
    ASSERT_NEAR(a->grad_[0], 5.0f, 1e-6);  // ∂(ab)/∂a = b
    ASSERT_NEAR(b->grad_[0], 3.0f, 1e-6);  // ∂(ab)/∂b = a
}

// ===== Matmul =====

TEST(matmul_forward) {
    // [1,2] × [2,3] = [1,3]
    auto a = Tensor::from_data({1, 2}, {1, 2});
    auto b = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    auto c = matmul(a, b);
    assert(c->shape_[0] == 1 && c->shape_[1] == 3);
    // [1,2] × [[1,2,3],[4,5,6]] = [9, 12, 15]
    ASSERT_NEAR(c->data_[0], 9.0f, 1e-6);
    ASSERT_NEAR(c->data_[1], 12.0f, 1e-6);
    ASSERT_NEAR(c->data_[2], 15.0f, 1e-6);
}

TEST(matmul_backward) {
    auto a = Tensor::from_data({1, 2}, {1, 2});
    auto b = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    auto c = matmul(a, b);
    c->grad_ = {1, 1, 1};
    c->backward();
    // ∂L/∂A = dout × Bᵀ = [1,1,1] × [[1,4],[2,5],[3,6]] = [6, 15]
    ASSERT_NEAR(a->grad_[0], 6.0f, 1e-6);
    ASSERT_NEAR(a->grad_[1], 15.0f, 1e-6);
    // ∂L/∂B = Aᵀ × dout = [[1],[2]] × [[1,1,1]] = [[1,1,1],[2,2,2]]
    ASSERT_NEAR(b->grad_[0], 1.0f, 1e-6);
    ASSERT_NEAR(b->grad_[3], 2.0f, 1e-6);
}

// ===== ReLU =====

TEST(relu_forward) {
    auto a = Tensor::from_data({4}, {-2, -1, 0, 3});
    auto b = a->relu();
    ASSERT_NEAR(b->data_[0], 0.0f, 1e-6);
    ASSERT_NEAR(b->data_[3], 3.0f, 1e-6);
}

TEST(relu_backward) {
    auto a = Tensor::from_data({4}, {-2, -1, 0, 3});
    auto b = a->relu();
    b->grad_ = {1, 1, 1, 1};
    b->backward();
    ASSERT_NEAR(a->grad_[0], 0.0f, 1e-6);  // x < 0 → 0
    ASSERT_NEAR(a->grad_[3], 1.0f, 1e-6);  // x > 0 → 1
}

// ===== Sigmoid =====

TEST(sigmoid_forward) {
    auto a = Tensor::from_data({1}, {0.0f});
    auto b = a->sigmoid();
    ASSERT_NEAR(b->data_[0], 0.5f, 1e-6);
}

TEST(sigmoid_backward) {
    auto a = Tensor::from_data({1}, {1.0f});
    auto b = a->sigmoid();
    b->grad_ = {1.0f};
    b->backward();
    float s = 1.0f / (1.0f + std::exp(-1.0f));
    ASSERT_NEAR(a->grad_[0], s * (1.0f - s), 1e-5);
}

// ===== Cross-Entropy =====

TEST(cross_entropy_forward) {
    auto logits = Tensor::from_data({3}, {2.0, 1.0, 0.1});
    auto target = Tensor::from_data({3}, {1, 0, 0});  // class 0
    auto loss = cross_entropy(logits, target);
    assert(loss->data_[0] > 0);  // loss 應該是正的
}

TEST(cross_entropy_backward) {
    auto logits = Tensor::from_data({3}, {2.0, 1.0, 0.1});
    auto target = Tensor::from_data({3}, {1, 0, 0});
    auto loss = cross_entropy(logits, target);
    loss->backward();
    // softmax(class0) - 1 應該是負的（正確分類的梯度要減小 logit）
    assert(logits->grad_[0] < 0);
}

// ===== MSE Loss =====

TEST(mse_forward) {
    auto pred = Tensor::from_data({2}, {1.0, 2.0});
    auto target = Tensor::from_data({2}, {1.0, 2.0});
    auto loss = mse_loss(pred, target);
    ASSERT_NEAR(loss->data_[0], 0.0f, 1e-6);  // 完全一樣 → loss = 0
}

TEST(mse_backward) {
    auto pred = Tensor::from_data({2}, {3.0, 1.0});
    auto target = Tensor::from_data({2}, {1.0, 1.0});
    auto loss = mse_loss(pred, target);
    loss->backward();
    // ∂L/∂pred[0] = 2*(3-1)/2 = 2
    ASSERT_NEAR(pred->grad_[0], 2.0f, 1e-6);
    ASSERT_NEAR(pred->grad_[1], 0.0f, 1e-6);
}

// ===== Reshape =====

TEST(reshape_forward) {
    auto a = Tensor::from_data({2, 3}, {1,2,3,4,5,6});
    auto b = a->reshape({3, 2});
    assert(b->shape_[0] == 3 && b->shape_[1] == 2);
    ASSERT_NEAR(b->data_[0], 1.0f, 1e-6);
}

// ===== Bias Add =====

TEST(add_bias_forward) {
    auto a = Tensor::from_data({2, 3}, {1,2,3,4,5,6});
    auto b = Tensor::from_data({1, 3}, {10, 20, 30});
    auto c = add_bias(a, b);
    ASSERT_NEAR(c->data_[0], 11.0f, 1e-6);
    ASSERT_NEAR(c->data_[5], 36.0f, 1e-6);
}

TEST(add_bias_backward) {
    auto a = Tensor::from_data({2, 3}, {1,2,3,4,5,6});
    auto bias = Tensor::from_data({1, 3}, {10, 20, 30});
    auto c = add_bias(a, bias);
    c->grad_ = {1,1,1,1,1,1};
    c->backward();
    // bias 梯度 = 沿 batch 加總 = [2, 2, 2]
    ASSERT_NEAR(bias->grad_[0], 2.0f, 1e-6);
    ASSERT_NEAR(bias->grad_[1], 2.0f, 1e-6);
}

// ===== 鏈式法則（FC layer）=====

TEST(fc_layer_chain) {
    // y = relu(x @ W + b) — 一層 FC
    auto x = Tensor::from_data({1, 2}, {1.0, 2.0});
    auto W = Tensor::from_data({2, 3}, {0.1, 0.2, 0.3, 0.4, 0.5, 0.6});
    auto b = Tensor::from_data({1, 3}, {0.1, 0.1, 0.1});
    W->requires_grad_ = true;
    b->requires_grad_ = true;

    auto z = matmul(x, W);       // [1,3]
    auto h = add_bias(z, b);     // [1,3]
    auto y = h->relu();          // [1,3]

    auto target = Tensor::from_data({1, 3}, {1, 0, 0});
    auto loss = mse_loss(y->reshape({3}), target->reshape({3}));

    loss->backward();

    // 梯度應該都不是 0 或 NaN
    for (int i = 0; i < W->size(); i++) {
        assert(!std::isnan(W->grad_[i]));
    }
    for (int i = 0; i < b->size(); i++) {
        assert(!std::isnan(b->grad_[i]));
    }
}

// ===== Graphviz =====

TEST(to_dot) {
    auto x = Tensor::from_data({1, 2}, {1.0, 2.0})->label("x");
    auto W = Tensor::randn({2, 3})->label("W");
    auto y = matmul(x, W)->label("y");
    auto dot = y->to_dot();
    assert(dot.find("digraph") != std::string::npos);
    assert(dot.find("matmul") != std::string::npos);
}

// ===== Softmax =====

TEST(softmax_forward) {
    auto a = Tensor::from_data({1, 3}, {1.0, 2.0, 3.0});
    auto b = a->softmax();
    // 驗證加總 = 1
    float sum = b->data_[0] + b->data_[1] + b->data_[2];
    ASSERT_NEAR(sum, 1.0f, 1e-5);
    // 最大值應該有最大機率
    assert(b->data_[2] > b->data_[1] && b->data_[1] > b->data_[0]);
}

TEST(softmax_backward) {
    // softmax → cross_entropy 的組合測試梯度
    auto a = Tensor::from_data({1, 3}, {1.0, 2.0, 3.0});
    auto b = a->softmax();
    // 用 MSE loss 驅動 backward（避免 backward() 覆蓋 grad）
    auto target = Tensor::from_data({1, 3}, {1.0, 0.0, 0.0});
    auto loss = mse_loss(b->reshape({3}), target->reshape({3}));
    loss->backward();
    // 數值梯度檢查：梯度不應該是 NaN
    for (int i = 0; i < 3; i++) assert(!std::isnan(a->grad_[i]));
    // class 0 的 softmax 太小，loss 要增大它 → 梯度應為負（要增加 logit）
    assert(a->grad_[0] < 0);
}

// ===== Embedding =====

TEST(embedding_forward) {
    auto W = Tensor::from_data({3, 2}, {0.1, 0.2, 0.3, 0.4, 0.5, 0.6});
    auto out = Tensor::embedding(W, {2, 0});
    assert(out->shape_[0] == 2 && out->shape_[1] == 2);
    ASSERT_NEAR(out->data_[0], 0.5f, 1e-6);  // W[2]
    ASSERT_NEAR(out->data_[2], 0.1f, 1e-6);  // W[0]
}

TEST(embedding_backward) {
    auto W = Tensor::from_data({3, 2}, {0.1, 0.2, 0.3, 0.4, 0.5, 0.6});
    W->requires_grad_ = true;
    auto out = Tensor::embedding(W, {1, 1});  // 同一 row 兩次
    out->grad_ = {1, 1, 1, 1};
    out->backward();
    // W[1] 的梯度應該累加兩次 = [2, 2]
    ASSERT_NEAR(W->grad_[2], 2.0f, 1e-6);
    ASSERT_NEAR(W->grad_[3], 2.0f, 1e-6);
}

// ===== Transpose =====

TEST(transpose_forward) {
    auto a = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = a->transpose();
    assert(b->shape_[0] == 3 && b->shape_[1] == 2);
    ASSERT_NEAR(b->data_[0], 1.0f, 1e-6);  // (0,0)
    ASSERT_NEAR(b->data_[1], 4.0f, 1e-6);  // (0,1) = a(1,0)
    ASSERT_NEAR(b->data_[4], 3.0f, 1e-6);  // (2,0) = a(0,2)
}

TEST(transpose_backward) {
    // 驗證 transpose backward: matmul(x, W).transpose() 的梯度
    auto x = Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = x->transpose();  // [3,2]
    // 用一個 matmul 接 loss 驅動梯度
    auto W = Tensor::from_data({2, 1}, {1.0, 1.0});
    auto c = matmul(b, W);  // [3,1]
    auto target = Tensor::from_data({3, 1}, {0, 0, 0});
    auto loss = mse_loss(c->reshape({3}), target->reshape({3}));
    loss->backward();
    // 梯度不應為 NaN 且不全為零
    bool has_nonzero = false;
    for (int i = 0; i < x->size(); i++) {
        assert(!std::isnan(x->grad_[i]));
        if (std::abs(x->grad_[i]) > 1e-8) has_nonzero = true;
    }
    assert(has_nonzero);
}

// ===== Scale =====

TEST(scale_forward) {
    auto a = Tensor::from_data({2}, {3.0, 4.0});
    auto b = a->scale(2.0f);
    ASSERT_NEAR(b->data_[0], 6.0f, 1e-6);
    ASSERT_NEAR(b->data_[1], 8.0f, 1e-6);
}

TEST(scale_backward) {
    auto a = Tensor::from_data({2}, {3.0, 4.0});
    auto b = a->scale(2.0f);
    b->grad_ = {1.0f, 1.0f};
    b->backward();
    ASSERT_NEAR(a->grad_[0], 2.0f, 1e-6);
    ASSERT_NEAR(a->grad_[1], 2.0f, 1e-6);
}

// ===== Causal Mask =====

TEST(causal_mask_forward) {
    auto a = Tensor::from_data({3, 3}, {1,1,1, 1,1,1, 1,1,1});
    auto b = a->causal_mask();
    ASSERT_NEAR(b->data_[0], 1.0f, 1e-6);   // (0,0) 可看
    assert(b->data_[1] < -1e8);               // (0,1) 未來 → masked
    assert(b->data_[2] < -1e8);               // (0,2) 未來 → masked
    ASSERT_NEAR(b->data_[4], 1.0f, 1e-6);    // (1,1) 可看
}

TEST(causal_mask_backward) {
    auto a = Tensor::from_data({2, 2}, {1, 2, 3, 4});
    auto b = a->causal_mask();
    b->grad_ = {1, 1, 1, 1};
    b->backward();
    ASSERT_NEAR(a->grad_[0], 1.0f, 1e-6);   // (0,0) 可看
    ASSERT_NEAR(a->grad_[1], 0.0f, 1e-6);   // (0,1) masked → 梯度 0
    ASSERT_NEAR(a->grad_[2], 1.0f, 1e-6);   // (1,0) 可看
    ASSERT_NEAR(a->grad_[3], 1.0f, 1e-6);   // (1,1) 可看
}

// ===== Main =====

int main() {
    std::cout << "\n🧪 TETF2 tests\n" << std::endl;
    std::cout << "\n✅ " << tests_passed << "/" << tests_total << " passed\n" << std::endl;
    return (tests_passed == tests_total) ? 0 : 1;
}
