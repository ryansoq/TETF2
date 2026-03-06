# TETF2 — Tiny Embedded Training Framework v2

> 從零手刻的深度學習訓練框架。現代 C++17，中文註解，記憶體安全。
>
> 老靈魂，AI 新傳承。

**Authors: Ryan & Nami** ✨

---

## 快速開始

```bash
git clone https://github.com/ryansoq/TETF2.git
cd TETF2
make test      # 跑 24 個測試（含 ASan 記憶體檢查）
```

```cpp
#include "tetf/tetf.hpp"
using namespace tetf;

// 建立一層 FC: y = relu(x @ W + b)
auto x = Tensor::from_data({1, 4}, input);
auto W = Tensor::randn({4, 10});        // 自動 Xavier 初始化
auto b = Tensor::zeros({1, 10});

auto z = matmul(x, W);                  // 矩陣乘法
auto h = add_bias(z, b);                // 加偏置
auto y = h->relu();                     // 激活

auto loss = cross_entropy(y->reshape({10}), target);
loss->backward();                        // 自動反向傳播！

W->sgd_step(0.01);                      // 更新權重
```

---

## 從 TETF v1 到 v2

| | TETF v1 (2019) | TETF2 (2026) |
|--|----------------|--------------|
| 建圖 | 手動 `AddLayer` | 自動 define-by-run |
| 記憶體 | 裸 `new` | `shared_ptr`，零 leak |
| 資料結構 | `vector<node>` | `vector<float>`，cache 友善 |
| Backward | node 遞迴 | tensor 矩陣公式 |
| 註解 | 英文 | 中文數學推導 |
| 測試 | 手動 | TCR 自動化 |
| 視覺化 | ❌ | Graphviz ✅ |

核心數學沒變 — add 的梯度是 1，matmul 的反向是轉置相乘，鏈式法則串起一切。

---

## 支援的 Op

| Op | forward | backward |
|----|---------|----------|
| **Add** | c = a + b | ∂L/∂a = ∂L/∂c |
| **Sub** | c = a - b | ∂L/∂a = ∂L/∂c, ∂L/∂b = -∂L/∂c |
| **Mul** | c = a ⊙ b | ∂L/∂a = b⊙∂L/∂c |
| **Matmul** | C = A×B | ∂L/∂A = ∂L/∂C × Bᵀ, ∂L/∂B = Aᵀ × ∂L/∂C |
| **ReLU** | max(0, x) | x>0 ? 1 : 0 |
| **Sigmoid** | σ(x) | σ(x)(1-σ(x)) |
| **CrossEntropy** | -Σ yᵢ log(softmax(xᵢ)) | softmax(x) - y |
| **MSE** | Σ(ŷ-y)²/n | 2(ŷ-y)/n |
| **Reshape** | 改 shape | 梯度直傳 |
| **BiasAdd** | A + broadcast(b) | ∂L/∂b = Σ_rows ∂L/∂C |

---

## 開發方式：TCR

```bash
# Test && Commit || Revert
./tcr.sh "commit message"
```

測試通過 → 自動 commit。失敗 → 砍掉重來。每個 commit 都是綠的。

---

## 專案歷史

- **2019** — Ryan 開始手刻 TETF，純 C++，從矩陣乘法的偏微分開始
- **2026** — Ryan & Nami 用 TCR 開發 TETF2，現代 C++17 重寫
- 六年的差距，核心數學不變，工具和方法論進化了

---

## License

MIT
