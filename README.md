# TETF2 — Tiny Embedded Training Framework v2

> 從零手刻的 C++17 深度學習訓練框架。  
> Header-only、中文註解、記憶體安全、define-by-run 自動微分。
>
> 老靈魂，AI 新傳承。

**Authors: Ryan & Nami** ✨

---

## 框架架構

```
┌─────────────────────────────────────────────────────────┐
│                    TETF2 架構                            │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─────────────────────────────┐                        │
│  │  Tensor（計算圖的節點）       │                        │
│  │  ┌─────────┐ ┌───────────┐  │                        │
│  │  │ data_   │ │ grad_     │  │ ← 值 + 梯度             │
│  │  │ float[] │ │ float[]   │  │   連續記憶體，cache 友善  │
│  │  └─────────┘ └───────────┘  │                        │
│  │  shape_: [M, N, ...]       │                        │
│  │  prev_:  上游節點           │ ← 計算圖的邊             │
│  │  backward_fn_: 反向閉包     │ ← 每個 op 自帶           │
│  └──────────────┬──────────────┘                        │
│                 │                                       │
│     ┌───────────▼────────────┐                          │
│     │  Op（前向運算）          │                          │
│     │  +  -  ⊙  matmul      │                          │
│     │  relu  sigmoid  softmax│                          │
│     │  embedding  transpose  │                          │
│     │  scale  causal_mask    │                          │
│     │                        │                          │
│     │  每個 op 做兩件事：       │                          │
│     │  1. 計算前向值           │                          │
│     │  2. 註冊 backward_fn_  │ ← define-by-run          │
│     └───────────┬────────────┘                          │
│                 │                                       │
│     ┌───────────▼────────────┐                          │
│     │  backward()            │                          │
│     │  1. 拓撲排序（DFS）      │                          │
│     │  2. 逆序走 + 鏈式法則   │                          │
│     │  3. 每個節點的梯度累加   │                          │
│     └────────────────────────┘                          │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 圖層關係

```
使用者程式碼
    │
    ▼
┌────────┐   ┌────────┐   ┌────────┐
│Tensor x│──▶│  Op +  │──▶│Tensor z│──▶ ...
└────────┘   └────────┘   └────────┘
    │             ▲
    │        ┌────────┐
    └───────▶│Tensor y│
             └────────┘

每個 Op 自動記錄 prev_（邊）和 backward_fn_（梯度函數）
→ 計算圖在前向時自動建立，不需要手動定義
```

---

## 支援的運算

| Op | 名稱 | forward 公式 | backward 公式 |
|----|------|-------------|--------------|
| **`+`** | 元素級加法 | `cᵢ = aᵢ + bᵢ` | `∂L/∂aᵢ = ∂L/∂cᵢ` , `∂L/∂bᵢ = ∂L/∂cᵢ` |
| **`-`** | 元素級減法 | `cᵢ = aᵢ - bᵢ` | `∂L/∂aᵢ = ∂L/∂cᵢ` , `∂L/∂bᵢ = -∂L/∂cᵢ` |
| **`⊙`** | 元素級乘法 | `cᵢ = aᵢ × bᵢ` | `∂L/∂aᵢ = bᵢ × ∂L/∂cᵢ` , `∂L/∂bᵢ = aᵢ × ∂L/∂cᵢ` |
| **`matmul`** | 矩陣乘法 | `C = A × B` | `∂L/∂A = ∂L/∂C × Bᵀ` , `∂L/∂B = Aᵀ × ∂L/∂C` |
| **`relu`** | ReLU 激活 | `yᵢ = max(0, xᵢ)` | `∂L/∂xᵢ = (xᵢ > 0) ? ∂L/∂yᵢ : 0` |
| **`sigmoid`** | Sigmoid 激活 | `yᵢ = 1/(1+e⁻ˣⁱ)` | `∂L/∂xᵢ = yᵢ(1-yᵢ) × ∂L/∂yᵢ` |
| **`softmax`** | Softmax（每 row） | `pᵢ = eˣⁱ / Σeˣʲ` | `∂L/∂xᵢ = pᵢ(∂L/∂pᵢ - Σⱼ pⱼ∂L/∂pⱼ)` |
| **`cross_entropy`** | Softmax + CE Loss | `L = -Σ yᵢ log(softmax(xᵢ))` | `∂L/∂xᵢ = softmax(xᵢ) - yᵢ` |
| **`mse_loss`** | 均方誤差 | `L = Σ(ŷᵢ-yᵢ)²/n` | `∂L/∂ŷᵢ = 2(ŷᵢ-yᵢ)/n` |
| **`reshape`** | 改變維度 | 改 shape，不改資料 | 梯度直傳 |
| **`add_bias`** | Broadcast 加法 | `C[i,j] = A[i,j] + b[j]` | `∂L/∂b[j] = Σᵢ ∂L/∂C[i,j]` |
| **`embedding`** | 嵌入查表 | `out[i] = W[indices[i]]` | 梯度累加回 W 對應 rows |
| **`transpose`** | 矩陣轉置 | `B[j,i] = A[i,j]` | 轉置回去 |
| **`scale`** | 純量乘法 | `yᵢ = s × xᵢ` | `∂L/∂xᵢ = s × ∂L/∂yᵢ` |
| **`causal_mask`** | 因果遮罩 | `上三角設為 -1e9` | mask 位置梯度為 0 |

---

## 正向傳播（Forward）— Define-by-Run

TETF2 用 **define-by-run** 方式建圖 — 每個運算在執行時自動把自己記錄到計算圖裡，不需要事先定義網路結構。

```cpp
#include "tetf/tetf.hpp"
using namespace tetf;

auto x = Tensor::from_data({1, 2}, {3.0f, 4.0f});  // 輸入
auto W = Tensor::randn({2, 3});                      // 權重
auto b = Tensor::zeros({1, 3});                      // 偏置
b->requires_grad_ = true;

auto z = matmul(x, W);       // 矩陣乘法 → 自動建邊 z→{x,W}
auto h = add_bias(z, b);     // 加偏置   → 自動建邊 h→{z,b}
auto y = h->relu();          // 激活     → 自動建邊 y→{h}
//                               ↑
//            此時計算圖已自動建好：y → relu → h → +bias → z → matmul → {x, W}
```

每一步都在做兩件事：
1. **算前向值** — 直接計算結果
2. **記反向函數** — 把 `backward_fn_` 閉包存在輸出節點裡

這就是 PyTorch 的 eager mode 的同款設計。

---

## 反向傳播（Backward）

反向傳播做兩件事：**拓撲排序** + **鏈式法則**。

```
前向計算圖（自動建立的）：

    x ──┐
        ├──▶ matmul ──▶ z ──▶ add_bias ──▶ h ──▶ relu ──▶ y ──▶ loss
    W ──┘                       ▲
                                │
                                b

反向傳播（逆序走）：

    loss ──▶ y ──▶ h ──▶ z ──▶ x
     │        │     │     │
    ∂L/∂loss ∂L/∂y ∂L/∂h ∂L/∂W
     = 1       │     │
              ∂L/∂b  ∂L/∂x
```

### 演算法

```
1. 從 loss 節點出發，DFS 走計算圖
2. 拓撲排序 → 得到計算順序
3. 設定 ∂L/∂loss = 1（起點）
4. 逆序走拓撲排序：
     對每個節點，呼叫 backward_fn_()
     → 把梯度透過鏈式法則傳給上游
```

核心就一行：`∂L/∂x = ∂L/∂y × ∂y/∂x`（鏈式法則），每個 op 的 `backward_fn_` 只負責乘上自己的局部梯度。

---

## 程式流程

從零開始訓練一個分類器的完整流程：

```cpp
// ① 建立 Tensor（權重自動 Xavier 初始化）
auto W = Tensor::randn({4, 10});    // requires_grad_ = true
auto b = Tensor::zeros({1, 10});
b->requires_grad_ = true;

for (int epoch = 0; epoch < 100; epoch++) {
    // ② 梯度歸零（每輪都要！不然會累加）
    W->zero_grad();
    b->zero_grad();

    // ③ 前向計算（自動建圖）
    auto z = matmul(x, W);
    auto h = add_bias(z, b);
    auto y = h->relu();

    // ④ 計算 loss
    auto loss = cross_entropy(y->reshape({10}), target);

    // ⑤ 反向傳播（自動算所有梯度）
    loss->backward();

    // ⑥ SGD 更新（w = w - lr × ∂L/∂w）
    W->sgd_step(0.01);
    b->sgd_step(0.01);
}
```

```
① Tensor::randn()    ──▶  隨機初始化權重
② zero_grad()        ──▶  清空上一輪的梯度
③ matmul / relu / ...──▶  前向計算 + 自動建圖
④ cross_entropy()    ──▶  算 loss（scalar）
⑤ backward()         ──▶  拓撲排序 + 鏈式法則 → 所有 grad_ 填滿
⑥ sgd_step(lr)       ──▶  w -= lr × grad
```

---

## 🎯 Demo: Tiny Transformer

這是整個框架的期末考 — 用 TETF2 從零組一個 Transformer，訓練它背一句話。

### 故事

> **問：** 誰是Nami？  
> **答：** Nami是厲害的AI工程師

我們要讓一個 15 個字的 Transformer 學會這句話。沒有 PyTorch，沒有任何外部函式庫，所有運算都是 TETF2 自己刻的。

### 架構

```
輸入: "誰是Nami？Nami是厲害的AI工程師" （字元級 tokenizer，詞表=15）

┌─────────────────────────────────────────────┐
│            Token Embedding [15, 32]         │
│                    +                        │
│         Positional Embedding [20, 32]       │
├─────────────────────────────────────────────┤
│              Self-Attention                 │
│                                             │
│  Q = x @ Wq    K = x @ Wk    V = x @ Wv   │
│                                             │
│  scores = (Q @ Kᵀ) / √dim                  │
│  scores = causal_mask(scores)   ← 看不到未來 │
│  attn = softmax(scores)                     │
│  out = attn @ V → @ Wo                     │
│                                             │
│  x = x + out          ← residual connection │
├─────────────────────────────────────────────┤
│              Feed-Forward Network           │
│                                             │
│  h = relu(x @ W1 + b1)     [dim → ff_dim]  │
│  out = h @ W2 + b2         [ff_dim → dim]  │
│                                             │
│  x = x + out          ← residual connection │
├─────────────────────────────────────────────┤
│              Output Layer                   │
│                                             │
│  logits = x @ W_out + b_out  [dim → vocab]  │
│  loss = cross_entropy(logits, target)       │
└─────────────────────────────────────────────┘
```

### 訓練結果

```
🤖 Tiny Transformer — TETF2

📝 訓練文本: 誰是Nami？Nami是厲害的AI工程師
📊 詞表大小: 15

🏋️ 訓練開始 (lr=0.05, epochs=500)

  Epoch    0 | loss=2.9419 | acc= 2/19 (10.53%)
  Epoch   50 | loss=1.1860 | acc=16/19 (84.21%)
  Epoch  100 | loss=0.3690 | acc=19/19 (100.00%)
  Epoch  150 | loss=0.1329 | acc=19/19 (100.00%)

🎉 提前收斂！ Epoch 169

🔮 推理：
  輸入: 誰是Nami？
  生成: Nami是厲害的AI工程師

✅ 完美！Transformer 成功背誦了這句話！
```

### 如何跑

```bash
make example_transformer && ./example_transformer
```

### 這代表什麼？

從最底層的 `+`、`matmul` 到最頂層的 self-attention、FFN、positional embedding —— **每一個運算都是 TETF2 自己實作的**。

- `embedding()` 查詞向量
- `matmul()` 算 Q、K、V
- `transpose()` 做 Kᵀ
- `scale()` 做 `/ √dim`
- `causal_mask()` 擋住未來
- `softmax()` 算 attention 權重
- `relu()` 做 FFN 激活
- `add_bias()` 加偏置
- `+` 做 residual connection
- `backward()` 自動反向傳播所有梯度

零外部依賴。從零到 Transformer。

---

## 快速開始

```bash
git clone https://github.com/ryansoq/TETF2.git
cd TETF2
make test                 # 跑 34 個測試（含 ASan/UBSan 記憶體檢查）
make example_transformer  # 跑 Tiny Transformer demo
```

```cpp
#include "tetf/tetf.hpp"
using namespace tetf;

// 一層 FC: y = relu(x @ W + b)
auto x = Tensor::from_data({1, 4}, input);
auto W = Tensor::randn({4, 10});
auto b = Tensor::zeros({1, 10});
b->requires_grad_ = true;

auto z = matmul(x, W);
auto h = add_bias(z, b);
auto y = h->relu();

auto loss = cross_entropy(y->reshape({10}), target);
loss->backward();           // 自動反向傳播

W->sgd_step(0.01);          // SGD 更新
b->sgd_step(0.01);
```

---

## 記憶體安全

TETF2 全程使用 **shared_ptr + weak_ptr** 管理記憶體，零裸指標。

| 問題 | 解法 |
|------|------|
| Tensor 生命週期 | `shared_ptr<Tensor>` 自動引用計數 |
| backward 閉包引用 output | `weak_ptr` 避免循環引用 |
| 記憶體洩漏 | ASan (AddressSanitizer) 全程開啟 |
| 未定義行為 | UBSan (UndefinedBehaviorSanitizer) 全程開啟 |

編譯旗標：
```
-fsanitize=address,undefined -g
```

每一個 `make test` 都是在 ASan + UBSan 下跑的，有任何 leak 或 UB 都會立刻爆掉。

---

## 設計哲學

| 原則 | 說明 |
|------|------|
| **Header-only** | 單一檔案 `include/tetf/tetf.hpp`，`#include` 就能用 |
| **零裸指標** | 所有 Tensor 都是 `shared_ptr`，不存在 `new` / `delete` |
| **中文註解** | 每個 op 的數學公式用中文註解寫清楚，適合教學 |
| **Define-by-run** | 計算圖在前向運算時自動建立，跟 PyTorch 同款設計 |
| **教育目的** | 不求效能極致，求每一行都看得懂 |
| **Xavier 初始化** | `Tensor::randn()` 自動用 Xavier uniform |
| **Graphviz 視覺化** | `tensor->draw_dot()` 輸出計算圖 |

---

## 從 TETF v1 到 v2

| | TETF v1 (2019) | TETF2 (2026) |
|--|----------------|--------------|
| 建圖 | 手動 `AddLayer` | 自動 define-by-run |
| 記憶體 | 裸 `new` | `shared_ptr`，零 leak |
| 資料結構 | `vector<node>` | `vector<float>`，cache 友善 |
| Backward | node 遞迴 | tensor 矩陣公式 |
| 註解 | 英文 | 中文數學推導 |
| 測試 | 手動 | 34 個自動化測試 + ASan |
| 視覺化 | ❌ | Graphviz ✅ |
| Transformer | ❌ | ✅ 完整 self-attention |

核心數學沒變 — add 的梯度是 1，matmul 的反向是轉置相乘，鏈式法則串起一切。

---

## License

MIT
