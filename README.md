# 手搓两层MLP实现MNIST手写数字识别

深度学习练习。用两种方式实现两层 MLP，在 MNIST 数据集上训练并识别手写数字。

- [手写版](my_first_simple_nn.ipynb) 手动定义参数、前向计算与参数更新。
- [`nn.Module` 版](first_simple_nn%28Module%29.ipynb) 用 PyTorch 的 `nn.Linear` 定义网络，用 SGD 训练。

## “MINST”优化版

[打开优化版 Notebook](first_simple_nn_Plus.ipynb)

相比于前面的 MNIST 实现，优化版有五项改进。

1. **网络结构与批归一化**：原来的一层 128 单元扩为两层隐藏层，每层 256 单元。每个隐藏层的线性变换后都接 `BatchNorm1d`，用于稳定训练，再接 ReLU 和 `Dropout(0.2)`。
2. **AdamW 优化器**：从 SGD 改为 AdamW，按各参数的梯度统计自适应调整更新幅度，并使用解耦权重衰减。
3. **动态学习率**：将固定学习率 `0.1` 改为以 `1e-3` 为基准的逐批次调度。前 10% 的计划训练步数用于预热，之后采用余弦退火。
4. **验证集与早停**：从原训练集划出 10% 作为验证集。验证损失连续 6 轮未改善时停止训练，最终用验证损失最低时的模型评估测试集。
5. **设备选择与并行加载**：有可用 CUDA 时，将模型和每批数据移到 GPU，否则在 CPU 上运行。训练数据加载器用 `num_workers=4` 启动 4 个工作进程并行准备图片批次。

## 极简RNN语言模型

一个基于 PyTorch 从零手搓的微型 RNN 语言模型。纯靠底层张量拼接，实现了从零构建词表、制作错位训练对，到训练和文本生成的完整流程。

[打开 Notebook](RNN_sentence_demo.ipynb) · [查看分词语料](rnn_corpus.txt)

语料共 96 句，每行一句，词与词之间用空格分隔。运行前，将 `corpus_path` 指向下载后的 `rnn_corpus.txt`。
