


# CNN with MNIST - Complete Notes

---

## 1. Why We Reshape the Data

When MNIST loads, the images come in shape `(60000, 28, 28)` — 60,000 images each 28×28 pixels. But CNNs in Keras expect 4D input in the format `(samples, height, width, channels)`. So we reshape to `(60000, 28, 28, 1)`, adding a channel dimension. The `1` means grayscale — just one color channel. A color image would have `3` channels for R, G, B. Without this reshape, Keras doesn't know what kind of image it's dealing with and will throw a shape error.

---

## 2. Why We Convert to float32

Pixel values originally come as `uint8` — whole numbers from 0 to 255. Neural networks need decimals because operations like weight multiplication and gradient computation produce decimal results. `uint8` can't store decimals so it would just cut them off, destroying precision. We use `float32` and not `float64` because `float64` is overkill — the extra precision doesn't improve accuracy, uses twice the memory, and GPUs are heavily optimized for `float32`. It is the standard for deep learning.

---

## 3. What to_categorical Does

`to_categorical` converts integer labels into one-hot encoded vectors. For example the label `7` becomes `[0, 0, 0, 0, 0, 0, 0, 1, 0, 0]` — a vector of length 10 with a `1` in position 7. The output shape should be `(10000, 10)` — 10,000 test images each with a vector of length 10 for digits 0–9. If you see a weird shape like `(10000, 10, 2, 2, 2)` it means something went wrong before — likely installing libraries without restarting the kernel. Always do Restart and Run All after pip installs.

---

## 4. What verbose Does in model.fit

`verbose` controls how much training progress is printed. `verbose=0` prints nothing, `verbose=1` shows an animated progress bar, and `verbose=2` shows one clean summary line per epoch. We use `verbose=2` because it's cleaner in notebooks — no flickering progress bars, just the loss and accuracy per epoch.

---

## 5. Epochs and Batch Size

The MNIST training set has 60,000 images. With `batch_size=200`, the model takes 200 images at a time, learns from them, updates its weights, then moves to the next 200. This means one epoch has `60,000 / 200 = 300` steps. After completing all 300 steps the model has seen the entire dataset once — that is one epoch. With `epochs=10`, it repeats this 10 times. Think of it like studying a textbook — the batch is reading 200 pages then taking notes, one epoch is finishing the whole book once, and 10 epochs is re-reading the book 10 times.

---

## 6. What Adam Is

Adam stands for Adaptive Moment Estimation. It is an optimizer — the algorithm that controls how the model updates its weights after each batch. Basic optimizers like SGD use the same step size for every weight. Adam is smarter — it gives each weight its own adaptive step size by tracking two things: which direction the gradient has been going (momentum) and how big the gradients have been recently (velocity). Think of it like walking down a hill in fog — SGD always takes the same size step, while Adam takes bigger steps on flat areas and smaller steps near the bottom. Adam is the most popular optimizer because it combines the best ideas from all previous optimizers and works well out of the box. Its default learning rate is `0.001` but you can override it manually with `Adam(learning_rate=0.01)`.

---

## 7. What model.evaluate Returns

`model.evaluate` returns two values matching what you defined in compile — `loss` and `accuracy`. `scores[0]` is the loss, which measures how wrong the model is — closer to 0 is better. `scores[1]` is the accuracy — how often the model is correct. A result of `0.9871` means 98.71% accuracy, meaning out of 10,000 test images the model got 9,871 right and only 129 wrong.

---

## 8. How the CNN Architecture Works

The first layer `Conv2D(16, (5,5))` creates 16 filters each of spatial size 5×5. Each filter slides across the image and produces one feature map, so 16 filters produce 16 feature maps. The number of output feature maps from one layer becomes the number of input channels for the next layer. So after the first Conv2D the output is `(24, 24, 16)` — 16 channels. MaxPooling reduces the spatial size but keeps the number of channels the same, giving `(12, 12, 16)`.

The second layer `Conv2D(8, (2,2))` creates 8 filters. You define only the number and spatial size — Keras automatically extends the depth to match the input channels, so each filter is actually `(2, 2, 16)` under the hood. Each of the 8 filters looks across all 16 input channels and produces one output map, giving 8 output feature maps.

---

## 9. Why Fewer Filters in the Second Layer

The first layer detects simple features like edges, corners, and basic lines. The second layer combines those into more complex patterns like curves and shapes. Since the second layer sees richer information it needs fewer filters to capture the important combinations. For a simple dataset like MNIST — just handwritten digits — 16 filters then 8 filters is enough. Using more would waste computation and risk overfitting. For harder problems like face recognition you would typically increase filters with each layer like 16 → 32 → 64.

---

## 10. How Batch Size Affects Speed and Accuracy

**Speed** — batch size does affect speed. With a small batch of 32, there are `60,000 / 32 = 1,875` steps per epoch — more updates means more overhead and slower training. With a larger batch of 200, there are only 300 steps — fewer updates and faster training. GPUs also love large batches because they can process many images in parallel efficiently.

**Accuracy** — smaller batches generally give better accuracy. Each batch is a random sample of the dataset. With small batches, every update is based on a different random slice of data so the model gets pushed in slightly different directions each time — like getting feedback every 32 throws of a basketball instead of one average tip after 200 throws. This helps the model explore more solutions and generalize better instead of getting stuck following one average path. Large batches give smooth, stable updates but can get stuck in suboptimal solutions.

---

## 11. How the Number of Epochs Affects Training

More epochs means more time — every extra epoch is one full pass through all 60,000 images again, so it scales linearly.

For accuracy, too few epochs means the model didn't learn enough — underfitting. Too many epochs causes overfitting — the model stops learning patterns and starts memorizing the training data. This is exactly like doing the same math exercises over and over. After about 5 times you fully understand the concept, but after that you are just memorizing those specific problems rather than learning the actual concept. You can see this clearly in the training results — after epoch 7 the validation accuracy started dropping while training accuracy kept rising, meaning the model was memorizing the training images but failing on new unseen ones. The goal is to find the sweet spot where the model has learned the real patterns without memorizing the specific examples it trained on.
