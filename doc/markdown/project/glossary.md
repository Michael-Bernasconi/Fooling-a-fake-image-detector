# Glossary

All the technical terms of the project, explained simply. Each entry is short: it says what the term means, and why it matters here.

The terms are split into six groups:

1. [Images and data](#1-images-and-data)
2. [Neural networks](#2-neural-networks)
3. [Training](#3-training)
4. [Output of a detector](#4-output-of-a-detector)
5. [Attacks](#5-attacks)
6. [Metrics](#6-metrics)

---

## 1. Images and data

### Pixels in [0, 1]
An image is a grid of pixels. Each pixel has three values: red, green and blue. In the files, each value goes from 0 to 255. In the code we divide it by 255, so it goes from 0 to 1. All the detectors and all the attacks work on these values.

### Tensor
The way PyTorch stores numbers. An image is a tensor of shape `(3, H, W)`: 3 colour channels, H rows, W columns. A group of N images has shape `(N, 3, H, W)`.

### Crop
A cut-out of the image. We take the central cut-out of 224×224 pixels. Cropping does not change the pixels: it copies them as they are.

### Resize
Changes the number of pixels of the image: it enlarges it or shrinks it. Unlike a crop, it computes new pixels from the old ones. So it can remove the finest details.

### Bilinear resize
A way to compute the new pixels: each new pixel is a weighted average of the four nearest old pixels.

### Antialias
When an image is shrunk a lot, each new pixel must represent many old pixels. With antialias, the new pixel is the average of all the pixels it covers. Without it, many old pixels would be ignored, and artefacts would appear (aliasing).

### Resize inside the model
Each detector works at its own size: 32×32, 64×64 or 224×224. We give all of them the same 224×224 crop, and each detector resizes it by itself, as its first step. So the attack always changes the same pixels, whatever the detector.

### Normalisation
Each pixel value has a mean subtracted and is divided by a standard deviation: `(x − mean) / std`. The values are those of the images the network was trained on (ImageNet or CLIP). The normalisation is also inside the model, so the attack works on pixels in [0, 1].

### Differentiable
An operation is differentiable if we can compute how its output changes when its input changes. Resize and normalisation are differentiable. So the gradient goes through them and reaches the pixels.

### Train, validation and test sets
The CIFAKE images are split into three groups.
- Train set: the network learns from these images.
- Validation set: checks the network during training, and is used to choose the best epoch.
- Test set: measures the network at the end, only once. The network has never seen these images.

### Data augmentation
Small random changes to the training images, to give the network more variety. We use only the horizontal flip. Other changes, such as blur or random crops, could remove the traces of the generator.

### Common evaluation set
The 9,999 crops of 224×224 pixels from Synthbuster (9,000 fake) and RAISE (999 real). All three detectors can take them as input.

### Domain and domain shift
The domain is the kind of images a network was trained on. If the network receives very different images, it works worse: this is the domain shift. For example, the small CNN and the ResNet-18 are trained on CIFAKE and work poorly on the Synthbuster and RAISE crops.

### JPEG
A lossy compression format: to take less space, it removes fine details that the eye barely sees. The quality goes from 1 to 100: the lower it is, the more details disappear.

### PNG
A lossless compression format: the saved image is identical to the original.

---

## 2. Neural networks

### Neural network
A function with many adjustable numbers. It receives an image and returns an answer. Training it means adjusting those numbers.

### Weights (parameters)
The adjustable numbers of the network. The small CNN has 0.29 million, the ResNet-18 11.2 million, UnivFD 304 million.

### Layer
One step of the network. The image goes through the layers one after the other.

### CNN (convolutional neural network)
A network made mostly of convolutions. It is the most common kind of network for images.

### 3×3 convolution
A small filter of 3×3 pixels that slides over the whole image. It looks for a local pattern, such as an edge or a texture.

### Channel
Each filter of a convolution produces a channel: a map that shows where its pattern appears. A layer with 64 channels has 64 different filters.

### BatchNorm
Brings the outputs of a convolution back to a stable scale. Training becomes faster and smoother.

### ReLU
Sets negative values to zero and leaves positive values unchanged. Without this step, the network could only represent simple (linear) relations.

### Max-pooling
Halves the width and the height, keeping the largest value of each 2×2 square. The next layers then see larger areas of the image.

### Global average pooling
Reduces each channel to a single number, its average. At the end of the small CNN, 128 numbers per image are left.

### Dropout
During training, it switches off a random part of the numbers (30% in the small CNN). The network cannot rely on a few of them, so it memorises less. At test time it does nothing.

### Linear layer
A weighted sum of its inputs. It is the last layer of all three detectors: it gives the final result.

### ResNet and residual connection
ResNet is a widely used deep network. Its key idea is the residual connection: each block adds its input to its output. So the information is not lost through the many layers.

### ImageNet
A dataset of 1.2 million photos of 1,000 classes of objects. Many networks are first trained on ImageNet, and then adapted to other tasks.

### Pre-training
A network is pre-trained if someone has already trained it on another task. The ResNet-18 is pre-trained on ImageNet.

### Fine-tuning
Adapting a pre-trained network to a new task, by training it further on the new data. We fine-tune the ResNet-18 on CIFAKE.

### Frozen
A layer is frozen if its weights no longer change. In UnivFD, CLIP is frozen.

### CLIP
A model by OpenAI, trained on 400 million image–text pairs. Its image encoder is the first block of UnivFD.

### Encoder
The part of a network that turns the input into a vector of numbers describing it. The CLIP encoder turns an image into 768 numbers.

### Features
The numbers produced by an encoder. They describe the content of the image in a form that is useful for a decision.

### ViT-L/14
The kind of CLIP encoder used by UnivFD: a large (L) Vision Transformer, which splits the image into squares of 14×14 pixels.

### float32 and float16
Two precisions the computer uses to store numbers. float32 is more precise, float16 takes half the memory. For the attacks we use float32, because it gives more precise gradients.

---

## 3. Training

### Label
The right answer for an image: 0 if it is real, 1 if it is fake.

### Loss function
Measures how far the answer of the network is from the right label. It is almost zero if the network answers correctly and with confidence. It is large if the network is wrong with confidence. Training the network means lowering the loss.

### Binary cross-entropy (BCE)
The loss for a network with a single output. The small CNN and the attacks use it.

### Cross-entropy (CE)
The loss for a network with one output per class. The ResNet-18, which has two outputs, uses it. With two classes, it is equal to the BCE.

### Gradient
Tells how to change each number to lower (or raise) the loss. In training it is computed with respect to the weights. In the attacks it is computed with respect to the pixels.

### Backpropagation
The method used to compute the gradient: it starts from the loss and goes backwards, layer by layer, down to the weights or the pixels.

### Optimiser
The rule that uses the gradient to update the weights.

### AdamW
The optimiser we use. It adapts the size of the step to each weight. It includes the weight decay.

### Weight decay
Pushes the weights towards small values. So the network memorises less.

### Learning rate
The size of the update step of the weights. Too large: training is unstable. Too small: training is slow.

### Cosine schedule
The learning rate goes down from its starting value to 0, following a cosine curve. Large steps at the start, small steps at the end to refine.

### Batch
The group of images used for one update of the weights. We use 128 images during training.

### Epoch
One full pass over all the training images. With 90,000 images and batches of 128, one epoch makes about 700 updates.

### Overfitting
The network learns the training images by heart, including useless details, and works worse on new images. It shows when the training loss goes down while the validation loss goes up.

### Model selection
After each epoch we measure the accuracy on the validation set. At the end we keep the weights of the best epoch.

### Seed
The number that fixes all the random choices: data split, initial weights, order of the images. With the same seed, the result can be repeated. We use 0.

---

## 4. Output of a detector

### Detector
A network that says whether an image is real or generated.

### Logit
The number the detector returns for each image. If it is positive, the image is classified as fake. If it is negative, as real.

### Sigmoid
Turns the logit into a probability between 0 and 1: `P(fake) = sigmoid(logit)`.

### P(fake)
The probability, according to the detector, that the image is fake.

### Threshold
The value of P(fake) above which an image is classified as fake. We use 0.5, that is logit > 0.

### Softmax
Turns several logits, one per class, into probabilities that add up to 1. With two logits `[z_real, z_fake]`, the probability of fake is equal to `sigmoid(z_fake − z_real)`. This is why the ResNet-18, which has two outputs, can return a single logit.

---

## 5. Attacks

### Adversarial attack
Changing an image very slightly, in an almost invisible way, so that the detector makes a mistake. In this project: making a fake image be classified as real.

### Perturbation
The change added to the image: `x_adv = x + perturbation`, where `x` is the original image and `x_adv` the attacked one.

### Targeted attack
The attack pushes the detector towards a specific answer. In this project the wanted answer is always "real".

### ε (epsilon, budget)
The largest change allowed for each pixel value. With ε = 4/255, no value can change by more than 4 levels out of 255. The larger ε, the stronger the attack, but the more visible the change.

### L∞ norm
The largest change among all the pixel values: `‖x_adv − x‖∞`. The constraint of the attack is `‖x_adv − x‖∞ ≤ ε`.

### ε-ball
The set of all the images that satisfy `‖x_adv − x‖∞ ≤ ε`. The attacked image must stay inside this set, and inside [0, 1].

### FGSM
Fast Gradient Sign Method. One single step: each pixel value moves by ε in the direction given by the sign of the gradient. It is fast, but not always effective.

### PGD
Projected Gradient Descent. Many small FGSM-like steps. After each step, the image is brought back inside the ε-ball and inside [0, 1]. It is slower than FGSM, but stronger.

### Projection
The PGD step that brings the image back inside the constraints: every pixel value that left the ε-ball or [0, 1] is moved back to the nearest limit.

### Step size (α)
How much each pixel value moves at each PGD iteration.

### Random start
PGD does not start from the original image, but from a random point inside the ε-ball. So it explores better, and more often finds an image that fools the detector.

### White-box
The attack knows the whole detector, and uses its gradient.

### Transfer
The attack is built on one detector (source) and tested on another (target). If it works, the attack "transfers".

### 8-bit quantisation
Bringing each value back to one of the 256 possible levels, as happens when the image is saved as PNG. A very small perturbation could disappear in this step, so we apply it before measuring.

### torchattacks
A Python library with many attacks already written and tested. We use it to check that our FGSM and PGD are correct.

---

## 6. Metrics

### Accuracy
The fraction of images classified correctly. It depends on the threshold.

### Accuracy on real and on fake images
The fraction of real images classified as real, and the fraction of fake images classified as fake. They show whether the detector makes more mistakes in one direction.

### Balanced accuracy
The mean of the accuracy on real images and the accuracy on fake images. It is useful when one class has many more images than the other: in the common evaluation set there are 9 fake images for each real one.

### AUC
The probability that a fake image chosen at random gets a higher P(fake) than a real image chosen at random. It does not depend on the threshold: it measures how well the detector separates the two classes.
- 1: perfect separation.
- 0.5: same as guessing.
- Below 0.5: to the detector, the fake images look more real than the real ones.

### ROC curve
The plot that shows, for every possible threshold, how many fake images are detected and how many real images are mistaken for fake. The AUC is the area under this curve.

### ASR (attack success rate)
The fraction of attacked fake images that the detector classifies as real. It counts only the fake images that the detector detected before the attack: an image that was already misclassified is not a success of the attack.

### PSNR
Measures how similar the attacked image is to the original, in decibels. The higher it is, the smaller the change. Usually, above about 40 dB the difference is hard to see.

### WPSNR
Like the PSNR, but it weights the differences by the sensitivity of the human eye: changes that are more visible count more.
