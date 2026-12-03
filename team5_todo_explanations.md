Part A: Understanding the quantiser
TODO 1: quantise_tensor(W, bits)
Q1. What is qmax, and what is it for 8 bits and 2 bits?

qmax is the maximum positive integer that can represent a quantised weight.

Formula: qmax = 2^(bits - 1) - 1

8 bits: qmax = 127, range = -127 to +127.
2 bits: qmax = 1, range = -1 to +1.
Q2. Why do we take the largest absolute weight?

We take the largest absolute weight to calculate a scale that can accommodate every weight without exceeding the allowed quantisation range.

Q3. What does scale mean in plain words?

Scale tells us how much real-world weight value one integer step represents. For example, if scale = 0.05, one integer step represents 0.05 in the original weight.

Q4. Why the if maxabs > 0 else 1.0? What would break without it?

If all weights are zero, maxabs is zero and scale would become zero. Dividing by zero would cause errors or invalid values. Using 1.0 prevents division by zero.

Q5. What does W / scale do?

It converts the original floating-point weights into values measured in integer steps so they can be rounded.

Q6. Why floor(v + 0.5) instead of Python's round()?

Python's round() uses round-to-even for exact halfway values, whereas floor(v + 0.5) rounds halfway values towards positive infinity. This matches the board's rounding behaviour.

Q7. Why clip to ±qmax?

Clipping ensures that no quantised weight exceeds the allowed integer range, preventing overflow and keeping values representable.

Q8. Why int8, even for 2-bit weights?

The computer and board store the quantised values in int8 containers for convenient processing. Even when only three values are used, they can still be stored as int8.

Q9. How do you get the original weight back, roughly?

Multiply the quantised integer weight by its scale.

W_reconstructed = Wq × scale

TODO 2a: calibrate(params, Xcal)
Q1. Why do activations need calibrating when weights don't?

Weights are fixed after training, but activations change depending on the input data. Calibration measures the range of values flowing between layers so they can be represented accurately using integers.

Q2. Why is the first value abs().max(), but later ones just max()?

The input can contain both positive and negative values, so we need the largest absolute value. Later layers use ReLU, which removes negative values, so their activations are non-negative and only the maximum is needed.

Q3. Why loop over params[:-1] and skip the last layer?

The last layer produces the final output scores rather than activations passed into another layer. Therefore, we only need calibration values for inputs to each layer, not another hidden activation after the final layer.

Q4. Why use the float model, and why 300 training windows rather than test windows?

The float model provides accurate reference activations without quantisation errors. We use training windows for calibration so the test data remains unseen and can be used for fair evaluation.

Q5. What do your three numbers (9.45, 27.71, 48.01) mean?

They represent the maximum activation magnitudes measured at three stages of the network:

9.45: maximum absolute input activation.
27.71: maximum activation after the first hidden layer.
48.01: maximum activation after the second hidden layer.
These values help determine the scaling factors used to convert activations into integers.

TODO 2b: quantise(params, act_max, bits)
Q1. Why is in_scale always divided by 127, whatever bits is?

Activations are always quantised to 8 bits (int8, maximum magnitude 127), whatever the weight bit width. Only the weights change bits, so in_scale always divides by 127.

Q2. What is acc_scale?

acc_scale represents how much real value one integer step in the accumulated result represents.

acc_scale = in_scale × w_scale

An integer input multiplied by an integer weight represents the product of their two scales in real-number terms.

Q3. Why must the bias be divided by acc_scale before it is added?

The matrix multiplication produces an integer accumulator measured in units of acc_scale. The bias must be converted into the same integer units before addition so both values represent the same scale.

Q4. Why int32 for the bias, and not int8?

The bias can become much larger after scaling, and it is added to the accumulated products of many weights. Int32 provides a much larger range and prevents overflow.

For example, acc_scale is tiny: layer 0 is:

0.07438 × 0.00252 ≈ 0.00019

So a bias of just 0.1 becomes approximately 534 integer units, far beyond int8's maximum of 127.

TODO 3: int_forward(layers, Xq)
Q1. Why cast to int32 before multiplying? What goes wrong otherwise?

Int8 multiplication and accumulation can overflow because int8 has a very limited range.

For example:

127 × 127 × 600 = 9,677,400

This is much larger than the maximum int8 value of 127.

The sneaky part: NumPy does not raise an error. Int8 × int8 stays int8 and silently wraps around, giving wrong answers with no warning. Int32 provides enough range to safely accumulate these products.

Q2. What is acc in real-number terms?

acc is the integer sum of all input-activation and weight products, plus the quantised bias. Its real-world value is approximately:

real_acc = acc × in_scale × w_scale

Q3. What does M do? Why divide by the next layer's in_scale?

M converts the current integer accumulator into the integer scale required by the next layer.

M = (current in_scale × current w_scale) / (next in_scale)

Dividing by the next layer's input scale ensures the output integers are represented in the correct units for the next layer.

Q4. Why compute M in float32 specifically?

The board implementation in mlp.h uses float32 arithmetic. Using float32 in Python ensures that our Python gives bit-for-bit the same answers as the board's kernel C. Task 6 checks this.

Q5. How does clip(y, 0, 127) do the ReLU at the same time?

ReLU changes all negative values to zero. Clipping to the range 0 to 127 does exactly that while also ensuring the result fits the positive activation range stored in int8.

Q6. Why isn't the last layer requantised? What does it return instead?

The last layer produces the final class scores (logits). These scores are converted back into approximate floating-point values using the accumulator scale.

output = acc × in_scale × w_scale

This allows the model to compare its final class scores without introducing another unnecessary quantisation step.

Q7. How did you prove this function is correct?

We compared the integer forward-pass results against the original float model in the TODO 3 check cell. The experiment showed that int8 inference matched float inference on all 120 test windows (120/120).

Also, 28 unit tests (team5_test_quantiser.py) check ranges, bias units, overflow and determinism. All 28 tests pass.

Part B: Understanding the experimental results
Experimental results:


Bits	Accuracy	Zero weights in layer 0
8	0.900	2%
6	0.900	8%
4	0.900	35%
3	0.850	70%
2	0.383	99%
Q7. Which of your guesses were right, and which were wrong?

My guesses for 8-bit, 6-bit and 2-bit quantisation were approximately correct. My 4-bit guess was wrong because accuracy stayed at 0.900 instead of dropping to 0.850. My 3-bit guess was also too pessimistic because accuracy was 0.850.

Q8. Something that surprised you: why did 4 bits not drop at all, even though 35% of layer-0 weights became zero?

The large-magnitude weights survived quantisation. They dominate the sum in each neuron, so losing smaller weights barely changes which gesture wins. Therefore, the model maintained its original accuracy.

Q9. Why did 2 bits collapse? Use the 99% number in your answer.

At 2 bits, 99% of layer-0 weights became zero, meaning almost all the weights lost their contribution. The model lost too much information, causing accuracy to collapse to 0.383. However, 0.383 is still above chance (0.17) because the 1% of surviving weights in layer 0 and the less-damaged later layers (91% and 84% zeros) still carry a little signal.

Q10. Why is 3 bits only slightly worse than 4, even though 70% of the weights became zero?

Although 70% of the weights became zero, the remaining large-magnitude weights preserved much of the useful information. Since these weights dominate the sum in each neuron, losing smaller weights barely changes which gesture wins. This explains why accuracy only decreased slightly to 0.850.

Q11. One thing you learned that you didn't know before running it.

I learned that the magnitude of a weight matters more than the total number of surviving weights. Large-magnitude weights dominate the sum in each neuron, so many small weights can become zero without changing the predicted gesture.

Part C: Prediction for the next experiment (QAT)
Q12. At 2 bits, will QAT score higher than 0.383? Give a number and a reason.

My prediction is 0.550. QAT should improve accuracy because the model learns to adjust its weights while accounting for quantisation errors during training.

Q13. Will QAT reach the float model's 0.900 at 2 bits? Why or why not?

I do not think QAT will reach 0.900 at 2 bits because only three signed values are available for each weight. Although retraining can compensate for some quantisation errors, the extremely limited precision still causes significant information loss.

What went wrong and how it was fixed
During development, we tested and debugged the quantiser to ensure that the integer calculations were correct and consistent. We used 28 unit tests covering value ranges, bias units, overflow and determinism. All 28 tests passed.

"Importing team_motion failed when running the notebook from outside its folder. We fixed this by running the notebook from the repository folder."

Overall understanding of the quantiser
Our quantiser turns every weight and activation into small integers using scales, allowing the board to run the whole network with integer mathematics while preserving the same predictions as the float model.

