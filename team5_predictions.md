Quantisation Experiment â€“ Q1 to Q13
Context and honesty note

We rounded the trained model's weights to 8, 6, 4, 3 and 2 bits using our own quantiser and tested it on 120 windows. The float baseline accuracy was 0.900, and chance accuracy was approximately 0.17.

Part A: Before the results

P1. What does "fewer bits" actually do to a weight?

Fewer bits mean fewer marks on the ruler, so the gap between marks gets bigger and each weight has to be rounded to a less precise value.

P2. How many possible values does a weight have?

Formula: qmax = 2^(bits-1) - 1, possible values = 2 Ã— qmax + 1.

Bits	qmax	Possible values
8	    127	    255
6	    31	    63
4	    7	    15
3	    3	    7
2	    1	    3

P3. If the gap between marks gets bigger, what happens to a weight that is much smaller than the biggest weight?

It may get rounded to zero because it is too small to reach the nearest non-zero mark.

P4. What's the best accuracy the shrunk model can possibly get, and what's the worst? Why?

Best: Approximately 0.900, matching the float model, if rounding only removes unnecessary detail.

Worst: Approximately 0.17 (1 in 6), because the model might always predict the same gesture. With 20 windows per gesture across 6 gestures, it would still get 20 out of 120 correct.

P5. Your guess for each bit width:

Bits	My guess	Reason
8	0.900	High precision, so very little information is lost.
6	0.900	Enough levels to preserve most useful weights.
4	0.850	Some small weights may become zero, but large-magnitude weights should survive.
3	0.700	Larger gaps cause more rounding errors.
2	0.400	Very few representable values cause significant information loss.

P6. At which bit width do you expect it to break, and why there?

I expect it to break at 2 bits because only three signed values are available, making it difficult to represent different weight magnitudes accurately.

Part B: After the results

Experimental results:

Bits	Accuracy	Zero weights in layer 0
8	0.900	2%
6	0.900	8%
4	0.900	35%
3	0.850	70%
2	0.383	99%

P7. Which of your guesses were right, and which were wrong?

My guesses for 8-bit, 6-bit and 2-bit quantisation were approximately correct. My 4-bit guess was wrong because accuracy stayed at 0.900 instead of dropping to 0.850. My 3-bit guess was also too pessimistic because accuracy was 0.850.

P8. Something that surprised you: why did 4 bits not drop at all, even though 35% of layer-0 weights became zero?

The large-magnitude weights survived quantisation. The weights that became zero at 4 bits were the small ones, and removing them doesn't change the answers: with only those weights set to zero and the rest kept as floats, the model still gets 108/120. So the model kept its original accuracy. 

P9. Why did 2 bits collapse? Use the 99% number in your answer.

At 2 bits, 99% of layer-0 weights became zero, meaning almost all the weights lost their contribution. The model lost too much information, causing accuracy to collapse to 0.383. However, 0.383 is still above chance (0.17) because the 1% of surviving weights in layer 0 and the less-damaged later layers (91% and 84% zeros) still carry a little signal.

P10. Why is 3 bits only slightly worse than 4, even though 70% of the weights became zero?

Although 70% of the weights became zero, the remaining large-magnitude weights preserved much of the useful information. Although 70% of the weights became zero, these were mostly small weights. Setting only those weights to zero gives 104/120, so most of the drop to 0.850 is explained by the lost weights, and the larger surviving weights still carry most of the useful information. This explains why accuracy only decreased slightly to 0.850.

P11. One thing you learned that you didn't know before running it.

I learned that the magnitude of a weight matters more than the total number of surviving weights. I learned that the size of a weight matters more than how many weights survive. Many small weights can be set to zero without changing the predicted gesture: 108/120 at 4 bits even with 35% of layer-0 weights removed.

Part C: Prediction for the next experiment (before QAT)

P12. At 2 bits, will QAT score higher than 0.383? Give a number and a reason.

My prediction is 0.550. QAT should improve accuracy because the model learns to adjust its weights while accounting for quantisation errors during training.

P13. Will QAT reach the float model's 0.900 at 2 bits? Why or why not?

I do not think QAT will reach 0.900 at 2 bits because only three signed values are available for each weight. Although retraining can compensate for some quantisation errors, the extremely limited precision still causes significant information loss.

### Result (QAT measured after my prediction)
| | My prediction | Measured |
|---|---|---|
| 2-bit QAT | 0.550 | 0.775 (93/120) |

I underestimated QAT. Retraining with the rounding inside the forward pass let the model move its useful weights to values that survive at ±1 × scale, so far fewer important weights were lost than I expected. It still did not reach 0.900 because three levels per weight is very coarse. 
