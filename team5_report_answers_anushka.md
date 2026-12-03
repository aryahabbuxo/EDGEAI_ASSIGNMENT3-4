**Q4. Where did PTQ break, and why?**

PTQ stayed at 90.0% accuracy with 8, 6 and 4 bits, fell a little to 85.0% at 3 bits, and broke at 2 bits, where it dropped to 38.3% (46 of 120 windows).

At 2 bits each weight can only be -1, 0 or +1 times one step size, and the step size is set by the largest weight in that layer. A weight has to be at least about half of the largest one, or it rounds to 0. At 3 bits this limit is about 1/6 of the largest weight and at 4 bits about 1/14, so many more weights survive there.

At 2 bits, 99.0% of the weights in layer 0, 90.7% in layer 1 and 83.9% in layer 2 became 0. With only layer 0 at 2 bits (the others at 8 bits) the model still got 91 of 120 windows right, with only layer 1 it got 98, and with only layer 2 it got 84. With all three at 2 bits it got 46. So the collapse comes from the damage in all layers adding up, not from one layer alone. The model also never had a chance to adapt, because the rounding happened after training.

**Q5. Why does QAT recover most of it? What does x + (q - x).detach() do?**

In QAT the model trains for 15 more epochs with the rounding switched on, so it adjusts its weights to give right answers after rounding. At 2 bits, accuracy rose from 38.3% to 77.5% (93 of 120 windows). It is still below the float model, and each weight still has only three possible values.

Here x is the original value and q is the rounded one. In the forward pass the two x terms cancel, so the result is q and the model works with rounded values. In the backward pass, detach() makes (q - x) a constant, so the gradient goes to x as if there were no rounding. This is the straight-through estimator. It is needed because rounding is flat almost everywhere, so its true gradient is zero and the weights would not learn.

At 8, 6 and 4 bits, QAT scored 92.5%, a little above the float model's 90.0%. This is not because rounding helps: the float model trained for the same 15 extra epochs without rounding also scored 92.5%. So at 2 bits the fair comparison is 77.5% against about 92.5%.
