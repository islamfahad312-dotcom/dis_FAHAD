# Report

## Part A: Checking the data

Why the results are misleading:

(i)The default loader, load_dataset("khondoker/SentNoB"), joins the three files into one train split.

(ii) Many comments are repeated across the train, validation and test files. 362 of the 1,586 test rows (about 23%) are also in train, so the test score would look better than it should.

(iii) 118 train comments have more than one label.

Fix: The default loader wasnt used instead i loaded train,val,test seperately. I checked for missing data in train and validation and found none. I normalized the text first, because it showed more repeats (542 before, 1,342 after). Then I removed comments with mixed labels, kept one copy of each repeat and removed from train and validation anything found in test. I also removed from train anything found in validation. The test set was not changed.

| Rows | Train | Val | Test |
|---|---|---|---|
| Before cleaning | 12,575 | 1,567 | 1,586 |
| After cleaning | 10,415 | 1,503 | 1,586 |

## Part C: Building and comparing

For the teacher I fine-tuned BanglaBERT on the gold labels with a learning rate of 2e-5. The best validation macro-F1 I got from it was 0.6939, so I saved that version and used its logits for the students.

All four students start from the same BanglaBERT small model. To keep the comparison fair I did not change anything between them except the loss. They all see the same cleaned comments, with a learning rate of 5e-5, a batch size of 32 and a maximum length of 128 tokens. I trained each one with seeds 0, 1 and 2. After every epoch I checked the validation macro-F1 and kept the best epoch.

The loss is written directly in PyTorch instead of using a ready-made distillation loss. Before training, the KL part was compared with PyTorch's own KL function and both gave the same values.

Choosing T: I trained S3 with seed 0 for each temperature.

| T | Validation macro-F1 |
|---|---|
| 1 | 0.6612 |
| 2 | 0.6571 |
| 4 | 0.6596 |
| 8 | 0.6583 |

T = 1 was the best, so I used it for S3 and S4. But the four scores are very close.

Test results:

| Model | Test macro-F1 | Parameters | CPU latency |
|---|---|---|---|
| Teacher | 0.6778 | 110,619,651 | 79.0 ms |
| S1 | 0.6476 ± 0.0062 | 13,738,755 | 18.9 ms |
| S2 | 0.6483 ± 0.0034 | 13,738,755 | 18.3 ms |
| S3 | 0.6521 ± 0.0021 | 13,738,755 | 18.5 ms |
| S4 | 0.6531 ± 0.0041 | 13,738,755 | 18.3 ms |

Student scores are mean ± std over 3 seeds. The teacher was trained once. Latency is the median time for one comment on a Kaggle CPU over 100 comments, with the tokenizer included.

The student is about 8 times smaller and about 4 times faster than the teacher. It loses about 0.025 to 0.03 macro-F1.

I predicted S3 > S4 > S2 > S1 (see PREDICTIONS.md). The result was S4 > S3 > S2 > S1, so only the top two were swapped and they are almost equal.

## Part D: Explanation

### Question 1

Let a be the teacher's softmax output and b the student's, both with temperature T:

$$a_i = \frac{e^{t_i/T}}{\sum_j e^{t_j/T}} \qquad b_i = \frac{e^{s_i/T}}{\sum_j e^{s_j/T}}$$

$$KL = \sum_i a_i \ln \frac{a_i}{b_i} = \sum_i a_i \ln a_i - \sum_i a_i \ln b_i$$

Putting in ln b:

$$KL = \sum_i a_i \ln a_i - \sum_i a_i \left( \frac{s_i}{T} - \ln \sum_j e^{s_j/T} \right)$$

Now I differentiate with respect to one student logit. The first part has no s in it, so it becomes 0:

$$\frac{\partial KL}{\partial s_k} = 0 - \frac{a_k}{T} + \frac{1}{T} \cdot \frac{e^{s_k/T}}{\sum_j e^{s_j/T}} = \frac{b_k - a_k}{T}$$

When T is large, e^x is about 1 + x, so this becomes (C is the number of classes, here 3):

$$\frac{\partial KL}{\partial s_k} \approx \frac{(s_k - \bar{s}) - (t_k - \bar{t})}{C T^2}$$

Why T²: the KL gradient shrinks roughly by 1/T². Multiplying by T² cancels this, so the KL part stays about equally strong for any T.

Example with real logits from one validation comment. The gold label is negative. The teacher says negative but S3 (seed 0) says neutral. The order is neutral, positive, negative and I look at the negative class.

Teacher logits t = [−0.088, −2.127, 2.291]

S3 logits s = [1.837, −0.358, −1.602]

|  | T = 1 | T = 8 |
|---|---|---|
| Teacher a | 0.084, 0.011, 0.905 | 0.320, 0.248, 0.431 |
| Student b | 0.874, 0.097, 0.028 | 0.415, 0.315, 0.270 |
| KL | 2.924 | 0.060 |
| Gradient without T² | (0.028 − 0.905) / 1 = −0.877 | (0.270 − 0.431) / 8 = −0.020 |
| Gradient with T² | −0.877 | −1.292 |

The gradient is negative, so training pushes this student logit up, towards the teacher. Without T² the push at T = 8 is very small.

At T = 8 without T², my S3 would become almost the same as S1, because only the gold label would really be teaching it. In my case the average gradient size over the 1,503 validation comments at T = 8 without T² was 0.0031 for the KL part, while the gold part was 0.228. So T² is needed to bring the KL part back to scale.

### Question 2

| Model | Test macro-F1 |
|---|---|
| Teacher | 0.6778 |
| S1 | 0.6476 ± 0.0062 |
| S2 | 0.6483 ± 0.0034 |
| S4 | 0.6531 ± 0.0041 |
| S3 | 0.6521 ± 0.0021 |

S1 to S2: S1 uses only the gold label. S2 uses the gold label and the teacher's hard label. This did not really change the performance (+0.0006). The teacher already agrees with the gold label on 92.5% of the train comments, so S2 mostly learns the same thing as S1.

S2 to S4: this adds the teacher's confidence. S4 keeps the top probability and averages the two non-top ones. This step looks helpful. The score went up by 0.0049 (about 0.7% relative) and it went up for all three seeds.

S4 to S3: this adds the dark knowledge. But S3 could not do better than S4. It was slightly lower (−0.0011).

So my results suggest that the teacher's confidence helped, but the dark knowledge did not.

### Question 3

The teacher's average top-class probability was 0.904 on train and 0.865 on validation. It agreed with the gold label on 92.5% of train but only 72.4% of validation. So the teacher has partly memorised the train comments.

Because the top probability is so high, the soft label becomes close to a hard label. Only about 0.096 is left for the other two classes, so the student cannot learn much dark knowledge from it.

Fix: we can use a k-fold split to make the soft labels. For example, split train into 5 parts. Each time we take a fresh teacher, train it on 4 parts and use it to make soft labels for the part that was left out. We repeat this for all 5 parts. Then the student is trained on the gold labels and these soft labels. This way the teacher never labels a comment it has already seen. I have not tested this.

### Question 4

These are the gaps between students with the same seed, over 3 seeds.

| Gap | Mean | Std |
|---|---|---|
| S2 − S1 | +0.0006 | 0.0083 |
| S4 − S2 | +0.0049 | 0.0026 |
| S3 − S4 | −0.0011 | 0.0021 |
| S3 − S1 | +0.0044 | 0.0081 |

Only S4 − S2 is bigger than the variation across seeds. But I had only 3 seeds, so I am not sure about it either.

What I cannot conclude:

(i) The gaps are too small to rank the four students properly.

(ii) In my test T = 1 was used, but changing the epoch or learning rate could give another T as the optimum.

(iii) It cannot be said that this order will always hold. The gaps are very small, so the results could be changed by a different training recipe, like the number of epochs or the learning rate.

(iv) It cannot be said that dark knowledge never helps. Only one dataset with 3 classes and one teacher were used.

## Part E: Errors

The teacher and S3 (seed 0) gave different answers on 326 of the 1,586 test comments. The teacher matched the gold label in 149 of them, S3 in 109 and neither in 68. I took 10 of these at random. The number in brackets is the model's probability.

(i) **আরে বাবা এদেখি অভিনব পদ্বতিতে ভিক্ষা । কি করছেন আমাদের সম্মানিত প্রশাষন** (row 68)\
Gold: neutral. Teacher: negative (0.77). S3: positive (0.89).\
Teacher is right and the gold label looks wrong. This is a sarcastic complaint. S3 may have taken "অভিনব" and "সম্মানিত" as real praise.

(ii) **যে দাম , এতা কি গাড়ি না বিমান** (row 294)\
Gold: negative. Teacher: negative (0.66). S3: neutral (0.91).\
Teacher is right. It is a joke about the high price. S3 may have read it as a normal question.

(iii) **১০ অথবা ১৫ আগে না কাটলে ভালো সিট পাবেন না** (row 298)\
Gold: neutral. Teacher: neutral (0.91). S3: negative (0.89).\
Teacher is right. It is only advice. S3 may have been confused by "না", which comes twice.

(iv) **এই রকম বিস্বাদ রান্না জীবনে প্রথম খাওয়া হলো** (row 622)\
Gold: negative. Teacher: negative (0.93). S3: positive (0.98).\
Teacher is right. "বিস্বাদ" means tasteless. S3 seems to have missed this word.

(v) **নারে ভাই ফলস না , আপনি একদিন খেয়েই দেখেন** (row 708)\
Gold: neutral. Teacher: neutral (0.56). S3: positive (0.47).\
Not clear. The person is telling someone to try the food, so positive also makes sense. Both models are unsure too.

(vi) **পেট ভোরে খাওয়ার পর ও আপনার ভিডিও দেখলে আবার খিদে পেয়ে যায়** (row 727)\
Gold: positive. Teacher: positive (0.96). S3: negative (0.48).\
Teacher is right. It is a compliment, but there is no direct praise word, so S3 may have missed it.

(vii) **ভাই ঘাইমা যাইতেছেন । এসি নাই ? তাহলে তো ১৬ আনাই বৃথা** (row 732)\
Gold: negative. Teacher: negative (0.45). S3: neutral (0.62).\
Teacher is right. "১৬ আনাই বৃথা" is a complaint. The dialect may have confused S3.

(viii) **বাংলাদেশের এই রকম হওয়া স্বাভাবিক কারণ এরাই আওয়ামী লীগকে ভোট চুরি করে ক্ষমতায় এনেছে এটা কোন ব্যাপার না** (row 747)\
Gold: negative. Teacher: neutral (0.48). S3: negative (0.91).\
S3 is right. The comment is accusing someone. Words like "স্বাভাবিক" and "কোন ব্যাপার না" may have made it look neutral to the teacher.

(ix) **এটা ভাল , এর চেয়ে অনেক ভাল জায়গা টা ছেরে দেয়াটা কি উচিৎ** (row 1197)\
Gold: negative. Teacher: negative (0.47). S3: positive (0.98).\
Teacher is right, but the comment is mixed. It says "ভাল" twice but complains about leaving a better place. S3 may have looked only at "ভাল".

(x) **বাংলাদেশের প্রত্যক্টা পইয়েন্টে পইয়েন্টে চূর বসাইচে সরকার ? /** (row 1363)\
Gold: negative. Teacher: neutral (0.92). S3: negative (0.97).\
S3 is right. It is an accusation written like a question. "চূর" is a misspelling, so the teacher may have missed it.

In total the teacher was right 7 times, S3 was right 2 times and 1 was not clear. Sarcasm and complaints written as questions caused many of the mistakes. S3 was sometimes very sure even when it was wrong, like in (iv) and (ix). But 10 comments are too few to say this is a pattern.
