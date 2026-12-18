I will give you a question, a correct answer, and a response from a model. Mark the response CORRECT if it contains the correct answer. Otherwise, mark it WRONG. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, it is also CORRECT. If the response only contains a subset of the information required by the answer, it is WRONG. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still CORRECT.

Question: $question

Correct Answer: $gold

Model Response: $answer

Reply with JSON: a one-sentence "reasoning", then a "verdict" of "CORRECT" or "WRONG".
